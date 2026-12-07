//! Diagnostic only. Frozen uniform policy; no Trainer, learning, source edits or checkpoint writes.
use std::{collections::{HashSet,HashMap},env,fs,path::Path};
use serde_json::{json,Value};
use zoom8_mccfr::{game::{abstract_actions,ActionList,BetSizing,Deal,GameConfig,HistKey,State,Street},
    mixed,sha_abstraction::tables::BucketTables,sha_cards::Rng,store::infoset_key};

fn mix(mut x:u64)->u64 {
    x = (x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x^(x>>27)).wrapping_mul(0x94d049bb133111eb);
    x^(x>>31)
}

#[derive(Default)]
struct Counts {
    visits:[usize;4], at_least_3_raises:usize, first_visits:usize, first_rows:usize,
    full:HashMap<u64,u8>, semantic:HashSet<(u32,u32)>, ordinal:HashSet<(u32,u32)>,
    current:HashSet<(u64,u32)>,
    joint_role_current:HashSet<(u32,u64,u32)>, action_roles:HashSet<(u32,u32)>,
    by_street_unique:[usize;4],
    // Exact interned path ids. Distinct prefix/token pairs never share an id.
    semantic_path:HashMap<(u32,u32),u32>, ordinal_path:HashMap<(u32,u32),u32>, role_path:HashMap<(u32,u32),u32>,
}
fn intern(m:&mut HashMap<(u32,u32),u32>, parent:u32, symbol:u32)->u32 {
    let id=m.len() as u32+1; *m.entry((parent,symbol)).or_insert(id)
}
struct Walker<'a> { sizing:&'a BetSizing, buckets:[[u32;4];8], player:usize, sample:u64 }
impl Walker<'_> {
    fn visit(&self, s:State, h:HistKey, ordinal:HistKey, sid:u32, oid:u32, rid:u32, c:&mut Counts) {
        if s.is_terminal() || s.is_folded(self.player) { return; }
        let actor=s.to_act().unwrap();
        let street=s.street().idx(); let bucket=self.buckets[actor][street];
        let full=infoset_key(mixed::history_key_v7(&s,&h,self.sizing),bucket);
        let visit=c.full.entry(full).or_default();
        if *visit==0 {c.by_street_unique[street]+=1;}
        *visit |= if actor==self.player {1} else {2};
        c.semantic.insert((sid,bucket)); c.ordinal.insert((oid,bucket));
        let public=mixed::history_key_v5(&s,&h,self.sizing);
        c.current.insert((public,bucket));
        c.joint_role_current.insert((rid,public,bucket)); c.action_roles.insert((rid,bucket));
        c.visits[street]+=1;
        c.at_least_3_raises+=usize::from(street>0 && s.hand().n_raises()>=3);
        let mut m=ActionList::new(); abstract_actions(&s,self.sizing,&mut m);
        let n=m.len();
        let draw=mix(self.sample^ordinal.key().rotate_left(17));
        let op=((u128::from(draw)*n as u128)>>64) as usize;
        for i in 0..n {
            if actor!=self.player && i!=op { continue; }
            let next=mixed::advance_menu_history(mixed::FORMAT_V7,&s,h,&m,i);
            // HistKey::pushed is reversible for a fixed parent. Recover the full token; the
            // interning table checks exact parent/token equality rather than matching hash traces.
            let y=next.key(); let z=(y^(y>>29)^(y>>58)).wrapping_mul(0xf1de83e19937733d);
            let token=u32::try_from((z^h.key().rotate_left(23))-1).unwrap();
            assert_eq!(next.key(),h.pushed(token as usize).key());
            let mut child=s.clone(); child.apply(m.get(i));
            if child.is_terminal() || child.is_folded(self.player) {continue;}
            let next_sid=intern(&mut c.semantic_path,sid,token);
            let next_oid=intern(&mut c.ordinal_path,oid,i as u32);
            let next_rid=intern(&mut c.role_path,rid,token&!0xff0000);
            self.visit(child,next,ordinal.pushed(i),next_sid,next_oid,next_rid,c);
        }
    }
}
fn measure(base:&GameConfig,sizing:&BetSizing,b:&BucketTables,mixed_stack:bool,rounds:u64,seed:u64)->Value{
    let mut c=Counts::default();
    for t in 0..rounds {
        let g=GameConfig{stacks:if mixed_stack { mixed::sample_stacks(seed,t) }else{[40000;8]},..base.clone()};
        for p in 0..8 {
            let namespace = mix(seed^t.wrapping_mul(0xd1b54a32d192ed03)^(p as u64).wrapping_mul(0x9e3779b97f4a7c15));
            let d=Deal::random(&mut Rng::new(mix(namespace^0x13f15c57c1e4b90)));
            let buckets=std::array::from_fn(|a|std::array::from_fn(|i|b.bucket(d.holes[a],&d.board[..Street::ALL[i].board_len()])));
            Walker{sizing,buckets,player:p,sample:mix(namespace^0x9e52147c0b91)}.visit(
                State::from_deal(&g,&d),HistKey::new(),HistKey::new(),0,0,0,&mut c);
        }
        if t==0 {c.first_visits=c.visits.iter().sum(); c.first_rows=c.full.len();}
    }
    if !mixed_stack {
        assert_eq!(c.ordinal.len(),c.semantic.len());
        assert_eq!(c.ordinal.len(),c.full.len());
    }
    json!({"stacks":if mixed_stack {"50-300BB"}else{"fixed200BB"},"rounds":rounds,"traversals":rounds*8,
       "decision_visits_by_street":c.visits,"decision_visits":c.visits.iter().sum::<usize>(),
       "v7_unique_rows":c.full.len(),"pure_v7_action_token_history_and_bucket":c.semantic.len(),
       "v7_unique_by_street":c.by_street_unique,"drop_prior_menu_indices_only_keep_v6_fields":c.joint_role_current.len(),
       "only_ordered_street_seat_role_with_bucket":c.action_roles.len(),
       "pure_ordinal_history_and_bucket":c.ordinal.len(),"v6_current_and_bucket":c.current.len(),
       "v7_rows_only_seen_as_sampled_opponent_in_this_probe":c.full.values().filter(|&&m|m==2).count(),
       "visited_after_three_or_more_postflop_aggressive_actions_this_street":c.at_least_3_raises,
       "first_round_visits":c.first_visits,"first_round_unique_v7_rows":c.first_rows})
}
fn main(){
    let arg:Vec<_>=env::args().collect(); let conf:Value=serde_json::from_slice(&fs::read(&arg[1]).unwrap()).unwrap();
    let rounds=arg[2].parse().unwrap(); let seed=arg[3].parse().unwrap();
    let b=BucketTables::load(Path::new(conf["buckets"].as_str().unwrap())).unwrap();
    let game:GameConfig=serde_json::from_value(conf["game"].clone()).unwrap();
    let sizing:BetSizing=serde_json::from_value(conf["sizing"].clone()).unwrap();
    let cases:Vec<_>=[false,true].into_iter().map(|m|measure(&game,&sizing,&b,m,rounds,seed)).collect();
    println!("{}",serde_json::to_string_pretty(&json!({"scope":"frozen uniform opponent policy, compare fixed vs mixed, paired chance and opponent choice by ordinal path/traverser; enumerate all traverser's actions, without regret update/pruning, no training or historical V7 trajectory replay","seed":seed,"cases":cases})).unwrap());
}
