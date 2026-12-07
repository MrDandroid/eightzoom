//! Frozen legal-path feature attribution. Never allocates a training store or updates a strategy.
use std::collections::{BTreeMap,HashMap,HashSet};
use serde_json::{json,Value};
use zoom8_mccfr::{game::{abstract_actions, Action,ActionList,BetSizing,Deal,FormalMenu,FormalOpen,GameConfig,HistKey,State,Street},
    mixed,sha_abstraction::tables::BucketTables,sha_cards::Rng,synthetic::mix,store::infoset_key};
include!("feature_extract.inc");

#[derive(Clone,Copy,PartialEq,Eq,Hash,Ord,PartialOrd)]
struct Row { path:u64, bucket:u16, menu:u16, f:[u8;10] }
const DEPTH:u16=1<<3;
const SPR:u16=1<<4;
const PRICE:u16=1<<5;
const ELIG:u16=1<<9;
const MENU:u16=1<<10;
const ALL:u16=2047;
const STACKS:u16=DEPTH|SPR;
const PRICES:u16=PRICE|ELIG;
const RESID:u16=ALL^(STACKS|PRICES|MENU);
impl Row {
    fn projected(&self, mask:u16) -> Self {
        let mut r=*self;
        for j in 0..10 {if mask & (1<<j)==0 {r.f[j]=0;}}
        if mask&MENU==0 {r.menu=0;}
        r
    }
}
fn counts(rows:&[Row],mask:u16)->usize {
    let mut p=rows.iter().map(|r|r.projected(mask)).collect::<Vec<_>>();
    p.sort_unstable();
    p.dedup();
    p.len()
}
fn extract(st:&State,trace:HistKey,sizing:&BetSizing,bucket:u32,menu:&ActionList,names:&mut HashMap<Vec<u16>,u16>)->(Row,u64){
    let h=st.hand();let a=h.to_act();
    let mut roles=Vec::with_capacity(menu.len());
    formal_actions(st,sizing,sizing.formal_menu.as_ref().unwrap(),|action,role|{
        assert_eq!(action,menu.get(roles.len())); roles.push(role);
    });
    assert_eq!(roles.len(),menu.len());
    let mut f=[0;10];
    f[..8].copy_from_slice(&coarse_features(st));
    f[8]=h.n_raises().min(sizing.max_raises[st.street().idx()]);
    let cost=h.to_call().min(h.stack(a));
    let mut pub_hash=0x8b7c1641c2ef395bu64;
    for by in f[..9].iter().copied().chain(roles.iter().flat_map(|r|r.to_le_bytes())) {
        pub_hash=(pub_hash^by as u64).wrapping_mul(0x100000001b3);
    }
    if st.street()!=Street::Preflop && cost!=0 {
        let ceil=h.hand_commit(a)+cost;
        let eligible:u64=(0..8).map(|p|h.hand_commit(p).min(ceil) as u64).sum();
        let band=(20*u64::from(cost)/(eligible+u64::from(cost))) as u8;
        f[9]=1+band;
        pub_hash=(pub_hash^u64::from(band)).wrapping_mul(0x100000001b3);
    }
    assert_eq!(pub_hash,mixed::history_key_v5(st,&trace,sizing));
    let native=mixed::history_key_v7(st,&trace,sizing);
    assert_eq!(mix(pub_hash^trace.key().rotate_left(17)^0x3a66_2644_ea8d_77b1),native);
    let next=u16::try_from(names.len()+1).unwrap();
    let menu_id=*names.entry(roles).or_insert(next);
    (Row{path:trace.key(),bucket:u16::try_from(bucket).unwrap(),menu:menu_id,f}, infoset_key(native,bucket))
}
fn stats(rows:&[Row],arity:&HashMap<u16,usize>)->Value {
    let mut c=BTreeMap::new();
    for i in 0..16 {
        let mask= [STACKS,PRICES,MENU,RESID].into_iter().enumerate().filter(|(j,_)|i&(1<<j)!=0)
                      .fold(0,|n,(_,m)|n|m);
        c.insert(i,counts(rows,mask));
    }
    let loo=(0..11).map(|j|rows.len()-counts(rows,ALL^(1<<j))).collect::<Vec<_>>();
    // Raw sample rows are already unique at the native V7 granularity.
    let mut bases:HashMap<(u64,u16),(u16,usize,bool,bool)> = HashMap::new();
    for row in rows{
        let v=bases.entry((row.path,row.bucket)).or_insert((row.menu,0,false,false));
        v.1+=1;
        v.2|=row.menu!=v.0;
        v.3|=arity[&row.menu]!=arity[&v.0];
    }
    let split=bases.values().filter(|v|v.1>1).count();
    let multi_menu=bases.values().filter(|v|v.2).count();
    let multi_arity=bases.values().filter(|v|v.3).count();
    json!({"subset_counts":c,"leave_one_feature_out_savings":loo,"split_base_groups":split,
           "multi_role_menu_base_groups":multi_menu,"different_arity_base_groups":multi_arity,
           "different_roles_with_constant_arity_groups":multi_menu-multi_arity})
}
fn cell(game:&GameConfig,sizing:&BetSizing,b:&BucketTables,passive:bool,fixed:bool)->Value {
    let mut native=HashSet::new();let mut full=HashSet::new();let mut names=HashMap::new();let mut visits=0;
    for t in 0..60000u64 {
        let mut chance=Rng::new(0xc7c1a8db73d831f9 ^ t.wrapping_mul(0x9e3779b97f4a7c15));
        let mut act=Rng::new(0x3b3dd518bbf23465 ^ t.wrapping_mul(0xd1b54a32d192ed03));
        let d=Deal::random(&mut chance);
        let stacks=if fixed {[40000;8]}else{mixed::sample_stacks(0x5a1183,t)};
        let mut st=State::from_deal(&GameConfig{stacks,..game.clone()},&d);
        let mut trace=HistKey::new();
        while let Some(p)=st.to_act(){
            let bucket=b.bucket(d.holes[p],st.hand().board());
            let mut actions=ActionList::new();abstract_actions(&st,sizing,&mut actions);
            let (row,key)=extract(&st,trace,sizing,bucket,&actions,&mut names);
            assert_eq!(full.insert(row),native.insert(key),"independent field equivalence vs native ID");
            visits+=1;
            let i=if passive && act.below(10)<7 {
                actions.as_slice().iter().position(|a|*a==Action::CheckCall).unwrap()
            }else{act.below(actions.len() as u32) as usize};
            trace=mixed::advance_menu_history(mixed::FORMAT_V7,&st,trace,&actions,i);
            st.apply(actions.get(i));
        }
    }
    let arity=names.iter().map(|(a,&n)|(n,a.len())).collect();
    let mut by_street=vec![];
    for j in 0..4 {let rows=full.iter().filter(|r|r.f[0]==j).copied().collect::<Vec<_>>();
        by_street.push(stats(&rows,&arity));}
    let native=full.len();let all=full.into_iter().collect::<Vec<_>>();
    let all_counts=stats(&all,&arity);
    for i in 0..16 {let k=i.to_string();assert_eq!(all_counts["subset_counts"][&k].as_u64().unwrap(),
        by_street.iter().map(|s|s["subset_counts"][&k].as_u64().unwrap()).sum::<u64>(),"cross-street ambiguity");}
    json!({"deals":60000,"visits":visits,"native_rows":native,"native_component_mismatches":0,"passive":passive,"fixed200":fixed,
           "total":all_counts,"streets":by_street,"unique_role_menus":names.len()})
}
fn main(){
    let c:Value=serde_json::from_slice(&std::fs::read(std::env::args().nth(1).unwrap()).unwrap()).unwrap();
    let b=BucketTables::load(std::path::Path::new(c["buckets"].as_str().unwrap())).unwrap();
    let g=serde_json::from_value(c["game"].clone()).unwrap();let z=serde_json::from_value(c["sizing"].clone()).unwrap();
    let mode=std::env::args().nth(2).unwrap();
    let out=cell(&g,&z,&b,mode.contains("passive"),mode.contains("fixed"));
    println!("{}",serde_json::to_string_pretty(&json!({"scope":"Matched frozen synthetic legal paths, no training; not the lost training table",
       "subset_bits":{"1":"depth+SPR","2":"gross+eligible price","4":"ordered legal action roles","8":"other current-state fields"},
       "loo_order":["street","live","position","depth","spr","gross_price","any_allin","pressure","raise_count","eligible_price","menu"],
       "street_order":["preflop","flop","turn","river"],"result":out})).unwrap());
}
