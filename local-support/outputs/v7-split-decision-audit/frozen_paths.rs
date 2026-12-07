//! Read-only audit on the same deterministic deals and stacks as the earlier path audit.
//! Actions are sampled from a frozen V6 average policy. No trainer or checkpoint writer.
use std::{collections::{HashSet,HashMap},env,fs,path::Path,sync::atomic::Ordering::Relaxed};
use serde_json::{json,Value};
use zoom8_mccfr::{checkpoint_io, game::{abstract_actions,ActionList,BetSizing,Action,Deal,FormalMenu,FormalOpen,GameConfig,HistKey,State,Street},
                   mixed, sha_abstraction::tables::BucketTables,sha_cards::Rng,synthetic::sample};

include!("feature/feature_extract.inc");
const FNV:u64=0x100000001b3;
fn keys(s:&State,roles:&[u16],z:&BetSizing)->(u64,u64,usize){
    let h=s.hand(); let a=h.to_act(); let pre=s.street()==Street::Preflop;
    let fields=coarse_features(s);
    let depth=fields[3];
    let cost=u64::from(h.to_call().min(h.stack(a)));
    let mut hash=[0x8b7c1641c2ef395bu64;2];
    for (i,key) in hash.iter_mut().enumerate(){
        let mut current=fields;
        if i==1{current[3]=0;}
        for v in current.into_iter().chain([h.n_raises().min(z.max_raises[s.street().idx()])]){
            *key=(*key^u64::from(v)).wrapping_mul(FNV);
        }
        for &role in roles { for x in role.to_le_bytes(){*key=(*key^u64::from(x)).wrapping_mul(FNV);} }
        if !pre&&cost>0{
            let ceiling=h.hand_commit(a)+cost as u32;
            let eligible:u64=(0..8).map(|p|u64::from(h.hand_commit(p).min(ceiling))).sum();
            *key=(*key^(20*cost/(eligible+cost))).wrapping_mul(FNV);
        }
    }
    (hash[0],hash[1],depth as usize)
}
fn audit(root:&Path, seed:u64, game:&GameConfig, sizing:&BetSizing, b:&BucketTables)->Value{
    let dir=root.join(seed.to_string()).join("300000000");let store=checkpoint_io::load(&dir.join("policy.bin"),0,0).unwrap();
    let mut pure=HashSet::new();let mut menus=HashSet::new();let mut actual=HashSet::new();
    let mut abs_to_native=HashMap::new();let mut no_depth=HashMap::<_,[u16;3]>::new();
    let mut seen=[0u64;3];let mut pre=0;let mut terminal=0;
    for t in 0..60_000u64{
        let mut rng=Rng::new(0xc7c1a8db73d831f9^t.wrapping_mul(0x9e3779b97f4a7c15));let deal=Deal::random(&mut rng);
        let mut s=State::from_deal(&GameConfig{stacks:mixed::sample_stacks(0x5a1183,t),..game.clone()},&deal);
        let mut h=HistKey::new();let mut action=Rng::new(0x3b3dd518bbf23465^t.wrapping_mul(0xd1b54a32d192ed03));
        while let Some(a)=s.to_act(){
            let bucket=b.bucket(deal.holes[a],s.hand().board());let mut m=ActionList::new();abstract_actions(&s,sizing,&mut m);
            let mut roles=[0u16;8];assert!(m.len()<=roles.len());let mut count=0;
            formal_actions(&s,sizing,sizing.formal_menu.as_ref().unwrap(),|action,role|{
                assert_eq!(action,m.get(count));roles[count]=role;count+=1;
            });assert_eq!(count,m.len());
            let (pubkey,reduced,depth)=keys(&s,&roles[..count],sizing);
            assert_eq!(pubkey,mixed::history_key_v5(&s,&h,sizing));
            let v7=mixed::history_key_v7(&s,&h,sizing);
            let trace=h.key();pure.insert((trace,bucket));
            menus.insert((trace,bucket,roles));actual.insert((v7,bucket));
            if let Some(old)=abs_to_native.insert((trace,bucket,pubkey),v7){assert_eq!(old,v7);}
            let u=f64::from(action.below(1<<24))/(1<<24) as f64;let mut weights=[0f32;8];let mut top=0;
            let mut source=2;
            if let Some(slot)=store.lookup(pubkey,bucket){
                assert_eq!(slot.n_actions as usize,m.len());let mut maximum=0;let mut sum=0f32;
                for (i,cell) in store.regrets(slot).iter().enumerate(){let w=cell.load(Relaxed);assert!(w>=0);
                    weights[i]=w as f32;sum+=weights[i];
                    if w>maximum{maximum=w;top=1<<i;}else if w==maximum {top|=1<<i;}
                }
                source=if maximum>0{for w in &mut weights[..m.len()]{*w/=sum;}0}else{top=0;1};
            }
            seen[source]+=1;
            if s.street()==Street::Preflop{
                pre+=1;let entry=no_depth.entry((trace,bucket,reduced)).or_default();
                let code=if top==0{1<<15}else{top};assert!(entry[depth]==0||entry[depth]==code);entry[depth]=code;
            }
            let j=sample(&weights[..m.len()],u);
            h=mixed::advance_menu_history(mixed::FORMAT_V7,&s,h,&m,j);s.apply(m.get(j));
        }
        assert_eq!(s.payoffs(&deal).iter().map(|x|i64::from(*x)).sum::<i64>(),-(s.hand().rake_chips() as i64));terminal+=1;
    }
    assert_eq!(abs_to_native.len(),actual.len());
    let mut extra=0;let mut common=0;let mut disagree=0;
    for g in no_depth.values(){
        extra+=g.iter().filter(|&&a|a!=0).count()-1;
        let positive:Vec<_>=g.iter().copied().filter(|&a|a>0&&a!=1<<15).collect();
        if positive.len()>=2{common+=1;if positive.iter().fold(u16::MAX,|overlap,&v|overlap&v)==0{disagree+=1;}}
    }
    json!({"frozen_v6_seed":seed,"hands":terminal,"visits_positive_empty_missing":seen,"preflop_visits":pre,
           "rows_actual_v7":actual.len(),"rows_semantic_history_and_bucket":pure.len(),"rows_with_current_legal_menu":menus.len(),
           "rows_saved_removing_starting_depth_only":extra,"preflop_groups_multiple_positive_depths":common,
           "groups_with_no_shared_most_probable_v6_action":disagree})
}
fn main(){
    let args:Vec<_>=env::args().collect();
    let c:Value=serde_json::from_slice(&fs::read(&args[1]).unwrap()).unwrap();let b=BucketTables::load(Path::new(c["buckets"].as_str().unwrap())).unwrap();
    let g:GameConfig=serde_json::from_value(c["game"].clone()).unwrap();let z:BetSizing=serde_json::from_value(c["sizing"].clone()).unwrap();
    let rows:Vec<_>=[11,22,33].into_iter().map(|s|audit(Path::new(&args[2]),s,&g,&z,&b)).collect();
    println!("{}",serde_json::to_string_pretty(&json!({"scope":"Frozen V6 behavior, same decks/stacks at all seeds; not historical V7 traversal counts, not EV and no learning. Counts are unique strategy rows across the four streets. Missing/zero use published uniform fallback.","observations":rows})).unwrap());
}
