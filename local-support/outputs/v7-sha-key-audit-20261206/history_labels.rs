//! Read-only relabelling on already frozen paths. No regret store or policy update.
use serde_json::{json, Value};
use std::{collections::HashSet, env, fs, path::Path};
use zoom8_mccfr::{
    game::{abstract_actions, Action, ActionList, BetSizing, Deal, FormalMenu, FormalOpen, GameConfig, HistKey, State, Street},
    mixed, sha_abstraction::tables::BucketTables, sha_cards::Rng, store::infoset_key,
};
include!("E:/eightzoom/outputs/v7-split-decision-audit/feature/feature_extract.inc");

fn audit(game:&GameConfig, z:&BetSizing,b:&BucketTables,fixed:bool,passive:bool)->Value{
    let mut sets:[HashSet<(u64,u64,u32)>;4]=std::array::from_fn(|_|HashSet::new());
    let mut native=HashSet::new();
    let(mut visits,mut total_actions,mut duplicate_amount_nodes,mut capped_selected)=(0u64,0u64,0u64,0u64);
    for t in 0..60_000u64 {
        let mut rng=Rng::new(0xc7c1a8db73d831f9^t.wrapping_mul(0x9e3779b97f4a7c15));
        let deal=Deal::random(&mut rng);
        let stacks=if fixed{[40000;8]}else{mixed::sample_stacks(0x5a1183,t)};
        let mut s=State::from_deal(&GameConfig{stacks,..game.clone()},&deal);
        let mut rng=Rng::new(0x3b3dd518bbf23465^t.wrapping_mul(0xd1b54a32d192ed03));
        let mut hist=[HistKey::new();4];
        while let Some(p)=s.to_act(){
            let bucket=b.bucket(deal.holes[p],s.hand().board());
            let public=mixed::history_key_v5(&s,&hist[0],z);
            native.insert(infoset_key(mixed::history_key_v7(&s,&hist[0],z),bucket));
            for (set,h) in sets.iter_mut().zip(hist){set.insert((h.key(),public,bucket));}
            let mut m=ActionList::new();abstract_actions(&s,z,&mut m);
            let mut roles=[0u16;8];let mut n=0;
            formal_actions(&s,z,z.formal_menu.as_ref().unwrap(),|a,role|{assert_eq!(m.get(n),a);roles[n]=role;n+=1;});
            assert_eq!(n,m.len());
            duplicate_amount_nodes+=u64::from((0..n).any(|i| (0..i).any(|j| m.get(i)==m.get(j))));
            total_actions+=n as u64;
            let idx=if passive && rng.below(10)<7 {m.as_slice().iter().position(|&a|a==Action::CheckCall).unwrap()}else{rng.below(n as u32) as usize};
            let actor=(p+8-s.hand().button())%8;
            let header=(s.street().idx()<<27)|(actor<<24);
            let role=usize::from(roles[idx]);
            let boundary=matches!(m.get(idx),Action::RaiseTo(_)) && role&24!=0;
            let price_role=if boundary {role&31}else{role};
            capped_selected+=u64::from(boundary && role!=price_role);
            let expected=mixed::advance_menu_history(mixed::FORMAT_V7,&s,hist[0],&m,idx);
            for (h,token) in hist.iter_mut().zip([idx<<16|role,role,idx<<16|price_role,price_role]){
                *h=h.pushed(header|token);
            }
            assert_eq!(hist[0].key(),expected.key());
            visits+=1;s.apply(m.get(idx));
        }
    }
    let counts=sets.map(|s|s.len());
    assert_eq!(native.len(),counts[0]);assert_eq!(duplicate_amount_nodes,0);
    json!({"stack":if fixed{"fixed200"}else{"mixed50-300"},"choices":if passive{"70pct_check_call"}else{"uniform_legal"},
        "hands":60000,"visits":visits,"menu_actions_examined":total_actions,"nodes_with_duplicate_concrete_action":duplicate_amount_nodes,
        "selected_bound_raises_with_proposal_bits":capped_selected,"physical_distinct_keys":native.len(),
        "native_distinct_rows":counts[0],"omit_historical_slot_index_only":counts[1],
        "omit_historical_raise_proposal_flags_at_bound_only":counts[2],"omit_both_historical_labels":counts[3]})
}
fn main(){
    let cfg:Value=serde_json::from_slice(&fs::read(env::args().nth(1).unwrap()).unwrap()).unwrap();
    let game=serde_json::from_value(cfg["game"].clone()).unwrap();let z=serde_json::from_value(cfg["sizing"].clone()).unwrap();
    let b=BucketTables::load(Path::new(cfg["buckets"].as_str().unwrap())).unwrap();
    let mut result=Vec::new();
    for fixed in [true,false]{for passive in [false,true]{result.push(audit(&game,&z,&b,fixed,passive));}}
    println!("{}",serde_json::to_string_pretty(&result).unwrap());
}
