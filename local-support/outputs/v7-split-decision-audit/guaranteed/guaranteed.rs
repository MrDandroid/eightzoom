//! No trainer is called: reconstruct the root's known deal and enumerate only its legal first moves.
use std::collections::{BTreeMap, BTreeSet};
use serde_json::{json, Value};
use zoom8_mccfr::{game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, Street}, mixed, sha_cards, store};

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let c: Value=serde_json::from_slice(&std::fs::read(&args[1]).unwrap()).unwrap();
    let g: GameConfig=serde_json::from_value(c["game"].clone()).unwrap();
    let sizing: BetSizing=serde_json::from_value(c["sizing"].clone()).unwrap();
    let seed=c["seed"].as_u64().unwrap();
    let log=std::fs::read_to_string(&args[2]).unwrap();
    let last=log.lines().filter_map(|s| serde_json::from_str::<Value>(s).ok()).filter(|v| v["progress"].is_u64()).last().unwrap();
    let end=last["progress"].as_u64().unwrap();
    assert!(end<c["schedule"]["prune_after"].as_u64().unwrap());
    assert!(end<c["schedule"]["avg_after"].as_u64().unwrap());
    let mut root_rows=BTreeMap::new();
    let mut root_menu=BTreeSet::new();
    let mut possible_pub=BTreeMap::<(usize,u64),BTreeSet<u64>>::new();
    let mut menus=BTreeMap::<(usize,u64),BTreeSet<Vec<u64>>>::new();
    let mut bucket_path_patterns=BTreeSet::<(u32,Vec<u64>)>::new();
    let mut options: Vec<BTreeMap<u64,u32>> = (0..32).map(|_|BTreeMap::new()).collect();
    let mut root_bucket_values=BTreeSet::new();
    let mut jam_examples=BTreeMap::new();
    for t in 0..end {
        let root=mixed::root(&g,seed,t);
        let a=root.to_act().unwrap();
        assert_eq!(a,3);
        let mut rng=sha_cards::Rng::new(seed ^ t.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let deal=Deal::random(&mut rng);
        let class=|actor:usize| {let h=deal.holes[actor];sha_cards::preflop_class(h[0],h[1]) as u32};
        let public=mixed::history_key_v7(&root,&HistKey::new(),&sizing);
        let bucket=class(a);
        let row=store::infoset_key(public,bucket);
        let h=root.hand();
        let stack=h.stack(a)+h.hand_commit(a);
        let depth=(if stack<100*h.big_blind(){0}else if stack<200*h.big_blind(){1}else{2}) as u8;
        let root_key=(depth,bucket);
        let prev=root_rows.insert(root_key,row);
        assert!(prev.is_none()||prev==Some(row));
        root_bucket_values.insert(bucket);
        let mut list=ActionList::new();abstract_actions(&root,&sizing,&mut list);
        root_menu.insert((0..list.len()).map(|i|mixed::advance_menu_history(mixed::FORMAT_V7,&root,HistKey::new(),&list,i).key()).collect::<Vec<_>>());
        let mut possible=vec![];
        for i in 0..list.len() {
            let hist=mixed::advance_menu_history(mixed::FORMAT_V7,&root,HistKey::new(),&list,i);
            let mut st=root.clone();st.apply(list.get(i));
            assert_eq!(st.to_act(),Some(4));
            assert!(st.street()==Street::Preflop && !st.is_folded(0));
            let key=mixed::history_key_v7(&st,&hist,&sizing);
            let path=(i,hist.key());
            possible_pub.entry(path).or_default().insert(key);
            let mut menu=ActionList::new();abstract_actions(&st,&sizing,&mut menu);
            menus.entry(path).or_default().insert((0..menu.len()).map(|j|mixed::advance_menu_history(mixed::FORMAT_V7,&st,HistKey::new(),&menu,j).key()).collect());
            if i==list.len()-1 {
                let sig=(0..menu.len()).map(|j|mixed::advance_menu_history(mixed::FORMAT_V7,&st,HistKey::new(),&menu,j).key()).collect::<Vec<_>>();
                jam_examples.entry(sig).or_insert_with(|| {
                    let h=st.hand();let p=st.to_act().unwrap();
                    json!({"iteration":t,"opener_total_ticks":root.hand().stack(a)+root.hand().hand_commit(a),"responder_behind_ticks":h.stack(p),"raw_call_ticks":h.to_call(),"actual_payable_ticks":h.to_call().min(h.stack(p)), "legal_actions":format!("{:?}",menu.as_slice())})
                });
            }
            let next=options[i].len() as u32;
            options[i].entry(key).or_insert(next);
            possible.push(key);
            assert_eq!(list.get(i)==Action::Fold, i==0);
        }
        bucket_path_patterns.insert((class(4),possible));
    }
    assert_eq!(root_rows.len(),507);
    assert_eq!(root_rows.values().copied().collect::<BTreeSet<_>>().len(),507);
    assert_eq!(root_bucket_values.len(),169);
    assert_eq!(root_menu.len(),1);
    let children: Vec<_>=possible_pub.iter().map(|(path,keys)|{
      json!({"first_action_slot":path.0,"native_path_hash":path.1,"distinct_public_variants":keys.len(),
             "current_legal_menus":menus[path].len(),"mandatory_all_its_public_variants_in_root_actors_traversal":path.0!=0,
             "max_excess_rows_over_route_and_bucket":(keys.len()-1)*169})
    }).collect();
    let graph:Vec<_>=bucket_path_patterns.iter().map(|(b,v)|json!([b,v.iter().enumerate().map(|(i,k)| options[i][k]).collect::<Vec<_>>()])).collect();
    std::fs::write(&args[3],serde_json::to_vec(&graph).unwrap()).unwrap();
    println!("{}",serde_json::to_string_pretty(&json!({"last_completed":end,"rows_in_log":last["infosets"],"root_only":{"verified_v7_rows":root_rows.len(),"base_bucket_rows":root_bucket_values.len(),"extra":root_rows.len()-root_bucket_values.len(),"current_legal_menus":root_menu.len(),"actual_varying_field":"actor's preflop starting depth band"}, "child_bounds":children,"observed_policy_path_constraints":graph.len(),"jam_examples_distinct_menus":jam_examples.values().collect::<Vec<_>>(),"scope":"Children only; first traverser (seat 0) sees seed-determined bucket at actor 4, which must visit exactly one of the possible first paths. On seat 3 traversal all nonfold first paths are visited, but the seat 4 card bucket is unknown. Child counts above are possible public variants, not counts of observed infosets."})).unwrap());
}
