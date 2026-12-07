//! Paired diagnostic of key definitions on identical legal paths. No trainer or policy updates.
use std::collections::HashMap;
use serde_json::{json, Value};
use zoom8_mccfr::{
    game::{abstract_actions,Action,ActionList,BetSizing,Deal,GameConfig,HistKey,State},
    mixed, sha_abstraction::tables::BucketTables, sha_cards::Rng,
};

#[derive(Default)]
struct Counts {
    rows: HashMap<(u64,u64,u32), (u8,usize)>,
    queries: usize,
}
impl Counts {
    fn add(&mut self, key:(u64,u64,u32), actions:usize) {
        let e=self.rows.entry(key).or_default();
        e.0=(e.0+1).min(2);
        e.1|=1usize<<actions;
        self.queries+=1;
    }
    fn report(&self)->Value {
        json!({"visits":self.queries,"distinct":self.rows.len(),
               "singletons":self.rows.values().filter(|(n,_)|*n==1).count(),
               "distinct_keys_merging_different_legal_action_counts":self.rows.values().filter(|(_,m)|m.count_ones()>1).count()})
    }
}

fn cell(tables:&BucketTables,game:&GameConfig,sizing:&BetSizing,mixed_stacks:bool,passive:bool)->Value{
    let mut counters:[Counts;4]=std::array::from_fn(|_|Counts::default());
    let deals=60000u64;
    for t in 0..deals {
        let mut chance=Rng::new(0xc7c1a8db73d831f9^t.wrapping_mul(0x9e3779b97f4a7c15));
        let mut actions=Rng::new(0x3b3dd518bbf23465^t.wrapping_mul(0xd1b54a32d192ed03));
        let deal=Deal::random(&mut chance);
        let stacks=if mixed_stacks {mixed::sample_stacks(0x5a1183,t)} else {[40000;8]};
        let mut state=State::from_deal(&GameConfig{stacks,..game.clone()},&deal);
        let (mut ordinal,mut trace)=(HistKey::new(),HistKey::new());
        while let Some(p)=state.to_act() {
            let bucket=tables.bucket(deal.holes[p],state.hand().board());
            let mut menu=ActionList::new();
            abstract_actions(&state,sizing,&mut menu);
            let n=menu.len();
            let current=mixed::history_key_v5(&state,&trace,sizing);
            let full=mixed::history_key_v7(&state,&trace,sizing);
            for (map,key) in counters.iter_mut().zip([(0,current,bucket),(0,ordinal.key(),bucket),
                              (ordinal.key(),current,bucket),(0,full,bucket)]) {map.add(key,n);}
            let i=if passive && actions.below(10)<7 {
                menu.as_slice().iter().position(|a|*a==Action::CheckCall).unwrap()
            } else {actions.below(n as u32) as usize};
            ordinal=ordinal.pushed(i);
            trace=mixed::advance_menu_history(mixed::FORMAT_V7,&state,trace,&menu,i);
            state.apply(menu.get(i));
        }
    }
    if !mixed_stacks {assert_eq!(counters[1].rows.len(),counters[3].rows.len());}
    assert!(counters[3].rows.values().all(|(_,a)|a.count_ones()==1));
    json!({"deals":deals,"stacks": if mixed_stacks {"50-300"}else{"fixed200"},
           "action_sampling":if passive {"70pct_check_or_call_else_uniform"}else{"uniform_legal"},
           "v6":counters[0].report(),"ordinal":counters[1].report(),
           "ordinal_plus_current_v6":counters[2].report(),"v7":counters[3].report()})
}
fn main(){
    let cfg:Value=serde_json::from_slice(&std::fs::read(std::env::args().nth(1).unwrap()).unwrap()).unwrap();
    let game:GameConfig=serde_json::from_value(cfg["game"].clone()).unwrap();
    let sizing:BetSizing=serde_json::from_value(cfg["sizing"].clone()).unwrap();
    let b=BucketTables::load(std::path::Path::new(cfg["buckets"].as_str().unwrap())).unwrap();
    let mut cells=vec![];
    for m in [false,true] {for passive in [false,true]{cells.push(cell(&b,&game,&sizing,m,passive));}}
    println!("{}",serde_json::to_string_pretty(&json!({"scope":"Independent diagnostic frequency on synthetic legal paths, not the interrupted training rows or its visitation distribution.","cells":cells})).unwrap());
}
