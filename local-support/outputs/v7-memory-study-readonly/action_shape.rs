//! Non-learning paired frequency diagnostic. Counts integral cells needed for each V7 row.
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use serde_json::{json,Value};
use zoom8_mccfr::{game::{abstract_actions,Action,ActionList,BetSizing,Deal,GameConfig,HistKey,State,Street},
                   mixed,sha_abstraction::tables::BucketTables,sha_cards::Rng,store::infoset_key};
fn cell(seed:u64, passive:bool,base:&GameConfig,sizing:&BetSizing,b:&BucketTables)->Value{
    let mut rows:HashMap<u64,(usize,bool)>=HashMap::new();
    let mut cells=0;
    let mut hist=[0u64;17];
    for t in 0..60_000u64{
        let mut chance=Rng::new(0xc7c1a8db73d831f9^t.wrapping_mul(0x9e3779b97f4a7c15));
        let mut actions=Rng::new(0x3b3dd518bbf23465^t.wrapping_mul(0xd1b54a32d192ed03));
        let d=Deal::random(&mut chance);
        let mut s=State::from_deal(&GameConfig{stacks:mixed::sample_stacks(seed,t),..base.clone()},&d);
        let mut path=HistKey::new();
        while let Some(p)=s.to_act(){
            let bucket=b.bucket(d.holes[p],s.hand().board());
            let key=infoset_key(mixed::history_key_v7(&s,&path,sizing),bucket);
            let mut menu=ActionList::new();abstract_actions(&s,sizing,&mut menu);
            let n=menu.len();let pre=s.street()==Street::Preflop;
            match rows.entry(key){
                Entry::Occupied(e)=>assert_eq!(*e.get(),(n,pre)),
                Entry::Vacant(e)=>{e.insert((n,pre));let count=n*(1+pre as usize);cells+=count;hist[count]+=1;}
            }
            let i=if passive && actions.below(10)<7 {
                menu.as_slice().iter().position(|a|*a==Action::CheckCall).unwrap()
            } else {actions.below(n as u32) as usize};
            path=mixed::advance_menu_history(mixed::FORMAT_V7,&s,path,&menu,i);
            s.apply(menu.get(i));
        }
    }
    json!({"layout_seed":seed,"deals":60000,"sampling":if passive {"70pct_call_or_check_else_uniform"}else{"uniform_legal"},
           "unique_rows":rows.len(),"integer_cells":cells,"avg_cells_per_row":cells as f64 / rows.len() as f64,
           "rows_by_cell_count":hist})
}
fn main(){
    let c:Value=serde_json::from_slice(&std::fs::read(std::env::args().nth(1).unwrap()).unwrap()).unwrap();
    let b=BucketTables::load(std::path::Path::new(c["buckets"].as_str().unwrap())).unwrap();
    let game=serde_json::from_value(c["game"].clone()).unwrap();
    let sizing=serde_json::from_value(c["sizing"].clone()).unwrap();
    let mut results=vec![];
    for seed in [11,22,33,0x5a1183]{for p in [false,true]{results.push(cell(seed,p,&game,&sizing,&b));}}
    println!("{}",serde_json::to_string_pretty(&json!({"scope":"Non-learning legal-path controls only. Does not reproduce training visits or project future mix.","cells":results})).unwrap());
}
