//! All21 checkpoints queried on the same existing state traces; no new games or training.
use std::{cell::RefCell,io::{BufRead,BufReader,Write},path::Path,sync::{Arc,atomic::Ordering::Relaxed}};
use blueprint::{io,store::Store};
use blueprint::trainer::Bucketer;
use bench::{bp::{BlueprintPolicy,Source},policy::{PolicyFactory,View,Event}};
use nlhe::{State,GameConfig,Action,Street,abstraction::{HistKey,ActionList,abstract_actions,Shadow,TrackOpts}};
use serde_json::{json,Value};
thread_local!{static QUERY:RefCell<Option<(u64,u32,usize,bool)>>=const{RefCell::new(None)};}
struct Model(Arc<Store>);
impl Source for Model{fn probs(&self,h:u64,b:u32,p:&mut[f32])->bool{let s=self.0.lookup(h,b).filter(|x|x.n_actions as usize==p.len());QUERY.with(|x|*x.borrow_mut()=Some((h,b,p.len(),s.is_some())));if let Some(s)=s{self.0.strategy(s,p);true}else{false}}}
fn action(s:&str)->Action{match s{"Fold"=>Action::Fold,"Check"=>Action::Check,"Call"=>Action::Call,_=>Action::RaiseTo(s.strip_prefix("RaiseTo(").unwrap().strip_suffix(')').unwrap().parse().unwrap())}}
fn main(){let a:Vec<_>=std::env::args().skip(1).collect();assert_eq!(a.len(),4,"ROOT BUCKETS TRACES OUT");
 let buckets=Arc::new(pluribus::TableBucketer(abstraction::tables::BucketTables::load(Path::new(&a[1])).unwrap()));let ib=bench::bp::bucketer_by_name(&format!("tables:{}",a[1])).unwrap();let cfg=GameConfig::new(6);
 let traces:Vec<Value>=BufReader::new(flate2::read::GzDecoder::new(std::fs::File::open(&a[2]).unwrap())).lines().map(|l|serde_json::from_str(&l.unwrap()).unwrap()).collect();assert!(!traces.is_empty());
 let mut w=std::io::BufWriter::new(std::fs::OpenOptions::new().create_new(true).write(true).open(&a[3]).unwrap());let mut total=0;let mut hit=0;
 for seed in [11,22,33]{for t in [16,400,4496,8592,12688,16784,20000]{
  let path=Path::new(&a[0]).join(format!("seed-{seed}/it-{t}"));let raw=io::load(&path.join("blueprint.bin"),0,0).unwrap();let export=Arc::new(io::load(&path.join("final.bin"),0,0).unwrap());let policy=BlueprintPolicy::from_source("probe21",Arc::new(Model(export.clone())),ib.clone(),pluribus::sizing("medium"));
  for (probe,tr) in traces.iter().enumerate(){
   let hole=[tr["visible_hole"][0].as_u64().unwrap()as u8,tr["visible_hole"][1].as_u64().unwrap()as u8];let board:Vec<u8>=tr["visible_board"].as_array().unwrap().iter().map(|x|x.as_u64().unwrap()as u8).collect();let actor=tr["context"][3].as_u64().unwrap()as usize;
   let mut state=State::new(&cfg);let mut hist=Vec::new();let mut player=policy.new_player(actor,&cfg,778899);let mut shadow=Shadow::new(&state,TrackOpts::default());let mut rng=cards::Rng::new(778899);
   for e in tr["public_history"].as_array().unwrap(){let seat=e[0].as_u64().unwrap()as usize;let st=e[1].as_u64().unwrap()as usize;let act=action(e[2].as_str().unwrap());assert_eq!(state.to_act(),Some(seat));assert_eq!(state.street()as usize,st);player.observe(&state,seat,act);shadow.observe(&state,&pluribus::sizing("medium"),act,seat==actor,&mut rng);state.apply(act);hist.push(Event{seat:seat as u8,street:Street::ALL[st],action:act});}
   let mut train=State::new(&cfg);let mut key=HistKey::new();for i in tr["record"]["abstract_indices"].as_array().unwrap(){let i=i.as_u64().unwrap()as usize;let mut l=ActionList::new();abstract_actions(&train,&pluribus::sizing("medium"),&mut l);assert!(i<l.len());train.apply(l.get(i));key=key.pushed(i);}
   assert_eq!(format!("{train:?}"),tr["trainer_abstract_state"].as_str().unwrap());assert_eq!(format!("{state:?}"),tr["real_state"].as_str().unwrap());
   let b=buckets.bucket(train.street(),hole,&board);QUERY.with(|x|*x.borrow_mut()=None);let d=player.dist(&View{cfg:&cfg,state:&state,board:&board,history:&hist,seat:actor},hole);
   let(h,qb,n,found)=QUERY.with(|x|x.borrow().unwrap());assert_eq!((h,qb),(key.key(),b));let rawslot=raw.lookup(h,b);let ex=export.lookup(h,b);assert_eq!(rawslot,ex);
   let mut prob=Vec::new();let mut regrets=Vec::new();let mut phi=Vec::new();let mut offset=None;
   if let Some(s)=ex{assert_eq!(found,s.n_actions as usize==n);if found{hit+=1;offset=Some(s.offset);prob.resize(n,0.);export.strategy(s,&mut prob);regrets=raw.regrets(s).iter().map(|x|x.load(Relaxed)).collect();if s.with_avg{phi=raw.avg(s).iter().map(|x|x.load(Relaxed)).collect();}
    let mut menu=ActionList::new();shadow.actions(&state,&pluribus::sizing("medium"),&mut menu);let mut wanted=bench::policy::Dist::new();for(i,&p)in prob.iter().enumerate(){wanted.push(shadow.real_action(&state,&menu,i),p);}assert_eq!(wanted.actions(),d.actions());for i in 0..d.len(){assert!((wanted.prob(i)-d.prob(i)).abs()<1e-12);}
   }}else{assert!(!found);}
   writeln!(w,"{}",json!({"seed":seed,"checkpoint":t,"probe":probe,"street":state.street()as u8,"actor":actor,"hist_key":h,"bucket":b,"record_exists":rawslot.is_some(),"native_source_found":found,"actions_count":n,"offset":offset,"raw_regrets":regrets,"phi":phi,"export_probabilities":prob,"native_actions":d.actions().iter().map(|x|format!("{x:?}")).collect::<Vec<_>>(),"native_probabilities":(0..d.len()).map(|i|d.prob(i)).collect::<Vec<_>>(),"state_trace_reference":probe})).unwrap();total+=1;
  }
 }}
 println!("{}",json!({"checkpoints":21,"common_existing_state_probes":traces.len(),"native_queries":total,"hits":hit,"state_key_errors":0,"missing_exported_record":0,"new_training":0,"new_games":0}));
}
