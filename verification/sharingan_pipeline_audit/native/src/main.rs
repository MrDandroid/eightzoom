//! Read-only replay of frozen evaluations. No Trainer entry points or policy changes.
use std::{cell::RefCell,io::{Read,Write,BufWriter},path::Path,sync::{Arc,Mutex,atomic::{AtomicU64,Ordering::Relaxed}}};
use abstraction::tables::BucketTables;
use blueprint::{io,store::{Store,Slot}};
use blueprint::trainer::Bucketer;
use bench::{bp::{BlueprintPolicy,Source,TableBucketer},policy::{Dist,Player,PolicyFactory,View},matchrun::play_hand};
use cards::Rng;
use nlhe::{Action,Deal,GameConfig,State};
use nlhe::abstraction::{abstract_actions,ActionList,HistKey,Shadow,TrackOpts};
use rayon::prelude::*;
use serde_json::{json,Value};
use flate2::{write::GzEncoder,Compression};

thread_local!{static LOOKUP:RefCell<Option<(u64,u32,usize,bool)>>=const{RefCell::new(None)};static CONTEXT:RefCell<(usize,u64,usize,usize)>=const{RefCell::new((0,0,0,0))};}
type Log=Arc<Mutex<GzEncoder<BufWriter<std::fs::File>>>>;
fn emit(log:&Log,v:&Value){let line=serde_json::to_vec(v).unwrap();let mut w=log.lock().unwrap();w.write_all(&line).unwrap();w.write_all(b"\n").unwrap();}
fn legal(s:&State,a:Action)->bool{let l=s.legal();match a{Action::Fold=>l.can_fold,Action::Check=>l.can_check,Action::Call=>!l.can_check&&l.call_amount>0,Action::RaiseTo(t)=>l.can_raise&&t>=l.min_raise_to&&t<=l.max_raise_to}}
struct ModelSource(Arc<Store>);
impl Source for ModelSource{fn probs(&self,h:u64,b:u32,out:&mut[f32])->bool{
 let found=self.0.lookup(h,b).filter(|s|s.n_actions as usize==out.len());
 LOOKUP.with(|x|*x.borrow_mut()=Some((h,b,out.len(),found.is_some())));
 if let Some(s)=found{self.0.strategy(s,out);true}else{false}
}}
struct Sums{used:Vec<u64>,values:Vec<u16>}
impl Sums{
 fn load(p:&Path)->Self{if !p.exists(){return Self{used:vec![],values:vec![]};}let mut f=std::fs::File::open(p).unwrap();let mut m=[0;8];f.read_exact(&mut m).unwrap();assert_eq!(&m,b"PLSA1\0\0\0");let read=|f:&mut std::fs::File|{let mut b=[0;8];f.read_exact(&mut b).unwrap();u64::from_le_bytes(b)};let k=read(&mut f);let used=(0..k).map(|_|read(&mut f)).collect();let n=read(&mut f);let mut b=vec![0;n as usize*2];f.read_exact(&mut b).unwrap();let values=b.chunks_exact(2).map(|x|u16::from_le_bytes([x[0],x[1]])).collect();Self{used,values}}
 fn weights(&self,s:Slot)->Vec<u16>{(0..s.n_actions as usize).map(|a|self.values.get(s.offset as usize+a).copied().unwrap_or(0)).collect()}
}
struct Data{raw:Store,export:Arc<Store>,sums:Sums}
struct ModelFactory{name:String,inner:BlueprintPolicy,data:Arc<Data>,buckets:Arc<TableBucketer>,log:Log,trace:Log,counters:Arc<Counters>}
#[derive(Default)]struct Counters{decisions:AtomicU64,hits:AtomicU64,avg_hits:AtomicU64,empty:AtomicU64,missing:AtomicU64,shape:AtomicU64,desync:AtomicU64,zero:AtomicU64,proofs:AtomicU64,traces:[AtomicU64;24]}
struct AuditPlayer{inner:Box<dyn Player>,seat:usize,shadow:Shadow,rng:Rng,data:Arc<Data>,buckets:Arc<TableBucketer>,log:Log,trace:Log,counters:Arc<Counters>,decisions:Vec<Value>,context:(usize,u64,usize,usize),hole:[u8;2]}
impl PolicyFactory for ModelFactory{
 fn name(&self)->String{self.name.clone()}
 fn new_player(&self,s:usize,c:&GameConfig,seed:u64)->Box<dyn Player>{Box::new(AuditPlayer{inner:self.inner.new_player(s,c,seed),seat:s,shadow:Shadow::new(&State::new(c),TrackOpts::default()),rng:Rng::new(seed),data:self.data.clone(),buckets:self.buckets.clone(),log:self.log.clone(),trace:self.trace.clone(),counters:self.counters.clone(),decisions:vec![],context:CONTEXT.with(|x|*x.borrow()),hole:[0,0]})}
}
impl Player for AuditPlayer{
 fn observe(&mut self,p:&State,s:usize,a:Action){
  if s==self.seat{if let Some(last)=self.decisions.last_mut(){last["actual_action"]=json!(format!("{a:?}"));}}
  self.inner.observe(p,s,a);self.shadow.observe(p,&pluribus::sizing("medium"),a,s==self.seat,&mut self.rng);
 }
 fn observe_board(&mut self,b:&[u8]){self.inner.observe_board(b)}
 fn dist(&mut self,v:&View,hole:[u8;2])->Dist{
  self.hole=hole;self.counters.decisions.fetch_add(1,Relaxed);LOOKUP.with(|x|*x.borrow_mut()=None);
  let d=self.inner.dist(v,hole);assert!(!d.is_empty());assert!(d.actions().iter().all(|a|legal(v.state,*a)));
  let st=v.state.street()as usize;let why=self.shadow.sync_reason(v.state);let lookup=LOOKUP.with(|x|*x.borrow());
  let mut rec=json!({"history_index":v.history.len(),"street":st,"actor":v.seat,"visible_board":v.board,"actual_action":Value::Null,
   "probabilities":(0..d.len()).map(|i|d.prob(i)).collect::<Vec<_>>(),"actions":d.actions().iter().map(|a|format!("{a:?}")).collect::<Vec<_>>(),
   "off_menu_history":self.shadow.off_tree(),"abstract_indices":self.shadow.history().indices(),"desync_reason":why});
  let class:usize;
  if why!=0{assert!(lookup.is_none());self.counters.desync.fetch_add(1,Relaxed);rec["primary"]=json!("UNREPRESENTABLE_HISTORY");rec["output_source"]=json!("HEURISTIC_FALLBACK");class=4;}
  else{
   let mut menu=ActionList::new();self.shadow.actions(v.state,&pluribus::sizing("medium"),&mut menu);
   let bucket=self.buckets.bucket(v.state.street(),hole,v.board);let key=self.shadow.key();let (qh,qb,qn,found)=lookup.expect("native query absent despite synced audit Shadow");
   assert_eq!((qh,qb,qn),(key,bucket,menu.len()));
   // Rebuild the entire trainer-side abstract state and action indices, not just a hash.
   let mut train_state=State::new(v.cfg);let mut train_key=HistKey::new();let mut path=vec![];
   for &i in self.shadow.history().indices(){let mut actions=ActionList::new();abstract_actions(&train_state,&pluribus::sizing("medium"),&mut actions);assert!((i as usize)<actions.len());path.push(json!({"actor":train_state.to_act(),"street":train_state.street()as u8,"actions":actions.as_slice().iter().map(|a|format!("{a:?}")).collect::<Vec<_>>(),"index":i}));train_state.apply(actions.get(i as usize));train_key=train_key.pushed(i as usize);}
   let mut train_menu=ActionList::new();abstract_actions(&train_state,&pluribus::sizing("medium"),&mut train_menu);
   assert_eq!(format!("{:?}",train_state),format!("{:?}",self.shadow.node(v.state)));
   assert_eq!(train_menu.as_slice(),menu.as_slice());assert_eq!(train_key.key(),key);assert_eq!(train_state.to_act(),Some(v.seat));
   let train_bucket=self.buckets.bucket(train_state.street(),hole,v.board);assert_eq!(train_bucket,bucket);self.counters.proofs.fetch_add(1,Relaxed);
   rec["hist_key"]=json!(key);rec["bucket"]=json!(bucket);rec["infoset_key"]=json!(blueprint::store::infoset_key(key,bucket));
   let raw=self.data.raw.lookup(key,bucket);let exported=self.data.export.lookup(key,bucket);assert_eq!(raw.is_some(),exported.is_some());
   if let Some(rs)=raw{
    let es=exported.unwrap();assert_eq!(rs,es);rec["raw_offset"]=json!(rs.offset);rec["export_offset"]=json!(es.offset);rec["record_actions"]=json!(rs.n_actions);
    if rs.n_actions as usize!=menu.len(){assert!(!found);self.counters.shape.fetch_add(1,Relaxed);rec["primary"]=json!("INFERENCE_ERROR");rec["reason"]=json!("ACTION_COUNT_MISMATCH");rec["output_source"]=json!("HEURISTIC_FALLBACK");class=5;}
    else{
     assert!(found);self.counters.hits.fetch_add(1,Relaxed);
     let regrets:Vec<i32>=self.data.raw.regrets(rs).iter().map(|x|x.load(Relaxed)).collect();let weights:Vec<i64>=if rs.with_avg{self.data.raw.avg(rs).iter().map(|x|x.load(Relaxed)as i64).collect()}else{self.data.sums.weights(rs).into_iter().map(|x|x as i64).collect()};
     let mass:i64=weights.iter().sum();rec["average_mass"]=json!(mass);rec["average_weights"]=json!(weights);rec["raw_regrets"]=json!(regrets);
     rec["covered_snapshots"]=json!(if rs.with_avg{0}else{self.data.sums.used.iter().filter(|&&end|end>rs.offset).count()});
     if mass>0{self.counters.avg_hits.fetch_add(1,Relaxed);rec["primary"]=json!("BLUEPRINT_HIT");rec["output_source"]=json!("AVERAGE_BLUEPRINT");class=0;}
     else{self.counters.empty.fetch_add(1,Relaxed);rec["primary"]=json!("AVERAGE_POLICY_EMPTY");rec["output_source"]=json!("CURRENT_REGRET_SUBSTITUTE");class=1;}
     let n=menu.len();let mut p=vec![0.;n];self.data.export.strategy(es,&mut p);
     let mut expected=Dist::new();for (i,&pi) in p.iter().enumerate(){expected.push(self.shadow.real_action(v.state,&menu,i),pi);}
     assert_eq!(d.actions(),expected.actions());for i in 0..d.len(){assert!((d.prob(i)-expected.prob(i)).abs()<1e-12);}
     let zero=p.iter().any(|&x|x==0.);if zero{self.counters.zero.fetch_add(1,Relaxed);}rec["BLUEPRINT_ZERO_ACTION"]=json!(zero);rec["export_probabilities"]=json!(p);
    }
   }else{assert!(!found);self.counters.missing.fetch_add(1,Relaxed);rec["primary"]=json!("KEY_MISSING");rec["output_source"]=json!("HEURISTIC_FALLBACK");class=3;}
   // Samples have complete input state, menu construction and trainer-side reconstructed state.
   let tracei=st*6+class;
   if self.counters.traces[tracei].fetch_add(1,Relaxed)<8{
    emit(&self.trace,&json!({"context":self.context,"state_origin":"reconstructed frozen-evaluation state; NOT historical training trace", "visible_hole":hole,"visible_board":v.board,"public_history":v.history.iter().map(|e|json!([e.seat,e.street as u8,format!("{:?}",e.action)])).collect::<Vec<_>>(),
     "real_state":format!("{:?}",v.state),"trainer_abstract_state":format!("{train_state:?}"),"path":path,"trainer_hist_key":train_key.key(),"inference_hist_key":key,"trainer_bucket":train_bucket,"inference_bucket":bucket,
     "trainer_actions":train_menu.as_slice().iter().map(|a|format!("{a:?}")).collect::<Vec<_>>(),"record":rec}));
   }
  }
  self.decisions.push(rec);d
 }
 fn finish(&mut self,deal:&Deal,hist:&[bench::policy::Event],end:&State){
  self.inner.finish(deal,hist,end);let(field,cluster,arm,hero)=self.context;
  emit(&self.log,&json!({"field":field,"cluster":cluster,"arm":arm,"hero":hero,"hero_hole":self.hole,
   "board_after_finish_only":deal.board,"actual_hero_hole_after_finish":deal.holes[hero],"history":hist.iter().map(|e|json!([e.seat,e.street as u8,format!("{:?}",e.action)])).collect::<Vec<_>>(),
   "return_bb":end.payoffs(deal)[hero]as f64/100.,"decisions":self.decisions}));
 }
}

include!("opponents.rs");

fn logger(path:&str)->Log{let file=std::fs::OpenOptions::new().create_new(true).write(true).open(path).unwrap();Arc::new(Mutex::new(GzEncoder::new(BufWriter::with_capacity(1<<20,file),Compression::fast())))}
fn main(){
 let a:Vec<String>=std::env::args().skip(1).collect();assert_eq!(a.len(),7,"ROOT BUCKETS CLUSTERS SEED HANDS LOG TRACES");
 let n:u64=a[2].parse().unwrap();let seed:u64=a[3].parse().unwrap();let cfg=GameConfig::new(6);
 let buckets=Arc::new(TableBucketer(BucketTables::load(Path::new(&a[1])).unwrap()));let log=logger(&a[5]);let trace=logger(&a[6]);
 let mut models=Vec::<Arc<dyn PolicyFactory>>::new();let mut counters=vec![];
 for s in [11,22,33]{for t in [16,400,4496,20000]{
  let path=Path::new(&a[0]).join(format!("seed-{s}/it-{t}"));let raw=io::load(&path.join("blueprint.bin"),0,0).unwrap();let export=Arc::new(io::load(&path.join("final.bin"),0,0).unwrap());
  let data=Arc::new(Data{raw,export:export.clone(),sums:Sums::load(&path.join("snapshots.sum"))});let counts=Arc::new(Counters::default());let name=format!("s{s}-it{t}");
  let inner=BlueprintPolicy::from_source(&name,Arc::new(ModelSource(export)),buckets.clone(),pluribus::sizing("medium"));
  models.push(Arc::new(ModelFactory{name,inner,data,buckets:buckets.clone(),log:log.clone(),trace:trace.clone(),counters:counts.clone()}));counters.push(counts);
 }}
 models.push(Arc::new(SimpleFactory(0)));let names:Vec<String>=models.iter().map(|m|m.name()).collect();
 let mut writer=BufWriter::new(std::fs::OpenOptions::new().create_new(true).write(true).open(&a[4]).unwrap());
 for field in 0..3{
  let results:Vec<Vec<Value>>=(0..n).into_par_iter().map(|cluster|{
   let deal=Deal::random(&mut Rng::new(bench::mix(seed,cluster)));let opponent:Arc<dyn PolicyFactory>=match field{0=>bench::builtin::builtin(if cluster%2==0{"tag"}else{"lag"}).unwrap(),1=>Arc::new(SimpleFactory(1)),_=>Arc::new(SimpleFactory(2))};
   models.iter().enumerate().map(|(arm,model)|{
    let mut returns=vec![];let mut last=vec![];let mut action_counts=vec![];
    for hero in 0..6{
     CONTEXT.with(|x|*x.borrow_mut()=(field,cluster,arm,hero));
     let mut players:Vec<Box<dyn Player>>=(0..6).map(|seat|{let f=if seat==hero{model.clone()}else{opponent.clone()};Box::new(StreetPlayer{inner:f.new_player(seat,&cfg,bench::mix(seed^cluster,(hero*8+seat)as u64)),hero:seat==hero})as Box<dyn Player>}).collect();
     LAST_STREET.with(|x|x.set(0));let mut rng=Rng::new(bench::mix(seed^0x43524e,cluster*8+hero as u64));let outcome=play_hand(&cfg,&deal,&mut players,&mut rng,None);
     assert_eq!(outcome.payoffs.iter().sum::<i32>(),0);returns.push(outcome.payoffs[hero]as f64/100.);last.push(LAST_STREET.with(|x|x.get()));action_counts.push(outcome.actions);
    }
    json!({"cluster":cluster,"field":field,"arm":arm,"policy":names[arm],"returns_bb":returns,"hero_last_street":last,"hand_actions":action_counts})
   }).collect()
  }).collect();for r in results.into_iter().flatten(){writeln!(writer,"{r}").unwrap();}writer.flush().unwrap();eprintln!("completed source {field}");
 }
 log.lock().unwrap().try_finish().unwrap();trace.lock().unwrap().try_finish().unwrap();
 println!("{}",json!({"models":counters.iter().enumerate().map(|(i,c)|json!({"policy":names[i],"decisions":c.decisions.load(Relaxed),"record_hits":c.hits.load(Relaxed),"average_hits":c.avg_hits.load(Relaxed),"average_empty":c.empty.load(Relaxed),"missing":c.missing.load(Relaxed),"shape_errors":c.shape.load(Relaxed),"desync_fallback":c.desync.load(Relaxed),"hits_with_zero_action":c.zero.load(Relaxed),"full_state_key_proofs":c.proofs.load(Relaxed)})).collect::<Vec<_>>(),"new_training":0}));
}
thread_local!{static LAST_STREET:std::cell::Cell<u8>=const{std::cell::Cell::new(0)};}
struct StreetPlayer{inner:Box<dyn Player>,hero:bool}
impl Player for StreetPlayer{
 fn observe(&mut self,p:&State,s:usize,a:Action){self.inner.observe(p,s,a)}
 fn observe_board(&mut self,b:&[u8]){self.inner.observe_board(b)}
 fn finish(&mut self,d:&Deal,h:&[bench::policy::Event],s:&State){self.inner.finish(d,h,s)}
 fn dist(&mut self,v:&View,h:[u8;2])->Dist{let d=self.inner.dist(v,h);if self.hero{LAST_STREET.with(|x|x.set(v.state.street()as u8));}assert!(d.actions().iter().all(|a|legal(v.state,*a)));d}
}
