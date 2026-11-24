//! Frozen-deal synthetic opponents; no training or Teacher labels.
use std::{cell::Cell,io::Write,path::Path,sync::{Arc,Mutex,atomic::{AtomicU64,Ordering::Relaxed}},time::Instant};
use abstraction::tables::BucketTables;
use blueprint::{io,store::Store};
use bench::{bp::{BlueprintPolicy,Source,TableBucketer},policy::{Dist,Player,PolicyFactory,View},matchrun::play_hand};
use cards::Rng;
use nlhe::{Action,Deal,GameConfig,State};
use rayon::prelude::*;
use serde_json::json;
thread_local!{static SOURCE_HIT:Cell<i8>=const{Cell::new(-1)};static HERO_STREET:Cell<u8>=const{Cell::new(0)};static LAST_LOOKUP:Cell<(u64,u32)>=const{Cell::new((0,0))};}
fn legal(s:&State,a:Action)->bool{let l=s.legal();match a{Action::Fold=>l.can_fold,Action::Check=>l.can_check,Action::Call=>!l.can_check&&l.call_amount>0,Action::RaiseTo(t)=>l.can_raise&&t>=l.min_raise_to&&t<=l.max_raise_to}}
struct ModelSource(Arc<Store>);
impl Source for ModelSource{fn probs(&self,h:u64,b:u32,out:&mut[f32])->bool{
 let Some(s)=self.0.lookup(h,b).filter(|s|s.n_actions as usize==out.len())else{SOURCE_HIT.with(|x|x.set(0));return false;};
 self.0.strategy(s,out);SOURCE_HIT.with(|x|x.set(1));LAST_LOOKUP.with(|x|x.set((h,b)));true
}}
#[derive(Default)]struct Counts{hit:[AtomicU64;4],miss:[AtomicU64;4],desync:[AtomicU64;4],samples:[Mutex<Option<serde_json::Value>>;4]}
struct ModelFactory{name:String,inner:BlueprintPolicy,counts:Arc<Counts>,store:Arc<Store>}
struct CountPlayer{inner:Box<dyn Player>,counts:Arc<Counts>,store:Arc<Store>}
impl PolicyFactory for ModelFactory{
 fn name(&self)->String{self.name.clone()}
 fn new_player(&self,s:usize,c:&GameConfig,seed:u64)->Box<dyn Player>{Box::new(CountPlayer{inner:self.inner.new_player(s,c,seed),counts:self.counts.clone(),store:self.store.clone()})}
}
impl Player for CountPlayer{
 fn observe(&mut self,p:&State,s:usize,a:Action){self.inner.observe(p,s,a)}
 fn observe_board(&mut self,b:&[u8]){self.inner.observe_board(b)}
 fn dist(&mut self,v:&View,h:[u8;2])->Dist{SOURCE_HIT.with(|x|x.set(-1));let d=self.inner.dist(v,h);let st=v.state.street()as usize;match SOURCE_HIT.with(Cell::get){1=>self.counts.hit[st].fetch_add(1,Relaxed),0=>self.counts.miss[st].fetch_add(1,Relaxed),_=>self.counts.desync[st].fetch_add(1,Relaxed)};
  if SOURCE_HIT.with(Cell::get)==1{let mut sample=self.counts.samples[st].lock().unwrap();if sample.is_none(){let(hist,bucket)=LAST_LOOKUP.with(Cell::get);let slot=self.store.lookup(hist,bucket).unwrap();let raw:Vec<i32>=self.store.regrets(slot).iter().map(|x|x.load(Relaxed)).collect();
   *sample=Some(json!({"street":st,"hero_seat":v.seat,"hero_hole":h,"visible_board":v.board,"pot":v.state.pot(),"history_key":hist,"bucket":bucket,"infoset_key":blueprint::store::infoset_key(hist,bucket),"export_probability_integers":raw,
    "real_actions":d.actions().iter().map(|a|format!("{a:?}")).collect::<Vec<_>>(),"probabilities":(0..d.len()).map(|i|d.prob(i)).collect::<Vec<_>>(),"public_history":v.history.iter().map(|e|json!({"seat":e.seat,"street":e.street as u8,"action":format!("{:?}",e.action)})).collect::<Vec<_>>()}));}}
  d}
}
struct SimpleFactory(usize);
struct SimplePlayer(usize);
impl PolicyFactory for SimpleFactory{fn name(&self)->String{if self.0==0{"fold-check".into()}else{format!("independent-source-{}",self.0)}}fn new_player(&self,_:usize,_:&GameConfig,_:u64)->Box<dyn Player>{Box::new(SimplePlayer(self.0))}}
impl Player for SimplePlayer{
 fn dist(&mut self,v:&View,h:[u8;2])->Dist{
  let l=v.state.legal();let passive=if l.can_check{Action::Check}else{Action::Call};
  if self.0==0{return Dist::pure(if l.can_check{Action::Check}else{Action::Fold});}
  let pair=h[0]/4==h[1]/4;let hi=(h[0]/4).max(h[1]/4);let lo=(h[0]/4).min(h[1]/4);
  let cat=if v.board.len()>=3{cards::category(cards::evaluate(cards::mask_of(&h)|cards::mask_of(v.board))) as u8}else{0};
  let pot=v.state.pot()as f64;let price=l.call_amount as f64/(pot+l.call_amount as f64).max(1.);
  let raise=|fraction:f64|Action::RaiseTo((v.state.cur_bet()+((pot+l.call_amount as f64)*fraction).round()as i32).clamp(l.min_raise_to,l.max_raise_to));
  if self.0==1{
   // Rank/price decision tree; no percentile enumeration or blueprint dependencies.
   let strength=if v.board.is_empty(){(hi as f64+lo as f64)/28.+if pair{0.35}else{0.}+if h[0]%4==h[1]%4{0.05}else{0.}}else{0.08+cat as f64*0.15+hi as f64/150.};
   if l.can_raise&&strength>0.78{return Dist::pure(raise(0.67));}
   return Dist::pure(if !l.can_check&&price>strength*0.38{Action::Fold}else{passive});
  }
  // Categorical spend-budget mechanism, independent of the rank/price tree and native builtins.
  let budget=if v.board.is_empty(){if pair{2200}else if hi>=10&&lo>=7{900}else if h[0]%4==h[1]%4{350}else{100}}else{match cat{0=>100,1=>1000,2=>2600,_=>10000}};
  if !l.can_check&&v.state.contributed(v.seat)+l.call_amount>budget{return Dist::pure(Action::Fold);}
  let mut d=Dist::new();d.push(passive,1.0);if l.can_raise&&((v.board.is_empty()&&pair)||cat>=2){d.push(raise(0.45),2.0);}d
 }
}
struct AuditPlayer{inner:Box<dyn Player>,hero:bool}
impl Player for AuditPlayer{
 fn observe(&mut self,p:&State,s:usize,a:Action){self.inner.observe(p,s,a)}
 fn observe_board(&mut self,b:&[u8]){self.inner.observe_board(b)}
 fn dist(&mut self,v:&View,h:[u8;2])->Dist{let d=self.inner.dist(v,h);assert!(!d.is_empty());let sum=(0..d.len()).map(|i|d.prob(i)).sum::<f64>();assert!((sum-1.).abs()<1e-8);assert!(d.actions().iter().all(|a|legal(v.state,*a)));if self.hero{HERO_STREET.with(|x|x.set(v.state.street()as u8));}d}
}
fn main(){
 let a:Vec<String>=std::env::args().skip(1).collect();assert!(a.len()==5,"ROOT BUCKETS CLUSTERS SEED OUT");
 let n:u64=a[2].parse().unwrap();let seed:u64=a[3].parse().unwrap();let cfg=GameConfig::new(6);
 let buckets=Arc::new(TableBucketer(BucketTables::load(Path::new(&a[1])).unwrap()));
 let mut models=Vec::<Arc<dyn PolicyFactory>>::new();let mut counters=vec![];
 for s in [11,22,33]{for t in[16,400,4496,20000]{
  let store=Arc::new(io::load(&Path::new(&a[0]).join(format!("seed-{s}/it-{t}/final.bin")),0,0).unwrap());
  let counts=Arc::new(Counts::default());let name=format!("s{s}-it{t}");
  let inner=BlueprintPolicy::from_source(&name,Arc::new(ModelSource(store.clone())),buckets.clone(),pluribus::sizing("medium"));
  models.push(Arc::new(ModelFactory{name,inner,counts:counts.clone(),store}));counters.push(counts);
 }}
 models.push(Arc::new(SimpleFactory(0)));
 let names:Vec<String>=models.iter().map(|m|m.name()).collect();
 let started=Instant::now();let mut writer=std::io::BufWriter::new(std::fs::File::create(&a[4]).unwrap());
 // Each cluster rotates the hero through all six seats. Arm-independent CRN.
 for field in 0..3{
  let results:Vec<Vec<serde_json::Value>>=(0..n).into_par_iter().map(|cluster|{
   let deal=Deal::random(&mut Rng::new(bench::mix(seed,cluster)));let opponent:Arc<dyn PolicyFactory>=match field{0=>bench::builtin::builtin(if cluster%2==0{"tag"}else{"lag"}).unwrap(),1=>Arc::new(SimpleFactory(1)),_=>Arc::new(SimpleFactory(2))};
   models.iter().enumerate().map(|(arm,model)|{
    let mut returns=vec![];let mut last=vec![];let mut action_counts=vec![];
    for hero in 0..6{
     let mut players:Vec<Box<dyn Player>>=(0..6).map(|seat|{let f=if seat==hero{model.clone()}else{opponent.clone()};Box::new(AuditPlayer{inner:f.new_player(seat,&cfg,bench::mix(seed^cluster,(hero*8+seat)as u64)),hero:seat==hero})as Box<dyn Player>}).collect();
     HERO_STREET.with(|x|x.set(0));let mut rng=Rng::new(bench::mix(seed^0x43524e,cluster*8+hero as u64));
     let outcome=play_hand(&cfg,&deal,&mut players,&mut rng,None);assert_eq!(outcome.payoffs.iter().sum::<i32>(),0);assert!(outcome.payoffs[..6].iter().all(|x|*x>=-10000));
     returns.push(outcome.payoffs[hero]as f64/100.);last.push(HERO_STREET.with(Cell::get));action_counts.push(outcome.actions);
    }
    json!({"cluster":cluster,"field":field,"arm":arm,"policy":names[arm],"returns_bb":returns,"hero_last_street":last,"hand_actions":action_counts})
   }).collect()
  }).collect();
  for r in results.into_iter().flatten(){writeln!(writer,"{r}").unwrap();}writer.flush().unwrap();
  eprintln!("completed field {field} at {:0.3}s",started.elapsed().as_secs_f64());
 }
 let snapshot:Vec<_>=counters.iter().enumerate().map(|(i,c)|json!({"policy":names[i],"hit":c.hit.iter().map(|x|x.load(Relaxed)).collect::<Vec<_>>(),"missing":c.miss.iter().map(|x|x.load(Relaxed)).collect::<Vec<_>>(),"desync":c.desync.iter().map(|x|x.load(Relaxed)).collect::<Vec<_>>(),"real_strategy_examples":c.samples.iter().map(|x|x.lock().unwrap().clone()).collect::<Vec<_>>()})).collect();
 println!("{}",json!({"clusters":n,"fields":3,"arms":13,"hands":n*3*13*6,"seed":seed,"seconds":started.elapsed().as_secs_f64(),"policy_counters":snapshot,"teacher_used":false,"new_models_from_scratch":true,"runtime_fallback":"unchanged upstream default heuristic, separately counted"}));
}
