//! Recover genuine traverser-0 root inputs from iteration RNG seeds; never traverses/updates.
use std::{path::Path,io::Write,sync::{Arc,atomic::Ordering::Relaxed}};
use bench::{bp::{BlueprintPolicy,Source},policy::{PolicyFactory,View}};
use blueprint::{io,store::Store,trainer::Bucketer};
use nlhe::{Deal,GameConfig,State,abstraction::{HistKey,abstract_actions,ActionList}};
use cards::Rng;
use serde_json::json;
struct Export(Arc<Store>);
impl Source for Export{fn probs(&self,h:u64,b:u32,p:&mut[f32])->bool{if let Some(s)=self.0.lookup(h,b).filter(|s|s.n_actions as usize==p.len()){self.0.strategy(s,p);true}else{false}}}
fn main(){
 let a:Vec<_>=std::env::args().skip(1).collect();assert_eq!(a.len(),3,"ROOT BUCKETS OUT");
 let buckets=Arc::new(pluribus::TableBucketer(abstraction::tables::BucketTables::load(Path::new(&a[1])).unwrap()));
 let infer_buckets=bench::bp::bucketer_by_name(&format!("tables:{}",a[1])).unwrap();let cfg=GameConfig::new(6);let state=State::new(&cfg);let actor=state.to_act().unwrap();let mut menu=ActionList::new();abstract_actions(&state,&pluribus::sizing("medium"),&mut menu);
 let mut w=std::io::BufWriter::new(std::fs::OpenOptions::new().create_new(true).write(true).open(&a[2]).unwrap());let mut count=0;
 for seed in [11u64,22,33]{for t in [16u64,400,4496,8592,12688,16784,20000]{
  let p=Path::new(&a[0]).join(format!("seed-{seed}/it-{t}"));let raw=io::load(&p.join("blueprint.bin"),0,0).unwrap();let export=Arc::new(io::load(&p.join("final.bin"),0,0).unwrap());
  let policy=BlueprintPolicy::from_source("authentic-root",Arc::new(Export(export.clone())),infer_buckets.clone(),pluribus::sizing("medium"));
  let mut iterations:Vec<_>=(0..t.min(256)).collect();iterations.extend((t.saturating_sub(128)..t).filter(|i|*i>=256));
  for it in iterations{
   // t=10000 has an earlier UPDATE-STRATEGY consuming a variable RNG stream; not recoverable from final state.
   if it>=800&&it%10000==0{continue;}
   let mut rng=Rng::new(seed^it.wrapping_mul(0xD1B5_4A32_D192_ED03));if it>200{let _=rng.f32();}
   let deal=Deal::random(&mut rng);let hole=deal.holes[actor];let bucket=buckets.bucket(state.street(),hole,&[]);let hist=HistKey::new().key();
   let slot=raw.lookup(hist,bucket).expect("actual root visited in retained training must exist");let es=export.lookup(hist,bucket).unwrap();assert_eq!(slot,es);assert_eq!(slot.n_actions as usize,menu.len());
   let mut expected=vec![0.;menu.len()];export.strategy(es,&mut expected);
   let mut player=policy.new_player(actor,&cfg,99001);let dist=player.dist(&View{cfg:&cfg,state:&state,board:&[],history:&[],seat:actor},hole);
   assert_eq!(dist.actions(),menu.as_slice());for i in 0..dist.len(){assert!((dist.prob(i)-expected[i]as f64/expected.iter().map(|x|*x as f64).sum::<f64>()).abs()<1e-12);}
   let regret:Vec<_>=raw.regrets(slot).iter().map(|x|x.load(Relaxed)).collect();let phi:Vec<_>=raw.avg(slot).iter().map(|x|x.load(Relaxed)).collect();
   writeln!(w,"{}",json!({"seed":seed,"checkpoint":t,"historical_iteration":it,"traverser":0,"actor":actor,"street":0,
    "origin":"actual original traverser0 root recovered from deterministic iteration RNG and sample_ctx order; no new traversal or training",
    "raw_training_state":format!("{state:?}"),"private_observation":hole,"visible_board":[],"action_indices":[],"trainer_hist_key":hist,"inference_hist_key":hist,"trainer_bucket":bucket,"export_bucket":bucket,
    "infoset_key":blueprint::store::infoset_key(hist,bucket),"raw_offset":slot.offset,"export_offset":es.offset,
    "regrets_at_checkpoint_not_visit_time":regret,"phi_at_checkpoint_not_visit_time":phi,"actions":menu.as_slice().iter().map(|a|format!("{a:?}")).collect::<Vec<_>>(),"probabilities":expected})).unwrap();count+=1;
  }
 }}
 println!("{}",json!({"authentic_root_state_witnesses":count,"checkpoints":21,"postflop_original_training_states_recoverable":false,"new_traversals":0,"new_training":0}));
}
