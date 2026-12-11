use std::io::Read;
use abstraction::tables::BucketTables;
use rayon::prelude::*;
use serde::{Deserialize,Serialize};
use serde_json::{Value,json};
use sha_cards::Rng;
use std::collections::{BTreeMap,HashMap};
use std::fs::{self,File};
use std::io::{self,Write,BufWriter};
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;
use zoom8_mccfr::{checkpoint_io,store::Store,mixed,game::{abstract_actions, Action,ActionList,BetSizing,Deal,GameConfig,HistKey,State},public_state::{history_key,InformationMode},synthetic::{action_uniform,mix,opponent_index,sample}};
include!("E:/eightzoom/worktrees/v7-disk-io/learning/zoom8_mccfr/src/bin/support/formal_config.rs");
#[path="E:/eightzoom/worktrees/v7-disk-io/learning/zoom8_mccfr/src/bin/support/v7_singleton_reader.rs"]
mod sr;
type Weights=[f32;8];
enum Model { Old(sr::Reader), Average(Store) }
impl Model {
 fn query(&self,k:u64,b:u32,s:usize,n:usize)->io::Result<(u8,Weights)>{
  match self {
   Self::Old(r)=>Ok(match r.lookup(k,b,s,n)? {None=>(0,[0.;8]),Some(row)=>(if row.weights[..n].iter().any(|&v|v>0.){2}else{1},row.weights)}),
   Self::Average(r)=>Ok(match r.lookup(k,b){None=>(0,[0.;8]),Some(slot)=>{
      if slot.n_actions as usize!=n {return Err(io::Error::other("mismatched slot"))}
      let positive=r.regrets(slot).iter().any(|x|x.load(Relaxed)>0);
      let mut w=[0.;8];r.strategy(slot,&mut w[..n]);(if positive{2}else{1},w)
   }})
  }
 }
}
// Recover the public semantic token through the native API; HistKey's single step is bijective.
fn token(st:&State,m:&ActionList,i:usize)->u32{
 let base=HistKey::new();
 let encoded=mixed::advance_menu_history(mixed::FORMAT_V7,st,base,m,i).key();
 let raw=(encoded^(encoded>>29)^(encoded>>58)).wrapping_mul(0xf1de83e19937733d);
 let t=(raw ^ base.key().rotate_left(23)).wrapping_sub(1);
 assert_eq!(base.pushed(t as usize).key(),encoded);
 let pos=(st.hand().to_act()+8-st.hand().button())%8;
 assert_eq!(t>>16,((st.street().idx()<<11)|(pos<<8)|i)as u64);
 assert_ne!(t as u16,0);
 t as u32
}
#[derive(Clone,Debug,Hash,Eq,PartialEq,Serialize)]
struct Group { history: Vec<u32>, actor:u8, street:u8,bucket:u32, raw_price:u32,call_cost:u32, menu:Vec<(u16,i8,u32,u32)> }
impl Group{
 fn of(route:&[u32],s:&State,menu:&ActionList,bucket:u32)->Self{
  let h=s.hand();let p=h.to_act();let cost=h.to_call().min(h.stack(p));
  Self{history:route.to_vec(),actor:((p+8-h.button())%8)as u8,street:s.street().idx()as u8,bucket,
    raw_price:h.to_call(),call_cost:cost,menu:menu.as_slice().iter().enumerate().map(|(i,a)|{
    let (kind,to,pay)=match a{Action::Fold=>(0,0,0),Action::CheckCall=>(1,h.street_commit(p)+cost,cost),Action::RaiseTo(v)=>(2,*v,*v-h.street_commit(p))};(token(s,menu,i) as u16,kind,to,pay)}).collect()}
 }
}
type TrainingRow=(Group,u64,Weights);
type Donors=HashMap<Group,BTreeMap<u64,Weights>>;
type Frozen=HashMap<Group,Weights>;
#[derive(Default,Serialize)]struct Count{all:[u32;4],miss:[u32;4],empty:[u32;4],matched:[u32;4],eligible:[u32;4],different:[u32;4],changed:[u32;4]}
#[derive(Default,Serialize)]struct Scores{neighbor_checks:[[u64;7];4],ticks:[i64;8],counts:Count}
struct Judge<'a>{config:&'a Config,tables:&'a BucketTables,model:Model}
impl Judge<'_>{

fn neighbors(&self,counts:&mut [u64;7],g:&Group,base:&GameConfig,original:&State,k:u64,b:u32,w:Weights)->io::Result<BTreeMap<u64,Weights>>{
 let mut table=BTreeMap::from([(k,w)]);let mut tested=std::collections::HashSet::from([k]);
 let hero=original.hand().to_act();let bb=base.bb;
 let mut probe=|stacks:[u32;8]|->io::Result<()>{
  if stacks==base.stacks{return Ok(())}counts[0]+=1;
  let mut cfg=base.clone();cfg.stacks=stacks;let mut st=State::new(&cfg);let mut hist=HistKey::new();
  for &t in &g.history{
   if st.is_terminal(){return Ok(())}
   let mut menu=ActionList::new();abstract_actions(&st,&self.config.sizing,&mut menu);let i=((t>>16)&255)as usize;
   if i>=menu.as_slice().len()||token(&st,&menu,i)!=t{return Ok(())}
   hist=mixed::advance_menu_history(&self.config.format,&st,hist,&menu,i);st.apply(menu.as_slice()[i]);
  }
  if st.is_terminal() || st.hand().to_act()!=hero || st.street()!=original.street(){return Ok(())}
  counts[1]+=1;let key=self.config.key(&st,&hist);if key!=k{counts[2]+=1;}if tested.contains(&key){return Ok(())}
  let mut menu=ActionList::new();abstract_actions(&st,&self.config.sizing,&mut menu);
  if Group::of(&g.history,&st,&menu,b)!=*g{return Ok(())}
  counts[3]+=1;tested.insert(key);let(q,weights)=self.model.query(key,b,st.street().idx(),menu.as_slice().len())?;
  counts[4+q as usize]+=1;if q==2{table.insert(key,weights);}Ok(())
 };
 for actor in 0..8{
  let h=original.hand();let mut values=vec![50,75,99,100,125,150,180,199,200,225,260,300].into_iter().map(|v|v*bb).collect::<Vec<_>>();
  for x in [h.pot(),4*h.pot(),h.to_call().min(h.stack(hero))]{
   let t=x+h.hand_commit(actor);for y in [t.saturating_sub(1),t,t+1]{values.push(y.clamp(50*bb,300*bb))}
  }
  values.sort_unstable();values.dedup();for v in values{let mut a=base.stacks;a[actor]=v;probe(a)?}
 }
 for v in [50,75,100,150,200,300]{let mut a=[v*bb;8];a[hero]=base.stacks[hero];probe(a)?}
 Ok(table)
}


 fn run(&self,field:usize,cluster:u64,seed:u64,shared:&Frozen,arm:bool,collect:bool)->io::Result<(Scores,Vec<TrainingRow>)>{
  let deal=Deal::random(&mut Rng::new(mix(seed^mix(cluster))));let game=self.config.game_for_cluster(seed,cluster);
  let mut v=Scores::default();let mut rows=Vec::new();
  for hero in 0..8{
   let mut st=State::from_deal(&game,&deal);let mut hist=HistKey::new();let mut route=Vec::new();let mut ord=[[0;4];8];
   while !st.is_terminal(){
    if route.len()>4096{return Err(io::Error::other("excess steps"))}
    let h=st.hand();let p=h.to_act();let s=st.street().idx();let mut menu=ActionList::new();abstract_actions(&st,&self.config.sizing,&mut menu);
    let acts=menu.as_slice();let n=acts.len();assert!((1..=8).contains(&n));
    let u=action_uniform(seed,cluster,field,hero,p,s,ord[p][s]);ord[p][s]+=1;
    let i=if p==hero{
     let b=self.tables.bucket(h.hole(p),h.board()); let k=self.config.key(&st,&hist);let (quality,w)=self.model.query(k,b,s,n)?;
     let sep=sample(&w[..n],u);let mut choice=sep;
     v.counts.all[s]+=1;
     match quality{
      0=>v.counts.miss[s]+=1,1=>v.counts.empty[s]+=1,2=>{
       v.counts.matched[s]+=1;let group=Group::of(&route,&st,&menu,b);
       if collect{rows.push((group,k,w))}
       else {
        let alt=self.neighbors(&mut v.neighbor_checks[s],&group,&game,&st,k,b,w)?;
        if alt.len()>=2 {
        let mut avg=[0.;8];for j in 0..n{avg[j]=(alt.values().map(|x|x[j] as f64).sum::<f64>() / alt.len() as f64) as f32;}
        if !arm && cluster<4096{
          let e=json!({"cluster":cluster,"field":field,"hero":hero,"group":group,"keys_and_weights":alt,"current":k.to_string(),"avg":avg,"u":u});
          writeln!(WITNESS.get().unwrap().lock().unwrap(),"{e}")?;
        }
        let other=&avg;

        v.counts.eligible[s]+=1;
        if (0..n).any(|j|(other[j]-w[j]).abs()>1.0e-6){v.counts.different[s]+=1}
        let replacement=sample(&other[..n],u);
        if replacement!=sep {v.counts.changed[s]+=1}
        if arm{choice=replacement}
       }
       }
      },_=>unreachable!()}
     choice
    }else{opponent_index(field,&st,acts,u)};
    let action=acts[i];let legal=match action{Action::Fold=>h.to_call()>0,Action::CheckCall=>true,Action::RaiseTo(t)=>h.raise_bounds().is_some_and(|(a,b)|(a..=b).contains(&t))};
    assert!(legal);
    route.push(token(&st,&menu,i));
    hist=mixed::advance_menu_history(&self.config.format,&st,hist,&menu,i);st.apply(action);
   }
   let pay=st.payoffs(&deal);assert_eq!(pay.iter().sum::<i64>(),-(st.hand().rake_chips()as i64));v.ticks[hero]=pay[hero];
  }
  Ok((v,rows))
 }
}
static WITNESS:std::sync::OnceLock<std::sync::Mutex<File>>=std::sync::OnceLock::new();
fn main()->Result<(),Box<dyn std::error::Error>>{
 let args:Vec<_>=std::env::args().collect();let root=Path::new(&args[1]); let old=args[2]=="2571670";
 assert!(!old);WITNESS.set(std::sync::Mutex::new(File::create_new(root.join("positive-witness.jsonl"))?)).unwrap();
 let prot:Value=serde_json::from_reader(File::open(root.join("protocol.json"))?)?;
 let cfg_path=if old{"E:/eightzoom/outputs/v7-disk-live-seed11/run/config.json"}else{"E:/eightzoom/outputs/v7-five-start-depths-pilot-v1/A11/profile.json"};
 let cfg:Config=serde_json::from_reader(File::open(cfg_path)?)?;
 let raw:Value=serde_json::from_reader(File::open(cfg_path)?)?;
 let buckets=Path::new(raw["buckets"].as_str().unwrap());cfg.check_inputs(buckets)?;let tables=BucketTables::load(buckets)?;
 let model=if old{
    let p=Path::new("E:/eightzoom/outputs/v7-bounded-storage-seed11-2571670-v1/state");
    let manifest:Value=serde_json::from_reader(File::open(p.join("state.json"))?)?;
    assert_eq!(file_hash(Path::new(cfg_path))?,manifest["source_marker"]["config_sha256"].as_str().unwrap());
    Model::Old(sr::Reader::open(p)?)
 }else{
    let p=Path::new("E:/eightzoom/outputs/v7-five-start-depths-pilot-v1/A11/average.bin");
    let hash=file_hash(p)?;assert_eq!(hash,"c204cb185e891fe77a7033d062b7bb1a9dec191af019183607f3e4a6df73ad82");cfg.check_export(p,&hash)?;
    Model::Average(checkpoint_io::load_policy(p,mixed::FORMAT_V7)?)
 };
 let judge=Judge{model,config:&cfg,tables:&tables};let mut src=Donors::new();let empty=Frozen::new();let mut matched=[0u64;4];
 for begin in (0..prot["dev_clusters"].as_u64().unwrap()).step_by(128){
  let seed=prot["dev_seed"].as_str().unwrap().parse::<u64>()?;
  let batch:Vec<_>=(begin..begin+128).into_par_iter().map(|i|->io::Result<_>{
   let mut merged=Vec::new();for f in 0..3{let (_,r)=judge.run(f,i,seed,&empty,false,true)?;merged.extend(r)}Ok(merged)
  }).collect();
  for item in batch {for (g,k,w) in item?{matched[g.street as usize]+=1; let old=src.entry(g).or_default().insert(k,w);assert!(old.is_none()||old==Some(w))}}
 }
 let mut frozen=Frozen::new();let mut donors=[0u64;4];let mut groups=[0u64;4];let mut distinctions=[0u64;4];
 let mut sout=BufWriter::new(File::create_new(root.join(format!("{}-groups.jsonl",args[2])))?);
 for (g,vals) in src {if vals.len()<2{continue}
  let s=g.street as usize;groups[s]+=1;donors[s]+=vals.len()as u64;
  if vals.values().any(|x|x!=vals.first_key_value().unwrap().1){distinctions[s]+=1}
  let mut w=[0.;8];for i in 0..g.menu.len(){w[i]=(vals.values().map(|x|x[i]as f64).sum::<f64>()/vals.len()as f64)as f32;}
  writeln!(sout,"{}",json!({"group":g,"donors":vals,"policy":w}))?;frozen.insert(g,w);
 }sout.flush()?;
 fs::write(root.join(format!("{}-dev.json",args[2])),serde_json::to_vec(&json!({"groups":groups,"donors":donors,"different_strategy_groups":distinctions,"positive_dev_visits":matched}))?)?;
 let seed=prot["test_seed"].as_str().unwrap().parse::<u64>()?;
 let mut out=BufWriter::new(File::create_new(root.join(format!("{}-clusters.jsonl",args[2])))?);
 for begin in (0..prot["test_clusters"].as_u64().unwrap()).step_by(128){
  let batch:Vec<_>=(begin..begin+128).into_par_iter().map(|i|->io::Result<_>{
   let mut f=Vec::new();for field in 0..3{
    let a=judge.run(field,i,seed,&frozen,false,false)?.0;
    let b=judge.run(field,i,seed,&frozen,true,false)?.0;
    f.push([a,b]);
   }Ok(json!({"cluster":i,"fields":f}))
  }).collect();for x in batch{writeln!(out,"{}",x?)?}
 }out.flush()?;Ok(())
}

