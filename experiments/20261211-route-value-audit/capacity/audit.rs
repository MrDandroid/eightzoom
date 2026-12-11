use serde_json::{json,Value};
use std::{collections::{HashMap,HashSet},fs::File,io::{Read,BufReader},hash::Hash};
use zoom8_mccfr::{game::{abstract_actions,Action,ActionList,BetSizing,Deal,FormalMenu,FormalOpen,GameConfig,HistKey,State,Street},mixed,sha_abstraction::tables::BucketTables,sha_cards::Rng,store::infoset_key};
include!("feature_extract.inc");
const SEED:u64=0xb62b76eedf2754b3;
const HANDS:u64=60_000;
fn intern<T:Hash+Eq>(m:&mut HashMap<T,u32>, v:T)->u32{let next=m.len() as u32; *m.entry(v).or_insert(next)}
#[derive(Copy,Clone)]
struct Observation { key:u64, base:u32,role:u32,call_group:u32,without_max:u32,exact:u32,arity:u8,street:u8,features:[u8;8] }
fn generate(g:&GameConfig,sizing:&BetSizing,tables:&BucketTables)->(Vec<Observation>,usize) {
 let mut obs=Vec::new();let mut trie=HashMap::new();let mut bases=HashMap::new();let mut menus=HashMap::new();let mut role_groups=HashMap::new();let mut exact_groups=HashMap::new();let mut costs=HashMap::new();let mut call_groups=HashMap::new();let mut without_max_groups=HashMap::new();let mut smaller_menus=HashMap::new();
 let mut split=0;for passive in [false,true]{for t in 0..HANDS {
  let mut rng=Rng::new(SEED ^ t.wrapping_mul(0x9e3779b97f4a7c15));
  let mut act=Rng::new(0x47ab269434efad19 ^ t.wrapping_mul(0xd1b54a32d192ed03));
  let deal=Deal::random(&mut rng);let mut s=State::from_deal(&GameConfig{stacks:mixed::sample_stacks(0x73a12c96,t),..g.clone()},&deal);
  let mut h=HistKey::new();let mut path=0;
  while let Some(a)=s.to_act(){
   let hand=s.hand();let pos=(a+8-hand.button())%8;
   let bucket=tables.bucket(deal.holes[a],hand.board());let street=s.street().idx();
   let mut m=ActionList::new();abstract_actions(&s,sizing,&mut m);
   let mut roles=Vec::new();let mut amounts=Vec::new();
   let cost=hand.to_call().min(hand.stack(a));let committed=hand.street_commit(a);
   formal_actions(&s,sizing,sizing.formal_menu.as_ref().unwrap(),|action,role|{
    assert_eq!(action,m.get(roles.len())); roles.push(role);
    amounts.push(match action{Action::Fold=>(0,0),Action::CheckCall=>(cost,committed+cost),Action::RaiseTo(x)=>(x-committed,x)});
   });
   let base=intern(&mut bases,(street,pos,path,bucket)); let menu_id=intern(&mut menus,roles.clone());
   let role=intern(&mut role_groups,(base,menu_id));
   let call_group=intern(&mut call_groups,(role,hand.to_call(),cost,committed+cost));
   let smaller:Vec<_>=roles.iter().zip(&amounts).filter_map(|(r,am)|if r&16==0{Some(*am)}else{None}).collect();
   let smaller_id=intern(&mut smaller_menus,smaller);let without_max=intern(&mut without_max_groups,(call_group,smaller_id));
   let cost_id=intern(&mut costs,(hand.to_call(),cost,amounts));let exact=intern(&mut exact_groups,(role,cost_id));
   let key=infoset_key(mixed::history_key_v7(&s,&h,sizing),bucket);
   obs.push(Observation{key,base,role,call_group,without_max,exact,arity:m.len() as u8,street:street as u8,features:coarse_features(&s)});
   let j=if passive && act.below(10)<7 {m.as_slice().iter().position(|x|*x==Action::CheckCall).unwrap()}else{act.below(m.len() as u32) as usize};
   let token=(street<<27)|(pos<<24)|(j<<16)|usize::from(roles[j]);
   let id=intern(&mut trie,(path,token as u32));path=id+1;
   let native=mixed::advance_menu_history(mixed::FORMAT_V7,&s,h,&m,j);assert_eq!(native,h.pushed(token));h=native;s.apply(m.get(j));
  }
  assert_eq!(s.payoffs(&deal).iter().map(|v|i64::from(*v)).sum::<i64>(),-i64::try_from(s.hand().rake_chips()).unwrap());
 } if !passive{split=obs.len();}}
 (obs,split)
}
fn selected(arms:&[&[Observation]], p:&str)->(HashSet<u64>,u64,u64) {
 let mut wanted=HashMap::new();let mut mask=vec![false;1<<24];
 for r in arms.iter().flat_map(|v|v.iter()){let spec=(r.arity,u8::from(r.street==0));if let Some(old)=wanted.insert(r.key,spec){assert_eq!(old,spec);}mask[r.key as usize&0xffffff]=true;}
 let mut file=BufReader::with_capacity(1<<20,File::open(p).unwrap());let mut header=[0;24];file.read_exact(&mut header).unwrap();
 assert_eq!(&header[..8],b"PLBP4\0\0\0");let n=u64::from_le_bytes(header[8..16].try_into().unwrap());let slots=u64::from_le_bytes(header[16..24].try_into().unwrap());
 assert_eq!(24+n*18+slots*4,file.get_ref().metadata().unwrap().len());
 let mut remaining=n as usize;let mut found=HashSet::new();let mut buf=vec![0;18*131072];while remaining>0{
  let rows=remaining.min(131072);file.read_exact(&mut buf[..rows*18]).unwrap();
  for rec in buf[..rows*18].chunks_exact(18){let k=u64::from_le_bytes(rec[..8].try_into().unwrap());if mask[k as usize &0xffffff]{if let Some(&spec)=wanted.get(&k){assert_eq!(spec,(rec[16],rec[17]));assert!(found.insert(k));}}}
  remaining-=rows;
 }(found,n,slots)
}
#[derive(Clone,Copy)]
struct Members{first:u64,native_count:usize,singletons:usize,arity:u8,feature_mask:u8,first_features:[u8;8]}
fn stats(obs:&[Observation],hits:&HashSet<u64>,street:u8,only_hits:bool)->Value{
 let mut native:HashMap<u64,(u32,bool)>=HashMap::new();let mut pairs=HashSet::new();let mut bases=HashSet::new();
 let mut calls=HashSet::new();let mut without_max=HashSet::new();let mut exact_except_max_native=HashSet::new();let mut role_native=HashSet::new();let mut base_native=HashSet::new();let mut actual_calls_native=HashSet::new();let mut roles=HashSet::new();let mut exact=HashSet::new();let mut amount_split:HashMap<u32,(u32,bool)>=HashMap::new();let mut visits=0usize;
 for r in obs.iter().filter(|r|r.street==street && (!only_hits || hits.contains(&r.key))){
  visits+=1;bases.insert(r.base);roles.insert(r.role);exact.insert(r.exact);calls.insert(r.call_group);without_max.insert(r.without_max);exact_except_max_native.insert((r.without_max,r.key));role_native.insert((r.role,r.key));base_native.insert((r.base,r.key));actual_calls_native.insert((r.call_group,r.key));
  let v=native.entry(r.key).or_insert((r.exact,false));v.1|=v.0!=r.exact;
  let z=amount_split.entry(r.role).or_insert((r.exact,false));z.1|=z.0!=r.exact;
  pairs.insert((r.exact,r.key,r.arity,r.features));
 }
 let mut exact_members:HashMap<u32,Members>=HashMap::new();let mut verified=HashSet::new();
 for &(group,key,arity,features) in &pairs{
  assert!(verified.insert((group,key)),"native row appeared with different coarse features");
  let v=exact_members.entry(group).or_insert(Members{first:key,native_count:0,singletons:0,arity,feature_mask:0,first_features:features});
  assert_eq!(v.arity,arity); v.native_count+=1;v.singletons+=usize::from(!native[&key].1);
  if key!=v.first{for i in 0..8{if features[i]!=v.first_features[i]{v.feature_mask|=1<<i;}}}
 }
 let mg=exact_members.values().filter(|x|x.native_count>1).count();
 let naive:usize=exact_members.values().map(|x|x.native_count-1).sum();
 let exclusive:usize=exact_members.values().map(|x|x.singletons.saturating_sub(1)).sum();
 let index_payload:u64=exact_members.values().map(|x|x.singletons.saturating_sub(1) as u64*(18+4*u64::from(x.arity)*(1+u64::from(street==0)))).sum();
 let varying:Vec<_>=(0..8).map(|i|exact_members.values().filter(|x|x.feature_mask&(1<<i)!=0).count()).collect();
 json!({"visits":visits,"native":native.len(),"route_position_bucket":bases.len(),"route_pos_bucket_legal_roles":roles.len(),"strict_groups":exact.len(),"route_pos_bucket_roles_exact_call":calls.len(),"all_except_max_raise_amount":without_max.len(),"base_pairs":base_native.len(),"role_pairs":role_native.len(),"call_pairs":actual_calls_native.len(),"except_max_pairs":exact_except_max_native.len(),"strict_native_pairs":verified.len(),"native_in_multiple_strict_groups":native.values().filter(|v|v.1).count(),"role_groups_with_multiple_amounts":amount_split.values().filter(|v|v.1).count(),"strict_groups_with_multiple_native_keys":mg,"within_group_extra_incidences_not_distinct_savings":naive,"exclusive_native_rows_eliminable_in_sample":exclusive,"gross_original_checkpoint_bytes_exclusive":index_payload,"multi_native_groups_with_feature_difference":varying})
}
fn main(){
 let a:Vec<_>=std::env::args().collect();let c:Value=serde_json::from_slice(&std::fs::read(&a[1]).unwrap()).unwrap();
 let tables=BucketTables::load(std::path::Path::new(c["buckets"].as_str().unwrap())).unwrap();
 let g=serde_json::from_value(c["game"].clone()).unwrap();let z=serde_json::from_value(c["sizing"].clone()).unwrap();
 let (records,cut)=generate(&g,&z,&tables);let arms=[&records[..cut],&records[cut..]];let (hits,n,slots)=selected(&arms,&a[2]);
 let results:Vec<_>=arms.iter().map(|v|json!({"all":(0..4).map(|s|stats(v,&hits,s,false)).collect::<Vec<_>>(),"checkpoint_hits":(0..4).map(|s|stats(v,&hits,s,true)).collect::<Vec<_>>()})).collect();
 println!("{}",serde_json::to_string_pretty(&json!({"hands_per_behavior":HANDS,"rows_in_scanned_index":n,"slots_in_checkpoint":slots,"matched_unique_row_ids":hits.len(),"combined_checkpoint_hits":(0..4).map(|s|stats(&records,&hits,s,true)).collect::<Vec<_>>(),"policies":["uniform_legal","70pct_check_call_otherwise_uniform"],"result":results,"feature_order":["street","live","position_band","initial_depth","spr","gross_price","any_allin","pressure"],"street_order":["preflop","flop","turn","river"]})).unwrap());
}


