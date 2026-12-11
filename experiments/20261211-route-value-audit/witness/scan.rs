use std::{collections::{HashMap,HashSet,BTreeMap},fs::File,io::{Read,Seek,SeekFrom}};
use serde_json::{Value,json};
use zoom8_mccfr::{game::{GameConfig,BetSizing,State,Deal,Action,ActionList,abstract_actions,HistKey,Street},mixed,store::infoset_key,sha_cards::Rng};
#[derive(Debug,Clone)]
struct End {public:u64, pot:u32, ticks:u32, pre:u32, gross:u32, actor:usize, third:usize, bettor:usize}
type Family=(Vec<(usize,usize,usize,u64)>,usize,u32,u64,u64);
fn node(cfg:&GameConfig,z:&BetSizing,d:&Deal,third:usize,bettor:usize,hero:usize,pre:u32,pay:u32)->Option<(Family,End)>{
 let mut c=cfg.clone(); c.stacks[third]=pre*c.bb; c.stacks[bettor]=(pre+pay)*c.bb; c.stacks[hero]=300*c.bb;
 if c.stacks[bettor]>=c.stacks[hero] {return None}
 let mut s=State::from_deal(&c,d); let mut h=HistKey::new();let mut trace=Vec::new();let mut river_jammed=false;let mut pre_jammed=false;
 for _ in 0..40 {
  let p=s.to_act()?;let st=s.street();
  let mut m=ActionList::new();abstract_actions(&s,z,&mut m);
  if st==Street::River && river_jammed && p==hero {
   if m.as_slice()!=[Action::Fold,Action::CheckCall]{return None}
   let cost=s.hand().to_call().min(s.hand().stack(p));if cost!=pay*c.bb{return None}
   let pot=s.hand().pot();let gross=pot+cost;
   return Some(((trace,p,cost,mixed::advance_menu_history(mixed::FORMAT_V7,&s,HistKey::new(),&m,0).key(),mixed::advance_menu_history(mixed::FORMAT_V7,&s,HistKey::new(),&m,1).key()),
    End{public:mixed::history_key_v7(&s,&h,z),pot,ticks:cost,pre,gross,actor:hero,third,bettor}));
  }
  let jam=(st==Street::Preflop && p==third && !pre_jammed)||(st==Street::River && p==bettor && !river_jammed);
  let i=if jam {
   if st==Street::River {river_jammed=true} else {pre_jammed=true}
   if !matches!(m.get(m.len()-1),Action::RaiseTo(t) if t==s.hand().street_commit(p)+s.hand().stack(p)){return None}
   m.len()-1
  }else if (st==Street::Preflop && (p==hero || p==bettor)) || st!=Street::Preflop {
   m.as_slice().iter().position(|a|*a==Action::CheckCall)?
  }else{m.as_slice().iter().position(|a|*a==Action::Fold)?};
  let tag=mixed::advance_menu_history(mixed::FORMAT_V7,&s,HistKey::new(),&m,i).key();
  trace.push((st.idx(),p,i,tag));
  h=mixed::advance_menu_history(mixed::FORMAT_V7,&s,h,&m,i);s.apply(m.get(i));
 }
 None
}
fn lookup(path:&str,wanted:&HashSet<u64>)->(u64,HashMap<u64,[i32;2]>) {
 let mut f=File::open(path).unwrap();let mut head=[0u8;24];f.read_exact(&mut head).unwrap();assert_eq!(&head[..8],b"PLBP4\0\0\0");let n=u64::from_le_bytes(head[8..16].try_into().unwrap());let arena=24+n*18;
 let mut rem=n;let mut hits=Vec::new();let mut buf=vec![0u8;18*262144];
 while rem!=0 {let take=rem.min(262144);let chunk=&mut buf[..take as usize*18];f.read_exact(chunk).unwrap();for r in chunk.chunks_exact(18){
   let k=u64::from_le_bytes(r[..8].try_into().unwrap());if wanted.contains(&k){assert_eq!((r[16],r[17]),(2,0));hits.push((k,u64::from_le_bytes(r[8..16].try_into().unwrap())));}
 } rem-=take;}
 let mut ans=HashMap::new();for (k,off) in hits{f.seek(SeekFrom::Start(arena+4*off)).unwrap();let mut v=[0u8;8];f.read_exact(&mut v).unwrap();let a=i32::from_le_bytes(v[..4].try_into().unwrap());let b=i32::from_le_bytes(v[4..].try_into().unwrap());assert!(ans.insert(k,[a,b]).is_none());} (n,ans)
}
fn main(){
 let args:Vec<String>=std::env::args().collect();let conf:Value=serde_json::from_slice(&std::fs::read(&args[1]).unwrap()).unwrap();
 let cfg:GameConfig=serde_json::from_value(conf["game"].clone()).unwrap(); let z=serde_json::from_value(conf["sizing"].clone()).unwrap();
 let d=Deal::random(&mut Rng::new(913661)); let mut gr:HashMap<Family,BTreeMap<u64,End>>=HashMap::new(); let mut nodes=0;
 for p in 0..8 {for v in 0..8 {for h in 0..8 {
  if p==v || p==h || v==h {continue}
  for pre in [50,55,65,75,85,95,100,115,135,150,175,200,225,250] {
   for pay in [2,5,10,20,30,33,40,45,60,75,100,120,150] {
    if let Some((k,e))=node(&cfg,&z,&d,p,v,h,pre,pay){gr.entry(k).or_default().entry(e.public).or_insert(e); nodes+=1;}
   }
  }
 }}}
 let pubkeys=gr.values().flat_map(|g|g.keys().copied()).collect::<HashSet<_>>();
 let wanted=pubkeys.iter().flat_map(|&h|(0..200u32).map(move|b|infoset_key(h,b))).collect::<HashSet<_>>();
 let (n,hits)=lookup(&args[2],&wanted);
 let positives=hits.values().filter(|r|r.iter().any(|i|*i>0)).count();
 let mut pair_count=0u64;let mut pos_pair_count=0u64;let mut newbest:Option<Value>=None;let mut bestf=-1f64;
 let mut pairs=Vec::new();let mut ids=HashSet::new(); let mut different_p=0;let mut flipped=0;let mut flips_supported=0;
 for (family,ends) in gr.iter().collect::<BTreeMap<_,_>>() {
  if ends.len()<2 {continue}
  for bucket in 0..200u32 {
   let matchlist=ends.values().filter_map(|e|hits.get(&infoset_key(e.public,bucket)).map(|row|(e,row))).collect::<Vec<_>>();
   for (i,(a,ar)) in matchlist.iter().enumerate() {for (b,br) in &matchlist[i+1..]{
    pair_count+=1;
    let tot_a=ar[0] as i64+ar[1] as i64; let tot_b=br[0] as i64+br[1] as i64;
    if tot_a<=0 || tot_b<=0 {continue}
    pos_pair_count+=1;
    let pa=ar[1] as f64/tot_a as f64;let pb=br[1] as f64/tot_b as f64;
    if (pa-0.5)*(pb-0.5)<0.{ flipped+=1;}
    let q=0.14;
    let del=|e:&End|{(q*(e.gross-(e.gross/20).min(1000)) as f64-e.ticks as f64)/200.0};
    let (va,vb)=(del(a),del(b));
    if va*vb<0. && (pa-0.5)*(pb-0.5)<0. {flips_supported+=1;}
    let score=(pa-pb).abs() + (va*vb<0.) as u32 as f64;
    let pair= {
     let norm=|e:&End|json!({"pre":e.pre,"pot_ticks":e.pot,"call_ticks":e.ticks,"hero":e.actor,"third":e.third,"bettor":e.bettor,"history_public":format!("{:016x}",e.public),"v7_key":format!("{:016x}",infoset_key(e.public,bucket))});
     json!({"bucket":bucket,"a":norm(a),"b":norm(b),"call_weights":[pa,pb],"raw":[ar,br],"call_vs_fold_at_q14":[va,vb],"route_tokens":family.0,"full_strict_signature":family})
    };
    let ka=infoset_key(a.public,bucket); let kb=infoset_key(b.public,bucket); ids.insert([ka.min(kb),ka.max(kb)]); if pa!=pb { different_p+=1; }
    if score>bestf {bestf=score;newbest=Some(pair.clone());} pairs.push(pair);
   }}
  }
 }
 let s1=u64::from_str_radix("cc10981f6047f951",16).unwrap();let s2=u64::from_str_radix("7d5ba604afdda201",16).unwrap();
 println!("{}",serde_json::to_string_pretty(&json!({"checkpoint_rows":n,"path":args[2],"accepted_legal_states":nodes,"families":gr.len(),"public_keys":pubkeys.len(),"query_all_buckets_distinct":wanted.len(),"lookup_hits":hits.len(),"with_positive_weight":positives,"distinct_public_keys_per_family_pair_bucket_both_hit":pair_count,"both_positive":pos_pair_count,"opposing_weight_majorities":flipped,"opposing_majorities_and_q14_cross":flips_supported,"diagnostic_example":newbest,"original_small_and_large_exact":[hits.get(&s1),hits.get(&s2)],"positive_pairs":pairs,"unique_fine_pairs":ids.len(),"different_prob_instances":different_p,"original_test_keys_generated":[wanted.contains(&s1),wanted.contains(&s2)],"scope":"Constructed family and all 200 integer bucket identifiers; expanded ones are not assumed naturally visited or card-realizable. Full V7 abstract history, current menu/payment identical per family. A row with no positive weight is not a learned policy."})).unwrap());
}
