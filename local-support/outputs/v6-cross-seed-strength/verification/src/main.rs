use std::{fs,io::{Write,BufWriter},path::Path};
use abstraction::tables::BucketTables;
use sha_cards::Rng;
use serde_json::{json,Value};
use zoom8_mccfr::game::{State,Deal,ActionList,Action,HistKey,GameConfig,BetSizing,abstract_actions};
use zoom8_mccfr::mixed;
fn mix(x:u64)->u64{let z=x.wrapping_add(0x9e3779b97f4a7c15);let z=(z^(z>>30)).wrapping_mul(0xbf58476d1ce4e5b9);let z=(z^(z>>27)).wrapping_mul(0x94d049bb133111eb);z^(z>>31)}
fn random(seed:u64,i:u64,h:usize,p:usize,s:usize,ord:u64)->f64{(mix(seed^mix(i)^mix(100)^mix(200+h as u64)^mix(300+p as u64)^mix(400+s as u64)^mix(500+ord))>>11) as f64/(1u64<<53) as f64}
fn info(h:u64,b:u32)->u64{let z=h^(b as u64+1).wrapping_mul(0x9e3779b97f4a7c15);let z=(z^(z>>30)).wrapping_mul(0xbf58476d1ce4e5b9);let z=(z^(z>>27)).wrapping_mul(0x94d049bb133111eb);(z^(z>>31))|1}
struct Table{entries:Vec<(u64,u64)>,weights:Vec<i32>}
impl Table{
 fn read(p:&str)->Self{
 let bytes=fs::read(p).unwrap();assert_eq!(&bytes[..8],b"PLBP4\0\0\0");let word=|x:usize|u64::from_le_bytes(bytes[x..x+8].try_into().unwrap());
 let rows=word(8) as usize;let n=word(16) as usize;let data=24+18*rows;assert_eq!(bytes.len(),data+4*n);
 let mut entries=Vec::with_capacity(rows);
 for i in 0..rows{let pos=24+18*i;let offset=word(pos+8);let arity=bytes[pos+16] as u64;assert!(arity>0 && arity<64 && offset+arity<=n as u64);entries.push((word(pos),offset*64+arity));}
 entries.sort_unstable_by_key(|x|x.0);assert!(entries.windows(2).all(|w|w[0].0<w[1].0));
 let weights=bytes[data..].chunks_exact(4).map(|x|i32::from_le_bytes(x.try_into().unwrap())).collect();
 Self{entries,weights}
 }
 fn pick(&self,h:u64,b:u32,n:usize,u:f64)->usize{
 let Ok(i)=self.entries.binary_search_by_key(&info(h,b),|p|p.0) else{return (u*n as f64) as usize};
 let encoded=self.entries[i].1 as usize;assert_eq!(encoded%64,n);let start=encoded/64;let row=&self.weights[start..start+n];
 let total: f32=row.iter().map(|&x|{assert!(x>=0);x as f32}).sum();
 if total==0.0{return (u*n as f64) as usize;}
 let total2:f64=row.iter().map(|&x|f64::from(x as f32/total)).sum();
 let target=u*total2;let mut running=0.;
 for (j,&x) in row.iter().enumerate(){running+=f64::from(x as f32/total);if target<running{return j;}}n-1
 }
}
fn eval5(cs:[u8;5])->u32{
 let mut count=[0u8;13];let flush=cs.iter().all(|c|c%4==cs[0]%4);
 for c in cs{count[(c/4) as usize]+=1;}
 let straight=(4..13).rev().find(|&hi|(hi-4..=hi).all(|r|count[r]>0)).map(|i|i as u32).or_else(||(count[12]>0&&(0..4).all(|r|count[r]>0)).then_some(3));
 let mut by:Vec<(u8,u32)>=(0..13).filter(|&r|count[r]>0).map(|r|(count[r],r as u32)).collect();by.sort_unstable_by(|a,b|b.cmp(a));
 let cat=if flush&&straight.is_some(){8}else if by[0].0==4{7}else if by[0].0==3&&by[1].0==2{6}else if flush{5}else if straight.is_some(){4}else if by[0].0==3{3}else if by[0].0==2&&by[1].0==2{2}else if by[0].0==2{1}else{0};
 let mut v=cat<<24;if cat==4||cat==8{return v+(straight.unwrap()<<16);}
 for (i,(_,r)) in by.iter().enumerate(){v+=r << (16-4*i);}v
}
fn rank(cs:[u8;7])->u32{let mut hi=0;for a in 0..7 {for b in a+1..7{let mut five=[0;5];let mut i=0;for (j,&c) in cs.iter().enumerate(){if j!=a&&j!=b{five[i]=c;i+=1;}}hi=hi.max(eval5(five));}}hi}
#[derive(Default)]struct Stats{hands:u64,showdowns:u64,multipots:u64,ties:u64,refunded:u64,raked:u64,cap:u64,decisions:u64}
fn settle(st:&State,deal:&Deal,stats:&mut Stats)->([i64;8],u32){
 let h=st.hand();let mut c:[u32;8]=std::array::from_fn(|s|h.hand_commit(s));let mut net:[i64;8]=c.map(|x|-i64::from(x));
 let mut ordered=c;ordered.sort();let refund=ordered[7]-ordered[6];
 if refund>0{let k=c.iter().position(|x|*x==ordered[7]).unwrap();c[k]-=refund;net[k]+=i64::from(refund);stats.refunded+=1;}
 let matched=c.iter().sum::<u32>();let rake=if h.board().is_empty(){0}else{(matched/20).min(1000)};assert_eq!(rake as u64,h.rake_chips());
 let live:Vec<usize>=(0..8).filter(|&p|!h.folded(p)).collect();let showdown=live.len()>1;
 stats.hands+=1;stats.raked+=(rake>0) as u64;stats.cap+=(rake==1000) as u64;
 if !showdown{net[live[0]]+=i64::from(matched-rake);}
 else{
 stats.showdowns+=1;assert_eq!(h.board(),deal.board);
 let ranks:[u32;8]=std::array::from_fn(|p|if h.folded(p){0}else{let a=deal.holes[p];let b=deal.board;rank([a[0],a[1],b[0],b[1],b[2],b[3],b[4]])});
 let mut levels=live.iter().map(|&p|c[p]).filter(|&x|x>0).collect::<Vec<_>>();levels.sort();levels.dedup();assert!(!levels.is_empty());stats.multipots+=(levels.len()>1) as u64;
 let mut last_paid=0;let mut last_fee=0;
 for (k,&lvl) in levels.iter().enumerate(){
 let paid=if k+1==levels.len(){matched}else{c.iter().map(|&v|v.min(lvl)).sum()};
 let fee=(u64::from(paid)*u64::from(rake)/u64::from(matched)) as u32;
 let available=paid-last_paid-(fee-last_fee);last_paid=paid;last_fee=fee;
 let eligible=live.iter().copied().filter(|&p| c[p]>=lvl).collect::<Vec<_>>();
 let best=eligible.iter().map(|&p|ranks[p]).max().unwrap();let winners=eligible.into_iter().filter(|&p|ranks[p]==best).collect::<Vec<_>>();
 let q=available/(winners.len() as u32);let rem=(available-q*(winners.len() as u32))as usize;stats.ties+=(winners.len()>1) as u64;
 for (j,p) in winners.iter().enumerate(){net[*p]+=i64::from(q)+i64::from(j<rem);}
 }}
 assert_eq!(net.iter().sum::<i64>(),-i64::from(rake));assert_eq!(net,st.payoffs(deal));assert_eq!(net,h.utilities());(net,rake)
}
fn indices(hero_model:usize,h:usize,age:usize,l:usize,same:bool)->[usize;8]{
 if same{return [0;8];}
 let mut other=(0..3).filter(|&x|x!=hero_model);let pair=[other.next().unwrap(),other.next().unwrap()];let mut result=[99;8];result[h]=hero_model*2+age;
 for off in 1..=7{let j=off-1;let s=(h+off)%8;let id=pair[(j+l%2)%2];let a=if l<=1{0}else if l<=3{1}else{(j/2)%2^(usize::from(l>=6))};result[s]=2*id+a;assert_ne!(id,hero_model);}
 result
}
struct Context{tables:Vec<Table>,buckets:BucketTables,game:GameConfig,size:BetSizing}
fn hand(ctx:&Context,ds:u64,cluster:u64,hero:usize,arr:[usize;8],stats:&mut Stats)->(i32,i32){
 let deal=Deal::random(&mut Rng::new(mix(ds^mix(cluster))));let mut cfg=ctx.game.clone();cfg.stacks=mixed::sample_stacks(ds^0x5354414b4553,cluster);let mut st=State::from_deal(&cfg,&deal);
 assert_eq!(st.hand().button(),7);let mut bits=0u64;for c in deal.deck{assert_eq!(bits&(1u64<<c),0);bits|=1u64<<c;}
 assert!(cfg.stacks.iter().all(|s|(10000..=60000).contains(s)));assert_eq!(st.hand().hand_commit(0),100);assert_eq!(st.hand().hand_commit(1),200);assert_eq!(st.hand().hand_commit(2),400);
 let mut ord=[[0;4];8];let mut hist=HistKey::new();let mut t=0;
 while let Some(p)=st.to_act(){let si=st.street().idx();assert_eq!(st.hand().hole(p),deal.holes[p]);assert_eq!(st.hand().board(),&deal.board[..[0,3,4,5][si]]);
 let u=random(ds,cluster,hero,p,si,ord[p][si]);ord[p][si]+=1;let mut menu=ActionList::new();abstract_actions(&st,&ctx.size,&mut menu);
 let b=ctx.buckets.bucket(st.hand().hole(p),st.hand().board());let key=mixed::history_key_v5(&st,&hist,&ctx.size);let j=ctx.tables[arr[p]].pick(key,b,menu.len(),u);
 let a=menu.get(j);match a{Action::RaiseTo(v)=>{let (lo,hi)=st.hand().raise_bounds().unwrap();assert!((lo..=hi).contains(&v))},Action::Fold=>assert!(st.hand().to_call()>0),_=>{}}
 st.apply(a);hist=hist.pushed(j);t+=1;assert!(t<4096);
 }
 stats.decisions+=t;let (net,rake)=settle(&st,&deal,stats);(net[hero].try_into().unwrap(),rake as i32)
}
fn main(){
 let args:Vec<_>=std::env::args().collect();let id:Value=serde_json::from_slice(&fs::read(&args[1]).unwrap()).unwrap();
 let cfg:Value=serde_json::from_slice(&fs::read(id["models"][0]["cfg"].as_str().unwrap()).unwrap()).unwrap();
 let ctx=Context{tables:id["models"].as_array().unwrap().iter().map(|e|Table::read(e["model"].as_str().unwrap())).collect(),buckets:BucketTables::load(Path::new(id["buckets"].as_str().unwrap())).unwrap(),game:serde_json::from_value(cfg["game"].clone()).unwrap(),size:serde_json::from_value(cfg["sizing"].clone()).unwrap()};
 let ds=args[2].parse().unwrap();let n=args[3].parse().unwrap();let output=&args[4];let mut writer=BufWriter::new(fs::File::create_new(output).unwrap());let mut stats=Stats::default();
 for i in 0..n{for s in 0..3{for l in 0..8{for h in 0..8{for a in 0..2{let arr=indices(s,h,a,l,false);let (u,r)=hand(&ctx,ds,i,h,arr,&mut stats);for x in [u,r]{writer.write_all(&x.to_le_bytes()).unwrap();}}}}}}
 writer.flush().unwrap();let mut ctrl=Stats::default();for i in 0..n.min(8){for h in 0..8{let x=hand(&ctx,ds,i,h,indices(1,h,0,5,true),&mut ctrl);let y=hand(&ctx,ds,i,h,indices(2,h,1,2,true),&mut ctrl);assert_eq!(x,y);}}
 println!("{}",json!({"clusters":n,"deck":ds,"hands":stats.hands,"decisions":stats.decisions,"showdowns":stats.showdowns,"tied_layers":stats.ties,"multi_layer_showdowns":stats.multipots,"uncalled_refunds":stats.refunded,"raked_hands":stats.raked,"at_fee_cap":stats.cap,"same_model_negative_control_hand_pairs":ctrl.hands/2,"asserted_all_seat_settlement":true,"three_way_rank_check":"independent 21 five-card subsets; native hand evaluator; Sharingan payoff evaluator","action_decoder":"independent PLBP4 reader and binary-search lookup; no Store API"}));
}

