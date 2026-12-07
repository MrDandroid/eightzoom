//! Fixed-policy tree probes. No poker policy is loaded or trained and no regret or EV is computed.
use nlhe::abstraction::BetSizing;
include!("pinned_sizes.inc");
use std::{collections::HashMap,fs,path::Path};
use serde_json::{json,Value};
use zoom8_mccfr::{game as v,mixed,sha_abstraction::tables::BucketTables,sha_cards::Rng,store::infoset_key};
use nlhe::abstraction as a;
type H=a::HistKey;

const LIMIT:u64=250_000;
#[derive(Default)]
struct StreetCounts {
    visits:u64,
    full:HashMap<u64,u32>,
    route_card:HashMap<u64,u32>,
    route_only:HashMap<u64,u32>,
}
#[derive(Default)]
struct Counts { streets:[StreetCounts;4], passive:bool, traversals:u64, roots:u64 }
impl Counts {
    fn add(&mut self, street:usize, actual:u64, route:u64, bucket:u32) {
        if street==0 || self.streets[street].visits>=LIMIT {return;}
        let c=&mut self.streets[street];
        c.visits+=1;
        *c.full.entry(infoset_key(actual,bucket)).or_default()+=1;
        *c.route_card.entry(infoset_key(route,bucket)).or_default()+=1;
        *c.route_only.entry(route).or_default()+=1;
    }
    fn done(&self)->bool{self.streets[1..].iter().all(|s|s.visits==LIMIT)}
    fn summary(&self)->Value{
        let counts=|map:&HashMap<u64,u32>| json!({"unique":map.len(),"singletons":map.values().filter(|&&v|v==1).count()});
        json!({"traversals":self.traversals,"roots":self.roots,"streets":self.streets[1..].iter().map(|c|
            json!({"visits":c.visits,"full":counts(&c.full),"route_bucket":counts(&c.route_card),"route_only":counts(&c.route_only)})).collect::<Vec<_>>()})
    }
}
fn walk_sha(c:&mut Counts, root:nlhe::State, h:H, b:&[[u32;4];8], sizing:&BetSizing, hero:usize,rng:&mut Rng) {
    if root.is_terminal() || root.is_folded(hero) {return;}
    let actor=root.to_act().unwrap(); let street=root.street().idx(); let mut m=a::ActionList::new();
    a::abstract_actions(&root,sizing,&mut m); let n=m.len(); c.add(street,h.key(),h.key(),b[actor][street]);
    let (first,end)=if actor==hero{(0,n)}else{let uniform=rng.below(n as u32) as usize;let bias=rng.below(100);let i=if c.passive && bias<55 { m.as_slice().iter().position(|x|matches!(x,nlhe::Action::Check | nlhe::Action::Call)).unwrap() } else {uniform};(i,i+1)};
    for i in first..end{let mut child=root;child.apply(m.get(i));walk_sha(c,child,h.pushed(i),b,sizing,hero,rng);}
}
fn walk_v7(c:&mut Counts,root:&v::State,h:H,b:&[[u32;4];8],sizing:&v::BetSizing,hero:usize,rng:&mut Rng){
    if root.is_terminal() || root.is_folded(hero){return;}
    let actor=root.to_act().unwrap();let street=root.street().idx();let mut m=v::ActionList::new();
    v::abstract_actions(root,sizing,&mut m);let n=m.len();
    c.add(street,mixed::history_key_v7(root,&h,sizing),h.key(),b[actor][street]);
    let (first,end)=if actor==hero{(0,n)}else{let uniform=rng.below(n as u32)as usize;let bias=rng.below(100);let i=if c.passive && bias<55 {m.as_slice().iter().position(|x|matches!(x,v::Action::CheckCall)).unwrap()}else{uniform};(i,i+1)};
    for i in first..end{let childh=mixed::advance_menu_history(mixed::FORMAT_V7,root,h,&m,i);let mut child=root.clone();child.apply(m.get(i));walk_v7(c,&child,childh,b,sizing,hero,rng);}
}
fn run(passive:bool, mode:&str, seed:u64, sets:usize, t:&BucketTables, game:&v::GameConfig,sizing:&v::BetSizing)->Value{
    let start=std::time::Instant::now();let mut c=Counts{passive,..Counts::default()};
    let native=nlhe::State::new(&nlhe::GameConfig::new(6));let med=sizing_by_name("medium").unwrap();
    for iteration in 1..=sets{
        let stacks=match mode{"v7_eight_mixed"=>mixed::sample_stacks(seed,iteration as u64),"v7_eight_175"=>[35_000;8],"v7_eight_shared"=>[mixed::sample_stacks(seed,iteration as u64)[0];8],_=>[20000;8]};
        let active:&[usize]=match mode {"sha_six_100"=>&[0,1,2,3,4,5],"v7_six_live_100"=>&[0,1,2,5,6,7],_=>&[0,1,2,3,4,5,6,7]};
        for &hero in active{
            let s=seed.wrapping_mul(0x517cc1b727220a95)^(iteration as u64).wrapping_mul(0x9e3779b97f4a7c15)^(hero as u64).wrapping_mul(0xafb57eb70d7ab365);
            let deal=v::Deal::random(&mut Rng::new(s));let mut rng=Rng::new(s^0x6d85955cd40a59f7);
            let buckets=std::array::from_fn(|p|std::array::from_fn(|street|t.bucket(deal.holes[p],&deal.board[..[0,3,4,5][street]])));
            if mode=="sha_six_100"{walk_sha(&mut c,native,H::new(),&buckets,&med,hero,&mut rng);}
            else {
                let mut root=v::State::from_deal(&v::GameConfig{stacks,..game.clone()},&deal);let mut h=H::new();
                if mode=="v7_six_live_100"{for actor in [3,4]{assert_eq!(root.to_act(),Some(actor));assert_eq!(root.contributed(actor),0);let mut m=v::ActionList::new();v::abstract_actions(&root,sizing,&mut m);
                    assert_eq!(m.get(0),v::Action::Fold);h=mixed::advance_menu_history(mixed::FORMAT_V7,&root,h,&m,0);root.apply(m.get(0));}}
                walk_v7(&mut c,&root,h,&buckets,sizing,hero,&mut rng);
            }
            c.traversals+=1;
        }
        c.roots+=1;
        if c.done(){break;}
    }
    assert!(c.done());json!({"passive":passive,"mode":mode,"seed":seed,"sets":sets,"elapsed_seconds":start.elapsed().as_secs_f64(),"counts":c.summary()})
}
fn main(){
    let args:Vec<_>=std::env::args().collect();
    let cfg:Value=serde_json::from_slice(&fs::read(&args[1]).unwrap()).unwrap();
    let buckets=BucketTables::load(Path::new(cfg["buckets"].as_str().unwrap())).unwrap();
    let g:v::GameConfig=serde_json::from_value(cfg["game"].clone()).unwrap();
    let m:v::BetSizing=serde_json::from_value(cfg["sizing"].clone()).unwrap();
    for passive in [false,true]{for s in [7011,7022]{for mode in ["sha_six_100","v7_six_live_100","v7_eight_100","v7_eight_175","v7_eight_shared","v7_eight_mixed"]{
        println!("{}",run(passive,mode,s,args[2].parse().unwrap(),&buckets,&g,&m));}}}
}
