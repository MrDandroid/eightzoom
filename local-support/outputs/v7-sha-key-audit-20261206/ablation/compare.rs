//! Fixed-policy tree probes. No poker policy is loaded or trained and no regret or EV is computed.
use nlhe::abstraction::BetSizing;
include!("pinned_sizes.inc");
use std::{collections::HashSet,fs,path::Path};
use serde_json::{json,Value};
use zoom8_mccfr::{game as v,mixed,sha_abstraction::tables::BucketTables,sha_cards::Rng,store::infoset_key};
use nlhe::abstraction as a;
type H=a::HistKey;

#[derive(Default)]
struct Counts {
    visits:u64, traversals:u64, rows:HashSet<u64>, route_bucket:HashSet<(u64,u32)>, public_keys:HashSet<u64>,
    branches:u64, hero_nodes:u64, roots:u64, checks:Vec<Value>
}
impl Counts {
    fn add(&mut self, actual:u64, route:u64, bucket:u32, hero:bool, n:usize){
        self.visits+=1; self.rows.insert(infoset_key(actual,bucket));
        self.public_keys.insert(actual); self.route_bucket.insert((route,bucket));
        if hero {self.hero_nodes+=1; self.branches+=n as u64;}
    }
    fn mark(&mut self, n:usize){self.checks.push(json!({"deal_sets":n,"traversals":self.traversals,"visits":self.visits,"rows":self.rows.len(),"route_bucket":self.route_bucket.len()}));}
    fn summary(&self)->Value{json!({"accepted_probe_steps":self.visits,"traversals":self.traversals,"hero_branch_nodes":self.hero_nodes,"hero_action_branches":self.branches,"unique_native_strategy_keys":self.rows.len(),"unique_public_native_keys":self.public_keys.len(),"unique_route_bucket":self.route_bucket.len(),"snapshots":self.checks})}
}
fn walk_sha(c:&mut Counts, root:nlhe::State, h:H, b:&[[u32;4];8], sizing:&BetSizing, hero:usize,rng:&mut Rng) {
    if root.is_terminal() || root.is_folded(hero) {return;}
    let actor=root.to_act().unwrap(); let street=root.street().idx(); let mut m=a::ActionList::new();
    a::abstract_actions(&root,sizing,&mut m); let n=m.len(); c.add(h.key(),h.key(),b[actor][street],actor==hero,n);
    let (first,end)=if actor==hero{(0,n)}else{let i=rng.below(n as u32) as usize;(i,i+1)};
    for i in first..end{let mut child=root;child.apply(m.get(i));walk_sha(c,child,h.pushed(i),b,sizing,hero,rng);}
}
fn walk_v7(c:&mut Counts,root:&v::State,h:H,b:&[[u32;4];8],sizing:&v::BetSizing,hero:usize,rng:&mut Rng){
    if root.is_terminal() || root.is_folded(hero){return;}
    let actor=root.to_act().unwrap();let street=root.street().idx();let mut m=v::ActionList::new();
    v::abstract_actions(root,sizing,&mut m);let n=m.len();
    c.add(mixed::history_key_v7(root,&h,sizing),h.key(),b[actor][street],actor==hero,n);
    let (first,end)=if actor==hero{(0,n)}else{let i=rng.below(n as u32)as usize;(i,i+1)};
    for i in first..end{let childh=mixed::advance_menu_history(mixed::FORMAT_V7,root,h,&m,i);let mut child=root.clone();child.apply(m.get(i));walk_v7(c,&child,childh,b,sizing,hero,rng);}
}
fn run(mode:&str, seed:u64, sets:usize, t:&BucketTables, game:&v::GameConfig,sizing:&v::BetSizing)->Value{
    let start=std::time::Instant::now();let mut c=Counts::default();
    let native=nlhe::State::new(&nlhe::GameConfig::new(6));let med=sizing_by_name("medium").unwrap();
    for iteration in 1..=sets{
        let stacks=match mode{"v7_eight_mixed"=>mixed::sample_stacks(seed,iteration as u64),"v7_eight_200"=>[40000;8],_=>[20000;8]};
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
        if iteration.is_power_of_two() || iteration==sets {c.mark(iteration);}
    }
    json!({"mode":mode,"seed":seed,"sets":sets,"elapsed_seconds":start.elapsed().as_secs_f64(),"counts":c.summary()})
}
fn main(){
    let args:Vec<_>=std::env::args().collect();
    let cfg:Value=serde_json::from_slice(&fs::read(&args[1]).unwrap()).unwrap();
    let buckets=BucketTables::load(Path::new(cfg["buckets"].as_str().unwrap())).unwrap();
    let g:v::GameConfig=serde_json::from_value(cfg["game"].clone()).unwrap();
    let m:v::BetSizing=serde_json::from_value(cfg["sizing"].clone()).unwrap();
    for s in [11,22]{for mode in ["sha_six_100","v7_six_live_100","v7_eight_100","v7_eight_200","v7_eight_mixed"]{
        println!("{}",run(mode,s,args[2].parse().unwrap(),&buckets,&g,&m));}}
}
