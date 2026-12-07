//! Read-only dictionary join against seed 11's sealed index. Does not allocate or update strategy rows.
use memmap2::Mmap;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{collections::{HashSet, HashMap}, error::Error, fs::{File, OpenOptions}, io::{self,Write}, path::{Path,PathBuf}, sync::atomic::{AtomicU64, Ordering::Relaxed}, time::Instant};
use zoom8_mccfr::{game::{abstract_actions,Action,ActionList,BetSizing,Deal,GameConfig,HistKey,State}, mixed, sha_abstraction::tables::BucketTables, sha_cards::Rng, store::infoset_key};

const ITERATIONS:u64=2_571_670;
const HANDS:u64=262_144;
const ROWS:u64=492_402_419;
const SLOTS:u64=1_988_824_579;
const SOURCE:&str="c11e475b3f0f99e0d3cd9437c2028460fff128b857cd80afd8d99609e1666695";

#[derive(Deserialize)]
struct Config {format:String,game:GameConfig,sizing:BetSizing,buckets:PathBuf}

struct Index {bins:Mmap,rows:Mmap}
fn u64at(d:&[u8],p:usize)->u64{u64::from_le_bytes(d[p..p+8].try_into().unwrap())}
impl Index {
    fn open(dir:&Path)->io::Result<Self>{
        let m:Value=serde_json::from_reader(File::open(dir.join("state.json"))?)?;
        if m["source_marker"]["checkpoint_sha256"]!=SOURCE || m["source_marker"]["infosets"]!=ROWS || m["source_marker"]["slots"]!=SLOTS || m["source_marker"]["iteration"]!=ITERATIONS {return Err(io::Error::other("wrong checkpoint identity"))}
        let map=|n:&str|unsafe{Mmap::map(&File::open(dir.join("index").join(n))?)};
        let index=Self{bins:map("directory.bin")?,rows:map("records.bin")?};
        assert_eq!(index.bins.len(),((1<<20)+1)*8);
        assert_eq!(index.rows.len(),ROWS as usize*10);
        assert_eq!(u64at(&index.bins,1<<23), ROWS);
        Ok(index)
    }
    fn find(&self,key:u64)->Option<(usize,u8,bool)>{
        let prefix=(key>>44) as usize;
        let target=(key>>1)&((1<<43)-1);
        let mut lo=u64at(&self.bins,prefix*8) as usize;
        let mut hi=u64at(&self.bins,(prefix+1)*8) as usize;
        while lo<hi {
            let mid=(lo+hi)/2;let p=mid*10;let w=u64at(&self.rows,p);
            match (w&((1<<43)-1)).cmp(&target) {
                std::cmp::Ordering::Less=>lo=mid+1,
                std::cmp::Ordering::Greater=>hi=mid,
                std::cmp::Ordering::Equal=>{
                    let descriptor=(w>>43)|(u64::from(u16::from_le_bytes(self.rows[p+8..p+10].try_into().unwrap()))<<21);
                    assert!(descriptor>>4<SLOTS);
                    return Some((mid,((descriptor>>1)&7) as u8+1,descriptor&1!=0));
                }
            }
        }
        None
    }
}

#[derive(Clone,Copy,Hash,Eq,Ord,PartialEq,PartialOrd)]
struct Class {route:u64, public:u64, native:u64, no_depth:u64, street:u8,width:u8,depth:u16}

fn public_without_depth(s:&State, z:&BetSizing, menu:&ActionList, expected:u64)->u64 {
    let h=s.hand();
    let a=h.to_act();
    let street=s.street().idx();
    let stack=h.stack(a);
    let pot=u64::from(h.pot());
    let cost=u64::from(h.to_call().min(stack));
    let first=(h.button()+if street==0{4}else{1})%8;
    let order=|p:usize|(p+8-first)%8;
    let mut largest=0;
    let mut later=0;
    let mut all_in=false;
    for p in 0..8 {
        if p==a || h.folded(p){continue}
        largest=largest.max(h.stack(p));
        all_in|=h.all_in(p);
        later+=usize::from(!h.all_in(p)&&order(p)>order(a));
    }
    let blind=a==(h.button()+1)%8 || a==(h.button()+2)%8;
    let pos=match later {0=>0,_ if street==0 && blind=>1,1=>3,_=>2};
    let start=stack+h.hand_commit(a);
    let bb=h.big_blind();
    let d=if street!=0 || start<100*bb {0} else if start<200*bb{1}else{2};
    let effective=u64::from(stack.min(largest));
    let spr=if effective<=pot {0}else if effective<=4*pot{1}else{2};
    let price=if cost==0{0}else if 5*cost<=pot+cost{1}else if 3*cost<=pot+cost{2}else{3};
    let live=match h.live_count(){2=>0,3|4=>1,_=>2};
    let raise_depth=h.n_raises().min(z.max_raises[street]);
    let pressure=if street==0{h.n_raises().min(2)}else{0};
    let add=|hash:u64,byte:u8|(hash^u64::from(byte)).wrapping_mul(0x100000001b3);
    let start_hash=0x8b7c1641c2ef395b_u64;
    let pack=|depth|[street as u8,live,pos,depth,spr,price,all_in as u8,pressure,raise_depth].into_iter().fold(start_hash,add);
    let mut full=pack(d);
    let mut masked=pack(0);
    let origin=HistKey::new();
    for i in 0..menu.len(){
        // Invert the native one-token permutation to read its public role without
        // duplicating any sizing proposal logic or accessing hidden game data.
        let encoded=mixed::advance_menu_history(mixed::FORMAT_V7,s,origin,menu,i).key();
        let unshift=encoded^(encoded>>29)^(encoded>>58);
        let token=(unshift.wrapping_mul(0xf1de83e19937733d)^origin.key().rotate_left(23)).wrapping_sub(1);
        let relative=(a+8-h.button())%8;
        let prefix=(street<<27)|(relative<<24)|(i<<16);
        assert_eq!(token&!65535,prefix as u64);
        assert_eq!(origin.pushed(token as usize).key(),encoded);
        for byte in (token as u16).to_le_bytes() {
            full=add(full,byte);
            masked=add(masked,byte);
        }
    }
    if street!=0 && cost>0{
        let max_commit=u64::from(h.hand_commit(a))+cost;
        let eligible:u64=(0..8).map(|p|u64::from(h.hand_commit(p)).min(max_commit)).sum();
        let band=20*cost/(eligible+cost);
        full=(full^band).wrapping_mul(0x100000001b3);
        masked=(masked^band).wrapping_mul(0x100000001b3);
    }
    assert_eq!(full, expected,"independent byte re-encoding disagrees with production public key");
    masked
}
#[derive(Default)]
struct Dictionary {classes:HashSet<Class>,edges:HashSet<(u64,u64,u64)>}
impl Dictionary {
    fn observe(&mut self,s:&State,h:HistKey,z:&BetSizing,depth:u16,menu:&ActionList) {
        let public=mixed::history_key_v5(s,&h,z);
        self.classes.insert(Class{route:h.key(),public,no_depth:public_without_depth(s,z,menu,public),
            native:mixed::history_key_v7(s,&h,z),street:s.street().idx() as u8,width:menu.len() as u8,depth});
    }
    fn next(&mut self,s:&State,h:HistKey,m:&ActionList,i:usize)->HistKey {
        let token=mixed::advance_menu_history(mixed::FORMAT_V7,s,HistKey::new(),m,i).key();
        let next=mixed::advance_menu_history(mixed::FORMAT_V7,s,h,m,i);
        self.edges.insert((next.key(),h.key(),token)); next
    }
    fn merge(mut self, other:Self)->Self{
        self.classes.extend(other.classes);self.edges.extend(other.edges);self
    }
}
fn menu(s:&State,z:&BetSizing)->ActionList{let mut m=ActionList::new();abstract_actions(s,z,&mut m);m}

fn dictionary(c:&Config)->Dictionary {
    let root=HistKey::new();let z=&c.sizing;
    let all_open=(0..ITERATIONS as usize).into_par_iter().with_min_len(16384).fold(Dictionary::default,|mut d,t|{
        let s=mixed::root(&c.game,11,t as u64);let m=menu(&s,z);
        d.observe(&s,root,z,0,&m);
        for i in 0..m.len() {
            let next=d.next(&s,root,&m,i);let mut child=s.clone();child.apply(m.get(i));
            if child.to_act().is_some(){d.observe(&child,next,z,1,&menu(&child,z))}
        }
        d
    }).reduce(Dictionary::default, Dictionary::merge);
    let deep=(0..HANDS as usize).into_par_iter().with_min_len(4096).fold(Dictionary::default,|mut d,j|{
        let j=j as u64;
        let mut t=mixed::root(&c.game,11,j*ITERATIONS/HANDS);
        let mut rng=Rng::new(0x126c_541f_f960_d821u64 ^ j.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut history=root;let mut depth=0;
        while t.to_act().is_some(){
            let m=menu(&t,z);
            d.observe(&t,history,z,depth,&m);
            let idx=if j%2==0 && rng.below(10)<7 {m.as_slice().iter().position(|a|*a==Action::CheckCall).unwrap()}else{rng.below(m.len() as u32) as usize};
            history=d.next(&t,history,&m,idx);
            t.apply(m.get(idx));depth+=1;
            assert!(depth<512);
        }
        d
    }).reduce(Dictionary::default,Dictionary::merge);
    deep.merge(all_open)
}

/// Card draws independently witness that all swept IDs correspond to real card buckets.
/// Card strength is not an input to the legality of a public action path.
fn real_buckets(tables:&BucketTables)->([Vec<u32>;4],u64) {
    let mut seen:[[bool;200];4]=[[false;200];4];let mut rng=Rng::new(0x923a_5c46_d87e_ea0c);
    let target=[169,200,200,200];let mut counts=[0;4];
    for draw in 1..=4_000_000u64 {
        let deal=Deal::random(&mut rng);
        for hole in deal.holes{
            for (s,board_len) in [0,3,4,5].into_iter().enumerate(){
                if counts[s]!=target[s]{
                    let b=tables.bucket(hole,&deal.board[..board_len]) as usize;
                    assert!(b<target[s]);
                    if !seen[s][b]{counts[s]+=1;seen[s][b]=true}
                }
            }
        }
        if counts==target || draw==4_000_000 {
            return (seen.map(|r|(0..200).filter(|&i|r[i]).map(|v|v as u32).collect()),draw)
        }
    }
    unreachable!()
}

#[derive(Clone,Copy,Default)]
struct Counts {routes:u64, route_bucket:u64,route_public:u64, rows:u64,probes:u64,without_depth:u64}
impl Counts{
    fn add(&mut self,o:Self){self.routes+=o.routes;self.route_bucket+=o.route_bucket;self.route_public+=o.route_public;self.rows+=o.rows;self.probes+=o.probes;self.without_depth+=o.without_depth}
    fn json(&self)->Value{json!({"route":self.routes,"route_bucket":self.route_bucket,"route_public":self.route_public,"physical_rows":self.rows,"probes":self.probes,
        "extra_card_first":self.route_bucket-self.routes,"extra_public_after_card":self.rows-self.route_bucket,"extra_public_first":self.route_public-self.routes,"extra_card_after_public":self.rows-self.route_public,
        "route_bucket_public_except_explicit_start_depth":self.without_depth,"extra_only_explicit_start_depth":self.rows-self.without_depth,"extra_other_public_after_card":self.without_depth-self.route_bucket})}
}
#[derive(Default)]
struct Panels{all:Counts, streets:[Counts;4], shallow:[Counts;2],multistreet:u64}
impl Panels{
    fn merge(mut self,o:Self)->Self{self.all.add(o.all);for i in 0..4{self.streets[i].add(o.streets[i])}for i in 0..2{self.shallow[i].add(o.shallow[i])}self.multistreet+=o.multistreet;self}
}

fn main()->Result<(),Box<dyn Error>> {
    let args:Vec<String>=std::env::args().skip(1).collect();
    if !(3..=4).contains(&args.len()){return Err("CONFIG COMPACT_STATE NEW_OUTPUT [ORIGINAL_WITNESS] required".into())}
    let (config,base,output)=(&args[0],&args[1],&args[2]);
    rayon::ThreadPoolBuilder::new().num_threads(12).build_global()?;
    let c:Config=serde_json::from_reader(File::open(config)?)?;
    assert_eq!(c.format,mixed::FORMAT_V7);
    let index=Index::open(Path::new(base))?;
    let (buckets,card_draws)=real_buckets(&BucketTables::load(&c.buckets)?);
    let timer=Instant::now();
    let dictionary=dictionary(&c);
    let mut edges:Vec<_>=dictionary.edges.into_iter().collect();edges.sort_unstable();
    assert!(edges.windows(2).all(|p|p[0].0!=p[1].0) && !edges.iter().any(|e| e.0==HistKey::new().key()),"witnessed route hash alias");
    drop(edges);
    let mut classes:Vec<_>=dictionary.classes.into_iter().collect();
    classes.sort_unstable_by_key(|r|r.native);
    assert!(classes.windows(2).all(|x|x[0].native!=x[1].native),"witnessed public-route native hash alias");
    classes.sort_unstable();
    let mut ranges=Vec::new();let mut begin=0;
    while begin<classes.len(){let last=begin+classes[begin..].partition_point(|c|c.route==classes[begin].route);ranges.push((begin,last));begin=last}
    let prep=timer.elapsed().as_secs_f64();
    eprintln!("Dictionary ready: {} routes / {} public variants", ranges.len(), classes.len());
    let marks:Vec<_>=(0..ROWS.div_ceil(64)).map(|_|AtomicU64::new(0)).collect();
    let collisions=AtomicU64::new(0);let wrong_shape=AtomicU64::new(0);
    let panels=ranges.par_iter().fold(Panels::default, |mut p,&(first,last)|{
        let mut group=[Counts::default();4];let mut masks=[[0u64;4];4];
        let mut no_depth_masks:HashMap<u64,[u64;4]>=HashMap::new();
        let depth=classes[first].depth;
        for c in &classes[first..last] {
            assert_eq!(c.depth,depth); let s=c.street as usize;
            let mut this=[0u64;4];let mut has=false;
            for &b in &buckets[s]{
                group[s].probes+=1;
                if let Some((id,n,pre))=index.find(infoset_key(c.native,b)){
                    if n!=c.width || pre!=(s==0){wrong_shape.fetch_add(1,Relaxed);continue}
                    if marks[id/64].fetch_or(1<<(id%64),Relaxed)&(1<<(id%64))!=0 {collisions.fetch_add(1,Relaxed);continue}
                    group[s].rows+=1;has=true;masks[s][b as usize/64]|=1<<(b%64);this[b as usize/64]|=1<<(b%64);
                }
            }
            group[s].route_public+=u64::from(has);
            if s==0 && has {let entry=no_depth_masks.entry(c.no_depth).or_default();for k in 0..4 {entry[k]|=this[k];}}
            if s>0 {assert_eq!(c.no_depth,c.public);}
        }
        let mut route=Counts::default();let mut seen_streets=0;
        for s in 0..4{group[s].route_bucket=masks[s].iter().map(|m|u64::from(m.count_ones())).sum();group[s].routes=u64::from(group[s].rows>0);seen_streets+=group[s].routes;
            group[s].without_depth=if s==0{no_depth_masks.values().flatten().map(|w|u64::from(w.count_ones())).sum()}else{group[s].rows};
            assert!((group[s].route_bucket..=group[s].rows).contains(&group[s].without_depth));
            p.streets[s].add(group[s]);route.add(group[s]);}
        p.multistreet+=u64::from(seen_streets>1);
        route.routes=u64::from(seen_streets>0);p.all.add(route);if depth<2 {p.shallow[depth as usize].add(route)}p
    }).reduce(Panels::default,Panels::merge);
    let duplicate=collisions.load(Relaxed);let bad=wrong_shape.load(Relaxed);
    assert_eq!(duplicate,0,"physical row claimed by multiple candidate tuples");
    assert_eq!(bad,0,"foreign witness hit with different shape");
    assert_eq!(panels.multistreet,0,"street must be part of card bucket for a multi-street route");
    let result=json!({"scope":"physical read-only matches with witnessed native V7 public histories and reachable private-bucket ids, no reconstruction of unwitnessed histories; no strategy updates",
        "source_sha256":SOURCE,"rows_total":ROWS,"all_actual_seed11_layouts_in_opening_prefix_sweep":ITERATIONS,
        "deeper_legal_discovery_hands":HANDS,"deep_policy":"uniform legal or 70% passive plus 30% uniform legal (alternating); iteration floor(j*2571670/262144); independent of training policy",
        "semantics":"Native ordered abstract public action sequence before each decision, including native street/relative-seat/slot/role tokens. Excludes previous private buckets and exact chip amounts. Public split includes all V7 public features, not stack alone.",
        "candidate_routes":ranges.len(),"candidate_route_public":classes.len(),"reachable_bucket_ids":buckets.each_ref().map(|v|v.len()),"offline_card_draws":card_draws,
        "candidate_history_or_public_aliases":0,"physical_row_claimed_twice":duplicate,"row_shape_errors":bad,"multistreet_routes_with_matches":panels.multistreet,
        "matched":panels.all.json(),"by_street":panels.streets.map(|n|n.json()),"initial_decision":panels.shallow[0].json(),"after_one_action":panels.shallow[1].json(),
        "setup_seconds":prep,"total_seconds_excluding_bucket_scan":timer.elapsed().as_secs_f64()});
    if let Some(reference)=args.get(3) {
        let original:Value=serde_json::from_reader(File::open(reference)?)?;
        for k in ["candidate_route_public","candidate_routes","reachable_bucket_ids","rows_total","source_sha256"]{assert_eq!(original[k],result[k]);}
        for (a,b) in ["matched","initial_decision","after_one_action"].iter().map(|&k|(&original[k],&result[k])).chain(original["by_street"].as_array().unwrap().iter().zip(result["by_street"].as_array().unwrap())){
            for (key,wanted) in a.as_object().unwrap(){assert_eq!(wanted,&b[key],"frozen original join count changed: {key}");}
        }
    }
    let mut out=OpenOptions::new().create_new(true).write(true).open(output)?;
    serde_json::to_writer_pretty(&mut out,&result)?;out.write_all(b"\n")?;out.sync_all()?;
    eprintln!("Joined {:?} real records", panels.all.rows);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Seek, SeekFrom};
    #[test]
    fn dictionary_join_matches_original_seed11_archive_entries() {
        let index=Index::open(Path::new("E:/eightzoom/outputs/v7-bounded-storage-seed11-2571670-v1/state")).unwrap();
        let mut native=File::open("E:/eightzoom/outputs/v7-disk-live-seed11/run/checkpoint-2571670/blueprint.bin").unwrap();
        let mut header=[0;24];
        native.read_exact(&mut header).unwrap();
        assert_eq!(&header[..8],b"PLBP4\0\0\0");
        assert_eq!(u64at(&header,8),ROWS);
        assert_eq!(u64at(&header,16),SLOTS);
        let mut seed=0xa1d5e071_u64;
        let mut unique=HashSet::new();
        for _ in 0..2048 {
            seed=seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let n=(seed>>3)%ROWS;
            native.seek(SeekFrom::Start(24+18*n)).unwrap();
            let mut rec=[0;18];
            native.read_exact(&mut rec).unwrap();
            let (id,width,pre)=index.find(u64at(&rec,0)).unwrap();
            let p=id*10;
            let desc=(u64at(&index.rows,p)>>43)|(u64::from(u16::from_le_bytes(index.rows[p+8..p+10].try_into().unwrap()))<<21);
            assert_eq!(desc>>4,u64at(&rec,8));
            assert_eq!((width,pre),(rec[16],rec[17]!=0));
            unique.insert(id);
        }
        assert!(unique.len()>=2046);
    }
}
