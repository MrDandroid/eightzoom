mod packed_index;
mod append;
mod tiers;
use blueprint::store::Slot;
use packed_index::PackedIndex;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32,AtomicUsize,Ordering::Relaxed};
use std::time::Instant;
const BASE:usize=1<<22;
const FIXED:usize=1<<24;
const BATCH:usize=65536;
const ADDRESS:u64=(1<<46)-1;

fn hash(mut x:u64)->u64{
    x=x.wrapping_add(0x9e3779b97f4a7c15);
    x=(x^(x>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x=(x^(x>>27)).wrapping_mul(0x94d049bb133111eb);
    x^(x>>31)
}
fn row(i:usize)->(u64,Slot){
    // V7 always sets the key's low bit; retain true-key/tag aliases in the same physical bucket.
    let seed=if i%8192==1 {i-1} else {i};
    let k=hash(seed as u64)|1;
    let key=if i%127==0 {k.wrapping_sub(1).max(2)} else {k};
    let address=if i%4093==0 {ADDRESS-i as u64} else {i as u64};
    (key,Slot{offset:(((1+i%511)as u64)<<46)|address,n_actions:if i%271==0{12}else{1+(i%8)as u8},with_avg:i%3==0})
}
fn idx(row:Slot)->usize {let i=row.offset&ADDRESS; if i>ADDRESS/2{(ADDRESS-i) as usize}else{i as usize}}
enum Mode {Append(append::Index),Fixed(PackedIndex),Online(PackedIndex),Tiers(tiers::Tiers)}
impl Mode {
    fn new(label:&str,n:usize)->Self{
        let bits:usize=std::env::var("BENCH_BASE_BITS").ok().and_then(|s|s.parse().ok()).unwrap_or(22);
        assert!((16..=25).contains(&bits));
        let base=1usize<<bits;
        match label{"append"=>Self::Append(append::Index::new((bits-3) as u32,n.div_ceil(8)+base/8)), "fixed"=>Self::Fixed(PackedIndex::new(FIXED)), "online"=>Self::Online(PackedIndex::new_online(base)), "tiers"=>Self::Tiers(tiers::Tiers::new(base)), _=>unreachable!()}
    }
    fn ins(&self,k:u64,s:Slot,f:impl FnOnce()->Option<Slot>)->Option<Slot>{let a=|t:Slot|t.offset>>46==s.offset>>46;match self{Self::Append(x)=>x.insert(k,a,f),Self::Tiers(x)=>x.insert(k,a,f),Self::Fixed(x)|Self::Online(x)=>x.get_or_insert_matching(k,a,f)}}
    fn get(&self,k:u64,s:Slot)->Option<Slot>{let a=|t:Slot|t.offset>>46==s.offset>>46;match self{Self::Append(x)=>x.find(k,a),Self::Tiers(x)=>x.find(k,a),Self::Fixed(x)|Self::Online(x)=>x.find_matching(k,a)}}
    fn size(&self)->(usize,usize){match self{Self::Append(x)=>(x.len_slots(),x.bytes()),Self::Tiers(x)=>(x.len_slots(),x.bytes()),Self::Fixed(x)|Self::Online(x)=>(x.table_len(),x.allocated_bytes())}}
    fn entry(&self,i:usize)->Option<(u64,Slot)>{match self {Self::Append(x)=>x.entry(i),Self::Tiers(x)=>x.entry(i),Self::Fixed(x)|Self::Online(x)=>x.entry_at(i)}}
}
fn mkvals(n:usize)->Vec<AtomicU32>{(0..n).map(|_|AtomicU32::new(0)).collect()}
fn run(label:&str,n:usize)->u64{
    let mut mode=Mode::new(label,n);let vals=mkvals(n);
    let mut growth=0.;let mut splits=0;
    let reads:usize=std::env::var("BENCH_REPEATS").ok().and_then(|s|s.parse().ok()).unwrap_or(1);
    let started=Instant::now();
    for lo in (0..n).step_by(BATCH){
        let hi=(lo+BATCH).min(n);
        if let Mode::Tiers(x)=&mut mode {
            let t=Instant::now();
            if x.prepare(lo,BATCH){splits+=1;}
            growth+=t.elapsed().as_secs_f64();
        }
        if let Mode::Online(x)=&mut mode {
            let t=Instant::now();let g=x.growth_plan_covering(BATCH,(lo+2*BATCH)*100/65).within_peak(u64::MAX);
            if g.splits>0{splits+=g.splits;x.grow_online(&g).unwrap();}
            growth+=t.elapsed().as_secs_f64();
        }
        (lo..hi).into_par_iter().for_each(|i|{
            let (k,s)=row(i);
            let actual=mode.ins(k,s,||Some(s)).unwrap();assert_eq!(actual,s);
            vals[idx(actual)].fetch_add(1,Relaxed);
        });
        (lo..hi).into_par_iter().for_each(|i|{for r in 0..reads {
            let j=if lo==0{i}else{hash(i as u64+250790777+(r as u64*76062331)) as usize%lo};
            let (k,s)=row(j);let actual=mode.get(k,s).unwrap();assert_eq!(actual,s);vals[idx(actual)].fetch_add(1,Relaxed);
        }});
    }
    let elapsed=started.elapsed().as_secs_f64();
    let (slots,bytes)=mode.size();
    let count=AtomicUsize::new(0);
    let digest=(0..slots).into_par_iter().filter_map(|i|mode.entry(i)).map(|(key,s)|{
        let j=idx(s);assert!(j<n);assert_eq!(row(j),(key,s));assert_eq!(mode.get(key,s),Some(s));count.fetch_add(1,Relaxed);
        hash(key^s.offset^hash(vals[j].load(Relaxed)as u64))
    }).reduce(||0,|a,b|a^b);
    assert_eq!(count.load(Relaxed),n);
    let over=if let Mode::Append(x)=&mode{x.overflow_blocks()}else{0};
    let ops=n*(1+reads);
    println!("label={label} rows={n} operations={ops} elapsed={elapsed:.6} mops={:.3} bytes={bytes} bytes_per_row={:.3} splits={splits} growth_s={growth:.6} overflow_blocks={over} checksum={digest:016x}",ops as f64*1e-6/elapsed,bytes as f64/n as f64);
    digest
}
fn exercise(){
    let x=append::Index::new(12,512);let mut expected=Vec::new();
    // One exact key with 511 distinct identity tags, requiring a long chain.
    for i in 0..511{
        let s=Slot{offset:((i+1)<<46)|i,n_actions:15,with_avg:false};expected.push((1,s));
    }
    (0..2048).into_par_iter().for_each(|i|{
        let (_,s)=expected[i%511];assert_eq!(x.insert(1,|v|v.offset>>46==s.offset>>46,||Some(s)),Some(s))
    });
    let mut entries=(0..x.len_slots()).filter_map(|i|x.entry(i)).collect::<Vec<_>>();entries.sort_by_key(|(k,s)|(*k,s.offset));
    assert_eq!(entries,expected);
    let restored=append::Index::new(12,512);
    entries.par_iter().for_each(|&(k,s)|{assert!(restored.insert(k,|r|r.offset>>46==s.offset>>46,||Some(s)).is_some());});
    for &(k,s) in &expected {assert_eq!(restored.find(k,|r|r.offset==s.offset),Some(s));}
    assert_eq!(x.insert(3,|_|true,||None),None);
    assert_eq!(x.find(3,|_|true),None);
    println!("identity_and_concurrent_replay=pass rows={}",entries.len());
}
fn main(){
    rayon::ThreadPoolBuilder::new().num_threads(20).build_global().unwrap();exercise();
    let args:Vec<_>=std::env::args().skip(1).collect();
    let n:usize=args[0].parse().unwrap();let mut exp=None;
    for a in &args[1..]{let h=run(a,n);assert_eq!(*exp.get_or_insert(h),h);}
}
