// Read-only archive audit: all exact keys, stratified sample of real postflop rows.
// Compile with rustc -O --edition 2021. No training/runtime or external crates.
use std::{env, fs::File, io::{BufReader, Read}, path::Path};

const C: u64 = 0x9e3779b97f4a7c15;
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn unmix(mut z: u64) -> u64 {
    z ^= (z >> 31) ^ (z >> 62);
    z = z.wrapping_mul(0x319642b2d24d8ec3);
    z ^= (z >> 27) ^ (z >> 54);
    z = z.wrapping_mul(0x96de1b173f119089);
    z ^ (z >> 30) ^ (z >> 60)
}
fn u64at(bytes: &[u8], i: usize) -> u64 { u64::from_le_bytes(bytes[i..i+8].try_into().unwrap()) }
struct Keys { slots: Vec<u64>, lengths: Vec<u8>, shift: u32 }
impl Keys {
    fn new(rows: usize) -> Self {
        let n=(rows*3/2).next_power_of_two();
        Self{slots:vec![0;n],lengths:vec![0;n],shift:64 - n.ilog2()}
    }
    fn position(&self, k:u64) -> usize {
        let mut i=(k >> self.shift) as usize;
        while self.slots[i]!=0 && self.slots[i]!=k { i=(i+1)&(self.slots.len()-1); }
        i
    }
    fn add(&mut self,k:u64,n:u8) {let i=self.position(k);assert_eq!(self.slots[i],0,"duplicate stored postflop key");self.slots[i]=k;self.lengths[i]=n;}
    fn has(&self,k:u64,n:u8)->bool{self.lengths[self.position(k)]==n}
}
struct Sample { items: Vec<(u64,u8)>, cap: usize, count:u64, rng:u64 }
impl Sample {
    fn new(cap:usize, seed:u64)->Self{Self{items:vec![],cap,count:0,rng:seed}}
    fn push(&mut self,k:u64,n:u8) {
        self.count+=1;
        if self.items.len()<self.cap {self.items.push((k,n));return;}
        self.rng=self.rng.wrapping_add(C);
        let j=((mix(self.rng) as u128 * self.count as u128)>>64) as usize;
        if j<self.cap { self.items[j]=(k,n); }
    }
}
fn has_peer(keys:&Keys,k:u64,n:u8,diffs:&[u64],negative_salt:u64)->bool {
    // The final OR 1 in the native lookup discarded the low bit; both preimages
    // and all unordered pairs of distinct valid card buckets are checked.
    for preimage in [unmix(k),unmix(k & !1)] {
        for &d in diffs {
            let other=mix(preimage ^ d ^ negative_salt)|1;
            if other!=k && keys.has(other,n) {return true;}
        }
    }
    false
}
fn main(){
    let args=env::args().collect::<Vec<_>>();
    let ck=Path::new(&args[1]);
    let b=std::fs::read(ck.join("v7-street-stats.bin")).unwrap();
    assert_eq!(&b[..8],b"V7STAT01");
    let rows=u64at(&b,32) as usize; let cells=u64at(&b,40) as usize;
    let pre=u64at(&b,48) as usize;
    let mut flags=Vec::with_capacity(cells.div_ceil(32));
    let mut off=176;
    while flags.len()<cells.div_ceil(32) {
        let len=(cells.div_ceil(32)-flags.len()).min(1024);
        let tag=b[off];off+=1;
        match tag {0=>flags.resize(flags.len()+len,0),1=>{for i in 0..len{flags.push(u64at(&b,off+i*8));}off+=len*8;},_=>panic!("bad tag")}
    }
    assert_eq!(off,b.len());drop(b);
    let mut input=BufReader::new(File::open(ck.join("blueprint.bin")).unwrap());
    let mut h=[0;24];input.read_exact(&mut h).unwrap();
    assert_eq!(&h[..8],b"PLBP4\0\0\0");assert_eq!(u64at(&h,8),rows as u64);assert_eq!(u64at(&h,16),cells as u64);
    let mut keys=Keys::new(rows-pre);
    let mut samps=[Sample::new(4096,771_136_851),Sample::new(1024,914_851_073)];
    let mut count=[[0u64;4];2]; let mut buf=vec![0;18*32768]; let mut left=rows;
    while left>0 {
        let m=left.min(buf.len()/18);let bytes=&mut buf[..18*m]; input.read_exact(bytes).unwrap(); left-=m;
        for r in bytes.chunks_exact(18){
            let key=u64at(r,0); let cell=u64at(r,8) as usize;let n=r[16];let pre=r[17] as usize;
            assert!(n>=1 && n<=8 && pre<=1 && key&1==1 && cell+usize::from(n)*(1+pre)<=cells);
            let f=(flags[cell/32]>>(2*(cell%32))) as usize & 3;count[pre][f]+=1;
            if pre==0 {keys.add(key,n);samps[f&1].push(key,n);}
        }
    }
    let mut diffs=Vec::new();
    for a in 1u64..=200 { for b in 1..a { diffs.push(a.wrapping_mul(C)^b.wrapping_mul(C)); } }
    diffs.sort_unstable();diffs.dedup();
    // The arithmetic test uses both possible low-bit cases and multiple pairs.
    let mut test=Keys::new(16);
    for (pubkey,n,first,last) in [(0x24ac67,2,3,173),(0x93f8e1,6,116,200)] {
        let anchor=mix(pubkey ^ C.wrapping_mul(first))|1;
        let other=mix(pubkey ^ C.wrapping_mul(last))|1;
        assert!(!has_peer(&test,anchor,n,&diffs,0));
        test.add(other,n);
        assert!(has_peer(&test,anchor,n,&diffs,0));
        assert_eq!(mix(unmix(anchor)),anchor);assert_eq!(mix(unmix(anchor & !1)),anchor & !1);
    }
    let mut res=vec![];
    for s in samps {
        let mut possible=0;let mut placebo=0;
        for (k,n) in &s.items {
            possible+=u64::from(has_peer(&keys,*k,*n,&diffs,0));
            placebo+=u64::from(has_peer(&keys,*k,*n,&diffs,0x52fbe9cbf1ad6824));
        }
        res.push(format!(r#"{{"population":{},"sample":{},"compatible_bucket_sibling":{},"no_possible_bucket_sibling":{},"negative_control_hits":{}}}"#,s.count,s.items.len(),possible,s.items.len() as u64-possible,placebo));
    }
    println!(r#"{{"rows":{},"cells":{},"flag_order":["once_no_update","repeat_no_update","once_updated","repeat_updated"],"postflop_flags":{:?},"preflop_flags":{:?},"bucket_pair_differences":{},"postflop_singletons":{},"postflop_repeaters":{}}}"#,rows,cells,count[0],count[1],diffs.len(),res[0],res[1]);
}
