use blueprint::store::Slot;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};

const LANES: usize = 8;
const PAGE: usize = 256;
const LOCK: u32 = 1 << 31;
const INLINE: u64 = 1 << 63;
const ADDRESS: u64 = (1 << 46) - 1;

#[derive(Default)]
struct Block {
    fingerprints: AtomicU64,
    // High bit is a writer lock on primary blocks. Low bits name the next block.
    link: AtomicU32,
    // Appended blocks need this for physical enumeration, including restore/export.
    owner: AtomicU32,
    lo: [AtomicU64; LANES],
    hi: [AtomicU32; LANES],
}
const _: () = assert!(size_of::<Block>() == 112);

struct Hold<'a>(&'a AtomicU32);
impl Drop for Hold<'_> {
    fn drop(&mut self) { self.0.fetch_and(!LOCK, Release); }
}
fn fill<T: Default>(n: usize) -> Box<[T]> {
    (0..n).map(|_| T::default()).collect::<Vec<_>>().into_boxed_slice()
}

pub struct Index {
    bits: u32,
    primary: Box<[Block]>,
    pages: Box<[OnceLock<Box<[Block]>>]>,
    used_extra: AtomicUsize,
    exceptions: [Mutex<Vec<(u64,Slot)>>; 64],
}
impl Index {
    pub fn new(bits: u32, limit_extra_blocks: usize) -> Self {
        assert!((1..=27).contains(&bits));
        assert!(limit_extra_blocks.div_ceil(PAGE)*PAGE < LOCK as usize);
        Self { bits, primary: fill(1usize << bits), pages: fill(limit_extra_blocks.div_ceil(PAGE)),
            used_extra: AtomicUsize::new(0), exceptions: std::array::from_fn(|_|Mutex::default()) }
    }
    #[inline] fn owner(&self,key:u64)->usize { (key>>(64-self.bits)) as usize }
    #[inline] fn fp(key:u64)->u8 { ((key>>1) as u8).max(1) }
    fn extra(&self, index:usize)->&Block {
        &self.pages[index/PAGE].get().expect("published page")[index%PAGE]
    }
    fn append(&self, owner:usize, tail:&Block) -> Option<&Block> {
        let limit=self.pages.len()*PAGE;
        let index=self.used_extra.fetch_update(Relaxed,Relaxed,|i|(i<limit).then_some(i+1)).ok()?;
        let page=self.pages[index/PAGE].get_or_init(||fill(PAGE));
        let dst=&page[index%PAGE];
        dst.owner.store(owner as u32,Relaxed);
        // Only a writer holding this primary lock can publish another link.
        assert_eq!(tail.link.fetch_or((index+1) as u32,Release)&!LOCK,0);
        Some(dst)
    }
    #[inline] fn unpack(&self, owner:usize, b:&Block, i:usize)->(u64,Slot) {
        let lo=b.lo[i].load(Relaxed);
        if lo&INLINE==0 {
            return self.exceptions[owner%64].lock().unwrap()[(lo-1) as usize];
        }
        let hi=b.hi[i].load(Relaxed);
        let raw=u128::from(lo&!INLINE)|(u128::from(hi)<<63);
        let suffix_bits=63-self.bits;
        let mask=(1u64<<suffix_bits)-1;
        let key=((owner as u64)<<(64-self.bits))|((lo&mask)<<1)|1;
        let offset=(raw>>suffix_bits) as u64 & ((1u64<<(19+self.bits))-1);
        (key,Slot { offset:offset|(((raw>>82)as u64&511)<<46), n_actions:((raw>>91) as u8&7)+1, with_avg:raw>>94!=0 })
    }
    fn pack(&self,owner:usize,b:&Block,i:usize,key:u64,s:Slot) {
        let suffix_bits=63-self.bits;
        let offset=s.offset&ADDRESS;
        if key&1!=0 && (1..=8).contains(&s.n_actions) && s.offset < (1u64<<55) && offset<(1u64<<(19+self.bits)) {
            let raw=u128::from((key>>1)&((1u64<<suffix_bits)-1)) | (u128::from(offset)<<suffix_bits)
                | (u128::from(s.offset>>46)<<82) | (u128::from(s.n_actions-1)<<91) | (u128::from(s.with_avg)<<94);
            b.hi[i].store((raw>>63) as u32,Relaxed);
            b.lo[i].store(raw as u64|INLINE,Relaxed);
        } else {
            let mut ex=self.exceptions[owner%64].lock().unwrap();
            ex.push((key,s)); b.lo[i].store(ex.len() as u64,Relaxed);
        }
    }
    // Byte comparison is only a prefilter. Subtraction may create extra matches in
    // a neighboring lane; every hit is independently checked against the full key.
    #[inline] fn matches(flags:u64,fp:u8)->u64 {
        let x=flags^(u64::from(fp)*0x0101010101010101);
        x.wrapping_sub(0x0101010101010101)&!x&0x8080808080808080
    }
    #[inline] fn probe_block(&self,owner:usize,b:&Block,flags:u64,key:u64,accept:&impl Fn(Slot)->bool)->Option<Slot>{
        let mut m=Self::matches(flags,Self::fp(key));
        while m!=0 {
            let i=m.trailing_zeros() as usize/8;
            if (flags>>(8*i)) as u8 == Self::fp(key) {
                let (found,slot)=self.unpack(owner,b,i);
                if found==key && accept(slot) { return Some(slot); }
            }
            m&=m-1;
        }
        None
    }
    fn scan(&self, owner:usize,key:u64,accept:&impl Fn(Slot)->bool)->(Option<Slot>,&Block,u64) {
        let mut b=&self.primary[owner];
        loop {
            let flags=b.fingerprints.load(Acquire);
            if let Some(row)=self.probe_block(owner,b,flags,key,accept) {return (Some(row),b,flags)}
            // The only writer for this prefix appends in order and never deletes.
            if flags>>56==0 {return (None,b,flags)}
            let next=b.link.load(Acquire)&!LOCK;
            if next==0 {return (None,b,flags)}
            b=self.extra(next as usize-1);
        }
    }
    pub fn find(&self,key:u64,accept:impl Fn(Slot)->bool)->Option<Slot>{
        if key==0 {return None}
        self.scan(self.owner(key),key,&accept).0
    }
    pub fn insert(&self,key:u64,accept:impl Fn(Slot)->bool,allocate:impl FnOnce()->Option<Slot>)->Option<Slot> {
        if key==0 {return None}
        let owner=self.owner(key);
        let (old,prior,pflags)=self.scan(owner,key,&accept);
        if old.is_some(){return old}
        let base=&self.primary[owner];let mut spins=0;
        loop {
            let v=base.link.load(Relaxed);
            if v&LOCK==0 && base.link.compare_exchange_weak(v,v|LOCK,Acquire,Relaxed).is_ok(){break}
            if spins<64 { std::hint::spin_loop();spins+=1; } else {std::thread::yield_now();}
        }
        let _hold=Hold(&base.link);
        let (mut b,mut flags)=(prior,pflags);
        if b.fingerprints.load(Acquire)!=flags || (flags>>56!=0 && b.link.load(Acquire)&!LOCK!=0) {
            let (found,tail,current)=self.scan(owner,key,&accept);if found.is_some(){return found}
            b=tail;flags=current;
        }
        if flags>>56!=0 { b=self.append(owner,b)?;flags=0; }
        let i=LANES-(flags.leading_zeros() as usize/8);
        let row=allocate()?;
        self.pack(owner,b,i,key,row);
        b.fingerprints.store(flags|(u64::from(Self::fp(key))<<(8*i)),Release);
        Some(row)
    }
    pub fn len_slots(&self)->usize { (self.primary.len()+self.used_extra.load(Acquire))*LANES }
    pub fn entry(&self,pos:usize)->Option<(u64,Slot)> {
        let bi=pos/LANES;let i=pos%LANES;
        let (owner,b)=if bi<self.primary.len(){(bi,&self.primary[bi])} else {
            let b=self.extra(bi-self.primary.len());(b.owner.load(Relaxed) as usize,b)
        };
        let flag=(b.fingerprints.load(Acquire)>>(8*i)) as u8;
        (flag!=0).then(||self.unpack(owner,b,i))
    }
    pub fn bytes(&self)->usize {
        size_of::<Self>()+size_of_val(&*self.primary)+size_of_val(&*self.pages)
            +self.pages.iter().filter(|p|p.get().is_some()).count()*PAGE*size_of::<Block>()
            +self.exceptions.iter().map(|x|x.lock().unwrap().capacity()*size_of::<(u64,Slot)>()).sum::<usize>()
    }
    pub fn overflow_blocks(&self)->usize{self.used_extra.load(Relaxed)}
}
