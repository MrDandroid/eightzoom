use crate::packed_index::Leaf;
use blueprint::store::Slot;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64,Ordering::Relaxed};

struct Frozen {
    index: Leaf,
    bits: Vec<AtomicU64>,
}
#[inline]
fn marks(k:u64) -> u64 {
    (1 << ((k>>1)&63)) | (1 << ((k>>8)&63)) | (1 << ((k>>51)&63))
}
impl Frozen {
    fn build(index:Leaf,n:usize)->Self {
        let words=(n.max(1).saturating_mul(12).div_ceil(64)).next_power_of_two();
        let bits:Vec<_>=(0..words).map(|_|AtomicU64::new(0)).collect();
        // All writers have joined. The keys in this generation become immutable.
        (0..index.capacity()).into_par_iter().with_min_len(2048).for_each(|i|{
            if let Some((k,_))=index.entry_at(i){
                bits[((k>>15) as usize)&(words-1)].fetch_or(marks(k),Relaxed);
            }
        });
        Self{index,bits}
    }
    #[inline] fn maybe(&self,k:u64,mask:u64)->bool{
        self.bits[((k>>15) as usize)&(self.bits.len()-1)].load(Relaxed)&mask==mask
    }
}
pub struct Tiers {
    past: Vec<Frozen>,
    working: Leaf,
    sealed_rows: usize,
}
impl Tiers {
    pub fn new(base:usize)->Self {Self{past:vec![],working:Leaf::new(base),sealed_rows:0}}
    pub fn prepare(&mut self,known:usize,max_batch_new:usize)->bool{
        let current=known-self.sealed_rows;
        if current+max_batch_new < self.working.capacity()*65/100 {return false}
        let new=Leaf::new((self.working.capacity()*2).max(max_batch_new*2));
        let sealed=std::mem::replace(&mut self.working,new);
        self.past.push(Frozen::build(sealed,current));
        self.sealed_rows=known;
        true
    }
    #[inline] fn historical(&self,k:u64,accept:&impl Fn(Slot)->bool)->Option<Slot>{
        if self.past.is_empty(){return None}
        let mask=marks(k);
        for tier in self.past.iter().rev(){
            if tier.maybe(k,mask){
                if let Some(s)=tier.index.find_matching(k,accept){return Some(s)}
            }
        }
        None
    }
    #[inline] pub fn find(&self,k:u64,accept:impl Fn(Slot)->bool)->Option<Slot>{
        self.historical(k,&accept).or_else(||self.working.find_matching(k,accept))
    }
    #[inline] pub fn insert(&self,k:u64,accept:impl Fn(Slot)->bool,allocate:impl FnOnce()->Option<Slot>)->Option<Slot>{
        self.historical(k,&accept).or_else(||self.working.get_or_insert_matching(k,accept,allocate))
    }
    pub fn len_slots(&self)->usize{
        self.past.iter().map(|p|p.index.capacity()).sum::<usize>()+self.working.capacity()
    }
    pub fn entry(&self,mut pos:usize)->Option<(u64,Slot)>{
        for tier in &self.past{
            let cap=tier.index.capacity();
            if pos<cap{return tier.index.entry_at(pos)}
            pos-=cap;
        }
        self.working.entry_at(pos)
    }
    pub fn bytes(&self)->usize{
        self.past.iter().map(|p|p.index.allocated_bytes()+p.bits.capacity()*8).sum::<usize>()+self.working.allocated_bytes()
    }
}
