//! Optional structural observations for quiescent snapshots. No strategy/RNG writes.
use crate::store::{infoset_key,Slot};
use std::sync::{Mutex,atomic::{AtomicBool,AtomicU64,Ordering::*}};

pub struct CaptureUpdates {
    enabled:AtomicBool,
    since:AtomicU64,
    shards:Vec<Mutex<Vec<(u64,Slot)>>>,
}
impl Default for CaptureUpdates {
    fn default()->Self {
        Self{enabled:AtomicBool::new(false),since:AtomicU64::new(0),
            shards:(0..rayon::current_num_threads()+1).map(|_|Mutex::new(Vec::new())).collect()}
    }
}
impl CaptureUpdates {
    /// Caller must be between joined training batches.
    pub fn start(&self,since:u64)->Result<(),String>{
        if self.enabled.load(Acquire){return Err("capture tracking already active".into());}
        for shard in &self.shards {shard.lock().map_err(|_|"capture shard poisoned")?.clear();}
        self.since.store(since,Release);self.enabled.store(true,Release);Ok(())
    }
    #[inline]
    pub fn record(&self,history:u64,bucket:u32,slot:Slot){
        if !slot.with_avg || !self.enabled.load(Relaxed) || slot.offset<self.since.load(Relaxed){return;}
        let index=rayon::current_thread_index().unwrap_or(self.shards.len()-1)%self.shards.len();
        self.shards[index].lock().expect("capture shard poisoned").push((infoset_key(history,bucket),slot));
    }
    /// Joined-batch caller; duplicate observations are intentional and deduped by key.
    pub fn drain(&self)->Result<Vec<(u64,Slot)>,String>{
        let mut out=vec![];
        for shard in &self.shards {out.extend(std::mem::take(&mut *shard.lock().map_err(|_|"capture shard poisoned")?));}
        Ok(out)
    }
    pub fn advance(&self,used:u64){self.since.store(used,Release);}
    pub fn disable(&self){self.enabled.store(false,Release);}
}
