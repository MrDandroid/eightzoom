//! Joined-batch snapshots track preflop allocations and optionally existing rows written by MCCFR.
use crate::store::{infoset_key, Slot};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::*},
    Mutex,
};

pub struct CaptureUpdates {
    enabled: AtomicBool,
    changed_rows: AtomicBool,
    discounted: AtomicBool,
    since: AtomicU64,
    shards: Vec<Mutex<Vec<(u64, Slot)>>>,
}
impl Default for CaptureUpdates {
    fn default() -> Self {
        Self {
            enabled: AtomicBool::new(false),
            changed_rows: AtomicBool::new(false),
            discounted: AtomicBool::new(false),
            since: AtomicU64::new(0),
            shards: (0..rayon::current_num_threads() + 1)
                .map(|_| Mutex::new(Vec::new()))
                .collect(),
        }
    }
}
impl CaptureUpdates {
    /// Caller must be between joined training batches.
    pub fn start(&self, since: u64) -> Result<(), String> {
        self.start_mode(since, false)
    }
    pub fn start_changes(&self, since: u64) -> Result<(), String> {
        self.start_mode(since, true)
    }
    fn start_mode(&self, since: u64, changed_rows: bool) -> Result<(), String> {
        if self.enabled.load(Acquire) {
            return Err("capture tracking already active".into());
        }
        for shard in &self.shards {
            shard.lock().map_err(|_| "capture shard poisoned")?.clear();
        }
        self.changed_rows.store(changed_rows, Relaxed);
        self.discounted.store(false, Relaxed);
        self.since.store(since, Release);
        self.enabled.store(true, Release);
        Ok(())
    }
    #[inline]
    pub fn observe(&self, history: u64, bucket: u32, slot: Slot, may_update: bool) {
        if !slot.with_avg || !self.enabled.load(Relaxed) {
            return;
        }
        if slot.offset < self.since.load(Relaxed)
            && !(may_update && self.changed_rows.load(Relaxed))
        {
            return;
        }
        let index =
            rayon::current_thread_index().unwrap_or(self.shards.len() - 1) % self.shards.len();
        self.shards[index]
            .lock()
            .expect("capture shard poisoned")
            .push((infoset_key(history, bucket), slot));
    }
    /// Joined-batch caller; duplicate observations are intentional and deduped by key.
    pub fn drain(&self) -> Result<Vec<(u64, Slot)>, String> {
        let mut out = vec![];
        for shard in &self.shards {
            out.extend(std::mem::take(
                &mut *shard.lock().map_err(|_| "capture shard poisoned")?,
            ));
        }
        Ok(out)
    }
    pub fn advance(&self, used: u64) {
        self.since.store(used, Release);
    }
    /// A native LCFR discount can change any row, even if no traverser visited it.
    pub fn mark_discount(&self) {
        self.discounted.store(true, Relaxed);
    }
    pub fn take_discount(&self) -> bool {
        self.discounted.swap(false, Relaxed)
    }
    pub fn disable(&self) {
        self.enabled.store(false, Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changed_old_row_and_newly_allocated_uniform_row_are_observed() {
        let feed = CaptureUpdates::default();
        feed.start_changes(100).unwrap();
        let old = Slot {
            offset: 2,
            n_actions: 2,
            with_avg: true,
        };
        let new = Slot { offset: 102, ..old };
        feed.observe(81, 2, old, true);
        feed.observe(82, 2, new, false);
        feed.observe(83, 2, old, false);
        assert_eq!(
            feed.drain().unwrap(),
            vec![(infoset_key(81, 2), old), (infoset_key(82, 2), new)]
        );
    }
}
