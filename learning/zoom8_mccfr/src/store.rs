//! V7 keeps the original probe hash but compares the complete store input.
pub(crate) mod disk;
pub(crate) mod directory;
mod tickets;
use tickets::Tickets;
use crate::{packed_arena::{PackedArena, PAGE_CELLS}, packed_index::PackedIndex};
use blueprint::store::Store as NativeStore;
pub use blueprint::store::{infoset_key, Slot, REGRET_FLOOR};
pub use crate::packed_index::{OnlineIndexPlan,PreparedStage};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering, Ordering::Relaxed};

// Only index descriptors and checkpoint records carry these high bits.
// No arena, snapshot or statistics operation is passed a tagged address.
pub(crate) const ADDRESS_MASK: u64 = (1 << 46) - 1;
pub(crate) const MAX_IDENTITY: u64 = 510;
#[inline]
fn address(mut s: Slot) -> Slot {
    s.offset &= ADDRESS_MASK;
    s
}

/// The two odd multiplies and all xor-shifts are invertible on u64. Given
/// the bucket and the bit lost to '| 1', the probe hash uniquely determines
/// history. This does not recover information discarded upstream of history.
/// Tag zero is reserved for imported rows whose original inputs were lost.
#[inline(always)]
fn identity(history: u64, bucket: u32) -> (u64, u64) {
    assert!(bucket < 255, "V7 bucket exceeds the identity field");
    let mut z = history ^ (u64::from(bucket) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z | 1, 1 + 2 * u64::from(bucket) + (z & 1))
}

pub struct Store(Backend, AtomicBool);

#[cfg(test)]
mod prefault_tests {
    use super::*;

    #[test]
    fn prefault_keeps_slots_identical_and_rejects_populated_tables() {
        let mut fresh = Store::with_packed_index(8192, 9001);
        let cold = Store::with_packed_index(8192, 9001);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let mut reservations = vec![];
        assert!(fresh.prefault_empty_index(&pool, |bytes| {
            reservations.push(bytes);
            Ok(true)
        }).unwrap());
        assert!(reservations[0] > 4096);
        assert_eq!(reservations.last(), Some(&0));
        assert_eq!((fresh.infosets(), fresh.used_slots()), (0, 0));
        for i in 0..120 {
            let a = fresh.infoset(i, 4, 3, 200, false);
            let b = cold.infoset(i, 4, 3, 200, false);
            assert_eq!(a, b);
        }
        assert!(fresh.prefault_empty_index(&pool, |_| panic!("must reject before touching")).is_err());
        for i in 0..120 {
            assert_eq!(fresh.lookup(i, 4), cold.lookup(i, 4));
        }
    }
}
enum Backend {
    Native(NativeStore),
    Packed(PackedStore),
    Disk(disk::DiskStore),
}
struct PackedStore {
    index: PackedIndex,
    cells: PackedArena,
    capacity: usize,
    alloc: AllocationCounters,
    tickets: Option<Tickets>,
    ticket_guard_pct: usize,
    prepare: bool,
    near_limit: AtomicBool,
    collisions: AtomicU64,
    full: AtomicBool,
}

// Keep the read-mostly capacity marker and immutable limits off the cache
// line that changes on every insertion. These are not serialized fields.
#[derive(Default)]
#[repr(C, align(128))]
struct AllocationCounters {
    used: AtomicU64,
    _pad: [u64; 15],
    rows: AtomicU64,
}

impl PackedStore {
    /// Called only under exclusive ownership after a successful resize. Any
    /// ticket still in flight would invalidate its published prefix, hence the
    /// &mut boundary. Existing unconsumed tickets remain within the new limits.
    fn refresh_limits(&mut self) {
        let (rows, slots) = self.tickets.as_ref().map_or_else(
            || (self.alloc.rows.load(Relaxed), self.alloc.used.load(Relaxed)),
            |t| t.counts(self),
        );
        self.near_limit.store(rows > self.index.capacity() as u64 / 2 || slots > self.capacity as u64 / 2, Relaxed);
        if let Some(mut tickets) = self.tickets.take() {
            if tickets.terminal() {
                // The bounded tail owns the exact counters.
                tickets.restart(self);
            } else {
                tickets.refresh_proof(self, rows, slots);
            }
            self.tickets = Some(tickets);
        }
    }

    #[inline]
    fn note_usage(&self, rows: u64, used: u64) {
        // Monotone: once near either limit, all subsequent probes use the
        // original exact checks. Restores publish this marker as well.
        if (rows > self.index.capacity() as u64 / 2 || used > self.capacity as u64 / 2)
            && !self.near_limit.load(Relaxed)
        {
            self.near_limit.store(true, Ordering::Release);
        }
    }

    #[inline]
    fn claim(&self, len: u64) -> Option<u64> {
        match &self.tickets {
            Some(tickets) => tickets.claim(self, len),
            None => self.claim_bounded(len),
        }
    }

    #[inline]
    fn claim_bounded(&self, len: u64) -> Option<u64> {
        let counters = &self.alloc;
        let limit = (self.index.capacity() * 17 / 20) as u64;
        // A row is a fixed-size ticket, not a row address. Even racing
        // callers cannot exceed the index load limit after publication.
        let rows = counters.rows.fetch_add(1, Relaxed);
        if rows >= limit {
            counters.rows.fetch_sub(1, Relaxed);
            return None;
        }
        // Variable-length offsets must *never* be rolled back: an intervening
        // claim could otherwise overlap a later one. Keep the bounded CAS.
        let offset = match counters.used.try_update(Relaxed, Relaxed, |used| {
            (used + len <= self.capacity as u64).then_some(used + len)
        }) {
            Ok(offset) => offset,
            Err(_) => {
                counters.rows.fetch_sub(1, Relaxed);
                return None;
            }
        };
        self.note_usage(rows + 1, offset + len);
        Some(offset)
    }
}

impl Store {
    /// Install only after all index rows and payloads have been restored.
    pub fn enable_parallel_claims(&mut self) {
        self.enable_parallel_claims_with_guard(crate::trainer::DEFAULT_INDEX_GUARD_PCT);
    }

    pub fn enable_parallel_claims_with_guard(&mut self, pct: usize) {
        assert!((1..=crate::trainer::SERIAL_INDEX_GUARD_MAX_PCT).contains(&pct));
        let Backend::Packed(s) = &mut self.0 else { panic!("resident packed store required") };
        assert!(s.tickets.is_none());
        s.ticket_guard_pct = pct;
        s.tickets = Some(Tickets::new(s, 1 << 26, 1024));
    }

    pub fn enable_chunk_preparation(&mut self) {
        let Backend::Packed(s) = &mut self.0 else { panic!("resident packed store required") };
        s.prepare = true;
    }

    #[inline]
    pub(crate) fn prepare_batch(&self, iterations: u64) -> Option<(usize, usize)> {
        if let Backend::Packed(s) = &self.0 {
            if s.prepare {
                let start = self.used_slots() as usize;
                let cells = iterations.min(65536) as usize * 1024;
                s.cells.prepare_chunks(start, cells);
                // Reusable, bounded append window. Includes its own stripe locks
                // in allocated_arena_bytes; never grows with the live table.
                // Small jobs keep the sparse path and its original memory budget.
                if iterations >= 256 {
                    let reserve = cells.min(24 * 1024 * 1024);
                    s.cells.prepare_payloads(start, reserve);
                    return Some((start, start.saturating_add(reserve)));
                }
            }
        }
        None
    }

    pub(crate) fn finish_batch(&self, window: Option<(usize, usize)>) {
        if let (Some((start, end)), Backend::Packed(s)) = (window, &self.0) {
            s.cells.finish_payloads(start, end);
        }
    }

    #[inline]
    pub(crate) fn prefetch_row(&self, slot: Slot) {
        if let Backend::Packed(s) = &self.0 {
            s.cells.prefetch_directory(slot.offset as usize);
        }
    }

    #[inline]
    pub(crate) fn past_training_limit(&self, pct: usize) -> bool {
        if let Backend::Packed(s) = &self.0 {
            if s.tickets.as_ref().is_some_and(|tickets| tickets.below_training_limits(pct)) {
                return false;
            }
            if pct >= 60 && !s.near_limit.load(Ordering::Acquire) {
                return false;
            }
        }
        self.used_slots() > self.capacity() as u64 * 4 / 5
            || self.infosets() > self.index_capacity() * pct / 100
    }

    /// Never touch an index that has been restored, populated, or shared.
    #[cfg(any(target_os = "linux", test))]
    pub fn prefault_empty_index(
        &mut self,
        pool: &rayon::ThreadPool,
        admit: impl FnMut(u64) -> std::io::Result<bool>,
    ) -> std::io::Result<bool> {
        match &mut self.0 {
            Backend::Packed(s) if s.tickets.is_none() && s.alloc.rows.load(Relaxed) == 0 && s.alloc.used.load(Relaxed) == 0 => {
                const STRIPE_WORDS: usize = (256 << 20) / size_of::<AtomicU64>();
                s.index.prefault(pool, STRIPE_WORDS, admit)
            }
            _ => Err(std::io::Error::other("index pre-touch requires a fresh resident V7 table")),
        }
    }

    pub fn with_disk(dir: &std::path::Path, expected_rows: usize) -> std::io::Result<Self> {
        Ok(Self(Backend::Disk(disk::DiskStore::new(
            dir,
            expected_rows,
        )?), AtomicBool::new(true)))
    }
    pub fn is_disk(&self) -> bool {
        matches!(&self.0, Backend::Disk(_))
    }
    pub fn disk_dir(&self) -> Option<&std::path::Path> {
        if let Backend::Disk(s) = &self.0 {
            Some(&s.dir)
        } else {
            None
        }
    }
    pub fn disk_batch_headroom_bytes(&self) -> u64 {
        if let Backend::Disk(s) = &self.0 {
            s.batch_headroom()
        } else {
            0
        }
    }
    fn find_encoded(&self, key: u64, accept: impl Fn(Slot) -> bool) -> Option<Slot> {
        match &self.0 {
            Backend::Disk(s) => s.find_matching(key, accept),
            Backend::Packed(s) => s.index.find_matching(key, accept),
            Backend::Native(_) => panic!("V7 raw key lookup requires V7 storage"),
        }
    }
    pub fn lookup_raw_key(&self, key: u64) -> Option<Slot> {
        // Legacy diagnostics without an identity must never pick an arbitrary alias.
        let hit = std::cell::Cell::new(None);
        let ambiguous = self.find_encoded(key, |s| hit.replace(Some(address(s))).is_some());
        if ambiguous.is_some() { None } else { hit.get() }
    }
    pub(crate) fn checkpoint_row(&self, key: u64, tag: u64) -> Option<Slot> {
        self.find_encoded(key, |s| s.offset >> 46 == tag)
    }
    pub(crate) fn tagged(&self) -> bool { self.1.load(Relaxed) }
    pub(crate) fn set_format(&mut self, tagged: bool) { *self.1.get_mut() = tagged; }
    fn mark_tagged(&self) {
        if !self.tagged() { self.1.store(true, Relaxed); }
    }
    pub fn new(capacity: usize) -> Self {
        Self(Backend::Native(NativeStore::new(capacity)), AtomicBool::new(false))
    }
    pub fn with_index(capacity: usize, max_infosets: usize) -> Self {
        Self(Backend::Native(NativeStore::with_index(
            capacity,
            max_infosets,
        )), AtomicBool::new(false))
    }
    pub fn with_packed_index(capacity: usize, max_infosets: usize) -> Self {
        Self::packed(capacity, max_infosets, false)
    }

    /// Construct the growable index before restoring any rows. Existing
    /// descriptors, offsets, value cells and serialized sidecars stay valid.
    pub fn with_online_packed_index(capacity: usize, max_infosets: usize) -> Self {
        Self::packed(capacity, max_infosets, true)
    }

    fn packed(capacity: usize, max_infosets: usize, online: bool) -> Self {
        let table = (max_infosets
            .checked_mul(10)
            .expect("index capacity overflow")
            / 7)
        .max(16);
        assert!(capacity as u64 <= 1u64 << 46);
        Self(Backend::Packed(PackedStore {
            index: if online && std::env::var("ZOOM8_SEALED_GENERATIONS").as_deref() == Ok("1") {
                PackedIndex::new_sealed(table)
            } else if online { PackedIndex::new_online(table) } else { PackedIndex::new(table) },
            cells: if online { PackedArena::new_online(capacity) } else { PackedArena::new(capacity) },
            capacity,
            alloc: AllocationCounters::default(),
            tickets: None,
            ticket_guard_pct: crate::trainer::DEFAULT_INDEX_GUARD_PCT,
            prepare: false,
            near_limit: false.into(),
            collisions: 0.into(),
            full: false.into(),
        }), AtomicBool::new(true))
    }

    pub fn is_online(&self) -> bool {
        matches!(&self.0, Backend::Packed(s) if s.index.is_online())
    }

    pub fn online_index_plan(&self, next_batch_rows: usize) -> std::io::Result<OnlineIndexPlan> {
        match &self.0 {
            Backend::Packed(s) if s.index.is_online() => Ok(s.index.full_growth_plan(next_batch_rows, 0, || self.infosets())),
            _ => Err(std::io::Error::other("online resident index required")),
        }
    }

    pub fn online_index_plan_covering(&self, next_batch_rows: usize, min_capacity: usize) -> std::io::Result<OnlineIndexPlan> {
        match &self.0 {
            Backend::Packed(s) if s.index.is_online() => Ok(s.index.full_growth_plan(next_batch_rows, min_capacity, || self.infosets())),
            _ => Err(std::io::Error::other("online resident index required")),
        }
    }

    /// Target an occupied leaf by the actual probe key captured from a record;
    /// use exactly the same split and admission checks as normal growth.
    pub fn online_index_plan_for_key(&self, key: u64) -> std::io::Result<OnlineIndexPlan> {
        match &self.0 {
            Backend::Packed(s) if s.index.is_online() => Ok(s.index.full_plan_for_key(key, || self.infosets())),
            _ => Err(std::io::Error::other("online resident index required")),
        }
    }

    pub fn grow_online_index(&mut self, plan: &OnlineIndexPlan) -> std::io::Result<()> {
        self.grow_online_with_stage(plan,None)
    }
    pub fn drop_filter_capture(&mut self)->bool{
        match &mut self.0{Backend::Packed(s)=>s.index.drop_capture(),_=>false}
    }
    pub fn filter_capture_info(&self)->(usize,usize,u64){
        match &self.0{Backend::Packed(s)=>s.index.capture_info(),_ => (0,0,0)}
    }
    pub fn scan_filter_ahead(&mut self,rows:usize,next:usize,admit:impl FnMut(u64)->std::io::Result<bool>)->std::io::Result<bool>{
        match &mut self.0{Backend::Packed(s)=>s.index.scan_ahead(rows,next,admit),_=>Ok(false)}
    }
    pub fn preparation_candidate(&self,rows:usize,next:usize)->Option<usize>{
        match &self.0 {Backend::Packed(s)=>s.index.prepare_ahead(rows,next),_=>None}
    }
    pub fn grow_online_with_stage(&mut self, plan:&OnlineIndexPlan, stage:Option<PreparedStage>)->std::io::Result<()>{
        if plan.generations > 0 && !plan.joined_rows_match(self.infosets()) {
            return Err(std::io::Error::other("generation plan no longer matches joined row count"));
        }
        match &mut self.0 {
            Backend::Packed(s) if s.index.is_online() => {
                s.index.grow_with_stage(plan,stage)?;
                s.refresh_limits();
                Ok(())
            }
            _ => Err(std::io::Error::other("online resident index required")),
        }
    }

    pub fn arena_growth_peak_bytes(&self, capacity: usize) -> std::io::Result<u64> {
        match &self.0 {
            Backend::Packed(s) if s.index.is_online() && (s.capacity..=1 << 46).contains(&capacity) =>
                Ok(s.cells.growth_bytes(capacity)),
            _ => Err(std::io::Error::other("invalid online slot capacity")),
        }
    }

    pub fn grow_arena(&mut self, capacity: usize) -> std::io::Result<()> {
        match &mut self.0 {
            Backend::Packed(s) if s.index.is_online() => {
                s.cells.grow(capacity)?;
                s.capacity = capacity;
                s.refresh_limits();
                Ok(())
            }
            _ => Err(std::io::Error::other("online resident arena required")),
        }
    }
    pub fn lookup(&self, history: u64, bucket: u32) -> Option<Slot> {
        self.lookup_inner(history, bucket, None)
    }
    pub fn lookup_shaped(&self, history: u64, bucket: u32, n: usize, avg: bool) -> Option<Slot> {
        self.lookup_inner(history, bucket, Some((n, avg)))
    }
    /// Missing an untagged row of the proper shape is not evidence of a
    /// malformed record for this identity. Used for inference diagnostics.
    pub fn lookup_identified(&self, history: u64, bucket: u32) -> Option<Slot> {
        if let Backend::Native(s) = &self.0 { return s.lookup(history, bucket); }
        let (key, tag) = identity(history, bucket);
        self.checkpoint_row(key, tag).map(address)
    }
    fn lookup_inner(&self, history: u64, bucket: u32, shape: Option<(usize, bool)>) -> Option<Slot> {
        let valid = |s: Slot| shape.is_none_or(|v| v == (usize::from(s.n_actions), s.with_avg));
        if let Backend::Native(s) = &self.0 {
            return s.lookup(history, bucket).filter(|&s| valid(s));
        }
        let (key, tag) = identity(history, bucket);
        let legacy = std::cell::Cell::new(None);
        let exact = self.find_encoded(key, |s| {
            if s.offset >> 46 == 0 && valid(s) { legacy.set(Some(s)); }
            s.offset >> 46 == tag
        });
        exact.or_else(|| legacy.get()).filter(|&s| valid(s)).map(address)
    }
    pub fn infoset(&self, history: u64, bucket: u32, n: usize, buckets: usize, avg: bool) -> Slot {
        self.try_infoset(history, bucket, n, buckets, avg)
            .expect("infoset store full or incompatible")
    }
    pub fn try_infoset(
        &self,
        history: u64,
        bucket: u32,
        n: usize,
        buckets: usize,
        avg: bool,
    ) -> Option<Slot> {
        match &self.0 {
            Backend::Native(s) => s.try_infoset(history, bucket, n, buckets, avg),
            Backend::Packed(_) | Backend::Disk(_) => self
                .try_packed_infoset_status(history, bucket, n, avg)
                .map(|r| r.0),
        }
    }

    /// Only the thread holding the packed-index reservation can allocate the row.
    pub(crate) fn try_packed_infoset_status(
        &self,
        history: u64,
        bucket: u32,
        n: usize,
        avg: bool,
    ) -> Option<(Slot, bool)> {
        let (key, tag) = identity(history, bucket);
        assert!((1..=8).contains(&n), "outside the frozen V7 menu");
        let (mut slot, mut inserted) = self.probe_row(key, tag, n, avg, true)?;
        if slot.offset >> 46 == 0 {
            (slot, inserted) = self.resolve_legacy(key, tag, n, avg, slot)?;
        }
        if slot.n_actions as usize != n || slot.with_avg != avg {
            let counter = match &self.0 {
                Backend::Packed(s) => &s.collisions,
                Backend::Disk(s) => &s.collisions,
                _ => unreachable!(),
            };
            counter.fetch_add(1, Relaxed);
            return None;
        }
        Some((address(slot), inserted))
    }

    /// An old file has no evidence about ownership beyond key and layout.
    /// First compatible writer inherits its counters once, without copying or
    /// splitting historical values. Later writers must prove the exact pair.
    /// Serialize only this transition, never hits/inserts in a fresh V7 run.
    #[cold]
    fn resolve_legacy(&self, key: u64, tag: u64, n: usize, avg: bool, old: Slot) -> Option<(Slot,bool)> {
        use std::sync::Mutex;
        static CLAIMS: [Mutex<()>; 4096] = [const { Mutex::new(()) }; 4096];
        let _guard = CLAIMS[(key >> 1) as usize % CLAIMS.len()].lock().unwrap();
        if let Some(exact) = self.checkpoint_row(key, tag) { return Some((exact, false)); }
        if old.n_actions as usize == n && old.with_avg == avg {
            let won = match &self.0 {
                Backend::Disk(s) => s.bind_legacy(key, old, tag),
                Backend::Packed(s) => s.index.bind_legacy(key, old, tag),
                _ => unreachable!(),
            };
            if won {
                self.mark_tagged();
                return Some((Slot { offset: old.offset | (tag << 46), ..old }, false));
            }
        }
        self.probe_row(key, tag, n, avg, false)
    }

    #[inline]
    fn probe_row(&self, key: u64, tag: u64, n: usize, avg: bool, legacy: bool) -> Option<(Slot,bool)> {
        let matches = |s: Slot| s.offset >> 46 == tag || (legacy && s.offset >> 46 == 0);
        if let Backend::Disk(s) = &self.0 {
            let (slot, fresh) = s.get_or_insert_matching(key, matches, || {
                self.mark_tagged();
                let offset = s.used.fetch_add((n * (1 + usize::from(avg))) as u64, Relaxed);
                assert!(offset <= ADDRESS_MASK);
                Slot { offset: offset | (tag << 46), n_actions: n as u8, with_avg: avg }
            });
            return Some((slot, fresh));
        }
        let Backend::Packed(s) = &self.0 else {
            panic!("V7 row statistics require a packed store")
        };
        let mut inserted = false;
        let len = (n * (1 + usize::from(avg))) as u64;
        let row = s
            .index
            .get_or_insert_matching(key, matches, || {
                let offset = s.claim(len)?;
                self.mark_tagged();
                inserted = true;
                Some(Slot {
                    offset: offset | (tag << 46),
                    n_actions: n as u8,
                    with_avg: avg,
                })
            });
        match row {
            None => {
                s.full.store(true, Relaxed);
                None
            }
            Some(slot) => Some((slot, inserted)),
        }
    }
    pub fn raw(&self, offset: u64, len: usize) -> Cells<'_> {
        match &self.0 {
            Backend::Native(s) => Cells::Native(s.raw(offset, len)),
            Backend::Disk(s) => Cells::Disk(&s.cells, offset as usize, len),
            Backend::Packed(s) => {
                let start = usize::try_from(offset).expect("offset exceeds address space");
                assert!(start <= s.capacity && len <= s.capacity - start);
                Cells::Packed(&s.cells, start, len)
            }
        }
    }
    pub fn regrets(&self, s: Slot) -> Cells<'_> {
        self.raw(s.offset, s.n_actions as usize)
    }
    pub fn avg(&self, s: Slot) -> Cells<'_> {
        assert!(s.with_avg);
        self.raw(s.offset + u64::from(s.n_actions), s.n_actions as usize)
    }
    pub fn strategy(&self, slot: Slot, out: &mut [f32]) {
        if let Backend::Native(s) = &self.0 {
            return s.strategy(slot, out);
        }
        self.strategy_with_positive(slot, out);
    }

    /// The recording pass needs both weights and the presence of positive
    /// regret. Derive them from the same row read, including the uniform case.
    #[inline]
    pub(crate) fn strategy_with_positive(&self, slot: Slot, out: &mut [f32]) -> bool {
        let mut sum = 0.;
        if let Backend::Packed(s) = &self.0 {
            let len = out.len().min(usize::from(slot.n_actions));
            let mut regrets = [0i32; 8];
            let start = usize::try_from(slot.offset).expect("offset exceeds address space");
            s.cells.read_row(start, &mut regrets[..len]);
            for (w, &v) in out.iter_mut().zip(&regrets[..len]) {
                *w = v.max(0) as f32;
                sum += *w;
            }
        } else {
            for (w, v) in out.iter_mut().zip(self.regrets(slot)) {
                *w = v.load(Relaxed).max(0) as f32;
                sum += *w;
            }
        }
        if sum > 0. {
            for w in out {
                *w /= sum;
            }
        } else {
            out.fill(1. / slot.n_actions as f32);
        }
        sum > 0.
    }
    pub fn average(&self, slot: Slot, out: &mut [f32]) {
        if let Backend::Native(s) = &self.0 {
            return s.average(slot, out);
        }
        if slot.with_avg {
            if let Backend::Packed(s) = &self.0 {
                let n = usize::from(slot.n_actions);
                let start = usize::try_from(slot.offset).expect("offset exceeds address space");
                let mut row = [0; 8];
                s.cells.read_row(start + n, &mut row[..n]);
                let sum: i64 = row[..n].iter().map(|&v| i64::from(v)).sum();
                if sum > 0 {
                    for (w, &v) in out.iter_mut().zip(&row[..n]) {
                        *w = v as f32 / sum as f32;
                    }
                    return;
                }
                return self.strategy(slot, out);
            }
            let cells = self.avg(slot);
            let sum: i64 = cells.iter().map(|c| i64::from(c.load(Relaxed))).sum();
            if sum > 0 {
                for (w, c) in out.iter_mut().zip(cells) {
                    *w = c.load(Relaxed) as f32 / sum as f32;
                }
                return;
            }
        }
        self.strategy(slot, out);
    }
    /// Only resident compressed rows use grouped locking. Other backends
    /// keep their existing individual cell operations.
    #[inline]
    pub(crate) fn packed_regret_row(&self, slot: Slot, deltas: &[i64], mask: u8) -> bool {
        let Backend::Packed(s) = &self.0 else { unreachable!() };
        debug_assert_eq!(deltas.len(), usize::from(slot.n_actions));
        s.cells.add_bounded_row(slot.offset as usize, deltas, mask, REGRET_FLOOR)
    }

    pub fn add_regret(&self, slot: Slot, action: usize, delta: f32) {
        if let Backend::Native(s) = &self.0 {
            return s.add_regret(slot, action, delta);
        }
        let cell = self.regrets(slot).at(action);
        let next = (i64::from(cell.load(Relaxed)) + delta.round() as i64)
            .clamp(i64::from(REGRET_FLOOR), i64::from(i32::MAX));
        cell.store(next as i32, Relaxed);
    }
    pub fn bump_avg(&self, slot: Slot, action: usize) {
        if let Backend::Native(s) = &self.0 {
            return s.bump_avg(slot, action);
        }
        let cell = self.avg(slot).at(action);
        if let Cell::Packed(arena, index) = cell {
            // A bounded +1 saturates exactly at MAX. Keep the check and
            // increment under the same guard even for the first write.
            arena.add_bounded_row(index, &[1], 1, i32::MIN);
            return;
        }
        if cell.load(Relaxed) < i32::MAX {
            cell.fetch_add(1, Relaxed);
        }
    }
    pub fn discount(&self, d: f64) {
        if let Backend::Native(s) = &self.0 {
            return s.discount(d);
        }
        if let Backend::Packed(s) = &self.0 {
            return s.cells.discount_prefix(self.used_slots() as usize, d);
        }
        self.raw(0, self.used_slots() as usize)
            .par_iter()
            .for_each(|c| c.store((c.load(Relaxed) as f64 * d) as i32, Relaxed));
    }
    pub fn capacity(&self) -> usize {
        match &self.0 {
            Backend::Native(s) => s.capacity(),
            Backend::Disk(_) => disk::LIMIT,
            Backend::Packed(s) => s.capacity,
        }
    }
    pub fn index_capacity(&self) -> usize {
        match &self.0 {
            Backend::Native(s) => s.index_capacity(),
            Backend::Disk(_) => disk::LIMIT,
            Backend::Packed(s) => s.index.capacity(),
        }
    }
    pub fn table_len(&self) -> usize {
        match &self.0 {
            Backend::Packed(s) => s.index.table_len(),
            Backend::Disk(s) => s.table_len(),
            Backend::Native(s) => s.index_capacity(),
        }
    }
    pub fn infosets(&self) -> usize {
        match &self.0 {
            Backend::Native(s) => s.infosets(),
            Backend::Disk(s) => s.rows.load(Relaxed),
            Backend::Packed(s) => s.tickets.as_ref().map_or_else(|| s.alloc.rows.load(Relaxed), |t| t.counts(s).0) as usize,
        }
    }
    pub fn used_slots(&self) -> u64 {
        match &self.0 {
            Backend::Native(s) => s.used_slots(),
            Backend::Disk(s) => s.used.load(Relaxed),
            Backend::Packed(s) => s.tickets.as_ref().map_or_else(|| s.alloc.used.load(Relaxed), |t| t.counts(s).1),
        }
    }
    pub fn collisions(&self) -> u64 {
        match &self.0 {
            Backend::Native(s) => s.collisions(),
            Backend::Disk(s) => s.collisions.load(Relaxed),
            Backend::Packed(s) => s.collisions.load(Relaxed),
        }
    }
    pub fn is_full(&self) -> bool {
        match &self.0 {
            Backend::Native(s) => s.is_full(),
            Backend::Disk(_) => false,
            Backend::Packed(s) => s.full.load(Relaxed),
        }
    }
    pub fn is_packed(&self) -> bool {
        matches!(self.0, Backend::Packed(_) | Backend::Disk(_))
    }
    pub fn allocated_index_bytes(&self) -> usize {
        match &self.0 {
            Backend::Native(s) => s.index_capacity() * 16,
            Backend::Disk(s) => s.index_bytes(),
            Backend::Packed(s) => s.index.allocated_bytes(),
        }
    }
    pub fn allocated_arena_bytes(&self) -> usize {
        match &self.0 {
            Backend::Native(s) => s.capacity() * 4,
            Backend::Disk(s) => s.cells.allocated(),
            Backend::Packed(s) => s.cells.allocated_bytes(),
        }
    }
    pub fn logical_storage_bytes(&self) -> usize {
        self.allocated_index_bytes() + self.allocated_arena_bytes()
    }
    pub fn bytes_used(&self) -> u64 {
        match &self.0 {
            Backend::Native(s) => s.bytes_used(),
            Backend::Packed(_) | Backend::Disk(_) => self.logical_storage_bytes() as u64,
        }
    }
    pub fn entry_at(&self, i: usize) -> Option<(u64, Slot)> {
        self.checkpoint_entry(i).map(|(k, s)| (k, address(s)))
    }
    pub(crate) fn checkpoint_entry(&self, i: usize) -> Option<(u64, Slot)> {
        match &self.0 {
            Backend::Native(s) => s.entry_at(i),
            Backend::Disk(s) => s.at(i),
            Backend::Packed(s) => s.index.entry_at(i),
        }
    }
    pub fn par_scan(&self, a: usize, b: usize, f: impl Fn(u64, Slot) + Sync + Send) {
        if let Backend::Disk(s) = &self.0 {
            (a..b.min(self.table_len()))
                .into_par_iter()
                .step_by(1 << 14)
                .for_each(|i| s.scan(i, (i + (1 << 14)).min(b), &|k, s| f(k, address(s))));
            return;
        }
        if let Backend::Native(s) = &self.0 {
            return s.par_scan(a, b, f);
        }
        (a..b.min(self.table_len()))
            .into_par_iter()
            .with_min_len(1 << 14)
            .for_each(|i| {
                if let Some((k, s)) = self.entry_at(i) {
                    f(k, s)
                }
            });
    }
    pub fn entries(&self) -> Vec<(u64, Slot)> {
        if let Backend::Native(s) = &self.0 {
            return s.entries();
        }
        let mut rows: Vec<_> = (0..self.table_len())
            .into_par_iter()
            .filter_map(|i| self.entry_at(i))
            .collect();
        rows.par_sort_unstable_by_key(|r| r.1.offset);
        rows
    }
    /// Restore one index block into a private checkpoint destination. A failed
    /// restore discards the store, including any unpublished entries.
    pub(crate) fn restore_checkpoint_rows(
        &mut self,
        rows: impl IndexedParallelIterator<Item = std::io::Result<(u64, Slot)>>,
    ) -> std::io::Result<()> {
        assert!(!matches!(&self.0, Backend::Packed(s) if s.tickets.is_some()));
        let count = rows.len();
        // Do not race to place the handful of rows in a small restore block.
        // This also preserves their source order when two different hashes
        // compete for the same home slot after the table is resized.
        rows.with_min_len(if count <= 4096 { count.max(1) } else { 1 }).try_for_each(|row| {
            let (key, slot) = row?;
            if !self.restore_row(key, slot) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "duplicate V7 checkpoint key",
                ));
            }
            Ok(())
        })?;
        if let Backend::Packed(s) = &mut self.0 {
            *s.alloc.rows.get_mut() += count as u64;
            s.note_usage(s.alloc.rows.load(Relaxed), 0);
        }
        Ok(())
    }

    fn restore_row(&self, key: u64, slot: Slot) -> bool {
        let same = |s: Slot| s.offset >> 46 == slot.offset >> 46;
        match &self.0 {
            Backend::Disk(s) => s.get_or_insert_matching(key, same, || slot).1,
            Backend::Native(s) => {
                s.insert_raw(key, slot);
                true
            }
            Backend::Packed(s) => {
                let mut inserted = false;
                s.index.get_or_insert_matching(key, same, || {
                    inserted = true;
                    Some(slot)
                });
                inserted
            }
        }
    }

    /// PLBP4 blocks start at page boundaries. Decode each page locally so the
    /// private packed loader needs no second block-sized value buffer.
    pub(crate) fn restore_packed_bytes(&mut self, start: usize, bytes: &[u8]) {
        let Backend::Packed(s) = &mut self.0 else { unreachable!() };
        assert!(s.tickets.is_none());
        assert_eq!(start % PAGE_CELLS, 0);
        assert_eq!(bytes.len() % 4, 0);
        let len = bytes.len() / 4;
        assert!(start <= s.capacity && len <= s.capacity - start);
        bytes.par_chunks(PAGE_CELLS * 4).enumerate().for_each(|(i, page)| {
            let mut cells = [0; PAGE_CELLS];
            for (value, bytes) in cells.iter_mut().zip(page.chunks_exact(4)) {
                *value = i32::from_le_bytes(bytes.try_into().unwrap());
            }
            s.cells.restore_page(start + i * PAGE_CELLS, &cells[..page.len() / 4]);
        });
        let used = s.alloc.used.get_mut();
        *used = (*used).max((start + len) as u64);
        s.note_usage(0, (start + len) as u64);
    }

    pub fn set_arena_prefix(&self, start: usize, values: &[i32]) {
        match &self.0 {
            Backend::Native(s) => s.set_arena_prefix(start, values),
            Backend::Disk(s) => {
                for (i, &v) in values.iter().enumerate() {
                    s.cells.at(start + i).store(v, Relaxed);
                }
                s.used.fetch_max((start + values.len()) as u64, Relaxed);
            }
            Backend::Packed(s) => {
                assert!(start <= s.capacity && values.len() <= s.capacity - start);
                assert!(s.tickets.is_none());
                let head = (start.next_multiple_of(PAGE_CELLS) - start).min(values.len());
                if head != 0 {
                    s.cells.restore_page(start, &values[..head]);
                }
                values[head..].par_chunks(PAGE_CELLS).enumerate().for_each(|(i, page)| {
                    s.cells.restore_page(start + head + i * PAGE_CELLS, page);
                });
                s.alloc.used.fetch_max((start + values.len()) as u64, Relaxed);
                s.note_usage(0, (start + values.len()) as u64);
            }
        }
    }
}

#[cfg(test)]
mod restore_tests {
    use super::*;

    #[test]
    fn packed_byte_blocks_keep_offsets_and_remain_writable_after_restore() {
        let mut store = Store::with_packed_index(2 * PAGE_CELLS + 3, 16);
        let mut block = vec![0; 4 * PAGE_CELLS];
        let empty = store.allocated_arena_bytes();
        store.restore_packed_bytes(0, &block);
        assert_eq!(store.allocated_arena_bytes(), empty);
        block[..4].copy_from_slice(&i32::MIN.to_le_bytes());
        block[4 * (PAGE_CELLS - 1)..].copy_from_slice(&127i32.to_le_bytes());
        store.restore_packed_bytes(PAGE_CELLS, &block);
        store.restore_packed_bytes(2 * PAGE_CELLS, &block[..12]);
        assert_eq!(store.used_slots(), (2 * PAGE_CELLS + 3) as u64);
        let cells = store.raw(PAGE_CELLS as u64, PAGE_CELLS + 3);
        assert_eq!(cells.at(0).fetch_add(-1, Relaxed), i32::MIN);
        assert_eq!(cells.at(0).load(Relaxed), i32::MAX);
        assert_eq!(cells.at(PAGE_CELLS - 1).fetch_add(1, Relaxed), 127);
        assert_eq!(cells.at(PAGE_CELLS - 1).load(Relaxed), 128);
        assert_eq!(cells.at(PAGE_CELLS).load(Relaxed), i32::MIN);
        block.fill(0);
        store.restore_packed_bytes(PAGE_CELLS, &block);
        assert!(store.raw(0, 2 * PAGE_CELLS).iter().all(|c| c.load(Relaxed) == 0));
        assert_eq!(store.raw((2 * PAGE_CELLS) as u64, 1).at(0).load(Relaxed), i32::MIN);
        assert_eq!(store.used_slots(), (2 * PAGE_CELLS + 3) as u64);
    }

    #[test]
    fn incomplete_packed_checkpoint_block_never_updates_the_row_count() {
        let mut store = Store::with_packed_index(32, 16);
        let slot = Slot { offset: 0, n_actions: 1, with_avg: false };
        store.restore_checkpoint_rows([Ok((7, slot)), Ok((11, slot))].into_par_iter()).unwrap();
        assert_eq!(store.infosets(), 2);
        let duplicate = [Ok((13, slot)), Ok((11, slot))].into_par_iter();
        assert!(store.restore_checkpoint_rows(duplicate).is_err());
        assert_eq!(store.infosets(), 2);
    }
}

/// A short-lived cell handle; a width change never invalidates the logical address.
#[derive(Clone, Copy)]
pub enum Cell<'a> {
    Native(&'a AtomicI32),
    Packed(&'a PackedArena, usize),
}
impl Cell<'_> {
    pub fn load(self, order: Ordering) -> i32 {
        match self {
            Self::Native(c) => c.load(order),
            Self::Packed(a, i) => a.load(i),
        }
    }
    pub fn store(self, v: i32, order: Ordering) {
        match self {
            Self::Native(c) => c.store(v, order),
            Self::Packed(a, i) => a.store(i, v),
        }
    }
    pub fn fetch_add(self, v: i32, order: Ordering) -> i32 {
        match self {
            Self::Native(c) => c.fetch_add(v, order),
            Self::Packed(a, i) => a.fetch_add(i, v),
        }
    }
    pub fn compare_exchange_weak(
        self,
        expected: i32,
        v: i32,
        ok: Ordering,
        fail: Ordering,
    ) -> Result<i32, i32> {
        match self {
            Self::Native(c) => c.compare_exchange_weak(expected, v, ok, fail),
            Self::Packed(a, i) => a.compare_exchange_weak(i, expected, v),
        }
    }
    pub fn try_update(
        self,
        ok: Ordering,
        fail: Ordering,
        f: impl FnMut(i32) -> Option<i32>,
    ) -> Result<i32, i32> {
        match self {
            Self::Native(cell) => cell.try_update(ok, fail, f),
            Self::Packed(arena, i) => arena.try_update(i, f),
        }
    }
    pub fn swap(self, v: i32, order: Ordering) -> i32 {
        self.try_update(order, Relaxed, |_| Some(v)).unwrap()
    }
}
#[derive(Clone, Copy)]
pub enum Cells<'a> {
    Native(&'a [AtomicI32]),
    Disk(&'a disk::DiskCells, usize, usize),
    Packed(&'a PackedArena, usize, usize),
}
impl<'a> Cells<'a> {
    pub fn len(self) -> usize {
        match self {
            Self::Native(s) => s.len(),
            Self::Disk(_, _, len) => len,
            Self::Packed(_, _, len) => len,
        }
    }
    pub fn at(self, i: usize) -> Cell<'a> {
        match self {
            Self::Native(s) => Cell::Native(&s[i]),
            Self::Disk(d, start, len) => {
                assert!(i < len);
                Cell::Native(d.at(start + i))
            }
            Self::Packed(a, start, len) => {
                assert!(i < len);
                Cell::Packed(a, start + i)
            }
        }
    }
    pub fn iter(self) -> impl ExactSizeIterator<Item = Cell<'a>> {
        (0..self.len()).map(move |i| self.at(i))
    }
    pub fn par_iter(self) -> impl IndexedParallelIterator<Item = Cell<'a>> {
        (0..self.len()).into_par_iter().map(move |i| self.at(i))
    }
}
impl<'a> IntoIterator for Cells<'a> {
    type Item = Cell<'a>;
    type IntoIter = CellsIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        CellsIter {
            cells: self,
            position: 0,
        }
    }
}
pub struct CellsIter<'a> {
    cells: Cells<'a>,
    position: usize,
}
impl<'a> Iterator for CellsIter<'a> {
    type Item = Cell<'a>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.position == self.cells.len() {
            return None;
        }
        let i = self.position;
        self.position += 1;
        Some(self.cells.at(i))
    }
}

#[cfg(test)]
mod capacity_monitor_tests {
    use super::*;

    fn check(store: &Store) {
        for pct in [1, 45, 60, 64, 65, 80] {
            assert_eq!(
                store.past_training_limit(pct),
                store.used_slots() > store.capacity() as u64 * 4 / 5
                    || store.infosets() > store.index_capacity() * pct / 100
            );
        }
    }

    #[test]
    fn capacity_monitor_matches_exact_limits_and_restores() {
        let source = Store::with_packed_index(20000, 350);
        for k in 0..370 {
            check(&source);
            source.infoset(k, 3, 2, 169, false);
        }
        let mut copy = Store::with_packed_index(20000, 350);
        copy.restore_checkpoint_rows(source.entries().into_par_iter().map(Ok)).unwrap();
        check(&copy);
        let mut arena = Store::with_packed_index(1000, 2000);
        arena.restore_packed_bytes(0, &[0; 800 * 4]);
        check(&arena);
        assert!(!arena.past_training_limit(65));
        arena.infoset(1, 4, 3, 169, false);
        check(&arena);
        assert!(arena.past_training_limit(65));
        let other = Store::with_packed_index(1000, 2000);
        other.set_arena_prefix(801, &[1]);
        check(&other);
    }

    #[test]
    fn concurrent_claims_leave_no_gaps_or_overflow() {
        let store = Store::with_packed_index(240017, 80000);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(32).build().unwrap();
        pool.install(|| (0..70000u64).into_par_iter().for_each(|k| {
            let _ = store.try_infoset(k, 5, (k % 8 + 1) as usize, 169, k % 2 == 0);
        }));
        let rows = store.entries();
        assert_eq!(rows.len(), store.infosets());
        let mut end = 0;
        for (_, row) in rows {
            assert_eq!(row.offset, end);
            end += u64::from(row.n_actions) * (1 + u64::from(row.with_avg));
        }
        assert_eq!(store.used_slots(), end);
        assert!(end <= store.capacity() as u64 && end + 2 > store.capacity() as u64);
        assert!(store.is_full());
        check(&store);
    }

    #[test]
    fn close_to_capacity_parallel_writers_cannot_reissue_an_offset() {
        let store = Store::with_packed_index(100, 300);
        let Backend::Packed(s) = &store.0 else { unreachable!() };
        // Force callers down the same path used before the first watermark.
        // Only operations that fit may advance the variable-length cursor.
        s.alloc.used.store(90, Relaxed);
        let gate = std::sync::Barrier::new(24);
        let mut ranges = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..24).map(|i| {
                let start = &gate;
                scope.spawn(move || {
                    start.wait();
                    let n = if i % 3 == 0 { 16 } else { 2 };
                    s.claim(n).map(|x| (x, n))
                })
            }).collect();
            handles.into_iter().filter_map(|h| h.join().unwrap()).collect::<Vec<_>>()
        });
        ranges.sort_unstable();
        assert_eq!(ranges, vec![(90,2), (92,2), (94,2), (96,2), (98,2)]);
        assert_eq!(store.used_slots(), 100);
        assert_eq!(store.infosets(), 5);
    }
}
