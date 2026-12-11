//! Exact immutable index generations. Action cells remain writable at their original offsets.
//! A joined growth barrier seals the active index and builds a negative membership filter.
//! One small directory read filters up to four generations. Positive matches always use
//! the full key, tag and collision overflow. No record is evicted or migrated.
use super::{InsertResult, Leaf, Slot, Spill, MAX_PROBES};
use rayon::prelude::*;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const LANES: usize = 4;
const MAX_CAPACITY: usize = 1usize << 46;

struct Stage {
    index: Leaf,
    spill: Spill,
}
impl Stage {
    fn new(cap: usize) -> Self {
        Self {
            index: Leaf::new(cap),
            spill: Spill::default(),
        }
    }
    #[inline]
    fn find(&self, k: u64, accept: &impl Fn(Slot) -> bool) -> Option<Slot> {
        self.index
            .find_bounded(k, accept, self.index.capacity().min(MAX_PROBES))
            .or_else(|| self.spill.find(k, accept))
    }
    #[inline]
    fn insert(
        &self,
        k: u64,
        accept: &impl Fn(Slot) -> bool,
        alloc: impl FnOnce() -> Option<Slot>,
    ) -> Option<Slot> {
        match self
            .index
            .insert_bounded(k, accept, alloc, self.index.capacity().min(MAX_PROBES))
        {
            InsertResult::Done(s) => s,
            InsertResult::Exhausted(f) => self.spill.insert(k, accept, f),
        }
    }
    fn bind(&self, k: u64, s: Slot, tag: u64) -> bool {
        self.index
            .bind_bounded(k, s, tag, self.index.capacity().min(MAX_PROBES))
            || self.spill.bind_legacy(k, s, tag)
    }
    fn len(&self) -> usize {
        self.index.capacity() + self.spill.count.load(Relaxed)
    }
    fn entry(&self, i: usize) -> Option<(u64, Slot)> {
        if i < self.index.capacity() {
            return self.index.entry_at(i);
        }
        self.spill
            .inner
            .read()
            .unwrap()
            .rows
            .get(i - self.index.capacity())
            .map(|&(k, s, _)| (k, s))
    }
    fn bytes(&self) -> usize {
        self.index.allocated_bytes()
            + self.spill.inner.read().unwrap().allocated()
            + size_of::<Spill>()
    }
}

#[repr(align(32))]
#[derive(Default)]
struct Line([AtomicU64; LANES]);
struct GroupFilter(Box<[Line]>, u32);

#[inline]
fn marks(k: u64) -> u64 {
    (1u64 << ((k >> 1) & 63)) | (1u64 << ((k >> 8) & 63)) | (1u64 << ((k >> 14) & 63))
}
impl GroupFilter {
    #[inline]
    fn address(&self, key: u64) -> usize {
        // Leaf home positions primarily increase with the high key bits. Adjacent
        // workers thus build nearby filter pages with little remote sharing.
        key.checked_shr(self.1).unwrap_or(0) as usize
    }
    fn words(rows: usize) -> usize {
        rows.max(1)
            .saturating_mul(24)
            .div_ceil(64)
            .next_power_of_two()
    }
    fn new(rows: usize) -> Self {
        let n = Self::words(rows);
        // All-zero bit patterns are valid for these atomic integers.
        Self(unsafe { Box::<[Line]>::new_zeroed_slice(n).assume_init() }, u64::BITS - n.ilog2())
    }
    fn bake(&self, stage: &Stage, lane: usize) {
        (0..stage.len())
            .into_par_iter()
            .with_min_len(2048)
            .for_each(|i| {
                if let Some((k, _)) = stage.entry(i) {
                    self.0[self.address(k)].0[lane].fetch_or(marks(k), Relaxed);
                }
            })
    }
}

#[derive(Clone, Debug)]
pub(super) struct Capacity {
    pub(super) before: usize,
    pub(super) joined_rows: usize,
    pub(super) allocation: usize,
    min_allocation: usize,
    overhead: u64,
}
impl Capacity {
    pub(super) fn peak(&self) -> u64 {
        Self::word_bytes(self.allocation).saturating_add(self.overhead)
    }
    fn word_bytes(cap: usize) -> u64 {
        cap.div_ceil(16) as u64 * 192 + 56
    }
    pub(super) fn fit(&self, bytes: u64) -> Option<Self> {
        if self.allocation < self.min_allocation {
            return None;
        }
        if bytes >= self.peak() {
            return Some(self.clone());
        }
        let cap = usize::try_from(bytes.saturating_sub(self.overhead).saturating_sub(56) / 192)
            .unwrap_or(0)
            * 16;
        (cap >= self.min_allocation).then(|| Self {
            allocation: cap,
            ..self.clone()
        })
    }
}

pub(crate) struct Generations {
    // Each end is the cumulative physical enumeration length (including exact spills).
    old: Vec<(usize, Stage)>,
    filters: Vec<GroupFilter>,
    work: Stage,
    physical_capacity: usize,
    sealed_rows: usize,
}
impl Generations {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            old: Vec::new(),
            filters: Vec::new(),
            work: Stage::new(cap),
            physical_capacity: cap,
            sealed_rows: 0,
        }
    }
    pub(super) fn capacity(&self) -> usize {
        self.physical_capacity
    }
    pub(super) fn len(&self) -> usize {
        self.old.last().map_or(0, |x| x.0) + self.work.len()
    }
    pub(super) fn plan(
        &self,
        rows: usize,
        next: usize,
        min: usize,
        force: bool,
    ) -> Option<Capacity> {
        let active = rows
            .checked_sub(self.sealed_rows)
            .expect("joined row counter regressed");
        let width = self.work.index.capacity();
        if !force
            && min <= self.physical_capacity
            && active.saturating_add(next.saturating_mul(2)) < width * 65 / 100
        {
            return None;
        }
        // At least 25% geometric growth bounds historical lookups even when RAM is
        // tight. Given V7's 46-bit address limit, there can be at most 36 groups
        // from the smallest allowed table. Typical admitted growth doubles width.
        let minimum = (width + width.div_ceil(4))
            .max(next.saturating_mul(4))
            .max(min.saturating_sub(self.physical_capacity));
        let ideal = (2 * width).max(minimum);
        // Only a new leaf, its packed words, one filter and small descriptors coexist.
        // Existing payload and collision overflow remain at their original addresses.
        let filter = if self.old.len() % LANES == 0 {
            GroupFilter::words(active) as u64 * size_of::<Line>() as u64
        } else {
            0
        };
        let overhead = filter
            .saturating_add((size_of::<Stage>() as u64) * ((self.old.len() + 4) as u64) * 2)
            .saturating_add(64 * 1024);
        Some(Capacity {
            before: self.physical_capacity,
            joined_rows: rows,
            allocation: ideal.min(MAX_CAPACITY - self.physical_capacity),
            min_allocation: minimum,
            overhead,
        })
    }
    pub(super) fn grow(&mut self, plan: &Capacity) -> io::Result<()> {
        if self.physical_capacity != plan.before
            || plan.joined_rows < self.sealed_rows
            || plan.allocation < plan.min_allocation
        {
            return Err(io::Error::other("stale or unaddressable generation plan"));
        }
        let lane = self.old.len() % LANES;
        if lane == 0 {
            self.filters
                .push(GroupFilter::new(plan.joined_rows - self.sealed_rows))
        }
        self.filters.last().unwrap().bake(&self.work, lane);
        let end = self.len();
        let stage = std::mem::replace(&mut self.work, Stage::new(plan.allocation));
        self.old.push((end, stage));
        self.sealed_rows = plan.joined_rows;
        self.physical_capacity += plan.allocation;
        Ok(())
    }
    #[inline]
    fn historical<T>(&self, k: u64, mut probe: impl FnMut(&Stage) -> Option<T>) -> Option<T> {
        if self.old.is_empty() {
            return None;
        }
        let mask = marks(k);
        for (group, filter) in self.filters.iter().enumerate().rev() {
            let base = group * LANES;
            let words = &filter.0[filter.address(k)].0;
            let valid = (self.old.len() - base).min(LANES);
            for lane in (0..valid).rev() {
                if words[lane].load(Relaxed) & mask == mask {
                    if let Some(t) = probe(&self.old[base + lane].1) {
                        return Some(t);
                    }
                }
            }
        }
        None
    }
    #[inline]
    pub(super) fn find(&self, k: u64, accept: &impl Fn(Slot) -> bool) -> Option<Slot> {
        self.historical(k, |s| s.find(k, accept))
            .or_else(|| self.work.find(k, accept))
    }
    #[inline]
    pub(super) fn insert(
        &self,
        k: u64,
        accept: &impl Fn(Slot) -> bool,
        alloc: impl FnOnce() -> Option<Slot>,
    ) -> Option<Slot> {
        self.historical(k, |s| s.find(k, accept))
            .or_else(|| self.work.insert(k, accept, alloc))
    }
    pub(super) fn bind(&self, k: u64, s: Slot, tag: u64) -> bool {
        self.historical(k, |t| t.bind(k, s, tag).then_some(()))
            .is_some()
            || self.work.bind(k, s, tag)
    }
    pub(super) fn entry(&self, i: usize) -> Option<(u64, Slot)> {
        let generation = self.old.partition_point(|(end, _)| *end <= i);
        let base = if generation == 0 {
            0
        } else {
            self.old[generation - 1].0
        };
        self.old
            .get(generation)
            .map_or(&self.work, |x| &x.1)
            .entry(i - base)
    }
    pub(super) fn bytes(&self) -> usize {
        // work lives inside Self and previous stages are inline in the vector.
        size_of::<Self>() + self.work.bytes() - size_of::<Stage>()
            + self.old.iter().map(|(_, s)| s.bytes() - size_of::<Stage>()).sum::<usize>()
            + self
                .filters
                .iter()
                .map(|f| size_of_val(&*f.0))
                .sum::<usize>()
            + self.old.capacity() * size_of::<(usize, Stage)>()
            + self.filters.capacity() * size_of::<GroupFilter>()
    }
    #[cfg(any(target_os = "linux", test))]
    pub(super) fn prefault(
        &mut self,
        pool: &rayon::ThreadPool,
        stripe: usize,
        admit: impl FnMut(u64) -> io::Result<bool>,
    ) -> io::Result<bool> {
        assert!(self.old.is_empty(), "only fresh stores may be prefaulted");
        self.work.index.prefault(pool, stripe, admit)
    }
}
