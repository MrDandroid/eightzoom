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
/// Private zero-backed storage for a future joined publication. No lookup can see
/// these pages, and this object never refers to the live index or action values.
pub struct PreparedStage(Stage);
impl PreparedStage {
    pub fn bytes(cap: usize) -> u64 {
        Capacity::word_bytes(cap)
    }
    pub fn capacity(&self) -> usize {
        self.0.index.capacity()
    }
    pub fn prepare(
        cap: usize,
        workers: usize,
        mut admit: impl FnMut(u64) -> io::Result<bool>,
    ) -> io::Result<Option<Self>> {
        if !matches!(workers, 1 | 4 | 8) {
            return Err(io::Error::other("unsupported preparation width"));
        }
        if !admit(Self::bytes(cap))? {
            return Ok(None);
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(io::Error::other)?;
        let mut result = Self(Stage::new(cap));
        if !result.0.index.prefault(&pool, (64 << 20) / 8, admit)? {
            return Ok(None);
        }
        Ok(Some(result))
    }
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
        Self(
            unsafe { Box::<[Line]>::new_zeroed_slice(n).assume_init() },
            u64::BITS - n.ilog2(),
        )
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
    batch_floor: usize,
    pub(super) pressure: bool,
    overhead: u64,
    filter_bytes: u64,
}
impl Capacity {
    pub(super) fn peak(&self) -> u64 {
        if self.pressure {
            Self::tail_peak(self.allocation).saturating_add(self.overhead)
        } else {
            Self::word_bytes(self.allocation)
                .saturating_add(self.overhead)
                .saturating_add(self.filter_bytes)
        }
    }
    fn word_bytes(cap: usize) -> u64 {
        cap.div_ceil(16) as u64 * 192 + 56
    }
    fn tail_parts(cap: usize) -> usize {
        cap.max(1)
            .div_ceil(super::MAX_LEAF_SLOTS)
            .next_power_of_two()
    }
    fn tail_peak(cap: usize) -> u64 {
        let shards = Self::tail_parts(cap);
        let per_leaf = Self::word_bytes(cap.div_ceil(shards))
            + size_of::<super::Shard>() as u64
            + size_of::<super::Route>() as u64
            + 256;
        (shards as u64) * per_leaf
            + (shards.div_ceil(super::COUNT_GROUP) as u64)
                * ((size_of::<super::CountPage>() + size_of::<Box<super::CountPage>>()) as u64)
    }
    pub(super) fn fit(&self, bytes: u64) -> Option<Self> {
        if self.allocation >= self.min_allocation && bytes >= self.peak() {
            return Some(self.clone());
        }
        let cap = (bytes
            .saturating_sub(self.overhead)
            .saturating_sub(self.filter_bytes)
            .saturating_sub(56)
            / 192
            * 16)
            .min(self.allocation as u64) as usize;
        if cap >= self.min_allocation {
            return Some(Self {
                allocation: cap,
                ..self.clone()
            });
        }
        // Do not require a geometric-sized wholesale allocation near the physical
        // floor. Future small increments use bounded leaves of one sharded tail
        // so this transition cannot accumulate arbitrarily many tiny generations.
        let spend = bytes.checked_sub(self.overhead)?;
        let (mut low, mut high) = (0usize, self.allocation);
        while low < high {
            let mid = low + (high - low).div_ceil(2);
            if Self::tail_peak(mid) <= spend {
                low = mid
            } else {
                high = mid - 1
            }
        }
        let shards = Self::tail_parts(low);
        let allocation = (low / shards) * shards;
        (allocation >= self.batch_floor).then(|| Self {
            allocation,
            pressure: true,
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
    tail: Option<Box<super::Online>>,
}
impl Generations {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            old: Vec::new(),
            filters: Vec::new(),
            work: Stage::new(cap),
            physical_capacity: cap,
            sealed_rows: 0,
            tail: None,
        }
    }
    pub(super) fn capacity(&self) -> usize {
        self.physical_capacity
    }
    pub(super) fn len(&self) -> usize {
        self.old.last().map_or(0, |x| x.0)
            + self.tail.as_ref().map_or_else(
                || self.work.len(),
                |t| t.capacity() + t.spill.count.load(Relaxed),
            )
    }
    pub(super) fn prepare_ahead(&self, rows: usize, next: usize) -> Option<usize> {
        if self.tail.is_some() || next == 0 {
            return None;
        }
        let active = rows.checked_sub(self.sealed_rows)?;
        let cap = self.work.index.capacity();
        // No work for a fresh or remote frontier. Allow up to eight real
        // observed batches of lead time and require at least 1/3 occupancy.
        if active < cap / 3 || active.saturating_add(next.saturating_mul(8)) < cap * 65 / 100 {
            return None;
        }
        self.plan(rows, next, 0, true)
            .filter(|p| p.allocation >= p.min_allocation)
            .map(|p| p.allocation)
    }
    pub(super) fn plan_or_tail(
        &self,
        rows: usize,
        next: usize,
        min: usize,
        key: Option<u64>,
    ) -> super::OnlineIndexPlan {
        if let Some(t) = &self.tail {
            let frozen = self.physical_capacity - t.capacity();
            return if let Some(k) = key {
                t.plan(std::iter::once(t.route(k)), false)
            } else {
                t.growth_plan(next, min.saturating_sub(frozen))
            };
        }
        super::OnlineIndexPlan::generation(self.plan(rows, next, min, key.is_some()))
    }
    pub(super) fn apply(
        &mut self,
        plan: &super::OnlineIndexPlan,
        prepared: Option<PreparedStage>,
    ) -> io::Result<()> {
        if let Some(p) = &plan.seal {
            return self.grow(p, prepared);
        }
        let t = self
            .tail
            .as_mut()
            .ok_or_else(|| io::Error::other("no admitted generation or tail split"))?;
        t.grow(plan)?;
        self.physical_capacity += plan.added_capacity;
        Ok(())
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
        let overhead = (size_of::<Stage>() as u64) * ((self.old.len() + 4) as u64) * 2 + 64 * 1024;
        let batch_floor = next
            .saturating_mul(100)
            .div_ceil(65)
            .max(min.saturating_sub(self.physical_capacity))
            .max(16);
        Some(Capacity {
            before: self.physical_capacity,
            joined_rows: rows,
            allocation: ideal.min(MAX_CAPACITY - self.physical_capacity),
            min_allocation: minimum,
            batch_floor,
            pressure: false,
            filter_bytes: filter,
            overhead,
        })
    }
    pub(super) fn grow(
        &mut self,
        plan: &Capacity,
        prepared: Option<PreparedStage>,
    ) -> io::Result<()> {
        if self.physical_capacity != plan.before
            || plan.joined_rows < self.sealed_rows
            || self.tail.is_some()
            || prepared
                .as_ref()
                .is_some_and(|s| s.capacity() != plan.allocation || plan.pressure)
            || plan.allocation
                < if plan.pressure {
                    plan.batch_floor
                } else {
                    plan.min_allocation
                }
        {
            return Err(io::Error::other("stale or unaddressable generation plan"));
        }
        if plan.pressure {
            // All previous groups remain valid. The last sealed table is checked
            // directly, so the transition never pays for a large filter allocation
            // or scan just as available RAM becomes scarce.
            let end = self.len();
            let old = std::mem::replace(&mut self.work, Stage::new(16));
            self.old.push((end, old));
            self.tail = Some(Box::new(super::Online::new(
                plan.allocation,
                super::MAX_LEAF_SLOTS,
            )));
            self.sealed_rows = plan.joined_rows;
            self.physical_capacity += plan.allocation;
            return Ok(());
        }
        let lane = self.old.len() % LANES;
        if lane == 0 {
            self.filters
                .push(GroupFilter::new(plan.joined_rows - self.sealed_rows))
        }
        self.filters.last().unwrap().bake(&self.work, lane);
        let end = self.len();
        let next = prepared.map_or_else(|| Stage::new(plan.allocation), |p| p.0);
        let stage = std::mem::replace(&mut self.work, next);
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
        let filtered = self.old.len() - usize::from(self.tail.is_some());
        if self.tail.is_some() {
            if let Some(v) = probe(&self.old[filtered].1) {
                return Some(v);
            }
        }
        let mask = marks(k);
        for (group, filter) in self.filters.iter().enumerate().rev() {
            let base = group * LANES;
            let words = &filter.0[filter.address(k)].0;
            let valid = (filtered - base).min(LANES);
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
        self.historical(k, |s| s.find(k, accept)).or_else(|| {
            if let Some(t) = &self.tail {
                t.find(k, accept)
            } else {
                self.work.find(k, accept)
            }
        })
    }
    #[inline]
    pub(super) fn insert(
        &self,
        k: u64,
        accept: &impl Fn(Slot) -> bool,
        alloc: impl FnOnce() -> Option<Slot>,
    ) -> Option<Slot> {
        self.historical(k, |s| s.find(k, accept)).or_else(|| {
            if let Some(t) = &self.tail {
                t.insert(k, accept, alloc)
            } else {
                self.work.insert(k, accept, alloc)
            }
        })
    }
    pub(super) fn bind(&self, k: u64, s: Slot, tag: u64) -> bool {
        self.historical(k, |t| t.bind(k, s, tag).then_some(()))
            .is_some()
            || if let Some(t) = &self.tail {
                t.bind(k, s, tag)
            } else {
                self.work.bind(k, s, tag)
            }
    }
    pub(super) fn entry(&self, i: usize) -> Option<(u64, Slot)> {
        let generation = self.old.partition_point(|(end, _)| *end <= i);
        let base = if generation == 0 {
            0
        } else {
            self.old[generation - 1].0
        };
        if let Some((_, stage)) = self.old.get(generation) {
            return stage.entry(i - base);
        }
        if let Some(t) = &self.tail {
            t.entry(i - base)
        } else {
            self.work.entry(i - base)
        }
    }
    pub(super) fn bytes(&self) -> usize {
        // work lives inside Self and previous stages are inline in the vector.
        size_of::<Self>() + self.work.bytes() - size_of::<Stage>()
            + self
                .old
                .iter()
                .map(|(_, s)| s.bytes() - size_of::<Stage>())
                .sum::<usize>()
            + self
                .filters
                .iter()
                .map(|f| size_of_val(&*f.0))
                .sum::<usize>()
            + self.old.capacity() * size_of::<(usize, Stage)>()
            + self.filters.capacity() * size_of::<GroupFilter>()
            + self.tail.as_ref().map_or(0, |t| t.bytes())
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
