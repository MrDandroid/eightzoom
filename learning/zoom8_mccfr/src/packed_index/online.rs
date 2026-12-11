use super::{InsertResult, Leaf, Slot};
use rayon::prelude::*;
use std::collections::HashMap;
use std::io;
use std::sync::{
    atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed},
    RwLock,
};
#[path = "sealed.rs"]
mod sealed;
pub use sealed::PreparedStage;

// Uniform-width leaves give O(1) physical addresses during a streaming
// checkpoint. Key lookup uses a high-bit directory, independent of scan order.
const MAX_LEAF_SLOTS: usize = 1 << 21;
const MAX_SPLITS_PER_PLAN: usize = 32;
// A pathological cluster can exceed a leaf's capacity inside a live batch.
// Preserve its exact keys and descriptors until the next exclusive split.
const MAX_PROBES: usize = 256;

pub(crate) enum PackedIndex {
    Fixed(Leaf),
    Online(Box<Online>),
    Sealed(Box<sealed::Generations>),
}

struct Shard {
    index: Leaf,
}

impl Shard {
    fn new(width: usize, bits: u32, prefix: u64) -> Self {
        Self {
            index: Leaf::routed(width, bits, prefix),
        }
    }

    #[inline]
    fn insert<F: FnOnce() -> Option<Slot>>(
        &self,
        spill: &Spill,
        key: u64,
        accept: &impl Fn(Slot) -> bool,
        allocate: F,
    ) -> Option<Slot> {
        match self.index.insert_bounded(
            key,
            accept,
            allocate,
            self.index.capacity().min(MAX_PROBES),
        ) {
            InsertResult::Done(slot) => slot,
            InsertResult::Exhausted(allocate) => spill.insert(key, accept, allocate),
        }
    }
}

// All readers of the growth counters run at a joined batch boundary. Separate
// writers by cache line, so both sockets don't continuously invalidate the
// same leaf counter. A page covers eight leaves; lane reuse remains atomic.
const COUNT_LANES: usize = 128;
const COUNT_GROUP: usize = 8;
#[repr(align(64))]
#[derive(Default)]
struct Lane([AtomicIsize; COUNT_GROUP]);
type CountPage = [Lane; COUNT_LANES];

thread_local! {
    static COUNT_LANE: usize = {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        NEXT.fetch_add(1, Relaxed) % COUNT_LANES
    };
}

struct Counts(Vec<Box<CountPage>>);

impl Counts {
    fn ensure(&mut self, shards: usize) {
        self.0.resize_with(shards.div_ceil(COUNT_GROUP), || {
            Box::new(std::array::from_fn(|_| Lane::default()))
        });
    }
    #[inline]
    fn inserted(&self, id: usize) {
        COUNT_LANE
            .with(|&lane| self.0[id / COUNT_GROUP][lane].0[id % COUNT_GROUP].fetch_add(1, Relaxed));
    }
    fn total(&self, id: usize) -> usize {
        let count: isize = self.0[id / COUNT_GROUP]
            .iter()
            .map(|lane| lane.0[id % COUNT_GROUP].load(Relaxed))
            .sum();
        usize::try_from(count).expect("negative joined leaf count")
    }
    fn reset(&mut self, id: usize, count: usize) {
        let lanes = &mut self.0[id / COUNT_GROUP];
        for lane in lanes.iter_mut() {
            *lane.0[id % COUNT_GROUP].get_mut() = 0;
        }
        *lanes[0].0[id % COUNT_GROUP].get_mut() = count as isize;
    }
    fn remove_spill(&mut self, id: usize) {
        // A restored spill need not belong to lane zero. Signed lane totals
        // permit exact subtraction without searching for its original writer.
        *self.0[id / COUNT_GROUP][0].0[id % COUNT_GROUP].get_mut() -= 1;
    }
}

#[derive(Default)]
struct Spilled {
    // A physical entry index is stable between exclusive splits, so all
    // exceptional entries remain enumerable by the checkpoint writer.
    rows: Vec<(u64, Slot, usize)>,
    head: HashMap<u64, usize>,
}

impl Spilled {
    fn matching(&self, key: u64, accept: &impl Fn(Slot) -> bool) -> Option<usize> {
        let mut i = *self.head.get(&key)?;
        while i != usize::MAX {
            let (_, value, prev) = self.rows[i];
            if accept(value) {
                return Some(i);
            }
            i = prev;
        }
        None
    }

    fn allocated(&self) -> usize {
        self.rows.capacity() * size_of::<(u64, Slot, usize)>()
            + self.head.capacity() * (2 * size_of::<(u64, usize)>() + 2)
    }
}

#[derive(Default)]
struct Spill {
    count: AtomicUsize,
    inner: RwLock<Spilled>,
}

impl Spill {
    fn find(&self, key: u64, accept: &impl Fn(Slot) -> bool) -> Option<Slot> {
        if self.count.load(Relaxed) == 0 {
            return None;
        }
        let map = self.inner.read().unwrap();
        map.matching(key, accept).map(|i| map.rows[i].1)
    }

    fn insert(
        &self,
        key: u64,
        accept: &impl Fn(Slot) -> bool,
        allocate: impl FnOnce() -> Option<Slot>,
    ) -> Option<Slot> {
        let mut map = self.inner.write().unwrap();
        if let Some(i) = map.matching(key, accept) {
            return Some(map.rows[i].1);
        }
        let slot = allocate()?;
        let i = map.rows.len();
        let prev = map.head.insert(key, i).unwrap_or(usize::MAX);
        map.rows.push((key, slot, prev));
        self.count.store(i + 1, Relaxed);
        Some(slot)
    }

    fn bind_legacy(&self, key: u64, old: Slot, tag: u64) -> bool {
        if self.count.load(Relaxed) == 0 {
            return false;
        }
        let mut map = self.inner.write().unwrap();
        if let Some(i) = map.matching(key, &|slot| slot == old) {
            map.rows[i].1.offset |= tag << 46;
            return true;
        }
        false
    }
}

enum Route {
    Leaf(usize),
    Branch(Box<[Route; 2]>),
}

pub(crate) struct Online {
    width: usize,
    root_bits: u32,
    roots: Vec<Route>,
    direct: Vec<usize>,
    direct_bits: u32,
    shards: Vec<Shard>,
    counts: Counts,
    spill: Spill,
    epoch: u64,
}

#[cfg(test)]
mod direct_route_tests {
    use super::*;
    #[test]
    fn direct_prefixes_agree_with_the_tree_after_deep_skew_and_repeated_splits() {
        let mut t = Online::new(256, 32);
        assert!(t.direct.is_empty());
        for i in 0..12 {
            let key = 5;
            let id = t.route(key);
            t.split(id);
            for j in 0..1000u64 {
                let k = j.wrapping_mul(0x9e3779b97f4a7c15);
                assert_eq!(t.route(k), t.tree_route(k));
            }
            assert_eq!(t.route(key), t.tree_route(key));
            assert!(
                t.direct.len() <= 16 * t.roots.len(),
                "skew must not grow the directory"
            );
            if i > 5 {
                assert!(t.direct.contains(&usize::MAX));
            }
        }
    }
}

#[derive(Clone, Debug)]
struct ScheduledSplit {
    leaf: usize,
    rows: usize,
    peak_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct OnlineIndexPlan {
    epoch: u64,
    leaves: Vec<ScheduledSplit>,
    width: usize,
    common_peak: u64,
    spill_rows: usize,
    pub splits: usize,
    pub added_capacity: usize,
    pub peak_bytes: u64,
    pub generations: usize,
    seal: Option<sealed::Capacity>,
}

impl OnlineIndexPlan {
    fn new(
        epoch: u64,
        width: usize,
        leaves: Vec<ScheduledSplit>,
        common_peak: u64,
        spill_rows: usize,
    ) -> Self {
        let splits = leaves.len();
        let peak_bytes = if splits == 0 {
            0
        } else {
            leaves
                .iter()
                .fold(common_peak, |sum, x| sum.saturating_add(x.peak_bytes))
        };
        Self {
            epoch,
            leaves,
            width,
            common_peak,
            spill_rows,
            splits,
            added_capacity: width * splits,
            peak_bytes,
            generations: 0,
            seal: None,
        }
    }

    /// Prefer the busiest affordable leaves. An unusually expensive migration
    /// must not prevent growth of a smaller leaf that also needs space.
    pub fn within_peak(&self, bytes: u64) -> Self {
        if let Some(request) = &self.seal {
            return Self::generation(request.fit(bytes));
        }
        let mut used = self.common_peak;
        let can = self
            .leaves
            .iter()
            .filter(|split| {
                if split.peak_bytes > bytes.saturating_sub(used) {
                    return false;
                }
                used += split.peak_bytes;
                true
            })
            .cloned()
            .collect();
        Self::new(
            self.epoch,
            self.width,
            can,
            self.common_peak,
            self.spill_rows,
        )
    }

    pub fn stage_capacity(&self)->Option<usize>{
        self.seal.as_ref().filter(|s|!s.pressure).map(|s|s.allocation)
    }
    pub(crate) fn joined_rows_match(&self, rows: usize) -> bool {
        self.seal.as_ref().is_none_or(|plan| plan.joined_rows == rows)
    }

    fn generation(seal: Option<sealed::Capacity>) -> Self {
        let mut plan = Self::new(0,0,Vec::new(),0,0);
        if let Some(s) = &seal {
            plan.generations=1;
            plan.added_capacity=s.allocation;
            plan.peak_bytes=s.peak();
        }
        plan.seal=seal;
        plan
    }
}

impl Online {
    fn new(capacity: usize, max_width: usize) -> Self {
        assert!(capacity > 0);
        let roots = capacity.div_ceil(max_width).next_power_of_two();
        let root_bits = roots.ilog2();
        let width = capacity.div_ceil(roots);
        let shards = (0..roots)
            .map(|i| {
                let prefix = ((i as u128) << (64 - root_bits)) as u64;
                Shard::new(width, root_bits, prefix)
            })
            .collect();
        let mut counts = Counts(Vec::new());
        counts.ensure(roots);
        Self {
            width,
            root_bits,
            roots: (0..roots).map(Route::Leaf).collect(),
            direct: Vec::new(),
            direct_bits: (root_bits + 4).min(20),
            counts,
            shards,
            spill: Spill::default(),
            epoch: 0,
        }
    }

    #[inline]
    fn root(&self, key: u64) -> usize {
        ((u128::from(key)) >> (64 - self.root_bits)) as usize
    }

    #[inline]
    fn route(&self, key: u64) -> usize {
        if self.shards.len() == self.roots.len() {
            return self.root(key);
        }
        if !self.direct.is_empty() {
            let id = self.direct[(key >> (64 - self.direct_bits)) as usize];
            if id != usize::MAX {
                return id;
            }
        }
        self.tree_route(key)
    }

    fn tree_route(&self, key: u64) -> usize {
        let mut node = &self.roots[self.root(key)];
        let mut bits = self.root_bits;
        while let Route::Branch(children) = node {
            bits += 1;
            node = &children[((key >> (64 - bits)) & 1) as usize];
        }
        let Route::Leaf(i) = *node else {
            unreachable!()
        };
        i
    }

    fn publish_split(&mut self, prefix: u64, old: usize, new: usize) {
        let root = self.root(prefix);
        let mut node = &mut self.roots[root];
        let mut bits = self.root_bits;
        while let Route::Branch(children) = node {
            bits += 1;
            node = &mut children[((prefix >> (64 - bits)) & 1) as usize];
        }
        assert!(matches!(*node, Route::Leaf(id) if id == old));
        *node = Route::Branch(Box::new([Route::Leaf(old), Route::Leaf(new)]));
        // At most 16 entries per initial root and at most 8 MiB in all.
        // Highly skewed deeper prefixes always retain their exact tree route.
        if self.direct_bits <= self.root_bits {
            return;
        }
        if self.direct.is_empty() {
            self.direct = (0..1usize << self.direct_bits)
                .map(|i| i >> (self.direct_bits - self.root_bits))
                .collect();
        }
        let first = (prefix >> (64 - self.direct_bits)) as usize;
        if bits >= self.direct_bits {
            self.direct[first] = usize::MAX;
        } else {
            let half = 1usize << (self.direct_bits - bits - 1);
            self.direct[first..first + half].fill(old);
            self.direct[first + half..first + 2 * half].fill(new);
        }
    }

    #[inline]
    fn find(&self, key:u64, accept:&impl Fn(Slot)->bool) -> Option<Slot> {
        self.shards[self.route(key)].index.find_bounded(key,accept,self.width.min(MAX_PROBES))
            .or_else(||self.spill.find(key,accept))
    }
    #[inline]
    fn insert(&self,key:u64,accept:&impl Fn(Slot)->bool,allocate:impl FnOnce()->Option<Slot>)->Option<Slot>{
        let id=self.route(key);
        self.shards[id].insert(&self.spill,key,accept,||{
            let row=allocate()?; self.counts.inserted(id); Some(row)
        })
    }
    fn entry(&self,i:usize)->Option<(u64,Slot)> {
        if i<self.capacity(){return self.shards[i/self.width].index.entry_at(i%self.width)}
        self.spill.inner.read().unwrap().rows.get(i-self.capacity()).map(|&(k,s,_)|(k,s))
    }
    fn bind(&self,key:u64,old:Slot,tag:u64)->bool {
        self.shards[self.route(key)].index.bind_bounded(key,old,tag,self.width.min(MAX_PROBES))
            || self.spill.bind_legacy(key,old,tag)
    }
    fn bytes(&self)->usize {
        self.shards.iter().map(|s|s.index.allocated_bytes()).sum::<usize>() + size_of::<Self>()
            + self.spill.inner.read().unwrap().allocated()
            + (self.shards.capacity()-self.shards.len())*size_of::<Shard>()
            + self.direct.capacity()*size_of::<usize>() + self.counts.0.capacity()*size_of::<Box<CountPage>>()
            + self.counts.0.len()*size_of::<CountPage>() + self.roots.capacity()*size_of::<Route>()
            + (self.shards.len()-self.roots.len())*2*size_of::<Route>()
    }
    fn capacity(&self) -> usize {
        self.shards.len() * self.width
    }

    fn plan(&self, leaves: impl Iterator<Item = usize>, allow_empty: bool) -> OnlineIndexPlan {
        let directory_peak = if self.direct.is_empty() && self.direct_bits > self.root_bits {
            (1u64 << self.direct_bits) * size_of::<usize>() as u64
        } else {
            0
        };
        let splits: Vec<_> = leaves
            .filter_map(|id| {
                let leaf = &self.shards[id];
                if leaf.index.route_bits >= 63 {
                    return None;
                }
                let rows = self.counts.total(id) as u64;
                if rows == 0 && !allow_empty {
                    return None;
                }
                // Both child arrays must fit before the parent is released. In
                // addition charge conservative room for a pathological overflow
                // vector + hash directory relocation and exception list growth.
                let children =
                    2 * ((self.width.div_ceil(16) * 192 + 56 + size_of::<Shard>()) as u64);
                Some(ScheduledSplit {
                    leaf: id,
                    rows: rows as usize,
                    peak_bytes: children.saturating_add(rows.saturating_mul(192)),
                })
            })
            .collect();
        let new_len = self.shards.len() + splits.len();
        let shard_peak = if new_len > self.shards.capacity() {
            self.shards.capacity().saturating_mul(2).max(new_len) * size_of::<Shard>()
        } else {
            0
        };
        let pages = new_len.div_ceil(COUNT_GROUP);
        let extra_pages = pages.saturating_sub(self.counts.0.len());
        let count_peak = extra_pages * size_of::<CountPage>()
            + if pages > self.counts.0.capacity() {
                pages.max(self.counts.0.capacity() * 2) * size_of::<Box<CountPage>>()
            } else {
                0
            };
        let common = self.spill.inner.read().unwrap().allocated() as u64 * 3
            + directory_peak
            + (shard_peak + count_peak) as u64;
        OnlineIndexPlan::new(
            self.epoch,
            self.width,
            splits,
            common,
            self.spill.count.load(Relaxed),
        )
    }

    fn growth_plan(&self, next_rows: usize, min_capacity: usize) -> OnlineIndexPlan {
        // In a mature table this caps permanent growth per boundary to
        // approximately twice a batch of rows, with one leaf granularity.
        // Starting near 55--62% leaves space for uneven arrivals; the largest
        // occupancies are always serviced first. No giant synchronized resize.
        let projected = min_capacity
            .saturating_sub(self.capacity())
            .div_ceil(self.width);
        let max = next_rows
            .saturating_mul(2)
            .div_ceil(self.width)
            .max(projected)
            .clamp(1, MAX_SPLITS_PER_PLAN);
        let mut candidates = Vec::new();
        let mut hot = 0;
        for (i, shard) in self.shards.iter().enumerate() {
            let rows = self.counts.total(i);
            if shard.index.route_bits >= 63 {
                continue;
            }
            let stagger = ((i as u64).wrapping_mul(0x9e3779b97f4a7c15) >> 61) as usize;
            let threshold = self.width.saturating_mul(55 + stagger) / 100;
            let busy = rows > 0 && rows >= threshold;
            if busy || projected > 0 {
                hot += usize::from(busy);
                candidates.push((busy, if busy { rows - threshold } else { rows }, i));
            }
        }
        let wanted = hot.max(projected).min(max);
        let key = |a: &(bool, usize, usize), b: &(bool, usize, usize)| {
            b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2))
        };
        if candidates.len() > wanted {
            candidates.select_nth_unstable_by(wanted, key);
            candidates.truncate(wanted);
        }
        candidates.sort_unstable_by(key);
        self.plan(candidates.into_iter().map(|(_, _, i)| i), projected > 0)
    }

    fn split(&mut self, id: usize) {
        let parent = &self.shards[id];
        let bits = parent.index.route_bits + 1;
        let prefix = parent.index.route_prefix;
        let split_bit = 1u64 << (64 - bits);
        let zero = Shard::new(self.width, bits, prefix);
        let one = Shard::new(self.width, bits, prefix | split_bit);
        // Count each worker's moved rows locally. A shared fetch_add on the two
        // destination counters would serialize a million-row migration.
        let totals = (0..self.width)
            .into_par_iter()
            .with_min_len(8192)
            .fold(
                || [0usize; 2],
                |mut counts, i| {
                    if let Some((key, row)) = parent.index.entry_at(i) {
                        let right = usize::from(key & split_bit != 0);
                        let destination = if right == 0 { &zero } else { &one };
                        // These are packed descriptors, including the 9-bit identity.
                        // No arena address is allocated or moved by a split.
                        let accept = |s: Slot| s.offset >> 46 == row.offset >> 46;
                        let mut fresh = false;
                        let alloc = || {
                            fresh = true;
                            Some(row)
                        };
                        let result = destination.index.insert_bounded(
                            key,
                            &accept,
                            alloc,
                            self.width.min(MAX_PROBES),
                        );
                        let moved = match result {
                            InsertResult::Done(value) => value,
                            InsertResult::Exhausted(alloc) => {
                                self.spill.insert(key, &accept, alloc)
                            }
                        };
                        assert!(
                            fresh && moved == Some(row),
                            "duplicate or invalid tagged row during split"
                        );
                        counts[right] += 1;
                    }
                    counts
                },
            )
            .reduce(|| [0, 0], |a, b| [a[0] + b[0], a[1] + b[1]]);
        let new = self.shards.len();
        self.counts.ensure(new + 1);
        self.counts.reset(id, totals[0]);
        self.counts.reset(new, totals[1]);
        self.shards[id] = zero;
        self.shards.push(one);
        self.publish_split(prefix, id, new);
    }

    fn grow(&mut self, plan: &OnlineIndexPlan) -> io::Result<()> {
        if plan.epoch != self.epoch
            || plan.width != self.width
            || plan.spill_rows != self.spill.count.load(Relaxed)
            || plan.leaves.iter().any(|split| {
                self.shards.get(split.leaf).is_none_or(|shard| {
                    shard.index.route_bits >= 63 || self.counts.total(split.leaf) != split.rows
                })
            })
        {
            return Err(io::Error::other("stale index growth plan"));
        }
        if plan.leaves.is_empty() {
            return Ok(());
        }
        self.shards
            .try_reserve(plan.leaves.len())
            .map_err(io::Error::other)?;
        // Empty old spill metadata before publishing children. Replaying its
        // rows below also preserves full-table collisions on unmodified leaves.
        let previous = std::mem::take(self.spill.inner.get_mut().unwrap());
        self.spill.count.store(0, Relaxed);
        for &(key, _, _) in &previous.rows {
            let id = self.route(key);
            self.counts.remove_spill(id);
        }
        for split in &plan.leaves {
            self.split(split.leaf);
        }
        for (key, row, _) in previous.rows {
            let id = self.route(key);
            let destination = &self.shards[id];
            let value = destination.insert(
                &self.spill,
                key,
                &|s| s.offset >> 46 == row.offset >> 46,
                || {
                    self.counts.inserted(id);
                    Some(row)
                },
            );
            assert_eq!(
                value,
                Some(row),
                "inconsistent tagged spill row during index split"
            );
        }
        self.epoch += 1;
        Ok(())
    }
}

impl PackedIndex {
    pub(crate) fn new(capacity: usize) -> Self {
        Self::Fixed(Leaf::new(capacity))
    }
    pub(crate) fn new_online(capacity: usize) -> Self {
        Self::Online(Box::new(Online::new(capacity, MAX_LEAF_SLOTS)))
    }

    pub(crate) fn new_sealed(capacity: usize) -> Self {
        Self::Sealed(Box::new(sealed::Generations::new(capacity)))
    }
    #[cfg(test)]
    pub(super) fn with_leaf_limit(capacity: usize, leaf_slots: usize) -> Self {
        Self::Online(Box::new(Online::new(capacity, leaf_slots)))
    }
    pub(crate) fn is_online(&self) -> bool {
        matches!(self, Self::Online(_) | Self::Sealed(_))
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        match self {
            Self::Fixed(t) => t.capacity(),
            Self::Online(t) => t.capacity(),
            Self::Sealed(t) => t.capacity(),
        }
    }
    pub(crate) fn table_len(&self) -> usize {
        match self {
            Self::Fixed(t) => t.capacity(),
            Self::Online(t) => t.capacity() + t.spill.count.load(Relaxed),
            Self::Sealed(t) => t.len(),
        }
    }
    pub(crate) fn growth_plan(&self, next_rows: usize) -> OnlineIndexPlan {
        self.growth_plan_covering(next_rows, 0)
    }

    pub(crate) fn full_growth_plan(&self, next: usize, min: usize, rows: impl FnOnce() -> usize) -> OnlineIndexPlan {
        match self {
            Self::Sealed(t) => t.plan_or_tail(rows(),next,min,None),
            _ => self.growth_plan_covering(next,min),
        }
    }
    pub(crate) fn full_plan_for_key(&self, key: u64, rows: impl FnOnce() -> usize) -> OnlineIndexPlan {
        match self {
            Self::Sealed(t) => t.plan_or_tail(rows(),0,0,Some(key)),
            _ => self.growth_plan_for_key(key),
        }
    }
    pub(crate) fn growth_plan_covering(
        &self,
        next_rows: usize,
        min_capacity: usize,
    ) -> OnlineIndexPlan {
        let Self::Online(t) = self else {
            panic!("online index required")
        };
        t.growth_plan(next_rows, min_capacity)
    }
    pub(crate) fn growth_plan_for_key(&self, key: u64) -> OnlineIndexPlan {
        let Self::Online(t) = self else {
            panic!("online index required")
        };
        t.plan(std::iter::once(t.route(key)), false)
    }
    pub(crate) fn grow_online(&mut self, plan: &OnlineIndexPlan) -> io::Result<()> {
        self.grow_with_stage(plan,None)
    }
    pub(crate) fn drop_capture(&mut self)->bool{
        match self{Self::Sealed(t)=>t.drop_capture(),_=>false}
    }
    pub(crate) fn capture_info(&self)->(usize,usize,u64){
        match self{Self::Sealed(t)=>t.capture_info(),_ => (0,0,0)}
    }
    pub(crate) fn scan_ahead(&mut self,rows:usize,next:usize,admit:impl FnMut(u64)->io::Result<bool>)->io::Result<bool>{
        match self{Self::Sealed(t)=>t.scan_ahead(rows,next,admit),_=>Ok(false)}
    }
    pub(crate) fn prepare_ahead(&self,rows:usize,next:usize)->Option<usize>{
        match self {Self::Sealed(t)=>t.prepare_ahead(rows,next),_=>None}
    }
    pub(crate) fn grow_with_stage(&mut self,plan:&OnlineIndexPlan,stage:Option<PreparedStage>)->io::Result<()>{
        if stage.is_some() && plan.stage_capacity().is_none(){return Err(io::Error::other("unexpected prepared stage"))}
        if let Self::Sealed(t) = self { return t.apply(plan,stage); }
        let Self::Online(t) = self else {
            return Err(io::Error::other("online index required"));
        };
        t.grow(plan)
    }

    #[inline]
    pub(crate) fn find_matching(&self, key: u64, accept: impl Fn(Slot) -> bool) -> Option<Slot> {
        match self {
            Self::Fixed(t) => t.find_matching(key, accept),
            Self::Sealed(t) => t.find(key, &accept),
            Self::Online(t) => t.find(key,&accept),
        }
    }

    #[inline]
    pub(crate) fn get_or_insert_matching(
        &self,
        key: u64,
        accept: impl Fn(Slot) -> bool,
        allocate: impl FnOnce() -> Option<Slot>,
    ) -> Option<Slot> {
        match self {
            Self::Fixed(t) => t.get_or_insert_matching(key, accept, allocate),
            Self::Sealed(t) => t.insert(key, &accept, allocate),
            Self::Online(t) => t.insert(key,&accept,allocate),
        }
    }

    pub(crate) fn entry_at(&self, i: usize) -> Option<(u64, Slot)> {
        match self {
            Self::Fixed(t) => t.entry_at(i),
            Self::Sealed(t) => t.entry(i),
            Self::Online(t) => t.entry(i),
        }
    }

    pub(crate) fn bind_legacy(&self, key: u64, old: Slot, tag: u64) -> bool {
        match self {
            Self::Fixed(t) => t.bind_legacy(key, old, tag),
            Self::Sealed(t) => t.bind(key, old, tag),
            Self::Online(t) => t.bind(key,old,tag),
        }
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        match self {
            Self::Fixed(t) => t.allocated_bytes(),
            Self::Sealed(t) => t.bytes(),
            Self::Online(t) => size_of::<Self>() + t.bytes(),
        }
    }

    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn prefault(
        &mut self,
        pool: &rayon::ThreadPool,
        stripe_words: usize,
        mut admit: impl FnMut(u64) -> io::Result<bool>,
    ) -> io::Result<bool> {
        match self {
            Self::Fixed(t) => t.prefault(pool, stripe_words, admit),
            Self::Sealed(t) => t.prefault(pool, stripe_words, admit),
            Self::Online(t) => {
                let words = t.shards[0].index.words.len();
                let mut remaining = (t.shards.len() * words * 8) as u64;
                for batch in t.shards.chunks((stripe_words / words).max(1)) {
                    if !admit(remaining)? {
                        return Ok(false);
                    }
                    pool.install(|| {
                        batch
                            .par_iter()
                            .flat_map(|shard| shard.index.words.par_chunks(1 << 16))
                            .for_each(|piece| {
                                for word in piece.iter().step_by(512) {
                                    word.store(std::hint::black_box(0), Relaxed);
                                }
                                piece
                                    .last()
                                    .unwrap()
                                    .store(std::hint::black_box(0), Relaxed);
                            })
                    });
                    remaining -= (batch.len() * words * 8) as u64;
                }
                admit(0)
            }
        }
    }
}
