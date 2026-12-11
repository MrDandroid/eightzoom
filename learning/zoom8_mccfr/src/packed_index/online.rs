use super::{InsertResult, Leaf, Slot};
use rayon::prelude::*;
#[cfg(target_os = "linux")]
#[path = "split_workers.rs"]
mod split_workers;
use std::collections::HashMap;
use std::io;
use std::sync::{
    atomic::{AtomicIsize, AtomicUsize, Ordering::Relaxed},
    RwLock,
};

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
}

struct Shard {
    index: Leaf,
    depth: u32,
    path: u64,
}

impl Shard {
    fn new(width: usize, bits: u32, prefix: u64) -> Self {
        Self {
            index: Leaf::routed(width, bits, prefix),
            depth: 0,
            path: prefix,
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
    fn low_hash_split_keeps_the_primary_allocation_and_separates_neighboring_hashes() {
        let mut t = Online::new(4097, 8192);
        let backing = t.shards[0].index.words.as_ptr();
        let mut expected = Vec::new();
        for i in 0..2100u64 {
            let k = i.wrapping_mul(0x9e3779b97f4a7c15) | 1;
            let row = Slot { offset: (1 << 46) | (i * 7), n_actions: 3, with_avg: false };
            assert_eq!(t.shards[0].insert(&t.spill,k,&|_|true,||Some(row)),Some(row));
            t.counts.inserted(0);
            expected.push((k,row));
        }
        t.split(0);
        assert_eq!(t.shards[0].index.words.as_ptr(), backing);
        assert_ne!(t.route(1),t.route(3));
        for (k,row) in expected {
            assert_eq!(t.shards[t.route(k)].index.find(k),Some(row));
        }
    }
    #[test]
    #[ignore = "manual single-process split microbenchmark"]
    fn matched_leaf_migrations() {
        let width=1_269_532;
        let pool=rayon::ThreadPoolBuilder::new().num_threads(12).build().unwrap();
        let mut t=Online::new(8*width, width);
        for i in 0..(8*width*6/10) as u64 {
            let key=i.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(23)|1;
            let row=Slot{offset: (1 << 46) | i, n_actions:3,with_avg:false};
            let id=t.route(key);
            assert!(t.shards[id].insert(&t.spill,key,&|_|true,||Some(row)).is_some());
            t.counts.inserted(id);
        }
        let now=std::time::Instant::now();
        pool.install(||for id in (0..8).step_by(2) { t.split_group(&[id,id+1]); });
        eprintln!("8 populated splits, {} ms",now.elapsed().as_millis());
    }
    #[test]
    fn concurrent_parent_splits_publish_in_schedule_order() {
        let mut t=Online::new(80_000,20_000);
        let mut rows=Vec::new();
        for i in 0..37_000u64 {
            let key=i.wrapping_mul(0x9e3779b97f4a7c15)|1;
            let id=t.route(key);
            let row=Slot{offset:(1<<46)|i,n_actions:4,with_avg:false};
            assert_eq!(t.shards[id].insert(&t.spill,key,&|_|true,||Some(row)),Some(row));
            t.counts.inserted(id);
            rows.push((key,row));
        }
        let pool=rayon::ThreadPoolBuilder::new().num_threads(20).build().unwrap();
        pool.install(||t.split_group(&[3,0,2]));
        assert_eq!(t.shards.len(),7);
        for (i,id) in [3,0,2].into_iter().enumerate() {assert_eq!(t.route((id<<62)|3),4+i);}
        assert_eq!((0..7).map(|i|t.counts.total(i)).sum::<usize>(),rows.len());
        for (k,r) in rows {assert_eq!(t.shards[t.route(k)].index.find(k),Some(r));}
    }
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
        }
    }

    /// Prefer the busiest affordable leaves. An unusually expensive migration
    /// must not prevent growth of a smaller leaf that also needs space.
    pub fn within_peak(&self, bytes: u64) -> Self {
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
            let extra = self.direct_bits - self.root_bits;
            let id = self.direct[(self.root(key) << extra) | ((key >> 1) as usize & ((1 << extra) - 1))];
            if id != usize::MAX {
                return id;
            }
        }
        self.tree_route(key)
    }

    fn tree_route(&self, key: u64) -> usize {
        let mut node = &self.roots[self.root(key)];
        let mut bits = 0;
        while let Route::Branch(children) = node {
            bits += 1;
            node = &children[((key >> bits) & 1) as usize];
        }
        let Route::Leaf(i) = *node else {
            unreachable!()
        };
        i
    }

    fn publish_split(&mut self, prefix: u64, old: usize, new: usize) {
        let root = self.root(prefix);
        let mut node = &mut self.roots[root];
        let mut bits = 0;
        while let Route::Branch(children) = node {
            bits += 1;
            node = &mut children[((prefix >> bits) & 1) as usize];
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
        let extra = self.direct_bits - self.root_bits;
        let mask = (1usize << bits.min(extra)) - 1;
        for local in 0..1usize << extra {
            if local & mask == (prefix >> 1) as usize & mask {
                self.direct[root << extra | local] = if bits >= extra {usize::MAX}
                    else if local >> bits & 1 == 0 {old} else {new};
            }
        }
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
                if leaf.depth + self.root_bits >= 63 {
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
                    2 * ((self.width.div_ceil(16) * 192 + 56 + size_of::<Shard>() + size_of::<super::Exceptions>()) as u64);
                Some(ScheduledSplit {
                    leaf: id,
                    rows: rows as usize,
                    peak_bytes: children.saturating_add(rows.saturating_mul(192))
                        .saturating_add(super::backing::Words::growth_padding(self.width) as u64),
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
        #[cfg(target_os = "linux")]
        let common = common + split_workers::startup_reserve(self.width);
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
            if shard.depth + self.root_bits >= 63 {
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

    #[cfg(test)]
    fn split(&mut self, id: usize) {
        self.split_group(&[id]);
    }

    fn split_one(parent: &mut Shard, width: usize, spill: &Spill) -> (Shard, [usize;2], u64) {
        let root_prefix=parent.index.route_prefix;
        let root_bits=parent.index.route_bits;
        let path = parent.path;
        let depth = parent.depth + 1;
        let bit = 1u64 << depth;
        let one = Shard {
            index: Leaf::routed_for_growth(width, root_bits, root_prefix, true), depth, path: path | bit,
        };
        let totals = if let Some(totals) = parent.index.partition(&one.index, bit) {
            totals
        } else {
            // No empty slot on a pathological full leaf. Rebuild its exact
            // probe chains using the bounded insertion and overflow path.
            let prev = std::mem::replace(&mut parent.index, Leaf::routed(width, root_bits, root_prefix));
            let mut totals = [0; 2];
            for i in 0..width {
                let (key, row) = prev.entry_at(i).expect("full leaf");
                let right = usize::from(key & bit != 0);
                let dst = if right == 0 { &*parent } else { &one };
                let mut fresh = false;
                let value = dst.insert(spill, key, &|r| r.offset >> 46 == row.offset >> 46, || {
                    fresh = true;
                    Some(row)
                });
                assert!(fresh && value == Some(row), "inconsistent full leaf");
                totals[right] += 1;
            }
            totals
        };
        parent.depth = depth;
        (one, totals, path)
    }

    fn split_group(&mut self, ids: &[usize]) {
        // All parents in a checked plan are distinct. Borrow disjoint existing
        // shards, then prepare/copy in parallel on the migration pool. Commit
        // the routing tree in the original schedule order after all jobs join.
        let mut order:Vec<_>=ids.iter().copied().enumerate().collect();
        order.sort_unstable_by_key(|&(_,id)| id);
        let mut shards=&mut self.shards[..];
        let mut next=0;
        let mut jobs=Vec::with_capacity(ids.len());
        for (ordinal,id) in order {
            let (_,tail)=shards.split_at_mut(id-next);
            let (parent,rest)=tail.split_first_mut().unwrap();
            jobs.push((ordinal,id,parent));
            shards=rest;
            next=id+1;
        }
        let (width,spill)=(self.width,&self.spill);
        let mut results:Vec<_>=jobs.into_par_iter().map(|(ordinal,id,p)| {
            let (child,counts,path)=Self::split_one(p,width,spill);
            (ordinal,id,child,counts,path)
        }).collect();
        results.sort_unstable_by_key(|entry|entry.0);
        self.counts.ensure(self.shards.len()+results.len());
        for (_,id,child,counts,path) in results {
            let new=self.shards.len();
            self.counts.reset(id,counts[0]);
            self.counts.reset(new,counts[1]);
            self.shards.push(child);
            self.publish_split(path,id,new);
        }
    }

    fn grow(&mut self, plan: &OnlineIndexPlan) -> io::Result<()> {
        if plan.epoch != self.epoch
            || plan.width != self.width
            || plan.spill_rows != self.spill.count.load(Relaxed)
            || plan.leaves.iter().any(|split| {
                self.shards.get(split.leaf).is_none_or(|shard| {
                    shard.depth + self.root_bits >= 63 || self.counts.total(split.leaf) != split.rows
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
        let ids:Vec<_> = plan.leaves.iter().map(|split|split.leaf).collect();
        let mut split_all = || self.split_group(&ids);
        #[cfg(target_os = "linux")]
        match split_workers::for_growth(plan.width) {
            Some(pool) => pool.install(split_all),
            None => split_all(),
        }
        #[cfg(not(target_os = "linux"))]
        split_all();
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
    #[cfg(test)]
    pub(super) fn with_leaf_limit(capacity: usize, leaf_slots: usize) -> Self {
        Self::Online(Box::new(Online::new(capacity, leaf_slots)))
    }
    pub(crate) fn is_online(&self) -> bool {
        matches!(self, Self::Online(_))
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        match self {
            Self::Fixed(t) => t.capacity(),
            Self::Online(t) => t.capacity(),
        }
    }
    pub(crate) fn table_len(&self) -> usize {
        match self {
            Self::Fixed(t) => t.capacity(),
            Self::Online(t) => t.capacity() + t.spill.count.load(Relaxed),
        }
    }
    pub(crate) fn growth_plan(&self, next_rows: usize) -> OnlineIndexPlan {
        self.growth_plan_covering(next_rows, 0)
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
        let Self::Online(t) = self else {
            return Err(io::Error::other("online index required"));
        };
        t.grow(plan)
    }

    #[inline]
    pub(crate) fn find_matching(&self, key: u64, accept: impl Fn(Slot) -> bool) -> Option<Slot> {
        match self {
            Self::Fixed(t) => t.find_matching(key, accept),
            Self::Online(t) => t.shards[t.route(key)]
                .index
                .find_bounded(key, &accept, t.width.min(MAX_PROBES))
                .or_else(|| t.spill.find(key, &accept)),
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
            Self::Online(t) => {
                let id = t.route(key);
                t.shards[id].insert(&t.spill, key, &accept, || {
                    let row = allocate()?;
                    t.counts.inserted(id);
                    Some(row)
                })
            }
        }
    }

    pub(crate) fn entry_at(&self, i: usize) -> Option<(u64, Slot)> {
        match self {
            Self::Fixed(t) => t.entry_at(i),
            Self::Online(t) if i < t.capacity() => {
                t.shards[i / t.width].index.entry_at(i % t.width)
            }
            Self::Online(t) => t
                .spill
                .inner
                .read()
                .unwrap()
                .rows
                .get(i - t.capacity())
                .map(|&(k, s, _)| (k, s)),
        }
    }

    pub(crate) fn bind_legacy(&self, key: u64, old: Slot, tag: u64) -> bool {
        match self {
            Self::Fixed(t) => t.bind_legacy(key, old, tag),
            Self::Online(t) => {
                t.shards[t.route(key)]
                    .index
                    .bind_bounded(key, old, tag, t.width.min(MAX_PROBES))
                    || t.spill.bind_legacy(key, old, tag)
            }
        }
    }

    pub(crate) fn allocated_bytes(&self) -> usize {
        match self {
            Self::Fixed(t) => t.allocated_bytes(),
            Self::Online(t) => {
                t.shards
                    .iter()
                    .map(|shard| shard.index.allocated_bytes())
                    .sum::<usize>()
                    + size_of::<Self>()
                    + size_of::<Online>()
                    + t.shards.len() * (size_of::<Shard>() - size_of::<Leaf>())
                    + t.spill.inner.read().unwrap().allocated()
                    + (t.shards.capacity() - t.shards.len()) * size_of::<Shard>()
                    + t.direct.capacity() * size_of::<usize>()
                    + t.counts.0.capacity() * size_of::<Box<CountPage>>()
                    + t.counts.0.len() * size_of::<CountPage>()
                    + t.roots.capacity() * size_of::<Route>()
                    + (t.shards.len() - t.roots.len()) * 2 * size_of::<Route>()
            }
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
