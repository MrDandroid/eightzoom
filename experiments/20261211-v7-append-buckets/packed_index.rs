//! V7's lossless 12-byte index. An occupied slot normally lies in the region
//! selected by its key prefix. Its physical position therefore encodes those
//! bits, leaving room to store the row offset and action shape. Displacement
//! across regions and unrepresentable descriptors take the exact overflow path.
//! The fixed layout probes across the table. The online layout routes to
//! independently splittable leaves and stores long probe chains exactly.
use blueprint::store::Slot;
mod online;
pub use online::OnlineIndexPlan;
pub(crate) use online::PackedIndex;
#[cfg(test)]
mod online_tests;
#[cfg(test)]
mod split_tests;
use std::sync::{
    atomic::{
        AtomicU32, AtomicU64,
        Ordering::{Acquire, Relaxed, Release},
    },
    RwLock,
};

const EMPTY: u64 = 0;
const WRITING: u64 = 1;
const FIRST_EXCEPTION: u64 = 2;
const INLINE: u64 = 1 << 63;
const EXCEPTION_LISTS: usize = 64;
type Exceptions = [RwLock<Vec<(u64, Slot)>>; EXCEPTION_LISTS];

// The first two cache lines each hold five complete slots and one
// extra upper word. The last line borrows those words for slots 14 and 15.
#[repr(C, align(64))]
struct Block {
    tags0: [AtomicU64; 5],
    upper0: [AtomicU32; 6],
    tags1: [AtomicU64; 5],
    upper1: [AtomicU32; 6],
    tags2: [AtomicU64; 6],
    upper2: [AtomicU32; 4],
}
const _: () = assert!(std::mem::size_of::<Block>() == 192);

pub(crate) struct Leaf {
    words: Box<[AtomicU64]>,
    capacity: usize,
    prefix_bits: u32,
    suffix_mask: u64,
    route_bits: u32,
    route_prefix: u64,
    exceptions: Box<Exceptions>,
}

// A failed or unwinding allocator must release the reserved probe slot.
struct Reservation<'a>(&'a AtomicU64);
impl Reservation<'_> {
    fn publish(self, tag: u64) {
        self.0.store(tag, Release);
        std::mem::forget(self);
    }
}
impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.0.store(EMPTY, Release);
    }
}

enum InsertResult<F> {
    Done(Option<Slot>),
    Exhausted(F),
}

impl Leaf {
    pub fn new(capacity: usize) -> Self {
        Self::routed(capacity, 0, 0)
    }

    fn routed(capacity: usize, route_bits: u32, route_prefix: u64) -> Self {
        assert!(capacity > 0);
        // Roughly 4096+ consecutive slots per prefix keeps boundary crossings
        // uncommon. The inline address now shares space with nine identity
        // bits. Large tables can recover up to 27 bits from the position.
        let prefix_bits = (route_bits + capacity.ilog2().saturating_sub(12)).min(27);
        // Keep the allocation naturally aligned so the system allocator can
        // use calloc for large sparse tables. Allow up to 7 words of alignment
        // padding rather than requesting an over-aligned, eagerly zeroed heap.
        let len = capacity.div_ceil(16).checked_mul(24).unwrap() + 7;
        // SAFETY: all-zero bit patterns are valid atomic integers.
        let words = unsafe { Box::<[AtomicU64]>::new_zeroed_slice(len).assume_init() };
        Self {
            words,
            capacity,
            prefix_bits,
            route_bits,
            route_prefix,
            suffix_mask: u64::MAX >> (prefix_bits + 1),
            exceptions: Box::new(std::array::from_fn(|_| RwLock::new(Vec::new()))),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Materialize zero-backed pages before publishing a fresh table. Read-only
    /// loads would map the shared zero page and leave write faults for training.
    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn prefault(
        &mut self,
        pool: &rayon::ThreadPool,
        stripe_words: usize,
        mut admit: impl FnMut(u64) -> std::io::Result<bool>,
    ) -> std::io::Result<bool> {
        use rayon::prelude::*;
        // 4 KiB covers the smallest Linux page on supported x86-64 hosts.
        const STEP: usize = 4096 / size_of::<AtomicU64>();
        const BLOCK: usize = (2 << 20) / size_of::<AtomicU64>();
        let mut remaining = size_of_val(&*self.words) as u64;
        for stripe in self.words.chunks(stripe_words) {
            if !admit(remaining)? { return Ok(false); }
            pool.install(|| stripe.par_chunks(BLOCK).for_each(|block| {
                for word in block.iter().step_by(STEP) {
                    word.store(std::hint::black_box(0), Relaxed);
                }
            }));
            // The allocation need not start at a page boundary.
            stripe.last().unwrap().store(std::hint::black_box(0), Relaxed);
            remaining -= size_of_val(stripe) as u64;
        }
        admit(0)
    }

    #[inline]
    fn fields(&self, pos: usize) -> (&AtomicU64, &AtomicU32) {
        debug_assert!(pos < self.capacity);
        // SAFETY: Block contains only naturally aligned atomic integers.
        // The allocation is zero-initialized and subsequently accessed only
        // through these fixed, disjoint fields, never as overlapping u64s.
        let (_, blocks, _) = unsafe { self.words.align_to::<Block>() };
        let block = &blocks[pos / 16];
        let i = pos % 16;
        match i {
            0..=4 => (&block.tags0[i], &block.upper0[i]),
            5..=9 => (&block.tags1[i - 5], &block.upper1[i - 5]),
            10..=13 => (&block.tags2[i - 10], &block.upper2[i - 10]),
            14 => (&block.tags2[4], &block.upper0[5]),
            _ => (&block.tags2[5], &block.upper1[5]),
        }
    }

    /// Owned index bytes including overflow capacity. This is not process RSS.
    pub fn allocated_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + std::mem::size_of::<Exceptions>()
            + std::mem::size_of_val(&*self.words)
            + self
                .exceptions
                .iter()
                .map(|list| list.read().unwrap().capacity() * std::mem::size_of::<(u64, Slot)>())
                .sum::<usize>()
    }

    /// Return the probe start, and the interval whose positions encode this key's prefix.
    #[inline]
    fn location(&self, key: u64) -> (usize, std::ops::Range<usize>) {
        let cap = self.capacity() as u128;
        let local_key = u128::from(key << self.route_bits);
        let home = ((local_key * cap) >> 64) as usize;
        let p = self.prefix_bits.saturating_sub(self.route_bits);
        let prefix = local_key >> (64 - p);
        let rounding = (1u128 << p) - 1;
        let lo = ((prefix * cap + rounding) >> p) as usize;
        let hi = (((prefix + 1) * cap + rounding) >> p) as usize;
        (home, lo..hi)
    }

    #[inline]
    fn read_tag(word: &AtomicU64) -> u64 {
        let mut spins = 0;
        loop {
            let tag = word.load(Acquire);
            if tag != WRITING {
                return tag;
            }
            // No probing past an unpublished reservation; it may be our key,
            // or may revert to EMPTY if the caller ran out of action slots.
            if spins < 32 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }

    #[inline]
    fn unpack_inline(&self, upper: &AtomicU32, tag: u64) -> Slot {
        let suffix_bits = 63 - self.prefix_bits;
        let bits = u128::from(tag & !INLINE) | (u128::from(upper.load(Relaxed)) << 63);
        let offset = ((bits >> suffix_bits) as u64) & ((1u64 << (19 + self.prefix_bits)) - 1);
        Slot {
            offset: offset | ((((bits >> 82) as u64) & 511) << 46),
            n_actions: (((bits >> 91) & 7) + 1) as u8,
            with_avg: (bits >> 94) != 0,
        }
    }

    #[inline]
    fn exception(&self, pos: usize, tag: u64) -> (u64, Slot) {
        self.exceptions[pos % EXCEPTION_LISTS].read().unwrap()[(tag - FIRST_EXCEPTION) as usize]
    }

    #[inline]
    fn matching(
        &self,
        pos: usize,
        upper: &AtomicU32,
        tag: u64,
        key: u64,
        native: bool,
    ) -> Option<Slot> {
        if tag & INLINE == 0 {
            let (stored, slot) = self.exception(pos, tag);
            return (key == stored).then_some(slot);
        }
        if key & 1 != 0 && native && (tag & self.suffix_mask) == ((key >> 1) & self.suffix_mask) {
            return Some(self.unpack_inline(upper, tag));
        }
        None
    }

    #[inline]
    fn next(&self, pos: usize) -> usize {
        if pos + 1 == self.capacity() {
            0
        } else {
            pos + 1
        }
    }

    #[cfg(test)]
    pub fn find(&self, key: u64) -> Option<Slot> {
        self.find_matching(key, |_| true)
    }

    pub fn find_matching(&self, key: u64, accept: impl Fn(Slot) -> bool) -> Option<Slot> {
        self.find_bounded(key, &accept, self.capacity)
    }

    fn find_bounded(&self, key: u64, accept: &impl Fn(Slot) -> bool, limit: usize) -> Option<Slot> {
        if key == 0 {
            return None;
        }
        let (mut pos, region) = self.location(key);
        for _ in 0..limit {
            let (word, upper) = self.fields(pos);
            let tag = Self::read_tag(word);
            if tag == EMPTY {
                return None;
            }
            if let Some(s) = self.matching(pos, upper, tag, key, region.contains(&pos)) {
                if accept(s) { return Some(s); }
            }
            pos = self.next(pos);
        }
        None
    }

    pub fn entry_at(&self, pos: usize) -> Option<(u64, Slot)> {
        assert!(pos < self.capacity);
        let (word, upper) = self.fields(pos);
        let tag = Self::read_tag(word);
        if tag == EMPTY {
            return None;
        }
        if tag & INLINE == 0 {
            return Some(self.exception(pos, tag));
        }
        let p = self.prefix_bits.saturating_sub(self.route_bits);
        let prefix = ((pos as u128) << p) / self.capacity() as u128;
        let key =
            self.route_prefix | ((prefix << (64 - self.prefix_bits)) as u64) | ((tag & self.suffix_mask) << 1) | 1;
        Some((key, self.unpack_inline(upper, tag)))
    }

    /// Scan a physical stripe while splitting. The recoverable key prefix
    /// changes at known slot boundaries, usually thousands of slots apart.
    fn scan_split_range(&self, stripe: std::ops::Range<usize>, mut visit: impl FnMut(u64, Slot)) {
        let local_bits = self.prefix_bits.saturating_sub(self.route_bits);
        let mut prefix = ((stripe.start as u128) << local_bits) / self.capacity as u128;
        let next_boundary = |p: u128| (p * self.capacity as u128).div_ceil(1u128 << local_bits) as usize;
        let mut next = next_boundary(prefix + 1);
        let prefix_key = |p: u128| self.route_prefix | ((p << (64 - self.prefix_bits)) as u64);
        let mut high = prefix_key(prefix);
        for pos in stripe {
            if pos == next {
                prefix += 1;
                high = prefix_key(prefix);
                next = next_boundary(prefix + 1);
            }
            let (word, upper) = self.fields(pos);
            let tag = word.load(Relaxed);
            if tag & INLINE != 0 {
                visit(high | ((tag & self.suffix_mask) << 1) | 1, self.unpack_inline(upper, tag));
            } else if tag != EMPTY {
                debug_assert_ne!(tag, WRITING, "split requires all writers to have joined");
                let (key, row) = self.exception(pos, tag);
                visit(key, row);
            }
        }
    }

    /// Exclusive destination subrange during a split. Other workers own
    /// disjoint stripes. Defer cross-stripe and wrapping probe chains until
    /// the join so that an ordinary lookup still finds every relocated key.
    fn relocate_in_stripe(&self, key: u64, row: Slot, stripe: std::ops::Range<usize>, limit: usize) -> bool {
        let (home, region) = self.location(key);
        if !stripe.contains(&home) { return false; }
        for pos in home..stripe.end.min(home.saturating_add(limit)) {
            let (word, upper) = self.fields(pos);
            if word.load(Relaxed) == EMPTY {
                let tag = self.encode(pos, upper, key, row, region.contains(&pos));
                word.store(tag, Release);
                return true;
            }
        }
        false
    }

    /// Ordinary inserts publish both parts with one release store. The rare
    /// overflow descriptor names a stable, append-only entry in a striped list.
    fn encode(&self, pos: usize, upper: &AtomicU32, key: u64, slot: Slot, native: bool) -> u64 {
        // The identity fits wholly in the atomic upper word. The address
        // still grows with the table. Overflow entries keep the original pair.
        let offset = slot.offset & ((1u64 << 46) - 1);
        if native
            && key & 1 != 0
            && (1..=8).contains(&slot.n_actions)
            && slot.offset < (1u64 << 55)
            && offset < (1u64 << (19 + self.prefix_bits))
        {
            let suffix_bits = 63 - self.prefix_bits;
            let bits = u128::from((key >> 1) & self.suffix_mask)
                | (u128::from(offset) << suffix_bits)
                | (u128::from(slot.offset >> 46) << 82)
                | (u128::from(slot.n_actions - 1) << 91)
                | (u128::from(slot.with_avg) << 94);
            upper.store((bits >> 63) as u32, Relaxed);
            return (bits as u64) | INLINE;
        }
        let mut list = self.exceptions[pos % EXCEPTION_LISTS].write().unwrap();
        let tag = FIRST_EXCEPTION + list.len() as u64;
        list.push((key, slot));
        tag
    }

    /// First compatible writer of an untagged legacy row can bind it once.
    /// Slot addresses, key words and payloads never move. If another writer
    /// won the race, the caller must repeat the exact-identity probe.
    pub fn bind_legacy(&self, key: u64, old: Slot, identity: u64) -> bool {
        self.bind_bounded(key, old, identity, self.capacity)
    }

    fn bind_bounded(&self, key: u64, old: Slot, identity: u64, limit: usize) -> bool {
        debug_assert_eq!(old.offset >> 46, 0);
        let (mut pos, region) = self.location(key);
        for _ in 0..limit {
            let (word, upper) = self.fields(pos);
            let tag = Self::read_tag(word);
            if tag == EMPTY { return false; }
            if self.matching(pos, upper, tag, key, region.contains(&pos)) == Some(old) {
                if tag & INLINE == 0 {
                    let mut list = self.exceptions[pos % EXCEPTION_LISTS].write().unwrap();
                    let row = &mut list[(tag - FIRST_EXCEPTION) as usize].1;
                    if *row != old { return false; }
                    row.offset |= identity << 46;
                    return true;
                }
                let before = upper.load(Relaxed);
                return (before >> 19) & 511 == 0
                    && upper.compare_exchange(before, before | ((identity as u32) << 19), Release, Relaxed).is_ok();
            }
            pos = self.next(pos);
        }
        false
    }

    #[cfg(test)]
    pub fn get_or_insert_with(
        &self,
        key: u64,
        allocate: impl FnOnce() -> Option<Slot>,
    ) -> Option<Slot> {
        self.get_or_insert_matching(key, |_| true, allocate)
    }

    pub fn get_or_insert_matching(
        &self,
        key: u64,
        accept: impl Fn(Slot) -> bool,
        allocate: impl FnOnce() -> Option<Slot>,
    ) -> Option<Slot> {
        match self.insert_bounded(key, &accept, allocate, self.capacity) {
            InsertResult::Done(row) => row,
            InsertResult::Exhausted(_) => None,
        }
    }

    fn insert_bounded<F: FnOnce() -> Option<Slot>>(
        &self, key: u64, accept: &impl Fn(Slot) -> bool, allocate: F, limit: usize,
    ) -> InsertResult<F> {
        assert_ne!(key, 0, "zero is not an infoset key");
        let (mut pos, region) = self.location(key);
        for _ in 0..limit {
            let (word, upper) = self.fields(pos);
            let tag = loop {
                let tag = Self::read_tag(word);
                if tag != EMPTY {
                    break tag;
                }
                // No thread can skip WRITING, so two simultaneous inserts of
                // the same key cannot reserve separate slots after a CAS race.
                if word
                    .compare_exchange(EMPTY, WRITING, Acquire, Relaxed)
                    .is_ok()
                {
                    let reserved = Reservation(word);
                    let Some(slot) = allocate() else { return InsertResult::Done(None); };
                    reserved.publish(self.encode(pos, upper, key, slot, region.contains(&pos)));
                    return InsertResult::Done(Some(slot));
                }
            };
            if let Some(s) = self.matching(pos, upper, tag, key, region.contains(&pos)) {
                if accept(s) { return InsertResult::Done(Some(s)); }
            }
            pos = self.next(pos);
        }
        InsertResult::Exhausted(allocate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::Leaf as PackedIndex;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Barrier,
    };

    fn slot(i: u64) -> Slot {
        Slot {
            offset: i,
            n_actions: (i % 8 + 1) as u8,
            with_avg: i & 1 != 0,
        }
    }
    fn key(i: usize) -> u64 {
        (i as u64).wrapping_mul(0x9e3779b97f4a7c15).rotate_left(31) | 1
    }

    #[test]
    fn prefault_covers_the_last_partial_page_and_honors_a_stop_between_stripes() {
        let mut ix = PackedIndex::new(12_000);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        for w in ix.words.iter() { w.store(33, Relaxed); }
        let mut remaining = Vec::new();
        let complete = ix.prefault(&pool, 1024, |bytes| {
            remaining.push(bytes);
            Ok(remaining.len() == 1)
        }).unwrap();
        assert!(!complete);
        assert_eq!(remaining[0] - remaining[1], 8192);
        assert_eq!(ix.words[0].load(Relaxed), 0);
        assert_eq!(ix.words[512].load(Relaxed), 0);
        assert_eq!(ix.words[1024].load(Relaxed), 33);
        assert!(ix.prefault(&pool, 1024, |_| Ok(true)).unwrap());
        assert_eq!(ix.words.last().unwrap().load(Relaxed), 0);
        assert!(ix.words.iter().step_by(512).all(|w| w.load(Relaxed) == 0));
    }

    #[test]
    fn fourteen_field_pairs_share_a_cache_line_per_block() {
        let ix = PackedIndex::new(48);
        for start in [0, 16, 32] {
            let local = (start..start + 16)
                .filter(|&pos| {
                    let (tag, upper) = ix.fields(pos);
                    std::ptr::from_ref(tag).addr() / 64 == std::ptr::from_ref(upper).addr() / 64
                })
                .count();
            assert_eq!(local, 14);
        }
    }

    #[test]
    fn partial_blocks_do_not_change_logical_capacity_or_probe_wraparound() {
        for cap in [1, 5, 10, 14, 15, 16, 17, 31, 32, 33] {
            let ix = PackedIndex::new(cap);
            assert_eq!(ix.capacity(), cap);
            let bytes = ix.allocated_bytes() - std::mem::size_of::<PackedIndex>() - size_of::<Exceptions>();
            let data = cap.div_ceil(16) * 192;
            assert!(
                (data..=data + 56).contains(&bytes),
                "capacity {cap}, bytes {bytes}"
            );
            // All keys start at the last bucket, then wrap through every field pair.
            for i in 0..cap {
                let k = u64::MAX - 2 * i as u64;
                let s = slot((1 << 28) - 1 - i as u64);
                assert_eq!(ix.get_or_insert_with(k, || Some(s)), Some(s));
            }
            assert_eq!(
                ix.get_or_insert_with(1, || panic!("padding is not a slot")),
                None
            );
            for i in 0..cap {
                let k = u64::MAX - 2 * i as u64;
                let s = slot((1 << 28) - 1 - i as u64);
                assert_eq!(ix.find(k), Some(s));
                assert_eq!(ix.entry_at((cap - 1 + i) % cap), Some((k, s)));
            }
        }
    }

    #[test]
    fn server_and_small_geometries_roundtrip_identity_and_boundary_offsets() {
        // Exercise large-prefix arithmetic without allocating a server-sized
        // table. Position zero is a native position for key 3 at every size.
        for p in [0, 1, 18, 23, 27] {
            let mut ix = PackedIndex::new(32);
            ix.prefix_bits = p;
            ix.suffix_mask = u64::MAX >> (p + 1);
            let last = (1u64 << (19 + p)) - 1;
            for off in [0, last, (last + 1).min((1 << 46) - 1), (1 << 46) - 1] {
                for identity in [0, 1, 255, 256, 400, 510] {
                    let upper = AtomicU32::new(0);
                    let s = slot(off | (identity << 46));
                    let tag = ix.encode(0, &upper, 3, s, true);
                    assert_eq!(tag & INLINE != 0, off <= last);
                    assert_eq!(ix.matching(0, &upper, tag, 3, true), Some(s));
                }
            }
        }
    }

    #[test]
    fn preserves_full_keys_and_large_offsets_even_across_probe_regions() {
        let ix = PackedIndex::new(8192);
        let expected: Vec<_> = (0..160u64)
            .map(|i| {
                let k = (1u64 << 63) - 1 - 2 * i;
                (k, slot(if i % 5 == 0 { (1u64 << 46) - 1 - i } else { i }))
            })
            .chain([(u64::MAX, slot(1 << 32)), (1, slot(0)), (2, slot(8))])
            .collect();
        for &(k, s) in &expected {
            assert_eq!(ix.get_or_insert_with(k, || Some(s)), Some(s));
        }
        for &(k, s) in &expected {
            assert_eq!(ix.find(k), Some(s));
        }
        let mut got: Vec<_> = (0..ix.capacity()).filter_map(|i| ix.entry_at(i)).collect();
        let mut want = expected;
        got.sort_by_key(|x| x.0);
        want.sort_by_key(|x| x.0);
        assert_eq!(got, want);
    }

    #[test]
    fn retains_capacity_on_skew_and_failed_allocation() {
        let ix = PackedIndex::new(128);
        assert_eq!(ix.get_or_insert_with(1, || None), None);
        for n in 0..128u64 {
            assert_eq!(
                ix.get_or_insert_with(2 * n + 1, || Some(slot(n))),
                Some(slot(n))
            );
        }
        assert_eq!(
            ix.get_or_insert_with(257, || panic!("must not allocate")),
            None
        );
        assert_eq!(ix.find(257), None);
        assert_eq!(
            ix.get_or_insert_with(255, || panic!("already present")),
            Some(slot(127))
        );
    }

    #[test]
    fn non_power_of_two_regions_do_not_alias_equal_suffixes() {
        let ix = PackedIndex::new(32_801);
        let suffix_bits = 63 - ix.prefix_bits;
        let mut expected = Vec::new();
        for prefix in 0..(1u64 << ix.prefix_bits) {
            for (i, suffix) in [0, 1, ix.suffix_mask / 2, ix.suffix_mask - 1, ix.suffix_mask]
                .into_iter()
                .enumerate()
            {
                let key = (prefix << (suffix_bits + 1)) | (suffix << 1) | 1;
                let slot = Slot {
                    offset: (1u64 << (28 + ix.prefix_bits)) - 1 - prefix,
                    n_actions: i as u8 + 1,
                    with_avg: i % 2 == 0,
                };
                expected.push((key, slot));
                assert_eq!(ix.get_or_insert_with(key, || Some(slot)), Some(slot));
            }
        }
        for &(key, s) in &expected {
            assert_eq!(ix.find(key), Some(s));
        }
        expected.sort_by_key(|r| r.0);
        let mut actual: Vec<_> = (0..ix.capacity()).filter_map(|i| ix.entry_at(i)).collect();
        actual.sort_by_key(|r| r.0);
        assert_eq!(actual, expected);
    }

    #[test]
    fn panic_in_allocator_releases_reservation() {
        let ix = PackedIndex::new(16);
        assert!(
            std::panic::catch_unwind(|| ix.get_or_insert_with(17, || panic!("aborted"))).is_err()
        );
        assert_eq!(ix.find(17), None);
        assert_eq!(ix.get_or_insert_with(17, || Some(slot(3))), Some(slot(3)));
    }

    #[test]
    fn twenty_threads_allocate_each_shared_key_once_and_publish_complete_rows() {
        let ix = PackedIndex::new(65_536);
        let arrivals = Barrier::new(20);
        let allocations = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for worker in 0..20 {
                let (ix, arrivals, allocations) = (&ix, &arrivals, &allocations);
                scope.spawn(move || {
                    arrivals.wait();
                    for i in 0..10_000 {
                        let n = (i + worker * 17) % 10_000;
                        let s = slot(n as u64);
                        assert_eq!(
                            ix.get_or_insert_with(key(n), || {
                                allocations.fetch_add(1, Ordering::Relaxed);
                                Some(s)
                            }),
                            Some(s)
                        );
                        assert_eq!(ix.find(key(n)), Some(s));
                    }
                });
            }
        });
        assert_eq!(allocations.load(Ordering::Relaxed), 10_000);
        assert_eq!(
            (0..ix.capacity()).filter_map(|i| ix.entry_at(i)).count(),
            10_000
        );
        assert!(ix.allocated_bytes() < 13 * ix.capacity());
    }
}
