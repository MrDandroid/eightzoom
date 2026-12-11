//! V7's lossless 12-byte index and optional 10-byte marker layout.
//! An occupied slot normally lies in the region
//! selected by its key prefix. Its physical position therefore encodes those
//! bits, leaving room to store the row offset and action shape. Displacement
//! across regions and unrepresentable descriptors take the exact overflow path.
//! A region has no allocation limit: linear probing traverses the entire table.
use blueprint::store::Slot;
use std::sync::{
    atomic::{
        AtomicU16, AtomicU32, AtomicU64,
        Ordering::{Acquire, Relaxed, Release},
    },
    RwLock,
};

const EMPTY: u64 = 0;
const WRITING: u64 = 1;
const FIRST_EXCEPTION: u64 = 2;
const INLINE: u64 = 1 << 63;
const EXCEPTION_LISTS: usize = 64;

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

// 32 markers in five cache lines. The last two lines each borrow three
// descriptors from the first three lines. All fields are naturally aligned.
#[repr(C)]
struct Six {
    tags: [AtomicU64; 6],
    upper: [AtomicU16; 8],
}
#[repr(C)]
struct Seven {
    tags: [AtomicU64; 7],
    upper: [AtomicU16; 4],
}
#[repr(C, align(64))]
struct MarkerBlock {
    six: [Six; 3],
    seven: [Seven; 2],
}
const _: () = assert!(std::mem::size_of::<MarkerBlock>() == 320);

#[derive(Clone, Copy)]
enum Upper<'a> {
    Standard(&'a AtomicU32),
    Marker(&'a AtomicU16),
}

impl Upper<'_> {
    #[inline]
    fn shape_bit(self) -> u32 {
        match self {
            Self::Standard(_) => 91,
            Self::Marker(_) => 75,
        }
    }

    #[inline]
    fn load(self) -> u128 {
        match self {
            Self::Standard(v) => u128::from(v.load(Relaxed)),
            Self::Marker(v) => u128::from(v.load(Relaxed)),
        }
    }

    #[inline]
    fn store(self, bits: u128) {
        match self {
            Self::Standard(v) => v.store(bits as u32, Relaxed),
            Self::Marker(v) => v.store(bits as u16, Relaxed),
        }
    }
}

pub struct PackedIndex {
    words: Box<[AtomicU64]>,
    capacity: usize,
    deferred: bool,
    prefix_bits: u32,
    suffix_mask: u64,
    exceptions: [RwLock<Vec<(u64, Slot)>>; EXCEPTION_LISTS],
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

impl PackedIndex {
    pub fn new(capacity: usize) -> Self {
        Self::with_layout(capacity, false)
    }

    pub fn new_deferred(capacity: usize) -> Self {
        Self::with_layout(capacity, true)
    }

    fn with_layout(capacity: usize, deferred: bool) -> Self {
        assert!(capacity > 0);
        // The marker stores a 63-p bit suffix, 12+p offset bits and four
        // shape bits. A prefix covers 128..256 slots, so even 16 counter
        // cells per entry fit inline at ordinary capacities. Full descriptors
        // handle cross-region probes and any larger offset without truncation.
        let (prefix_bits, words) = if deferred {
            (
                capacity.ilog2().saturating_sub(7).min(34),
                capacity.div_ceil(32).checked_mul(40),
            )
        } else {
            (
                capacity.ilog2().saturating_sub(12).min(18),
                capacity.div_ceil(16).checked_mul(24),
            )
        };
        // Keep the allocation naturally aligned so the system allocator can
        // use calloc for large sparse tables. Allow up to 7 words of alignment
        // padding rather than requesting an over-aligned, eagerly zeroed heap.
        let len = words.unwrap().checked_add(7).unwrap();
        // SAFETY: all-zero bit patterns are valid atomic integers.
        let words = unsafe { Box::<[AtomicU64]>::new_zeroed_slice(len).assume_init() };
        Self {
            words,
            capacity,
            deferred,
            prefix_bits,
            suffix_mask: u64::MAX >> (prefix_bits + 1),
            exceptions: std::array::from_fn(|_| RwLock::new(Vec::new())),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    fn fields(&self, pos: usize) -> (&AtomicU64, &AtomicU32) {
        debug_assert!(!self.deferred);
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

    #[inline]
    fn parts(&self, pos: usize) -> (&AtomicU64, Upper<'_>) {
        if !self.deferred {
            let (word, high) = self.fields(pos);
            return (word, Upper::Standard(high));
        }
        debug_assert!(pos < self.capacity);
        // SAFETY: same allocation contract as Block. For a marker index the
        // backing allocation is accessed only via disjoint MarkerBlock fields.
        let (_, blocks, _) = unsafe { self.words.align_to::<MarkerBlock>() };
        let block = &blocks[pos / 32];
        let i = pos % 32;
        if i < 18 {
            let line = &block.six[i / 6];
            return (&line.tags[i % 6], Upper::Marker(&line.upper[i % 6]));
        }
        let j = (i - 18) / 7;
        let k = (i - 18) % 7;
        let line = &block.seven[j];
        let high = if k < 4 {
            &line.upper[k]
        } else {
            &block.six[k - 4].upper[6 + j]
        };
        (&line.tags[k], Upper::Marker(high))
    }

    /// Owned index bytes including overflow capacity. This is not process RSS.
    pub fn allocated_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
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
        let home = ((u128::from(key) * cap) >> 64) as usize;
        let p = self.prefix_bits;
        let prefix = u128::from(key) >> (64 - p);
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
    fn unpack_inline(&self, upper: Upper<'_>, tag: u64) -> Slot {
        let suffix_bits = 63 - self.prefix_bits;
        let shape = upper.shape_bit();
        let bits = u128::from(tag & !INLINE) | (upper.load() << 63);
        Slot {
            offset: ((bits >> suffix_bits) as u64) & ((1u64 << (shape - suffix_bits)) - 1),
            n_actions: (((bits >> shape) & 7) + 1) as u8,
            with_avg: (bits >> (shape + 3)) != 0,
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
        upper: Upper<'_>,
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

    pub fn find(&self, key: u64) -> Option<Slot> {
        if key == 0 {
            return None;
        }
        let (mut pos, region) = self.location(key);
        for _ in 0..self.capacity() {
            let (word, upper) = self.parts(pos);
            let tag = Self::read_tag(word);
            if tag == EMPTY {
                return None;
            }
            if let Some(s) = self.matching(pos, upper, tag, key, region.contains(&pos)) {
                return Some(s);
            }
            pos = self.next(pos);
        }
        None
    }

    pub fn entry_at(&self, pos: usize) -> Option<(u64, Slot)> {
        assert!(pos < self.capacity);
        let (word, upper) = self.parts(pos);
        let tag = Self::read_tag(word);
        if tag == EMPTY {
            return None;
        }
        if tag & INLINE == 0 {
            return Some(self.exception(pos, tag));
        }
        let prefix = ((pos as u128) << self.prefix_bits) / self.capacity() as u128;
        let key =
            ((prefix << (64 - self.prefix_bits)) as u64) | ((tag & self.suffix_mask) << 1) | 1;
        Some((key, self.unpack_inline(upper, tag)))
    }

    /// Ordinary inserts publish both parts with one release store. The rare
    /// overflow descriptor names a stable, append-only entry in a striped list.
    fn encode(&self, pos: usize, upper: Upper<'_>, key: u64, slot: Slot, native: bool) -> u64 {
        let suffix_bits = 63 - self.prefix_bits;
        let shape = upper.shape_bit();
        if native
            && key & 1 != 0
            && (1..=8).contains(&slot.n_actions)
            && slot.offset < (1u64 << (shape - suffix_bits))
        {
            let bits = u128::from((key >> 1) & self.suffix_mask)
                | (u128::from(slot.offset) << suffix_bits)
                | (u128::from(slot.n_actions - 1) << shape)
                | (u128::from(slot.with_avg) << (shape + 3));
            upper.store(bits >> 63);
            return (bits as u64) | INLINE;
        }
        let mut list = self.exceptions[pos % EXCEPTION_LISTS].write().unwrap();
        let tag = FIRST_EXCEPTION + list.len() as u64;
        list.push((key, slot));
        tag
    }

    pub fn get_or_insert_with(
        &self,
        key: u64,
        allocate: impl FnOnce() -> Option<Slot>,
    ) -> Option<Slot> {
        assert_ne!(key, 0, "zero is not an infoset key");
        let (mut pos, region) = self.location(key);
        for _ in 0..self.capacity() {
            let (word, upper) = self.parts(pos);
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
                    let slot = allocate()?;
                    reserved.publish(self.encode(pos, upper, key, slot, region.contains(&pos)));
                    return Some(slot);
                }
            };
            if let Some(s) = self.matching(pos, upper, tag, key, region.contains(&pos)) {
                return Some(s);
            }
            pos = self.next(pos);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
            let bytes = ix.allocated_bytes() - std::mem::size_of::<PackedIndex>();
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
        check_shared_keys(PackedIndex::new(65_536));
        check_shared_keys(PackedIndex::new_deferred(65_536));
    }

    #[test]
    fn deferred_descriptors_are_exact_across_wraparound_overflow_and_partial_blocks() {
        for cap in [1usize, 5, 16, 29, 31, 32, 33, 64, 97, 513, 8193] {
            let base = PackedIndex::new(cap);
            let small = PackedIndex::new_deferred(cap);
            let bytes = small.allocated_bytes() - std::mem::size_of::<PackedIndex>();
            assert!((cap.div_ceil(32) * 320..=cap.div_ceil(32) * 320 + 56).contains(&bytes));
            let limit = 1u64 << (12 + small.prefix_bits);
            assert_eq!(small.get_or_insert_with(1, || None), None);
            for i in 0..cap {
                let k = match i % 4 {
                    0 => u64::MAX - 2 * i as u64,
                    1 => 2 * i as u64,
                    _ => key(i),
                };
                let mut s = slot(i as u64);
                s.offset = [0, limit - 1, limit, (1 << 46) - 1, i as u64][i % 5];
                s.with_avg = (i / 8) % 2 != 0;
                assert_eq!(small.get_or_insert_with(k, || Some(s)), Some(s));
                assert_eq!(base.get_or_insert_with(k, || Some(s)), Some(s));
            }
            for pos in 0..cap {
                let (k, s) = base.entry_at(pos).unwrap();
                assert_eq!(small.entry_at(pos), Some((k, s)));
                assert_eq!(small.find(k), Some(s));
            }
        }
    }

    #[test]
    fn deferred_partial_prefix_boundaries_do_not_alias_suffixes() {
        let ix = PackedIndex::new_deferred(32_801);
        let mut expected = Vec::new();
        for prefix in 0..(1u64 << ix.prefix_bits) {
            for i in 0..16 {
                let k = (prefix << (64 - ix.prefix_bits)) | (2 * i + 1);
                let s = Slot {
                    offset: (1u64 << (12 + ix.prefix_bits)) - 1 - i,
                    n_actions: (i % 8 + 1) as u8,
                    with_avg: i < 8,
                };
                assert_eq!(ix.get_or_insert_with(k, || Some(s)), Some(s));
                expected.push((k, s));
            }
        }
        for &(k, s) in &expected {
            assert_eq!(ix.find(k), Some(s));
        }
        let mut actual: Vec<_> = (0..ix.capacity()).filter_map(|i| ix.entry_at(i)).collect();
        actual.sort_by_key(|r| r.0);
        assert_eq!(actual, expected);
    }

    fn check_shared_keys(ix: PackedIndex) {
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
