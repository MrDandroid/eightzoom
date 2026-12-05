//! V7's lossless 12-byte index. An occupied slot normally lies in the region
//! selected by its key prefix. Its physical position therefore encodes those
//! bits, leaving room to store the row offset and action shape. Displacement
//! across regions and unrepresentable descriptors take the exact overflow path.
//! A region has no allocation limit: linear probing traverses the entire table.
use blueprint::store::Slot;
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

pub struct PackedIndex {
    tags: Box<[AtomicU64]>,
    upper: Box<[AtomicU32]>,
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
        assert!(capacity > 0);
        // Roughly 4096+ consecutive slots per prefix keeps boundary crossings
        // uncommon. 18 prefix bits allow the full native 46-bit arena offset.
        let prefix_bits = capacity.ilog2().saturating_sub(12).min(18);
        // SAFETY: all-zero bit patterns are valid atomic integers. Zeroed heap
        // allocation lets the OS commit physical pages as they are touched.
        let tags = unsafe { Box::<[AtomicU64]>::new_zeroed_slice(capacity).assume_init() };
        let upper = unsafe { Box::<[AtomicU32]>::new_zeroed_slice(capacity).assume_init() };
        Self {
            tags,
            upper,
            prefix_bits,
            suffix_mask: u64::MAX >> (prefix_bits + 1),
            exceptions: std::array::from_fn(|_| RwLock::new(Vec::new())),
        }
    }

    pub fn capacity(&self) -> usize {
        self.tags.len()
    }

    /// Owned index bytes including overflow capacity. This is not process RSS.
    pub fn allocated_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.capacity() * 12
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
    fn read_tag(&self, pos: usize) -> u64 {
        let mut spins = 0;
        loop {
            let tag = self.tags[pos].load(Acquire);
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
    fn unpack_inline(&self, pos: usize, tag: u64) -> Slot {
        let suffix_bits = 63 - self.prefix_bits;
        let bits = u128::from(tag & !INLINE) | (u128::from(self.upper[pos].load(Relaxed)) << 63);
        Slot {
            offset: ((bits >> suffix_bits) as u64) & ((1u64 << (28 + self.prefix_bits)) - 1),
            n_actions: (((bits >> 91) & 7) + 1) as u8,
            with_avg: (bits >> 94) != 0,
        }
    }

    #[inline]
    fn exception(&self, pos: usize, tag: u64) -> (u64, Slot) {
        self.exceptions[pos % EXCEPTION_LISTS].read().unwrap()[(tag - FIRST_EXCEPTION) as usize]
    }

    #[inline]
    fn matching(&self, pos: usize, tag: u64, key: u64, native: bool) -> Option<Slot> {
        if tag & INLINE == 0 {
            let (stored, slot) = self.exception(pos, tag);
            return (key == stored).then_some(slot);
        }
        if key & 1 != 0 && native && (tag & self.suffix_mask) == ((key >> 1) & self.suffix_mask) {
            return Some(self.unpack_inline(pos, tag));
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
            let tag = self.read_tag(pos);
            if tag == EMPTY {
                return None;
            }
            if let Some(s) = self.matching(pos, tag, key, region.contains(&pos)) {
                return Some(s);
            }
            pos = self.next(pos);
        }
        None
    }

    pub fn entry_at(&self, pos: usize) -> Option<(u64, Slot)> {
        let tag = self.read_tag(pos);
        if tag == EMPTY {
            return None;
        }
        if tag & INLINE == 0 {
            return Some(self.exception(pos, tag));
        }
        let prefix = ((pos as u128) << self.prefix_bits) / self.capacity() as u128;
        let key =
            ((prefix << (64 - self.prefix_bits)) as u64) | ((tag & self.suffix_mask) << 1) | 1;
        Some((key, self.unpack_inline(pos, tag)))
    }

    /// Ordinary inserts publish both parts with one release store. The rare
    /// overflow descriptor names a stable, append-only entry in a striped list.
    fn encode(&self, pos: usize, key: u64, slot: Slot, native: bool) -> u64 {
        if native
            && key & 1 != 0
            && (1..=8).contains(&slot.n_actions)
            && slot.offset < (1u64 << (28 + self.prefix_bits))
        {
            let suffix_bits = 63 - self.prefix_bits;
            let bits = u128::from((key >> 1) & self.suffix_mask)
                | (u128::from(slot.offset) << suffix_bits)
                | (u128::from(slot.n_actions - 1) << 91)
                | (u128::from(slot.with_avg) << 94);
            self.upper[pos].store((bits >> 63) as u32, Relaxed);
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
            let tag = loop {
                let tag = self.read_tag(pos);
                if tag != EMPTY {
                    break tag;
                }
                // No thread can skip WRITING, so two simultaneous inserts of
                // the same key cannot reserve separate slots after a CAS race.
                if self.tags[pos]
                    .compare_exchange(EMPTY, WRITING, Acquire, Relaxed)
                    .is_ok()
                {
                    let reserved = Reservation(&self.tags[pos]);
                    let slot = allocate()?;
                    reserved.publish(self.encode(pos, key, slot, region.contains(&pos)));
                    return Some(slot);
                }
            };
            if let Some(s) = self.matching(pos, tag, key, region.contains(&pos)) {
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
