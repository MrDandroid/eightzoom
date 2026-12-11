//! At an exclusive growth boundary both children use the parent's physical
//! home function. Their next routing bit comes from the opposite end of the
//! mixed hash. This lets an inline descriptor retain its encoding and the zero
//! child keep the original storage. An empty slot separates probe chains;
//! different workers compact only disjoint, complete chains.
use super::{Leaf, Slot, EMPTY, EXCEPTION_LISTS, FIRST_EXCEPTION, INLINE, WRITING};
use rayon::prelude::*;
use std::sync::atomic::Ordering::Relaxed;

type OldExceptions = [Vec<(u64, Slot)>; EXCEPTION_LISTS];

impl Leaf {
    pub(super) fn partition(&mut self, twin: &Leaf, bit: u64) -> Option<[usize; 2]> {
        debug_assert_eq!(self.capacity, twin.capacity);
        debug_assert_eq!(self.route_bits, twin.route_bits);
        debug_assert_eq!(self.route_prefix, twin.route_prefix);
        let cap = self.capacity;
        let first_empty =
            |from: usize| (from..cap).find(|&p| self.fields(p).0.load(Relaxed) == EMPTY);
        let first = first_empty(0)?;
        let mut bounds = vec![first];
        for start in (8192..cap).step_by(8192) {
            if start <= *bounds.last().unwrap() {
                continue;
            }
            let Some(next) = first_empty(start) else {
                break;
            };
            bounds.push(next);
        }
        bounds.push(first + cap);
        // Exception tags index per-position lists. Retire the old lists only
        // after publishing all new exceptional descriptors, including rare
        // native rows crossing a physically encoded prefix boundary.
        let old: OldExceptions =
            std::array::from_fn(|i| std::mem::take(self.exceptions[i].get_mut().unwrap()));
        Some(
            bounds
                .par_windows(2)
                .map(|b| {
                    let mut count = [0; 2];
                    self.move_span(twin, bit, &old, b[0]..b[1].min(cap), &mut count);
                    if b[1] > cap {
                        self.move_span(twin, bit, &old, 0..b[1] - cap, &mut count);
                    }
                    count
                })
                .reduce(|| [0; 2], |a, b| [a[0] + b[0], a[1] + b[1]]),
        )
    }

    fn move_span(
        &self,
        twin: &Leaf,
        bit: u64,
        old: &OldExceptions,
        span: std::ops::Range<usize>,
        count: &mut [usize; 2],
    ) {
        if span.is_empty() {
            return;
        }
        let p = self.prefix_bits.saturating_sub(self.route_bits);
        let boundary =
            |prefix: u128| (prefix * self.capacity as u128).div_ceil(1u128 << p) as usize;
        let mut prefix = ((span.start as u128) << p) / self.capacity as u128;
        let mut lo = boundary(prefix);
        let mut hi = boundary(prefix + 1);
        let mut high = self.route_prefix | ((prefix << (64 - self.prefix_bits)) as u64);
        for from in span {
            if from == hi {
                prefix += 1;
                lo = hi;
                hi = boundary(prefix + 1);
                high = self.route_prefix | ((prefix << (64 - self.prefix_bits)) as u64);
            }
            let (src, upper) = self.fields(from);
            let tag = src.load(Relaxed);
            if tag == EMPTY {
                continue;
            }
            debug_assert_ne!(tag, WRITING);
            let inline = tag & INLINE != 0;
            let key = if inline {
                high | (tag & self.suffix_mask) << 1 | 1
            } else {
                old[from % EXCEPTION_LISTS][(tag - FIRST_EXCEPTION) as usize].0
            };
            let side = usize::from(key & bit != 0);
            count[side] += 1;
            let dest = if side == 0 { self } else { twin };
            let local = key << self.route_bits;
            let mut to = (u128::from(local) * self.capacity as u128 >> 64) as usize;
            // Subsetting a probe chain cannot make it longer. The first free
            // destination lies at or before its original source in cyclic order.
            while to != from && dest.fields(to).0.load(Relaxed) != EMPTY {
                to = dest.next(to);
            }
            if side == 0 && from == to && inline {
                continue;
            }
            let (word, upper_to) = dest.fields(to);
            let new_tag = if inline && (lo..hi).contains(&to) {
                upper_to.store(upper.load(Relaxed), Relaxed);
                tag
            } else {
                let row = if inline {
                    self.unpack_inline(upper, tag)
                } else {
                    old[from % EXCEPTION_LISTS][(tag - FIRST_EXCEPTION) as usize].1
                };
                let native = if inline {
                    false
                } else {
                    self.location(key).1.contains(&to)
                };
                dest.encode(to, upper_to, key, row, native)
            };
            if side == 1 || from != to {
                src.store(EMPTY, Relaxed);
            }
            word.store(new_tag, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_wrapped_and_cross_stripe_clusters_with_exact_exceptions() {
        let cap = 32_771;
        let mut parent = Leaf::routed(cap, 0, 0);
        let twin = Leaf::routed(cap, 0, 0);
        let mut expected = Vec::new();
        for home in [0usize, 4094, 8190, 16381, 24570, cap - 14] {
            let first = ((home as u128) << 64).div_ceil(cap as u128) as u64;
            for i in 0..106u64 {
                let key = first + (i | 1);
                let row = Slot {
                    offset: ((2 + (i % 491)) << 46) | if i % 9 == 0 { 1 << 40 } else { i },
                    n_actions: 1 + (i % 9) as u8,
                    with_avg: i % 5 == 0,
                };
                assert_eq!(
                    parent.get_or_insert_matching(key, |r| r == row, || Some(row)),
                    Some(row)
                );
                expected.push((key, row));
            }
        }
        let n = parent.partition(&twin, 2).unwrap();
        assert_eq!(n[0] + n[1], expected.len());
        let mut actual: Vec<_> = [&parent, &twin]
            .into_iter()
            .flat_map(|leaf| (0..cap).filter_map(|i| leaf.entry_at(i)))
            .collect();
        let key = |x: &(u64, Slot)| (x.0, x.1.offset, x.1.n_actions, x.1.with_avg);
        expected.sort_unstable_by_key(key);
        actual.sort_unstable_by_key(key);
        assert_eq!(actual, expected);
        for (k, row) in expected {
            let leaf = if k & 2 == 0 { &parent } else { &twin };
            assert_eq!(leaf.find_matching(k, |s| s == row), Some(row));
        }
    }
}
