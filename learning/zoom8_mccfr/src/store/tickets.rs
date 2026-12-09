//! Monotone row/offset reservations for the resident V7 store.
//! The public checkpoint contains absolute counts and offsets as before.
use super::PackedStore;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::OnceLock;

const ONE_ROW: u64 = 1 << 32;
const MAX_CELLS: u64 = 16;
const MAX_ROWS: u64 = 1 << 26;

#[repr(align(128))]
struct Cursor(AtomicU64);

struct Segment {
    rows: u64,
    used: u64,
    limit: u64,
    cursor: Cursor,
}

pub(super) struct Tickets {
    active: AtomicUsize,
    max_rows: u64,
    segments: Box<[OnceLock<Segment>]>,
}

impl Tickets {
    pub(super) fn new(s: &PackedStore, max_rows: u64, count: usize) -> Self {
        assert!((1..=MAX_ROWS).contains(&max_rows));
        let pool = Self {
            active: AtomicUsize::new(0),
            max_rows,
            segments: (0..=count).map(|_| OnceLock::new()).collect(),
        };
        pool.publish(s, 0, s.alloc.rows.load(Relaxed), s.alloc.used.load(Relaxed));
        pool
    }

    // Publish only from the last valid ticket, never from the live cursor:
    // later contenders can have incremented it before they notice rollover.
    fn publish(&self, s: &PackedStore, i: usize, rows: u64, used: u64) {
        let index_limit = (s.index.capacity() * 17 / 20) as u64;
        let limit = if i + 1 == self.segments.len() { 0 } else {
            self.max_rows.min(index_limit.saturating_sub(rows))
                .min((s.capacity as u64 - used) / MAX_CELLS)
        };
        if limit == 0 {
            // End the fast path permanently. Only the original bounded
            // allocator may issue subsequent addresses, including short rows.
            s.alloc.rows.store(rows, Relaxed);
            s.alloc.used.store(used, Relaxed);
        }
        let next = Segment { rows, used, limit, cursor: Cursor(AtomicU64::new(0)) };
        // Announce the new index first. Readers wait on this OnceLock;
        // after observing its publication they cannot revisit the old cursor.
        self.active.fetch_max(i, Release);
        assert!(self.segments[i].set(next).is_ok());
    }

    #[inline]
    pub(super) fn claim(&self, s: &PackedStore, len: u64) -> Option<u64> {
        debug_assert!((1..=MAX_CELLS).contains(&len));
        let mut i = self.active.load(Acquire);
        loop {
            let seg = self.segments[i].wait();
            if seg.limit == 0 { return s.claim_bounded(len); }
            // At most 2^26 valid tickets x 16 cells = 2^30 slots. Each
            // concurrent worker can issue at most one stale ticket per
            // segment before waiting for its successor. Even Linux's maximum
            // thread count cannot carry into the upper half. No ticket is
            // rolled back; only the valid prefix ever publishes addresses.
            let old = seg.cursor.0.fetch_add(ONE_ROW + len, Relaxed);
            let ordinal = old >> 32;
            if ordinal >= seg.limit {
                i += 1;
                continue;
            }
            let offset = seg.used + u64::from(old as u32);
            let rows = seg.rows + ordinal + 1;
            s.note_usage(rows, offset + len);
            if ordinal + 1 == seg.limit {
                self.publish(s, i + 1, rows, offset + len);
            }
            return Some(offset);
        }
    }

    #[inline]
    pub(super) fn counts(&self, s: &PackedStore) -> (u64, u64) {
        let mut i = self.active.load(Acquire);
        loop {
            let seg = self.segments[i].wait();
            if seg.limit == 0 {
                return (s.alloc.rows.load(Relaxed), s.alloc.used.load(Relaxed));
            }
            let x = seg.cursor.0.load(Relaxed);
            if x >> 32 < seg.limit {
                return (seg.rows + (x >> 32), seg.used + u64::from(x as u32));
            }
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{Backend,Store};
    use std::sync::Barrier;
    use rayon::prelude::*;

    #[test]
    fn short_segments_race_without_holes_and_fall_back_exactly() {
        let mut store = Store::with_packed_index(310_000, 125_000);
        let Backend::Packed(p) = &mut store.0 else { unreachable!() };
        p.tickets = Some(Tickets::new(p, 19, 700));
        let ready = Barrier::new(24);
        std::thread::scope(|s| {
            for t in 0..24 {
                let (st, b) = (&store, &ready);
                s.spawn(move || {
                    b.wait();
                    for i in 0..2400 {
                        let k = i * 24 + t;
                        let _ = st.try_infoset(k, 7, 1 + (k % 8) as usize, 169, k % 3 == 0);
                        if i % 7 == 0 {
                            assert!(st.used_slots() <= st.capacity() as u64);
                            assert!(st.infosets() <= 57600);
                        }
                    }
                });
            }
        });
        let rows = store.entries();
        assert!(store.is_full());
        assert_eq!(rows.len(), store.infosets());
        let mut cursor = 0;
        for (_, row) in rows {
            assert_eq!(row.offset, cursor);
            cursor += u64::from(row.n_actions) * (1 + u64::from(row.with_avg));
        }
        assert_eq!(cursor,store.used_slots());
        assert!(cursor <= 310000 && cursor+16 > 310000);
        assert!(store.past_training_limit(65));
    }

    #[test]
    fn restored_prefix_and_serial_layout_match_at_every_boundary() {
        let a = Store::with_packed_index(120_000, 15000);
        let mut b = Store::with_packed_index(120_000, 15000);
        for k in 0..301 { a.infoset(k, 1, 4, 169, true); }
        b.restore_checkpoint_rows(a.entries().into_par_iter().map(Ok)).unwrap();
        b.set_arena_prefix(0,&vec![0;a.used_slots() as usize]);
        let Backend::Packed(p) = &mut b.0 else { unreachable!() };
        p.tickets = Some(Tickets::new(p, 31, 2000));
        for k in 0..20000 {
            let n = if k<301 {4} else {1+(k%8) as usize};
            let avg = k<301 || k%2==0;
            assert_eq!(a.try_infoset(k,1,n,169,avg),b.try_infoset(k,1,n,169,avg));
            assert_eq!((a.infosets(),a.used_slots()),(b.infosets(),b.used_slots()));
            assert_eq!(a.past_training_limit(65),b.past_training_limit(65));
        }
        assert_eq!(a.entries(),b.entries());
    }

    #[test]
    fn segment_budgets_both_limits_and_never_reserves_padding() {
        let mut st = Store::with_packed_index(128, 50);
        st.enable_parallel_claims();
        for k in 0..8 {
            assert_eq!(st.infoset(k,3,8,169,true).offset,16*k);
            assert_eq!(st.used_slots(),16*(k+1));
        }
        assert!(st.try_infoset(8,3,1,169,false).is_none());
        assert_eq!((st.used_slots(),st.infosets()),(128,8));
        assert_eq!(st.lookup(7,3).unwrap().offset,112);
    }
}
