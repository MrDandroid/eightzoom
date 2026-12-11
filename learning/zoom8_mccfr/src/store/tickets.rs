//! Monotone row/offset reservations for the resident V7 store.
//! The public checkpoint contains absolute counts and offsets as before.
use super::PackedStore;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::sync::OnceLock;

const ONE_ROW: u64 = 1 << 32;
const MAX_CELLS: u64 = 16;
const MAX_ROWS: u64 = 1 << 26;
const LANES: usize = 16;
const GROUPS: usize = 16;
const _: () = assert!(LANES <= 32);
static NEXT_WORKER: AtomicUsize = AtomicUsize::new(0);
thread_local! { static WORKER: usize = NEXT_WORKER.fetch_add(1, Relaxed); }
#[cfg(test)]
thread_local! { static COUNT_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

#[repr(align(128))]
struct Cursor(AtomicU64);

// The first caller starts its own reservation immediately. Only requests
// posted while it is busy join the second reservation. Swapping the mask
// back to zero elects a fresh leader independently of distributing results.
// No quorum, allocation of spare offsets, or unbounded drain loop.
struct Group {
    pending: Cursor, // high half = cells, low half = occupied lane bits
    slots: [Cursor; LANES], // 0 idle, 1..=16 requested cells, otherwise reply
}

impl Group {
    fn new() -> Self {
        Self {
            pending: Cursor(AtomicU64::new(0)),
            slots: std::array::from_fn(|_| Cursor(AtomicU64::new(0))),
        }
    }

    fn claim(&self, tickets: &Tickets, s: &PackedStore, lane: usize, len: u64) -> Option<u64> {
        let slot = &self.slots[lane].0;
        // Worker IDs can alias across pools. A busy lane never blocks an
        // unrelated caller and cannot be reused until its owner has read it.
        if slot.compare_exchange(0, len, Acquire, Relaxed).is_err() {
            return tickets.claim_one(s, len);
        }
        // The exclusive slot prevents duplicate bits. Release publishes the
        // length, and the leader's acquire swap observes every prior post.
        let request = (len << 32) | (1 << lane);
        if self.pending.0.fetch_add(request, AcqRel) != 0 {
            return self.result(lane);
        }
        let own = tickets.claim_one(s, len);
        let others = self.pending.0.swap(0, Acquire) - request;
        slot.store(0, Release);
        if others != 0 {
            self.fulfill(tickets, s, others as u32, others >> 32);
        }
        own
    }

    fn result(&self, lane: usize) -> Option<u64> {
        let slot = &self.slots[lane].0;
        let mut spins = 0;
        loop {
            let reply = slot.load(Acquire);
            if reply > MAX_CELLS {
                slot.store(0, Release);
                return (reply != u64::MAX).then_some(reply - (MAX_CELLS + 1));
            }
            if spins < 64 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }

    fn fulfill(&self, tickets: &Tickets, s: &PackedStore, mut mask: u32, cells: u64) {
        let i = tickets.active.load(Acquire);
        let seg = tickets.segments[i].wait();
        if seg.limit != 0 {
            let count = u64::from(mask.count_ones());
            let old = seg.cursor.0.fetch_add(count * ONE_ROW + cells, Relaxed);
            let ordinal = old >> 32;
            let mut offset = seg.used + u64::from(old as u32);
            // Only lengths in the valid prefix contribute to the next
            // segment's absolute base. No cursor rollback, even on a split.
            for j in ordinal..(ordinal + count).min(seg.limit) {
                let slot = &self.slots[mask.trailing_zeros() as usize].0;
                mask &= mask - 1;
                let len = slot.load(Relaxed);
                let rows = seg.rows + j + 1;
                s.note_usage(rows, offset + len);
                if j + 1 == seg.limit {
                    tickets.publish(s, i + 1, rows, offset + len);
                }
                slot.store(offset + MAX_CELLS + 1, Release);
                offset += len;
            }
        }
        // Terminal capacity and the rare suffix crossing a boundary use the
        // ordinary exact path. A rejected long row need not reject short ones.
        while mask != 0 {
            let slot = &self.slots[mask.trailing_zeros() as usize].0;
            mask &= mask - 1;
            let answer = tickets.claim_one(s, slot.load(Relaxed));
            slot.store(answer.map_or(u64::MAX, |offset| offset + MAX_CELLS + 1), Release);
        }
    }
}

struct Segment {
    rows: u64,
    used: u64,
    limit: u64,
    cursor: Cursor,
}

pub(super) struct Tickets {
    active: AtomicUsize,
    // Smallest index guard percentage proved safe for every reservation in
    // the published segment. Values above 100 force the ordinary checks.
    min_safe_guard_pct: AtomicUsize,
    max_rows: u64,
    segments: Box<[OnceLock<Segment>]>,
    groups: Option<Box<[Group]>>,
}

impl Tickets {
    pub(super) fn new(s: &PackedStore, max_rows: u64, count: usize) -> Self {
        let combine = match std::env::var("ZOOM8_COMBINE_CLAIMS").as_deref() {
            Ok("0") | Err(std::env::VarError::NotPresent) => false,
            Ok("1") => true,
            _ => panic!("ZOOM8_COMBINE_CLAIMS must be 0 or 1"),
        };
        Self::with_combining(s, max_rows, count, combine)
    }

    fn with_combining(s: &PackedStore, max_rows: u64, count: usize, combine: bool) -> Self {
        assert!((1..=MAX_ROWS).contains(&max_rows));
        let pool = Self {
            active: AtomicUsize::new(0),
            min_safe_guard_pct: AtomicUsize::new(101),
            max_rows,
            segments: (0..=count).map(|_| OnceLock::new()).collect(),
            groups: combine.then(|| (0..GROUPS).map(|_| Group::new()).collect()),
        };
        pool.publish(s, 0, s.alloc.rows.load(Relaxed), s.alloc.used.load(Relaxed));
        pool
    }

    // Publish only from the last valid ticket, never from the live cursor:
    // later contenders can have incremented it before they notice rollover.
    fn publish(&self, s: &PackedStore, i: usize, rows: u64, used: u64) {
        // In growable tables the next exclusive resize usually arrives before
        // the training guard. Keep the segment provably safe throughout that
        // window. Close to a guard the exact allocator can still issue short
        // rows through equality and the node guard observes actual crossings.
        let (index_limit, cell_limit) = if s.index.is_online() {
            ((s.index.capacity() * s.ticket_guard_pct / 100) as u64, s.capacity as u64 * 4 / 5)
        } else {
            ((s.index.capacity() * 17 / 20) as u64, s.capacity as u64)
        };
        let limit = if i + 1 == self.segments.len() { 0 } else {
            self.max_rows.min(index_limit.saturating_sub(rows))
                .min(cell_limit.saturating_sub(used) / MAX_CELLS)
        };
        if limit == 0 {
            // End the fast path permanently. Only the original bounded
            // allocator may issue subsequent addresses, including short rows.
            s.alloc.rows.store(rows, Relaxed);
            s.alloc.used.store(used, Relaxed);
        }
        // This bound covers ALL workers, including combined reservations. It
        // uses the reserved prefix, never the live cursor's rollover overshoot.
        // Equality with a stop line is legal. The bounded tail has no segment
        // ceiling, so it must go through the previous checks.
        self.publish_proof(s, rows, used, limit);
        let next = Segment { rows, used, limit, cursor: Cursor(AtomicU64::new(0)) };
        // Announce the new index first. Readers wait on this OnceLock;
        // after observing its publication they cannot revisit the old cursor.
        self.active.fetch_max(i, Release);
        assert!(self.segments[i].set(next).is_ok());
    }

    fn publish_proof(&self, s: &PackedStore, rows: u64, used: u64, remaining: u64) {
        let guard_pct = if remaining != 0 && used + remaining * MAX_CELLS <= s.capacity as u64 * 4 / 5 {
            ((u128::from(rows + remaining) * 100).div_ceil(s.index.capacity() as u128)) as usize
        } else {
            101
        };
        self.min_safe_guard_pct.store(guard_pct, Release);
    }

    // Called with all allocators joined. Count only unissued tickets at
    // maximum width; previously issued rows and their offsets are unchanged.
    pub(super) fn refresh_proof(&mut self, s: &PackedStore, rows: u64, used: u64) {
        let segment = self.segments[*self.active.get_mut()].wait();
        let remaining = segment.rows + segment.limit - rows;
        debug_assert!(remaining > 0);
        self.publish_proof(s, rows, used, remaining);
    }

    #[inline]
    pub(super) fn below_training_limits(&self, pct: usize) -> bool {
        pct.min(100) >= self.min_safe_guard_pct.load(Acquire)
    }

    pub(super) fn terminal(&self) -> bool {
        self.segments[self.active.load(Acquire)].wait().limit == 0
    }

    /// All workers have joined. The bounded allocator owns the exact
    /// published counters, so old segment slots can be reused in place.
    pub(super) fn restart(&mut self, s: &PackedStore) {
        let last = *self.active.get_mut();
        debug_assert_eq!(self.segments[last].wait().limit, 0);
        for entry in &mut self.segments[..=last] {
            entry.take();
        }
        *self.active.get_mut() = 0;
        self.publish(s, 0, s.alloc.rows.load(Relaxed), s.alloc.used.load(Relaxed));
    }

    #[inline]
    pub(super) fn claim(&self, s: &PackedStore, len: u64) -> Option<u64> {
        debug_assert!((1..=MAX_CELLS).contains(&len));
        if let Some(groups) = &self.groups {
            let id = rayon::current_thread_index().unwrap_or_else(|| WORKER.with(|&id| id));
            return groups[id / LANES % GROUPS].claim(self, s, id % LANES, len);
        }
        self.claim_one(s, len)
    }

    #[inline]
    fn claim_one(&self, s: &PackedStore, len: u64) -> Option<u64> {
        let mut i = self.active.load(Acquire);
        loop {
            let seg = self.segments[i].wait();
            if seg.limit == 0 { return s.claim_bounded(len); }
            // At most 2^26 valid tickets x 16 cells = 2^30 slots. Each
            // outstanding request can contribute at most one stale ticket
            // plus a retry from a split group. Even Linux's maximum thread
            // count cannot carry into the upper half. No ticket is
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
        #[cfg(test)]
        COUNT_READS.with(|count| count.set(count.get() + 1));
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
    fn online_large_segment_avoids_live_counter_reads_between_half_full_and_guard() {
        let mut store = Store::with_online_packed_index(128_000, 2_100);
        let cap = store.index_capacity();
        let start = cap * 53 / 100;
        for key in 0..start {
            store.infoset(key as u64, 0, 1, 169, false);
        }
        store.enable_parallel_claims();
        let before = COUNT_READS.with(|c| c.get());
        for key in start..cap * 65 / 100 {
            assert!(!store.past_training_limit(65));
            assert_eq!(store.infoset(key as u64, 0, 1, 169, false).offset, key as u64);
        }
        assert_eq!(COUNT_READS.with(|c| c.get()), before);
        for i in 0..12 {
            let count = cap * 65 / 100 + i;
            for pct in 1..=80 {
                assert_eq!(store.past_training_limit(pct), count > cap * pct / 100);
            }
            assert_eq!(store.infoset(count as u64, 0, 1, 169, false).offset, count as u64);
        }
    }

    #[test]
    fn online_growth_rechecks_the_still_active_segment_ceiling() {
        let mut store = Store::with_online_packed_index(128_000, 2_100);
        let cap = store.index_capacity();
        for i in 0..cap * 53 / 100 {
            store.infoset(i as u64, 0, 1, 169, false);
        }
        store.enable_parallel_claims();
        let peak = store.online_index_plan_for_key(2).unwrap();
        store.grow_online_index(&peak).unwrap();
        assert_eq!(store.index_capacity(), cap + peak.added_capacity);
        if peak.generations == 0 { assert_eq!(store.index_capacity(), cap * 2); }
        let before = COUNT_READS.with(|c| c.get());
        assert!(!store.past_training_limit(40));
        assert_eq!(COUNT_READS.with(|c| c.get()), before);
        let k = cap * 53 / 100;
        assert_eq!(store.infoset(k as u64, 0, 1, 169, false).offset, k as u64);
    }

    #[test]
    fn requested_online_guard_and_short_cell_tail_match_exact_limits() {
        for pct in [1, 37, 60, 65, 80] {
            let mut store = Store::with_online_packed_index(128_000, 2_100);
            store.enable_parallel_claims_with_guard(pct);
            let end = store.index_capacity() * pct / 100;
            let before = COUNT_READS.with(|c| c.get());
            for i in 0..end {
                assert!(!store.past_training_limit(pct));
                store.infoset(i as u64, 0, 1, 169, false);
            }
            assert_eq!(COUNT_READS.with(|c| c.get()), before);
            assert!(!store.past_training_limit(pct));
            store.infoset(end as u64, 0, 1, 169, false);
            assert!(store.past_training_limit(pct));
        }
        let mut store = Store::with_online_packed_index(1024, 2_100);
        store.restore_packed_bytes(0, &vec![0; 754 * 4]);
        store.enable_parallel_claims();
        let before = COUNT_READS.with(|c| c.get());
        for offset in 754..801 {
            assert!(!store.past_training_limit(65));
            assert_eq!(store.infoset(offset, 0, 1, 169, false).offset, offset);
        }
        assert_eq!(COUNT_READS.with(|c| c.get()), before);
        for offset in 801..825 {
            assert_eq!(store.past_training_limit(65), offset > 819);
            assert_eq!(store.infoset(offset, 0, 1, 169, false).offset, offset);
        }
    }

    #[test]
    fn online_growth_rearms_the_terminal_allocator_without_reusing_a_cell() {
        let mut store = Store::with_online_packed_index(16, 1000);
        store.enable_parallel_claims();
        let (first, _) = store.try_packed_infoset_status(10, 2, 8, true).unwrap();
        assert_eq!(first.offset, 0);
        assert!(store.past_training_limit(70));
        let Backend::Packed(p) = &store.0 else {
            unreachable!()
        };
        assert!(p.tickets.as_ref().unwrap().terminal());
        store.grow_arena(4096).unwrap();
        let Backend::Packed(p) = &store.0 else {
            unreachable!()
        };
        assert!(!p.tickets.as_ref().unwrap().terminal());
        assert!(!store.past_training_limit(70));
        let (next, _) = store.try_packed_infoset_status(11, 2, 8, true).unwrap();
        assert_eq!(next.offset, 16);
        assert_eq!(store.lookup(10, 2).unwrap().offset, 0);
        assert_eq!((store.infosets(), store.used_slots()), (2, 32));
    }

    #[test]
    fn safe_segment_skips_exact_counts_even_after_half_full() {
        let mut store = Store::with_packed_index(32_000, 2_000);
        let rows = store.index_capacity() * 56 / 100;
        for i in 0..rows {
            store.infoset(i as u64, 0, 1, 169, false);
        }
        let Backend::Packed(p) = &mut store.0 else { unreachable!() };
        assert!(p.near_limit.load(Acquire));
        p.tickets = Some(Tickets::with_combining(p, 8, 200, false));
        let before = COUNT_READS.with(|c| c.get());
        for pct in [57, 60, 65, 80] {
            assert!(!store.past_training_limit(pct));
        }
        assert_eq!(COUNT_READS.with(|c| c.get()) - before, 0);
        assert!(store.past_training_limit(55));
    }

    #[test]
    fn restored_segment_and_bounded_tail_use_strict_stop_lines() {
        for (restored, tail) in [(799, false), (800, true), (801, false)] {
            let mut store = Store::with_packed_index(1000, 1000);
            store.restore_packed_bytes(0, &vec![0; restored * 4]);
            let Backend::Packed(p) = &mut store.0 else { unreachable!() };
            p.tickets = Some(Tickets::with_combining(p, 1, usize::from(!tail), false));
            for i in 0..4 {
                assert_eq!(store.past_training_limit(65), restored + i > 800);
                store.infoset(i as u64, 0, 1, 169, false);
            }
        }
    }

    #[test]
    fn twenty_workers_reuse_and_update_rows_across_safe_segments() {
        let mut store = Store::with_packed_index(64_000, 4200);
        let prefix = (store.index_capacity() * 56 / 100) as u64;
        for key in 0..prefix {
            store.infoset(key, 0, 2, 169, true);
        }
        let Backend::Packed(p) = &mut store.0 else { unreachable!() };
        assert!(p.near_limit.load(Acquire));
        p.tickets = Some(Tickets::with_combining(p, 7, 100, true));
        let barrier = Barrier::new(20);
        std::thread::scope(|scope| {
            for worker in 0..20 {
                let (store, barrier) = (&store, &barrier);
                scope.spawn(move || {
                    barrier.wait();
                    let reads_before = COUNT_READS.with(|c| c.get());
                    for i in 0..10 {
                        let id = worker * 10 + i;
                        for (key, is_new) in [(id, false), (prefix + id, true), (prefix + id, false)] {
                            assert!(!store.past_training_limit(65));
                            let (slot, inserted) = store.try_packed_infoset_status(key, 0, 2, true).unwrap();
                            assert_eq!(inserted, is_new);
                            store.add_regret(slot, 0, 3.0);
                            store.bump_avg(slot, 1);
                        }
                    }
                    assert_eq!(COUNT_READS.with(|c| c.get()), reads_before);
                });
            }
        });
        assert_eq!(store.infosets() as u64, prefix + 200);
        assert_eq!(store.used_slots(), 4 * (prefix + 200));
        for i in 0..200 {
            for (key, updates) in [(i, 1), (prefix + i, 2)] {
                let slot = store.lookup_shaped(key, 0, 2, true).unwrap();
                assert_eq!(store.regrets(slot).at(0).load(Relaxed), 3 * updates);
                assert_eq!(store.avg(slot).at(1).load(Relaxed), updates);
            }
        }
    }

    #[test]
    fn concurrent_guard_never_misses_a_crossed_row_or_cell_limit() {
        let workers = rayon::ThreadPoolBuilder::new().num_threads(20).build().unwrap();
        for (capacity, max_infosets) in [(64_000, 1000), (4000, 6000)] {
            for combine in [false, true] {
                let mut store = Store::with_packed_index(capacity, max_infosets);
                let row_limit = store.index_capacity() * 65 / 100;
                let cell_limit = capacity * 4 / 5;
                // One cell per row makes the exact crossing predictable, while
                // which worker gets its reservation first remains unrestricted.
                let boundary = row_limit.min(cell_limit);
                let prefix = boundary - 60;
                for k in 0..prefix {
                    store.infoset(k as u64, 0, 1, 169, false);
                }
                let Backend::Packed(p) = &mut store.0 else { unreachable!() };
                p.tickets = Some(Tickets::with_combining(p, 7, 100, combine));
                let exact = || store.used_slots() > cell_limit as u64 || store.infosets() > row_limit;
                let check = || {
                    let before = exact();
                    let observed = store.past_training_limit(65);
                    let after = exact();
                    assert!(!before || observed);
                    assert!(!observed || after);
                };
                workers.broadcast(|worker| {
                    for j in 0..3 {
                        store.infoset((prefix + worker.index() * 3 + j) as u64, 0, 1, 169, false);
                        check();
                    }
                });
                assert_eq!(store.infosets(), boundary);
                assert!(!store.past_training_limit(65));
                workers.broadcast(|worker| {
                    for j in 0..8 {
                        check();
                        store.infoset((boundary + worker.index() * 8 + j) as u64, 0, 1, 169, false);
                        assert!(store.past_training_limit(65));
                    }
                });
                assert_eq!(store.infosets(), boundary + 160);
                assert_eq!(store.used_slots(), (boundary + 160) as u64);
            }
        }
    }

    #[test]
    fn combined_requests_split_exactly_at_rollover_and_bounded_tail() {
        let store = Store::with_packed_index(36, 100);
        let Backend::Packed(p) = &store.0 else { unreachable!() };
        let tickets = Tickets::with_combining(p, 2, 1, true);
        assert_eq!(tickets.claim(p, 3), Some(0));
        let group = &tickets.groups.as_ref().unwrap()[0];
        // One ticket remains. Remaining requests must use the bounded
        // allocator, including a short request after a failed long one.
        for (lane, len) in [16, 14, 8, 3].into_iter().enumerate() {
            group.slots[lane].0.store(len, Relaxed);
        }
        group.fulfill(&tickets, p, 0b1111, 41);
        assert_eq!(group.result(0), Some(3));
        assert_eq!(group.result(1), Some(19));
        assert_eq!(group.result(2), None);
        assert_eq!(group.result(3), Some(33));
        assert_eq!(tickets.counts(p), (4, 36));
        assert_eq!(tickets.claim(p, 1), None);
    }

    #[test]
    fn combined_claims_are_contiguous_with_competing_lane_owners() {
        let store = Store::with_packed_index(1_000_000, 100_000);
        let Backend::Packed(p) = &store.0 else { unreachable!() };
        let tickets = Tickets::with_combining(p, 7, 6000, true);
        let group = &tickets.groups.as_ref().unwrap()[0];
        let ready = Barrier::new(24);
        let mut rows = std::thread::scope(|scope| {
            let workers: Vec<_> = (0..24).map(|t| {
                let (ready, tickets) = (&ready, &tickets);
                scope.spawn(move || {
                    ready.wait();
                    (0..1500).map(|i| {
                        let len = 1 + ((i + t) % 16) as u64;
                        let offset = group.claim(tickets, p, t % 8, len).unwrap();
                        assert!(tickets.counts(p).1 >= offset + len);
                        (offset, len)
                    }).collect::<Vec<_>>()
                })
            }).collect();
            workers.into_iter().flat_map(|h| h.join().unwrap()).collect::<Vec<_>>()
        });
        rows.sort_unstable();
        let mut end = 0;
        for (offset, len) in rows {
            assert_eq!(offset, end);
            end += len;
        }
        assert_eq!(tickets.counts(p), (36_000, end));
    }

    #[test]
    fn short_segments_race_without_holes_and_fall_back_exactly() {
        check_short_segments(false);
        check_short_segments(true);
    }

    fn check_short_segments(combine: bool) {
        let mut store = Store::with_packed_index(310_000, 125_000);
        let Backend::Packed(p) = &mut store.0 else { unreachable!() };
        p.tickets = Some(Tickets::with_combining(p, 19, 700, combine));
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
            for pct in [1, 45, 59, 60, 64, 65, 80] {
                assert_eq!(a.past_training_limit(pct), b.past_training_limit(pct));
            }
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
