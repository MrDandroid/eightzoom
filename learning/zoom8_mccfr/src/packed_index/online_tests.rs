use super::PackedIndex;
use blueprint::store::Slot;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn steadier_splits_across_multiple_generations_preserve_every_row() {
    let width = 1024;
    let batch = 32;
    let rows = 64 * width;
    let mut counts = Vec::new();
    for paced in [false, true] {
        let mut ix = PackedIndex::with_leaf_limit(16 * width, width);
        if paced {
            ix.enable_paced_growth();
        }
        let mut splits = Vec::new();
        for start in (0..rows).step_by(batch) {
            let min_capacity = (start + 2 * batch) * 100 / 65;
            let plan = ix.growth_plan_covering(batch, min_capacity);
            splits.push(plan.splits);
            if plan.splits > 0 {
                ix.grow_online(&plan).unwrap();
            }
            for i in start..start + batch {
                let (k, row) = record(i);
                assert_eq!(
                    ix.get_or_insert_matching(k, |s| s == row, || Some(row)),
                    Some(row)
                );
            }
        }
        assert!(ix.capacity() >= 100 * width);
        assert_eq!(
            (0..ix.table_len()).filter_map(|i| ix.entry_at(i)).count(),
            rows
        );
        for i in 0..rows {
            let (k, row) = record(i);
            assert_eq!(ix.find_matching(k, |s| s == row), Some(row));
        }
        counts.push(
            splits
                .windows(4)
                .map(|w| w.iter().sum::<usize>())
                .max()
                .unwrap(),
        );
    }
    assert_eq!(
        counts[1], 1,
        "spread out steady arrivals after every generation"
    );
    assert!(
        counts[0] > counts[1],
        "the released schedule must reproduce a burst"
    );
}

#[test]
fn paced_growth_spaces_soft_splits_by_distinct_new_rows() {
    let width = 512;
    let mut ix = PackedIndex::with_leaf_limit(16 * width, width);
    ix.enable_paced_growth();
    let put = |ix: &PackedIndex, i| {
        let (key, row) = record(i);
        assert_eq!(
            ix.get_or_insert_matching(key, |s| s == row, || Some(row)),
            Some(row)
        );
    };
    let warmed = 3520;
    for i in 0..warmed {
        put(&ix, i);
    }
    let first = ix.growth_plan(16);
    assert_eq!(
        first.splits, 1,
        "begin before a wave of equal-age leaves reaches 55%"
    );
    ix.grow_online(&first).unwrap();
    for i in 0..warmed {
        put(&ix, i);
    }
    assert_eq!(
        ix.growth_plan(16).splits,
        0,
        "repeated reads must not spend a split"
    );
    for i in warmed..warmed + width / 4 - 1 {
        put(&ix, i);
    }
    assert_eq!(
        ix.growth_plan(16).splits,
        0,
        "no adjacent soft split without enough new rows"
    );
    put(&ix, warmed + width / 4 - 1);
    assert_eq!(ix.growth_plan(16).splits, 1);
    let next = ix.growth_plan(16);
    ix.grow_online(&next).unwrap();
    // Required global admission can still act during cooldown.
    let cap = ix.capacity();
    assert!(ix.growth_plan_covering(1, cap + width).splits > 0);
    for i in 0..warmed + width / 4 {
        let (k, s) = record(i);
        assert_eq!(ix.find_matching(k, |x| x == s), Some(s));
    }
}

#[test]
fn paced_growth_services_a_locally_pressured_leaf_even_during_cooldown() {
    let width = 512;
    let mut ix = PackedIndex::with_leaf_limit(16 * width, width);
    ix.enable_paced_growth();
    let put = |ix: &PackedIndex, i| {
        let (k, s) = record(i);
        assert_eq!(
            ix.get_or_insert_matching(k, |v| v == s, || Some(s)),
            Some(s)
        );
    };
    // 68% on each original leaf. One soft split cannot split both 8 and 9.
    for i in 0..5570 {
        put(&ix, i);
    }
    let first = ix.growth_plan(16);
    assert_eq!(first.splits, 1);
    ix.grow_online(&first).unwrap();
    assert_eq!(ix.growth_plan(16).splits, 0);
    for prefix in [8, 9] {
        for i in (100_000..)
            .filter(|&i| record(i).0 >> 60 == prefix)
            .take(16)
        {
            put(&ix, i);
        }
    }
    assert_eq!(ix.growth_plan(16).splits, 1);
}

fn record(i: usize) -> (u64, Slot) {
    let key = (i as u64).wrapping_mul(0x9e3779b97f4a7c15) | 1;
    (
        key,
        Slot {
            offset: ((1 + i as u64 % 511) << 46) | i as u64,
            n_actions: (1 + i % 8) as u8,
            with_avg: i % 3 == 0,
        },
    )
}

#[test]
fn all_workers_share_the_same_keys_across_successive_splits() {
    let mut ix = PackedIndex::new_online(8192);
    let fresh = AtomicUsize::new(0);
    for pass in 0..4 {
        std::thread::scope(|scope| {
            for worker in 0..20 {
                let (ix, fresh) = (&ix, &fresh);
                scope.spawn(move || {
                    for n in 0..2400 {
                        let i = (n + 37 * worker) % 2400;
                        let (key, row) = record(i);
                        assert_eq!(
                            ix.get_or_insert_matching(
                                key,
                                |s| s.offset >> 46 == row.offset >> 46,
                                || {
                                    fresh.fetch_add(1, Ordering::Relaxed);
                                    Some(row)
                                }
                            ),
                            Some(row)
                        );
                    }
                });
            }
        });
        assert_eq!(fresh.load(Ordering::Relaxed), 2400);
        let mut restored: Vec<_> = (0..ix.table_len()).filter_map(|i| ix.entry_at(i)).collect();
        restored.sort_by_key(|e| e.0);
        let mut expected: Vec<_> = (0..2400).map(record).collect();
        expected.sort_by_key(|e| e.0);
        assert_eq!(restored, expected);
        if pass < 3 {
            let plan = ix.growth_plan_for_key(record(149).0);
            assert_eq!(plan.splits, 1);
            assert!(plan.peak_bytes > 0);
            ix.grow_online(&plan).unwrap();
            assert!(ix.grow_online(&plan).is_err());
        }
    }
}

#[test]
fn dense_collisions_preserve_overflow_legacy_and_distinct_tags_on_restore() {
    // The cluster occupies one probe region in one tiny leaf. Deliberately
    // overflow it, including many descriptors with the same 64-bit key.
    let mut ix = PackedIndex::with_leaf_limit(256, 64);
    let mut rows = Vec::new();
    for i in 0..400 {
        let k = if i < 130 { 3 } else { 2 * i as u64 + 1 };
        let tag = if i == 350 { 0 } else { i as u64 + 1 };
        let s = Slot {
            offset: ((1u64 << 37) + i as u64) | tag << 46,
            n_actions: 3,
            with_avg: i % 2 == 0,
        };
        assert_eq!(
            ix.get_or_insert_matching(k, |s| s.offset >> 46 == tag, || Some(s)),
            Some(s)
        );
        rows.push((k, s));
    }
    assert!(ix.table_len() > ix.capacity());
    let (lk, legacy) = rows[350];
    assert!(ix.bind_legacy(lk, legacy, 371));
    rows[350].1.offset |= 371 << 46;
    assert!(!ix.bind_legacy(lk, legacy, 371));
    let by_identity = |(k, s): &(u64, Slot)| (*k, s.offset);
    rows.sort_by_key(by_identity);
    for _ in 0..3 {
        let plan = ix.growth_plan(30);
        assert!(plan.splits >= 1);
        assert_eq!(plan.within_peak(0).splits, 0);
        ix.grow_online(&plan).unwrap();
        let mut raw: Vec<_> = (0..ix.table_len()).filter_map(|i| ix.entry_at(i)).collect();
        raw.sort_by_key(by_identity);
        assert_eq!(raw, rows);
        for &(k, s) in &rows {
            let tag = s.offset >> 46;
            assert_eq!(ix.find_matching(k, |s| s.offset >> 46 == tag), Some(s));
            assert_eq!(
                ix.get_or_insert_matching(
                    k,
                    |s| s.offset >> 46 == tag,
                    || panic!("duplicate record")
                ),
                Some(s)
            );
        }
        // A fresh, differently sized index consumes exactly the same rows,
        // preserving all absolute offsets and per-key identity tags.
        let restored = PackedIndex::with_leaf_limit(1057, 91);
        for &(k, s) in rows.iter().rev() {
            assert_eq!(
                restored.get_or_insert_matching(
                    k,
                    |t| t.offset >> 46 == s.offset >> 46,
                    || Some(s)
                ),
                Some(s)
            );
        }
        let mut decoded: Vec<_> = (0..restored.table_len())
            .filter_map(|i| restored.entry_at(i))
            .collect();
        decoded.sort_by_key(by_identity);
        assert_eq!(decoded, rows);
    }
}

#[test]
fn small_routed_leaves_inline_mature_global_offsets() {
    // Roughly 100 billion cells, similar to the real validation generation.
    // A leaf's local position alone encodes too few high key bits. The radix
    // route + within-leaf location together must carry full-size addresses.
    let prefix = 0xadae000000000000;
    for route_bits in [17, 19, 23, 29] {
        let mask = u64::MAX >> (route_bits as u32);
        let base = prefix & !mask;
        let ix = super::Leaf::routed(24_576, route_bits, base);
        let owned = ix.allocated_bytes();
        let mut expected = Vec::new();
        for i in 0..12_000u64 {
            let k = base | (i.wrapping_mul(0x9e3779b97f4a7c15) & mask) | 1;
            let s = Slot {
                offset: (100_000_000_000 + i) | ((i % 511) << 46),
                n_actions: 2,
                with_avg: i % 3 == 1,
            };
            assert_eq!(ix.get_or_insert_matching(k, |_| true, || Some(s)), Some(s));
            expected.push((k, s));
        }
        assert!(
            ix.allocated_bytes() - owned < 12_000,
            "most keys should inline"
        );
        expected.sort_by_key(|r| r.0);
        let mut seen: Vec<_> = (0..ix.capacity()).filter_map(|j| ix.entry_at(j)).collect();
        seen.sort_by_key(|r| r.0);
        assert_eq!(seen, expected);
    }
}

#[test]
fn only_affordable_splits_are_published_and_stale_plans_cannot_modify_the_index() {
    let mut ix = PackedIndex::with_leaf_limit(1600, 100);
    for i in 0..1150 {
        let (k, s) = record(i);
        assert_eq!(ix.get_or_insert_matching(k, |_| true, || Some(s)), Some(s));
    }
    let all = ix.growth_plan(700);
    assert!(all.splits >= 8);
    assert_eq!(all.within_peak(all.peak_bytes).splits, all.splits);
    let limited = all.within_peak(all.peak_bytes / 3);
    assert!((1..all.splits).contains(&limited.splits));
    let cap = ix.capacity();
    ix.grow_online(&limited).unwrap();
    assert_eq!(ix.capacity(), cap + limited.added_capacity);
    assert!(ix.grow_online(&all).is_err());
    let k = record(1).0;
    let stale = ix.growth_plan_for_key(k);
    let extra = Slot {
        offset: 400 << 46,
        n_actions: 1,
        with_avg: false,
    };
    ix.get_or_insert_matching(k, |s| s == extra, || Some(extra))
        .unwrap();
    assert!(ix.grow_online(&stale).is_err());
    for i in 0..1150 {
        let (k, s) = record(i);
        assert_eq!(ix.find_matching(k, |x| x == s), Some(s));
    }
}

#[test]
fn projected_global_demand_can_split_ordinary_or_even_fresh_leaves() {
    let mut ix = PackedIndex::with_leaf_limit(6400, 100);
    let cap = ix.capacity();
    assert_eq!(ix.growth_plan(1).splits, 0);
    let fresh = ix.growth_plan_covering(1, cap + 100);
    assert_eq!(fresh.splits, 1);
    ix.grow_online(&fresh).unwrap();
    for i in 0..320 {
        let (k, s) = record(i);
        ix.get_or_insert_matching(k, |_| true, || Some(s)).unwrap();
    }
    assert_eq!(ix.growth_plan(1).splits, 0);
    let target = cap + 4000;
    let first = ix.growth_plan_covering(1, target);
    assert!(first.added_capacity > 0 && ix.capacity() + first.added_capacity < target);
    ix.grow_online(&first).unwrap();
    let second = ix.growth_plan_covering(1, target);
    ix.grow_online(&second).unwrap();
    assert!(ix.capacity() >= target);
    assert_eq!(ix.growth_plan_covering(1, target).splits, 0);
    for i in 0..320 {
        let (k, s) = record(i);
        assert_eq!(ix.find_matching(k, |x| x == s), Some(s));
    }
}
