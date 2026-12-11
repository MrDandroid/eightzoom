use super::PackedIndex;
use blueprint::store::Slot;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[test]
fn sealed_generations_preserve_offsets_aliases_spill_and_updates() {
    let mut ix = PackedIndex::new_sealed(512);
    let mut rows = 0;
    let mut adds = 0;
    let mut expected = Vec::new();
    for batch in 0..32 {
        let g = ix.full_growth_plan(128, 0, || rows);
        if g.generations > 0 {
            assert_eq!(g.splits, 0);
            assert_eq!(g.within_peak(0).generations, 0);
            ix.grow_online(&g).unwrap();
            assert!(ix.grow_online(&g).is_err());
            adds += 1;
        }
        let fresh = AtomicUsize::new(0);
        let ops: Vec<_> = (0..128)
            .map(|i| {
                let j = batch * 128 + i;
                // Deliberately shared home, same key distinct tag, legacy and oversized rows.
                let key = ((j / 2) * 2 + 1) as u64;
                let slot = Slot {
                    offset: (((j % 2) as u64) << 46) | j as u64,
                    n_actions: if j % 3 == 0 { 12 } else { 3 },
                    with_avg: j % 5 == 0,
                };
                (key, slot)
            })
            .collect();
        (0..ops.len() * 4).into_par_iter().for_each(|n| {
            let (k, s) = ops[n % ops.len()];
            assert_eq!(
                ix.get_or_insert_matching(
                    k,
                    |v| v.offset >> 46 == s.offset >> 46,
                    || {
                        fresh.fetch_add(1, Relaxed);
                        Some(s)
                    }
                ),
                Some(s)
            );
        });
        assert_eq!(fresh.into_inner(), ops.len());
        rows += ops.len();
        expected.extend(ops);
    }
    assert!(adds >= 3);
    let mut decoded: Vec<_> = (0..ix.table_len()).filter_map(|i| ix.entry_at(i)).collect();
    decoded.sort_by_key(|r| (r.0, r.1.offset));
    expected.sort_by_key(|r| (r.0, r.1.offset));
    assert_eq!(decoded, expected);
    let restored = PackedIndex::new_sealed(rows * 2);
    decoded.par_iter().for_each(|&(k, s)| {
        assert_eq!(ix.find_matching(k, |v| v.offset == s.offset), Some(s));
        assert_eq!(
            restored.get_or_insert_matching(k, |v| v.offset == s.offset, || Some(s)),
            Some(s)
        );
    });
    let (k, s) = expected[0];
    assert!(ix.bind_legacy(k, s, 99));
    let tagged = Slot {
        offset: s.offset | (99 << 46),
        ..s
    };
    assert_eq!(
        ix.find_matching(k, |v| v.offset == tagged.offset),
        Some(tagged)
    );
    for &(k, s) in &expected {
        assert_eq!(restored.find_matching(k, |v| v.offset == s.offset), Some(s));
    }
}

#[test]
fn constrained_peak_switches_once_to_exact_growable_tail() {
    let mut ix = PackedIndex::new_sealed(65_536);
    let mut all = Vec::new();
    let mut rows = 0;
    for batch in 0..12 {
        if batch == 1 || batch >= 3 {
            let mut p = ix.full_plan_for_key(1, || rows);
            if batch == 1 {
                assert_eq!(p.generations, 1);
                assert!(p.peak_bytes > 900_000);
                p = p.within_peak(240_000);
                assert_eq!(p.generations, 1);
                assert!(p.added_capacity >= 16 && p.added_capacity < 65_536);
                assert!(p.peak_bytes <= 240_000);
            } else {
                assert_eq!(p.generations, 0);
                assert_eq!(p.splits, 1);
            }
            let was = ix.capacity();
            ix.grow_online(&p).unwrap();
            assert_eq!(ix.capacity(), was + p.added_capacity);
        }
        let operations: Vec<_> = (0..512)
            .map(|i| {
                let j = batch * 512 + i;
                let key = (j / 2) as u64 * 2 + 1;
                (
                    key,
                    Slot {
                        offset: (((j % 2) as u64) << 46) | j as u64,
                        n_actions: if j % 6 == 0 { 13 } else { 2 },
                        with_avg: false,
                    },
                )
            })
            .collect();
        (0..operations.len() * 8).into_par_iter().for_each(|n| {
            let (k, s) = operations[n % operations.len()];
            assert_eq!(
                ix.get_or_insert_matching(k, |v| v.offset == s.offset, || Some(s)),
                Some(s)
            );
        });
        rows += operations.len();
        all.extend(operations);
        for &(k, s) in &all {
            assert_eq!(ix.find_matching(k, |v| v.offset == s.offset), Some(s))
        }
    }
    let mut result: Vec<_> = (0..ix.table_len()).filter_map(|i| ix.entry_at(i)).collect();
    result.sort_by_key(|x| (x.0, x.1.offset));
    all.sort_by_key(|x| (x.0, x.1.offset));
    assert_eq!(result, all);
}

#[test]
fn private_prewarmed_generation_publishes_only_matching_empty_pages() {
    use super::PreparedStage;
    let mut ix = PackedIndex::new_sealed(2500);
    let before = Slot {
        offset: 17,
        n_actions: 3,
        with_avg: true,
    };
    ix.get_or_insert_matching(1, |_| true, || Some(before))
        .unwrap();
    let plan = ix.full_plan_for_key(1, || 1);
    let n = plan.stage_capacity().unwrap();
    for w in [1, 4, 8] {
        let rejected = PreparedStage::prepare(n, w, |_| Ok(false)).unwrap();
        assert!(rejected.is_none());
    }
    let wrong = PreparedStage::prepare(n - 1, 1, |_| Ok(true)).unwrap();
    assert!(ix.grow_with_stage(&plan, wrong).is_err());
    assert_eq!(ix.find_matching(1, |_| true), Some(before));
    let staged = PreparedStage::prepare(n, 4, |_| Ok(true)).unwrap();
    ix.grow_with_stage(&plan, staged).unwrap();
    assert_eq!(ix.find_matching(1, |_| true), Some(before));
    assert!(ix.find_matching(7, |_| true).is_none());
    let after = Slot {
        offset: 39,
        ..before
    };
    assert_eq!(
        ix.get_or_insert_matching(7, |_| true, || Some(after)),
        Some(after)
    );
    assert_eq!(
        (0..ix.table_len()).filter_map(|i| ix.entry_at(i)).count(),
        2
    );
}

#[test]
fn incremental_membership_captures_new_rows_in_previously_scanned_regions() {
    let mut ix = PackedIndex::new_sealed(20_000);
    let ops: Vec<_> = (0..14_000)
        .map(|i| {
            let h = ((i / 2) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            // Insert into both already-scanned and unscanned slots plus the exact
            // spill. Two tags may name distinct rows with precisely the same key.
            let k = if i % 12 == 0 { 1 } else { h | 1 };
            let s = Slot {
                offset: (((i % 2) as u64) << 46) | i as u64,
                n_actions: if i % 71 == 0 { 13 } else { 4 },
                with_avg: i % 3 == 0,
            };
            (k, s)
        })
        .collect();
    let ins = |table: &PackedIndex, (k, s): (u64, Slot)| {
        assert_eq!(
            table.get_or_insert_matching(k, |v| v.offset == s.offset, || Some(s)),
            Some(s)
        )
    };
    ops[..9_000].par_iter().copied().for_each(|x| ins(&ix, x));
    assert!(!ix.scan_ahead(9_000, 800, |_| Ok(false)).unwrap());
    assert_eq!(ix.capture_info(), (0, 0, 0));
    assert!(ix.scan_ahead(9_000, 800, |_| Ok(true)).unwrap());
    let (pos, end, bytes) = ix.capture_info();
    assert!(pos > 0 && pos < end && bytes <= 2 * 9_000);
    ops[9_000..11_000]
        .par_iter()
        .copied()
        .for_each(|x| ins(&ix, x));
    assert!(ix.scan_ahead(11_000, 800, |_| Ok(true)).unwrap());
    ops[11_000..].par_iter().copied().for_each(|x| ins(&ix, x));
    let plan = ix.full_growth_plan(800, 0, || ops.len());
    assert_eq!(plan.generations, 1);
    ix.grow_online(&plan).unwrap();
    ops.par_iter().copied().for_each(|(k, s)| {
        assert_eq!(ix.find_matching(k, |v| v.offset == s.offset), Some(s));
        assert_eq!(
            ix.get_or_insert_matching(k, |v| v.offset == s.offset, || panic!("duplicate")),
            Some(s)
        );
    });
    assert_eq!(
        (0..ix.table_len()).filter_map(|i| ix.entry_at(i)).count(),
        ops.len()
    );
}
