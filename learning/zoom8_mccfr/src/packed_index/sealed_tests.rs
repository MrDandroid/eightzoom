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
