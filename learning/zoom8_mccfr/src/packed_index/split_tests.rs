use super::*;

#[test]
fn split_scan_preserves_key_bits_and_exact_overflow_in_odd_width_leaf() {
    let leaf = Leaf::routed(21_311, 3, 5 << 61);
    let shape = Slot { offset: 13, n_actions: 3, with_avg: true };
    for i in 0..7000u64 {
        let key = (5 << 61) | (i.wrapping_mul(0x9e3779b97f4a7c15) >> 3) | 1;
        let row = Slot { offset: if i % 11 == 0 { (1 << 42) + i } else { i }, ..shape };
        assert_eq!(leaf.get_or_insert_matching(key, |_| true, || Some(row)), Some(row));
    }
    for a in (0..leaf.capacity()).step_by(701) {
        let range = a..(a + 701).min(leaf.capacity());
        let expected: Vec<_> = range.clone().filter_map(|pos| leaf.entry_at(pos)).collect();
        let mut got = Vec::new();
        leaf.drain_split_range(range.clone(), |key, row| got.push((key, row)));
        assert_eq!(got, expected);
        assert!(range.into_iter().all(|pos| leaf.entry_at(pos).is_none()));
    }
}

