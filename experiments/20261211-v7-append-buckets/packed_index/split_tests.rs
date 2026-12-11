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
        leaf.scan_split_range(range, |key, row| got.push((key, row)));
        assert_eq!(got, expected);
    }
}

#[test]
fn relocation_leaves_wrapping_and_cross_stripe_probes_for_exact_fallback() {
    let leaf = Leaf::new(32);
    let a = 31u64 << 59 | 1;
    let b = a + 2;
    let row = Slot { offset: 37, n_actions: 2, with_avg: false };
    assert!(!leaf.relocate_in_stripe(a, row, 0..16, 32));
    assert!(leaf.relocate_in_stripe(a, row, 16..32, 32));
    assert!(!leaf.relocate_in_stripe(b, row, 16..32, 32));
    assert_eq!(leaf.find(a), Some(row));
    assert_eq!(leaf.find(b), None);
    assert_eq!(leaf.get_or_insert_matching(b, |_| true, || Some(row)), Some(row));
    assert_eq!(leaf.find(b), Some(row));
}
