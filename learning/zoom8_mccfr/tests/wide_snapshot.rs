use zoom8_mccfr::{snapshot, store::Store};
#[test]
fn legacy_saturation_independent_sum() {
    let st = Store::new(16);
    let slot = st.infoset(1, 0, 2, 1, false);
    st.add_regret(slot, 0, 1.);
    let mut snapshots = snapshot::ResidentSnapshots::load(&st, None).unwrap();
    for _ in 0..600 {
        snapshots.fold(&st).unwrap();
    }
    let path = path("legacy-saturation");
    snapshots.save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let start = 24 + 600 * 8;
    let sum = u16::from_le_bytes(bytes[start..start + 2].try_into().unwrap()) as u64;
    assert_eq!(sum, u16::MAX as u64);
    assert_ne!(
        sum,
        600 * 255,
        "characterizes legacy saturation without endorsing it"
    );
    std::fs::remove_file(path).unwrap();
}

use std::sync::atomic::Ordering::Relaxed;
use zoom8_mccfr::wide_snapshot as wide;
fn path(label: &str) -> std::path::PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::var_os("ZOOM8_TEST_OUTPUT_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join(format!("wide-{label}-{}-{nonce}.sum", std::process::id()))
}
fn decode(p: &std::path::Path) -> (Vec<u64>, Vec<u64>) {
    let b = std::fs::read(p).unwrap();
    assert_eq!(&b[..8], b"PLSA2\0\0\0");
    let words: Vec<u64> = b[8..]
        .chunks_exact(8)
        .map(|x| u64::from_le_bytes(x.try_into().unwrap()))
        .collect();
    let k = words[0] as usize;
    let used = words[1..1 + k].to_vec();
    let n = words[1 + k] as usize;
    assert_eq!(b.len(), 24 + 8 * k + 8 * n);
    (used, words[2 + k..].to_vec())
}
#[test]
fn six_hundred_snapshots_exact_bytes_resume_growth_and_normalization() {
    let st = Store::new(32);
    let pre = st.infoset(10, 0, 2, 1, true);
    let early = st.infoset(11, 0, 2, 1, false);
    st.bump_avg(pre, 0);
    st.bump_avg(pre, 1);
    st.add_regret(early, 0, 1.);
    let mut all = wide::ResidentSnapshots::load(&st, None).unwrap();
    for _ in 0..300 {
        all.fold(&st).unwrap();
    }
    let p = path("resume");
    all.save(&p).unwrap();
    let mut resumed = wide::ResidentSnapshots::load(&st, Some(&p)).unwrap();
    let late = st.infoset(12, 0, 3, 1, false);
    st.add_regret(late, 0, 1.);
    st.add_regret(late, 1, 3.);
    st.add_regret(early, 1, 1.);
    for _ in 0..300 {
        all.fold(&st).unwrap();
        resumed.fold(&st).unwrap();
    }
    all.save(&p).unwrap();
    let q = path("uninterrupted");
    resumed.save(&q).unwrap();
    assert_eq!(std::fs::read(&p).unwrap(), std::fs::read(&q).unwrap());
    assert_eq!(wide::snapshot_count(&p).unwrap(), 600);
    assert_eq!(all.count(), 600);
    let (used, sums) = decode(&p);
    assert_eq!(&used[..300], &vec![6; 300]);
    assert_eq!(&used[300..], &vec![9; 300]);
    assert_eq!(
        sums,
        vec![
            0,
            0,
            0,
            0,
            300 * 255 + 300 * 128,
            300 * 128,
            300 * 64,
            300 * 191,
            0
        ]
    );
    let report = wide::export_average_in_place(&st, Some(&p)).unwrap();
    assert_eq!(report.preflop.phi_nonempty, 1);
    assert_eq!(report.postflop_unknown_street.snapshot_nonempty, 2);
    for slot in [early, late] {
        let exact: Vec<u64> =
            sums[slot.offset as usize..slot.offset as usize + slot.n_actions as usize].to_vec();
        let tot = exact.iter().sum::<u64>() as f32;
        let expected: Vec<i32> = exact
            .iter()
            .map(|&v| ((v as f32 / tot) * 1_000_000.).round() as i32)
            .collect();
        assert_eq!(
            st.regrets(slot)
                .iter()
                .map(|v| v.load(Relaxed))
                .collect::<Vec<_>>(),
            expected
        );
    }
    assert_eq!(
        st.regrets(pre)
            .iter()
            .map(|v| v.load(Relaxed))
            .collect::<Vec<_>>(),
        vec![500000, 500000]
    );
    for file in [p, q] {
        std::fs::remove_file(file).unwrap();
    }
}
fn encoded(used: &[u64], n: u64, sums: &[u64]) -> Vec<u8> {
    let mut b = b"PLSA2\0\0\0".to_vec();
    b.extend((used.len() as u64).to_le_bytes());
    for &u in used {
        b.extend(u.to_le_bytes());
    }
    b.extend(n.to_le_bytes());
    for &v in sums {
        b.extend(v.to_le_bytes());
    }
    b
}

#[test]
fn disk_compact_matches_upstream_bytes_and_wide_strategy_across_restore() {
    let dir = path("disk-compact");
    std::fs::create_dir(&dir).unwrap();
    let upstream = dir.join("upstream.sum");
    let short = dir.join("short.sum");
    let long = dir.join("long.sum");
    let make_store = || {
        let st = Store::new(64);
        let pre = st.infoset(10, 1, 2, 1, true);
        st.bump_avg(pre, 1);
        let river = st.infoset(11, 1, 3, 1, false);
        st.add_regret(river, 1, 1.);
        st.add_regret(river, 2, 3.);
        (st, river)
    };
    let (st, _) = make_store();
    let mut resident = wide::ResidentSnapshots::load(&st, None).unwrap();
    let mut disk = wide::DiskSnapshots::load(&st, None, &dir).unwrap();
    for i in 0..4 {
        snapshot::accumulate(&st, &upstream).unwrap();
        resident.fold(&st).unwrap();
        disk.fold(&st).unwrap();
        resident.save(&long).unwrap();
        disk.save(&short).unwrap();
        assert_eq!(std::fs::read(&short).unwrap(), std::fs::read(&upstream).unwrap());
        assert_eq!(wide::snapshot_count(&short).unwrap(), i + 1);
        if i < 2 {
            let source = if i == 0 { &short } else { &long };
            let old = std::fs::read(source).unwrap();
            disk = wide::DiskSnapshots::load(&st, Some(source), &dir).unwrap();
            assert_eq!(old, std::fs::read(source).unwrap());
        }
    }
    assert!(!disk.is_wide());
    let (left, a) = make_store();
    let (right, b) = make_store();
    wide::export_average_in_place(&left, Some(&short)).unwrap();
    wide::export_average_in_place(&right, Some(&long)).unwrap();
    let regrets = |st: &Store, slot| st.regrets(slot).iter().map(|r| r.load(Relaxed)).collect::<Vec<_>>();
    assert_eq!(regrets(&left, a), regrets(&right, b));
    let verified = dir.join("verified.sum");
    assert_eq!(disk.save_verified(&verified).unwrap().len(), 64);
    assert_eq!(std::fs::read(&short).unwrap(), std::fs::read(verified).unwrap());
    drop(disk);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn disk_promotes_on_actual_overflow_and_resumes_without_losing_any_weight() {
    let dir = path("disk-promote");
    std::fs::create_dir(&dir).unwrap();
    let source = dir.join("source.sum");
    let checkpoint = dir.join("checkpoint.sum");
    let st = Store::new(32);
    let slot = st.infoset(88, 1, 2, 1, false);
    st.add_regret(slot, 0, 1.);
    std::fs::write(&source, encoded(&vec![2; 257], 2, &[65535, 0])).unwrap();
    let original = std::fs::read(&source).unwrap();
    let mut disk = wide::DiskSnapshots::load(&st, Some(&source), &dir).unwrap();
    assert!(!disk.is_wide());
    disk.fold(&st).unwrap();
    assert!(disk.is_wide());
    disk.save(&checkpoint).unwrap();
    assert_eq!(decode(&checkpoint), (vec![2; 258], vec![65790, 0]));
    let mut resumed = wide::DiskSnapshots::load(&st, Some(&checkpoint), &dir).unwrap();
    assert!(resumed.is_wide());
    resumed.fold(&st).unwrap();
    resumed.save(&checkpoint).unwrap();
    assert_eq!(decode(&checkpoint), (vec![2; 259], vec![66045, 0]));
    assert_eq!(std::fs::read(source).unwrap(), original);
    drop(resumed);
    drop(disk);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn disk_reclaims_interrupted_staging_and_exports_empty_averages() {
    let dir = path("disk-recover");
    let stale = dir.join(".snapshot-work-0");
    std::fs::create_dir_all(&stale).unwrap();
    std::fs::write(stale.join("current.sum"), b"unpublished").unwrap();
    std::fs::write(stale.join("next.sum"), b"incomplete").unwrap();
    let st = Store::new(32);
    let slot = st.infoset(81, 1, 2, 1, false);
    st.add_regret(slot, 0, 1.);
    let empty = wide::DiskSnapshots::load(&st, None, &dir).unwrap();
    assert!(!stale.join("next.sum").exists());
    let p = dir.join("checkpoint.sum");
    empty.save(&p).unwrap();
    assert_eq!(std::fs::metadata(&p).unwrap().len(), 24);
    assert_eq!(wide::snapshot_count(&p).unwrap(), 0);
    let report = wide::export_average_in_place(&st, Some(&p)).unwrap();
    assert_eq!(report.postflop_unknown_street.average_empty, 1);
    assert_eq!(st.regrets(slot).at(0).load(Relaxed), 0);
    std::fs::write(&p, encoded(&[2], 2, &[u64::MAX, 0])).unwrap();
    let old_bytes = std::fs::read(&p).unwrap();
    let mut other = wide::DiskSnapshots::load(&st, Some(&p), &dir).unwrap();
    assert!(other.fold(&st).is_err());
    assert_eq!(other.count(), 1);
    let after = dir.join("after.sum");
    other.save(&after).unwrap();
    assert_eq!(std::fs::read(&after).unwrap(), old_bytes);
    assert_eq!(std::fs::read(&p).unwrap(), old_bytes);
    drop(other);
    drop(empty);
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn malformed_truncated_legacy_and_outside_store_are_rejected() {
    let st = Store::new(16);
    st.infoset(21, 0, 2, 1, false);
    let p = path("malformed");
    let valid = encoded(&[2], 2, &[255, 0]);
    let mut bad = vec![
        encoded(&[2, 1], 1, &[0]),
        encoded(&[1], 2, &[0, 0]),
        encoded(&[3], 3, &[0, 0, 0]),
        encoded(&[], 1, &[0]),
    ];
    for n in 0..valid.len() {
        bad.push(valid[..n].to_vec());
    }
    let mut trailing = valid.clone();
    trailing.push(0);
    bad.push(trailing);
    let mut legacy = valid.clone();
    legacy[4] = b'1';
    bad.push(legacy);
    let mut huge = valid.clone();
    huge[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    bad.push(huge);
    for b in bad {
        std::fs::write(&p, &b).unwrap();
        assert!(wide::ResidentSnapshots::load(&st, Some(&p)).is_err());
        assert!(wide::export_average_in_place(&st, Some(&p)).is_err());
        assert_eq!(std::fs::read(&p).unwrap(), b);
    }
    let small = Store::new(16);
    let mut resident = wide::ResidentSnapshots::load(&st, None).unwrap();
    resident.fold(&st).unwrap();
    assert!(resident.fold(&small).is_err());
    assert_eq!(resident.count(), 1);
    std::fs::remove_file(p).unwrap();
}
#[test]
fn checked_overflow_preserves_resident_state() {
    let st = Store::new(16);
    let slot = st.infoset(31, 0, 2, 1, false);
    st.add_regret(slot, 0, 1.);
    let p = path("overflow");
    let bytes = encoded(&[2], 2, &[u64::MAX - 254, 0]);
    std::fs::write(&p, &bytes).unwrap();
    let mut r = wide::ResidentSnapshots::load(&st, Some(&p)).unwrap();
    assert!(r.fold(&st).is_err());
    assert_eq!(r.count(), 1);
    r.save(&p).unwrap();
    assert_eq!(std::fs::read(&p).unwrap(), bytes);
    std::fs::remove_file(p).unwrap();
}
#[test]
fn empty_averages_and_upstream_fallback_match_legacy_modes() {
    for mode in [
        wide::ExportMode::AverageOrUniform,
        wide::ExportMode::UpstreamAverageOrCurrent,
    ] {
        let st = Store::new(16);
        let post = st.infoset(41, 0, 2, 1, false);
        st.add_regret(post, 0, 10.);
        let report = wide::export_with_mode(&st, None, mode).unwrap();
        let expected = if mode == wide::ExportMode::AverageOrUniform {
            vec![0, 0]
        } else {
            vec![1000000, 0]
        };
        assert_eq!(
            st.regrets(post)
                .iter()
                .map(|v| v.load(Relaxed))
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(report.postflop_unknown_street.average_empty, 1);
    }
}
#[test]
fn zero_snapshot_file_exports_uniform_and_keeps_current_regrets_out() {
    let st = Store::new(32);
    let post = st.infoset(51, 0, 2, 1, false);
    st.add_regret(post, 0, 99.);
    let p = path("zero-count");
    wide::ResidentSnapshots::load(&st, None)
        .unwrap()
        .save(&p)
        .unwrap();
    assert_eq!(decode(&p), (vec![], vec![]));
    assert_eq!(wide::snapshot_count(&p).unwrap(), 0);
    let report = wide::export_average_in_place(&st, Some(&p)).unwrap();
    assert_eq!(report.postflop_unknown_street.average_empty, 1);
    assert_eq!(report.postflop_unknown_street.uniform_empty, 1);
    assert_eq!(report.postflop_unknown_street.current_positive_fallback, 0);
    assert!(st.regrets(post).iter().all(|v| v.load(Relaxed) == 0));
    let mut p_strategy = [0.; 2];
    st.strategy(post, &mut p_strategy);
    assert_eq!(p_strategy, [0.5, 0.5]);
    std::fs::remove_file(&p).unwrap();
    assert!(wide::export_average_in_place(&st, Some(&p)).is_err());
}

#[test]
fn deterministic_six_hundred_sum_is_exact_and_large_zero_addition_is_allowed() {
    let st = Store::new(16);
    let slot = st.infoset(61, 0, 2, 1, false);
    st.add_regret(slot, 0, 1.);
    let mut resident = wide::ResidentSnapshots::load(&st, None).unwrap();
    for _ in 0..600 {
        resident.fold(&st).unwrap();
    }
    let p = path("deterministic");
    resident.save(&p).unwrap();
    let (coverage, sums) = decode(&p);
    assert_eq!(coverage, vec![2; 600]);
    assert_eq!(sums, vec![153000, 0]);
    // Actual checked addition accepts MAX + 0 while checking the other action.
    std::fs::write(&p, encoded(&[2], 2, &[0, u64::MAX])).unwrap();
    let mut r = wide::ResidentSnapshots::load(&st, Some(&p)).unwrap();
    r.fold(&st).unwrap();
    r.save(&p).unwrap();
    assert_eq!(decode(&p), (vec![2, 2], vec![255, u64::MAX]));
    std::fs::remove_file(p).unwrap();
}
