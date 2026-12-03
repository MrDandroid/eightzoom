use super::*;
use std::collections::BTreeMap;
use zoom8_mccfr::{
    game::{abstract_actions, ActionList, BetSizing, GameConfig, HistKey, State, Street},
    store::infoset_key,
};
#[test]
fn parallel_encoding_preserves_every_byte_across_chunks_and_worker_counts(){
    let p=Profile::initial(GameConfig::default(),BetSizing::default(),11).unwrap();
    let rows=(0..200017u64).map(|key|{
        let r=match key%6 {
            0=>vec![0,0],1=>vec![1,0,0],2=>vec![-310000000,1,3,7],
            3=>vec![i32::MAX,1,i32::MAX,0],4=>vec![1,1,1,1],_=>vec![-1,-2,-3],
        };(key,r)
    }).collect();
    let source=FrozenPolicy::from_rows(&p,1000,rows).unwrap();
    let mut expected=vec![];write_snapshot_serial_reference(&source,&mut expected).unwrap();
    for workers in [1,5,10,20,40,80] {
        let actual=rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(||{
            let mut out=vec![];write_snapshot_parallel(&source,&mut out).unwrap();out
        });
        assert_eq!(actual,expected,"encoded bytes differ for{workers} workers");
    }
}
fn fixture() -> (Profile, usize, Vec<usize>, HistKey, usize) {
    let p = Profile::initial(GameConfig::default(), BetSizing::default(), 11).unwrap();
    let mut st = State::new(&p.game);
    let hero = st.to_act().unwrap();
    let mut hist = HistKey::new();
    let mut path = vec![];
    let mut menu = ActionList::new();
    for index in [1, 2] {
        abstract_actions(&st, &p.sizing, &mut menu);
        assert!(index < menu.len());
        st.apply(menu.get(index));
        hist = hist.pushed(index);
        path.push(index);
    }
    while st.to_act() != Some(hero) {
        assert!(!st.is_terminal() && st.street() == Street::Preflop);
        abstract_actions(&st, &p.sizing, &mut menu);
        st.apply(menu.get(1));
        hist = hist.pushed(1);
        path.push(1);
    }
    abstract_actions(&st, &p.sizing, &mut menu);
    (p, hero, path, hist, menu.len())
}
fn dir(label: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = std::env::temp_dir().join(format!("zoom8-lazy-{label}-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&p).unwrap();
    p
}
#[test]
fn own_reach_mean_is_point_two_six_and_ignores_opponent_reach() {
    let (p, hero, path, hist, n) = fixture();
    let d = dir("analytic");
    let mut paths = vec![];
    let mut incremental = disk_history::Writer::new(&p, &d, 4, 8192).unwrap();
    let mut rootmenu = ActionList::new();
    abstract_actions(&State::new(&p.game), &p.sizing, &mut rootmenu);
    for t in 0..2 {
        let mut root = vec![0; rootmenu.len()];
        root[1] = if t == 0 { 9 } else { 1 };
        root[0] = 10 - root[1];
        let mut later = vec![0; n];
        later[0] = if t == 0 { 2 } else { 8 };
        later[1] = 10 - later[0];
        let mut rows = BTreeMap::from([
            (infoset_key(HistKey::new().key(), 0), root),
            (infoset_key(hist.key(), 0), later),
        ]);
        // The first opponent's observed path action has zero policy reach in t0.
        // It must never enter hero's own-reach weight.
        let mut opp = State::new(&p.game);
        let mut opp_menu = ActionList::new();
        abstract_actions(&opp, &p.sizing, &mut opp_menu);
        opp.apply(opp_menu.get(path[0]));
        abstract_actions(&opp, &p.sizing, &mut opp_menu);
        let mut opp_regrets = vec![0; opp_menu.len()];
        opp_regrets[if t == 0 { 0 } else { path[1] }] = 1;
        rows.insert(
            infoset_key(HistKey::new().pushed(path[0]).key(), 0),
            opp_regrets,
        );
        let source = FrozenPolicy::from_rows(&p, t, rows).unwrap();
        let file = d.join(format!("{t}.bin"));
        assert!(save_snapshot_new(&file, &source).is_ok());
        // Read the old frame independently. The fixture keeps the same nonuniform keys.
        let full = Snapshot::load(&file, 1024 * 1024).unwrap();
        let changes = crate::DeltaFrame {
            boundary: t,
            total_source_rows: full.header.total_source_rows,
            full: t == 0,
            rows: (0..full.header.rows as usize).map(|i| full.entry(i)).collect(),
            payload: full.bytes[full.payload_start..full.payload_start + full.header.payload_bytes as usize].to_vec(),
        };
        incremental.push_delta(&changes).unwrap();
        paths.push(file);
    }
    let mean = LazyAverage::load(&paths, &p, 1024 * 1024).unwrap();
    let q = mean.query(&path, hero, 0).unwrap();
    assert!((q.probabilities[0] - 0.26).abs() < 1e-7, "{:?}", q);
    assert_eq!(q.positive_current_snapshots, 2);
    assert_eq!(q.nonuniform_current_snapshots, 2);
    assert_eq!(q.status, "informed");
    assert!((q.probabilities.iter().sum::<f64>() - 1.).abs() < 1e-6);
    let index = d.join("incremental.json");
    incremental.save_new(&index).unwrap();
    let hashes = (0..2).map(|i| incremental.frame_sha(i).unwrap().to_owned()).collect::<Vec<_>>();
    let actual = LazyAverage::load_bound_history(&index, &disk_history::sha_file(&index).unwrap(),
        disk_history::FORMAT, &p, &hashes, 1024 * 1024, 8192).unwrap();
    assert_eq!(actual.query(&path, hero, 0).unwrap(), q);
    std::fs::remove_dir_all(d).unwrap();
}
#[test]
fn missing_rows_are_uniform_for_all_classes_and_report_low_support() {
    let (p, hero, _, _, _) = fixture();
    let d = dir("missing");
    let file = d.join("0.bin");
    let source = FrozenPolicy::initial(&p).unwrap();
    save_snapshot_new(&file, &source).unwrap();
    let mean = LazyAverage::load(&[file], &p, 1024 * 1024).unwrap();
    for bucket in 0..169 {
        let q = mean.query(&[], hero, bucket).unwrap();
        assert_eq!(q.status, "low_support");
        assert_eq!(q.positive_current_snapshots, 0);
        assert_eq!(q.current_rows, 0);
        assert!((q.probabilities.iter().sum::<f64>() - 1.).abs() < 1e-6);
    }
    assert!(mean.query(&[], hero, 169).is_err());
    assert!(mean.query(&[], (hero + 1) % 8, 0).is_err());
    std::fs::remove_dir_all(d).unwrap();
}
#[test]
fn pure_then_omitted_uniform_is_a_fresh_uniform_policy() {
    let (p, hero, _, _, _) = fixture();
    let d = dir("uniform-omit");
    let mut menu = ActionList::new();
    abstract_actions(&State::new(&p.game), &p.sizing, &mut menu);
    let key = infoset_key(HistKey::new().key(), 0);
    let mut pure = vec![0; menu.len()];
    pure[0] = 1;
    let mut paths = vec![];
    for (t, row) in [pure, vec![0; menu.len()]].into_iter().enumerate() {
        let source = FrozenPolicy::from_rows(&p, t as u64, BTreeMap::from([(key, row)])).unwrap();
        let path = d.join(format!("{t}.bin"));
        let meta = save_snapshot_new(&path, &source).unwrap();
        assert_eq!(meta.rows, if t == 0 { 1 } else { 0 });
        paths.push(path);
    }
    let mean = LazyAverage::load(&paths, &p, 1024 * 1024).unwrap();
    let q = mean.query(&[], hero, 0).unwrap();
    let uniform = (1f32 / menu.len() as f32) as f64;
    assert_eq!(q.probabilities[0], (1. + uniform) / 2.);
    assert_eq!(q.probabilities[1], uniform / 2.);
    assert_eq!(q.current_rows, 1);
    assert_eq!(q.positive_current_snapshots, 1);
    std::fs::remove_dir_all(d).unwrap();
}
#[test]
fn frozen_sigma_roundtrip_matches_native_strategy_bits_including_rounding_to_one() {
    use std::sync::atomic::Ordering::Relaxed;
    use zoom8_mccfr::store::Store;
    let (p, _, _, _, _) = fixture();
    let d = dir("native-bits");
    for (j, regrets) in [
        vec![i32::MAX, 1],
        vec![7, 8, 9],
        vec![0, -1, 0],
        vec![i32::MAX, i32::MAX, i32::MAX, 1],
        vec![7],
    ]
    .into_iter()
    .enumerate()
    {
        let store = Store::new(512);
        let slot = store.infoset(987, 0, regrets.len(), 169, true);
        for (cell, &r) in store.regrets(slot).iter().zip(&regrets) {
            cell.store(r, Relaxed);
        }
        let mut expected = vec![0f32; regrets.len()];
        store.strategy(slot, &mut expected);
        let source = FrozenPolicy::from_rows(&p, 0, BTreeMap::from([(987, regrets)])).unwrap();
        let path = d.join(format!("{j}.bin"));
        save_snapshot_new(&path, &source).unwrap();
        let snap = Snapshot::load(&path, 1024 * 1024).unwrap();
        let actual = snap.policy(987, expected.len()).unwrap();
        assert_eq!(
            actual.sigma[..expected.len()]
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
    }
    std::fs::remove_dir_all(d).unwrap();
}
#[test]
fn zero_own_reach_returns_explicit_uniform_low_support() {
    let (p, hero, path, hist, n) = fixture();
    let d = dir("zero-reach");
    let mut menu = ActionList::new();
    abstract_actions(&State::new(&p.game), &p.sizing, &mut menu);
    let mut root = vec![0; menu.len()];
    root[0] = 1;
    let mut later = vec![0; n];
    later[0] = 1;
    let source = FrozenPolicy::from_rows(
        &p,
        0,
        BTreeMap::from([
            (infoset_key(HistKey::new().key(), 0), root),
            (infoset_key(hist.key(), 0), later),
        ]),
    )
    .unwrap();
    let file = d.join("0.bin");
    save_snapshot_new(&file, &source).unwrap();
    let mean = LazyAverage::load(&[file], &p, 1024 * 1024).unwrap();
    let q = mean.query(&path, hero, 0).unwrap();
    assert_eq!(q.own_reach_sum, 0.);
    assert_eq!(q.status, "low_support");
    assert_eq!(q.positive_current_snapshots, 0);
    assert_eq!(q.current_rows, 1);
    assert!(q
        .probabilities
        .iter()
        .all(|&x| x == (1f32 / n as f32) as f64));
    std::fs::remove_dir_all(d).unwrap();
}
#[test]
fn every_root_class_has_full_frozen_policy_support() {
    let (p, hero, _, _, _) = fixture();
    let d = dir("all-classes");
    let mut menu = ActionList::new();
    abstract_actions(&State::new(&p.game), &p.sizing, &mut menu);
    let rows: BTreeMap<_, _> = (0..169)
        .map(|bucket| {
            let mut r = vec![0; menu.len()];
            r[bucket as usize % menu.len()] = 1;
            (infoset_key(HistKey::new().key(), bucket), r)
        })
        .collect();
    let source = FrozenPolicy::from_rows(&p, 0, rows).unwrap();
    let file = d.join("0.bin");
    let metadata = save_snapshot_new(&file, &source).unwrap();
    assert_eq!(metadata.rows, 169);
    let mean = LazyAverage::load(&[file], &p, 1024 * 1024).unwrap();
    for bucket in 0..169 {
        let q = mean.query(&[], hero, bucket).unwrap();
        assert_eq!(q.status, "informed");
        assert_eq!(q.positive_current_snapshots, 1);
        assert_eq!(q.probabilities[bucket as usize % menu.len()], 1.);
    }
    std::fs::remove_dir_all(d).unwrap();
}
#[test]
fn query_rejects_present_menu_shape_and_illegal_history() {
    let (p, hero, _, _, _) = fixture();
    let d = dir("shape");
    let file = d.join("0.bin");
    let source = FrozenPolicy::from_rows(
        &p,
        0,
        BTreeMap::from([(infoset_key(HistKey::new().key(), 0), vec![1, 0])]),
    )
    .unwrap();
    save_snapshot_new(&file, &source).unwrap();
    let mean = LazyAverage::load(&[file], &p, 1024 * 1024).unwrap();
    assert!(mean
        .query(&[], hero, 0)
        .unwrap_err()
        .contains("menu mismatch"));
    assert!(mean.query(&[usize::MAX], hero, 0).is_err());
    std::fs::remove_dir_all(d).unwrap();
}
#[test]
fn snapshot_bounds_checksum_duplicate_index_and_immutable_publish_fail_closed() {
    let (p, _, _, _, _) = fixture();
    let d = dir("corrupt");
    let path = d.join("0.bin");
    let source = FrozenPolicy::from_rows(
        &p,
        0,
        BTreeMap::from([(123, vec![1, 0]), (456, vec![1, 2])]),
    )
    .unwrap();
    let meta = save_snapshot_new(&path, &source).unwrap();
    let good = std::fs::read(&path).unwrap();
    assert_eq!(
        meta.sha256,
        hex(ring::digest::digest(&ring::digest::SHA256, &good).as_ref())
    );
    assert!(save_snapshot_new(&path, &source).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), good);
    assert!(Snapshot::load(&path, good.len() as u64 - 1).is_err());
    assert!(LazyAverage::load(&[path.clone(), path.clone()], &p, 1024 * 1024).is_err());
    let snap = Snapshot::load(&path, 1024 * 1024).unwrap();
    fn resigned(bytes: &mut [u8]) {
        let n = bytes.len() - 32;
        let digest = ring::digest::digest(&ring::digest::SHA256, &bytes[..n]);
        bytes[n..].copy_from_slice(digest.as_ref());
    }
    for pos in [0, 8, good.len() - 1] {
        let mut bad = good.clone();
        bad[pos] ^= 1;
        std::fs::write(&path, bad).unwrap();
        assert!(Snapshot::load(&path, 1024 * 1024).is_err());
    }
    for n in [0, 7, good.len() - 1] {
        std::fs::write(&path, &good[..n]).unwrap();
        assert!(Snapshot::load(&path, 1024 * 1024).is_err());
    }
    let mut bad = good.clone();
    bad[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    resigned(&mut bad);
    std::fs::write(&path, bad).unwrap();
    assert!(Snapshot::load(&path, 1024 * 1024).is_err());
    let mut bad = good.clone();
    let a = snap.index_start;
    bad[a + 16..a + 24].copy_from_slice(&good[a..a + 8]);
    resigned(&mut bad);
    std::fs::write(&path, bad).unwrap();
    assert!(Snapshot::load(&path, 1024 * 1024)
        .err().unwrap()
        .contains("duplicate"));
    for meta in [
        0u64,
        2 | (3 << 8) | (1 << 10),
        2 | (2 << 8) | (1 << 10) | (u64::MAX << OFFSET_SHIFT),
    ] {
        let mut bad = good.clone();
        bad[a + 8..a + 16].copy_from_slice(&meta.to_le_bytes());
        resigned(&mut bad);
        std::fs::write(&path, bad).unwrap();
        assert!(Snapshot::load(&path, 1024 * 1024).is_err());
    }
    std::fs::remove_dir_all(d).unwrap();
}
