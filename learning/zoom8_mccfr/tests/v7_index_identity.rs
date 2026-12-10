//! Real public paths found by enumerating every admissible bucket of 84,359,979
//! distinct V7 histories. These are collision regressions, not frequency data.
use std::{fs, path::PathBuf, sync::atomic::Ordering::Relaxed};
use zoom8_mccfr::{
    game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey},
    io, mixed,
    sha_cards::Rng,
    snapshot,
    store::{infoset_key, Store},
    trainer::add_regret_atomic,
};

const PAIRS: &[((u32, u32), (u32, u32))] = &[
    ((88394365, 134), (69801229, 102)),
    ((129194732, 117), (40441613, 13)),
    ((129194732, 13), (40441613, 117)),
    ((123153091, 94), (15352244, 163)),
    ((82185553, 130), (3316079, 144)),
    ((130907886, 86), (114829573, 138)),
    ((133631576, 101), (118359144, 30)),
    ((31529578, 167), (124592024, 151)),
    ((31529578, 151), (124592024, 167)),
    ((108553271, 134), (87348638, 10)),
    ((108553271, 10), (87348638, 134)),
    ((116249048, 178), (114662426, 63)),
    ((93411965, 133), (120732354, 70)),
    ((93411965, 70), (120732354, 133)),
];

const SEED: u64 = 0x6b71af342ac180c9;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Q {
    h: u64,
    id: u32,
    n: usize,
    st: u8,
    actor: usize,
}
fn generate(g: &GameConfig, z: &BetSizing, id: u32) -> Q {
    let mut state = mixed::root(g, SEED, u64::from(id));
    let mut history = HistKey::new();
    let mut r = (u64::from(id) + 1).wrapping_mul(0x9e3779b97f4a7c15) ^ SEED;
    let mut next = || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        r >> 16
    };
    let depth = (7 + next() % 17) as u8;
    for d in 0..=depth {
        let mut menu = ActionList::new();
        abstract_actions(&state, z, &mut menu);
        let n = menu.len();
        assert!(n > 0);
        let x = next() % 100;
        let passive = usize::from(menu.get(0) == Action::Fold);
        let selected = if x < 18 {
            0
        } else if x < 56 {
            passive
        } else {
            (next() % n as u64) as usize
        };
        let mut after = state.clone();
        after.apply(menu.get(selected));
        if d == depth || after.is_terminal() {
            let h = mixed::history_key_v7_from_menu(&state, &history, z, &menu);
            assert_eq!(h, mixed::history_key_v7(&state, &history, z));
            return Q {
                h,
                id,
                n,
                st: state.street().idx() as u8,
                actor: state.to_act().unwrap(),
            };
        }
        history = mixed::advance_menu_history(mixed::FORMAT_V7, &state, history, &menu, selected);
        state = after;
    }
    unreachable!()
}

fn paths() -> Vec<(Q, u32)> {
    let mut rows = Vec::new();
    for &(left, right) in PAIRS {
        for (id, bucket) in [left, right] {
            let q = generate(&GameConfig::default(), &BetSizing::formal_v5(), id);
            assert!(bucket < if q.st == 0 { 169 } else { 200 });
            rows.push((q, bucket));
        }
        let [(a, b), (c, d)] = rows[rows.len() - 2..] else {
            unreachable!()
        };
        assert_ne!((a.h, b), (c.h, d));
        assert_eq!(infoset_key(a.h, b), infoset_key(c.h, d));
    }
    rows
}

#[test]
#[ignore = "requires real frozen ZOOM8_BUCKETS"]
fn deal_witnesses() {
    let dir = PathBuf::from(std::env::var_os("ZOOM8_BUCKETS").unwrap());
    let tables = zoom8_mccfr::sha_abstraction::tables::BucketTables::load(&dir).unwrap();
    let mut rng = Rng::new(SEED);
    for (q, b) in paths() {
        let n = [0, 3, 4, 5][q.st as usize];
        assert!(
            (0..1_000_000).any(|_| {
                let deal = Deal::random(&mut rng);
                tables.bucket(deal.holes[q.actor], &deal.board[..n]) == b
            }),
            "unreachable bucket {q:?} {b}"
        );
    }
}

fn temp(name: &str) -> PathBuf {
    let parent = std::env::temp_dir().join(format!(
        "v7-identity-{}-{}-{}",
        name,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&parent).unwrap();
    parent
}

#[test]
fn alias_pairs_survive_simultaneous_updates_save_restore_and_export() {
    let base = temp("pairs");
    let rows = paths();
    assert_eq!(
        rows.chunks_exact(2)
            .filter(|p| (p[0].0.n, p[0].0.st == 0) == (p[1].0.n, p[1].0.st == 0))
            .count(),
        3
    );
    let mut store = Store::with_packed_index(2048, 80);
    store.enable_parallel_claims();
    let workers: usize = std::env::var("V7_TEST_WORKERS")
        .unwrap_or_else(|_| "20".into())
        .parse()
        .unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .unwrap();
    pool.broadcast(|ctx| {
        for j in 0..rows.len() {
            let i = (j + ctx.index()) % rows.len();
            let (q, b) = rows[i];
            let slot = store.infoset(q.h, b, q.n, 200, q.st == 0);
            add_regret_atomic(&store, slot, i % 2, (i + 1) as f32);
            if q.st == 0 {
                store.bump_avg(slot, i % 2)
            }
        }
    });
    assert_eq!((store.infosets(), store.collisions()), (rows.len(), 0));
    let sums = base.join("sums");
    snapshot::accumulate(&store, &sums).unwrap();
    let original = base.join("original");
    io::save(&store, &original).unwrap();
    let bytes = fs::read(&original).unwrap();
    assert_eq!(&bytes[..8], b"PLBP5\0\0\0");
    assert_eq!(
        bytes.len(),
        24 + rows.len() * 18 + 4 * store.used_slots() as usize
    );
    let disk = io::load_v7_disk(&original, &base.join("scratch")).unwrap();
    let copy = base.join("copy");
    io::save_in_reference_order(&disk, &original, &copy).unwrap();
    assert_eq!(bytes, fs::read(&copy).unwrap());
    let restored = io::load(&copy, 0, 0).unwrap();
    for s in [&store, &disk, &restored] {
        for (i, &(q, b)) in rows.iter().enumerate() {
            let a = s.lookup_shaped(q.h, b, q.n, q.st == 0).unwrap();
            assert!(s.lookup_raw_key(infoset_key(q.h, b)).is_none());
            assert_eq!(
                s.regrets(a).at(i % 2).load(Relaxed),
                ((i + 1) * workers) as i32
            );
            assert_eq!(s.regrets(a).at(1 - i % 2).load(Relaxed), 0);
            if q.st == 0 {
                assert_eq!(s.avg(a).at(i % 2).load(Relaxed), workers as i32)
            }
        }
        snapshot::export_average_in_place(s, Some(&sums)).unwrap();
        for (i, &(q, b)) in rows.iter().enumerate() {
            let a = s.lookup(q.h, b).unwrap();
            let mut probs = vec![0.; q.n];
            s.strategy(a, &mut probs);
            assert_eq!(probs[i % 2], 1.);
        }
    }
    drop(disk);
    fs::remove_dir_all(base).unwrap();
}

#[test]
fn all_bucket_and_parity_variants_of_one_hash_have_separate_rows() {
    let salt = 0x9e37_79b9_7f4a_7c15u64;
    let seed = [0xe63f_c550_fb61_4feau64, 0x61c0_fb49_7118_598a];
    let hash = infoset_key(seed[0], 0);
    let s = Store::with_packed_index(4096, 600);
    for b in 0..255u32 {
        for (bit, &h) in seed.iter().enumerate() {
            let history = h ^ salt ^ salt.wrapping_mul(u64::from(b) + 1);
            assert_eq!(infoset_key(history, b), hash);
            let row = s.infoset(history, b, 2, 255, false);
            assert_eq!(row.offset, 4 * u64::from(b) + 2 * bit as u64);
        }
    }
    assert_eq!(s.infosets(), 510);
    assert!(s.entries().iter().all(|(key, _)| *key == hash));
    for b in (0..255u32).rev() {
        for (bit, &h) in seed.iter().enumerate() {
            let history = h ^ salt ^ salt.wrapping_mul(u64::from(b) + 1);
            let row = s.lookup(history, b).unwrap();
            assert_eq!(row.offset, 4 * u64::from(b) + 2 * bit as u64);
        }
    }
}

#[test]
fn concurrent_updates_after_legacy_import_do_not_keep_sharing_one_row() {
    let base = temp("legacy-writers");
    let path = base.join("old");
    let a = 0xe63f_c550_fb61_4fea;
    let b = 0x61c0_fb49_7118_598a;
    let old = Store::with_index(256, 32);
    let slot = old.infoset(a, 0, 3, 1, true);
    old.bump_avg(slot, 2);
    io::save(&old, &path).unwrap();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(20)
        .build()
        .unwrap();
    for (i, s) in [
        io::load_packed(&path, 256, 32, true).unwrap(),
        io::load_v7_disk(&path, &base.join("scratch")).unwrap(),
    ]
    .into_iter()
    .enumerate()
    {
        pool.broadcast(|ctx| {
            for k in 0..128 {
                let side = (ctx.index() + k) % 2;
                let hit = s.infoset([a, b][side], 0, 3, 1, true);
                s.bump_avg(hit, side);
            }
        });
        assert_eq!(s.infosets(), 2);
        let out = base.join(format!("typed-{i}"));
        io::save(&s, &out).unwrap();
        let t = io::load_packed(&out, 256, 32, true).unwrap();
        let mut inherited = 0;
        for (side, h) in [a, b].into_iter().enumerate() {
            let row = t.lookup(h, 0).unwrap();
            assert_eq!(t.avg(row).at(side).load(Relaxed), 1280);
            assert_eq!(t.avg(row).at(1 - side).load(Relaxed), 0);
            inherited += t.avg(row).at(2).load(Relaxed);
        }
        assert_eq!(inherited, 1);
    }
    fs::remove_dir_all(base).unwrap();
}

#[test]
fn legacy_row_is_preserved_without_attaching_an_invented_identity() {
    let base = temp("legacy");
    let old = base.join("old");
    let new = base.join("new");
    let a = 0xe63f_c550_fb61_4fea;
    let b = 0x61c0_fb49_7118_598a;
    assert_eq!(infoset_key(a, 0), infoset_key(b, 0));
    let old_store = Store::with_index(256, 32);
    let slot = old_store.infoset(a, 0, 3, 1, true);
    old_store.bump_avg(slot, 2);
    io::save(&old_store, &old).unwrap();
    let mixed = io::load_packed(&old, 256, 32, true).unwrap();
    assert!(mixed.lookup_shaped(b, 0, 2, false).is_none());
    let extra = mixed.infoset(b, 0, 2, 1, false);
    assert_ne!(slot.offset, extra.offset);
    mixed.add_regret(extra, 1, 91.);
    io::save(&mixed, &new).unwrap();
    let restored = io::load_packed(&new, 256, 32, true).unwrap();
    assert_eq!(restored.lookup_shaped(a, 0, 3, true), Some(slot));
    assert_eq!(restored.avg(slot).at(2).load(Relaxed), 1);
    assert_eq!(restored.lookup_shaped(b, 0, 2, false), Some(extra));
    assert_eq!(restored.regrets(extra).at(1).load(Relaxed), 91);
    assert_eq!(restored.infosets(), 2);
    // An exact identity must take precedence even if an older untagged
    // descriptor of the requested shape lies earlier in the probe sequence.
    let mut ordered = fs::read(&new).unwrap();
    let mut records = ordered[24..60]
        .chunks_exact(18)
        .map(|r| r.to_vec())
        .collect::<Vec<_>>();
    records.sort_by_key(|r| u64::from_le_bytes(r[8..16].try_into().unwrap()) >> 46);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for order in 0..2 {
        ordered[24..60].copy_from_slice(&records.concat());
        fs::write(&new, &ordered).unwrap();
        for table in [
            pool.install(|| io::load_packed(&new, 256, 32, true))
                .unwrap(),
            pool.install(|| io::load_v7_disk(&new, &base.join(format!("disk-{order}"))))
                .unwrap(),
        ] {
            assert_eq!(table.lookup_shaped(b, 0, 3, true), None);
            assert!(
                table.try_infoset(b, 0, 3, 1, true).is_none(),
                "must not update an unrelated legacy row"
            );
            assert_eq!(table.infoset(b, 0, 2, 1, false), extra);
            assert_eq!(table.infosets(), 2);
        }
        records.reverse();
    }
    let mut bytes = fs::read(&new).unwrap();
    let invalid = base.join("invalid");
    for rec in bytes[24..60].chunks_exact_mut(18) {
        let old = u64::from_le_bytes(rec[8..16].try_into().unwrap());
        rec[8..16].copy_from_slice(&((old & ((1 << 46) - 1)) | (9 << 46)).to_le_bytes());
    }
    fs::write(&invalid, &bytes).unwrap();
    assert!(io::load_packed(&invalid, 256, 32, true).is_err());
    bytes[32..40].copy_from_slice(&(511u64 << 46).to_le_bytes());
    fs::write(&invalid, bytes).unwrap();
    assert!(io::load_packed(&invalid, 256, 32, true).is_err());
    fs::remove_dir_all(base).unwrap();
}
