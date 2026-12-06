//! Real V7 traversals over an isolated small card abstraction. Never opens a
//! production checkpoint. A serial pool makes all update ordering reproducible.
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::Ordering::Relaxed,
};
use zoom8_mccfr::{
    game::{ActionList, BetSizing, GameConfig, HistKey, State, Street},
    io, mixed, snapshot,
    store::Store,
    street_stats::StreetStats,
    trainer::{Bucketer, PlRecorder, Schedule, Trainer},
};

struct MiniCards;
impl Bucketer for MiniCards {
    fn bucket(&self, street: Street, hole: [u8; 2], board: &[u8]) -> u32 {
        assert_eq!(board.len(), street.board_len());
        u32::from(hole[0] / 4 + hole[1] / 4 + board.iter().map(|c| c / 4).sum::<u8>()) % 4
    }
    fn n_buckets(&self, _: Street) -> u32 {
        4
    }
    fn iteration_root(&self, game: &GameConfig, seed: u64, iteration: u64) -> State {
        mixed::root(game, seed, iteration)
    }
    fn history_key(&self, s: &State, h: &HistKey, z: &BetSizing) -> u64 {
        mixed::history_key_v7(s, h, z)
    }
    fn advance_history(&self, s: &State, h: HistKey, menu: &ActionList, i: usize) -> HistKey {
        mixed::advance_menu_history(mixed::FORMAT_V7, s, h, menu, i)
    }
}

fn fixture(store: Store) -> Trainer<'static, MiniCards> {
    let mut t = Trainer::with_store(
        GameConfig::default(),
        BetSizing::formal_v5(),
        Schedule {
            discount_interval: 8,
            lcfr_until: 20,
            prune_after: u64::MAX,
            prune_prob: 0.95,
            prune_threshold: -300_000_000,
            strategy_interval: 8,
            avg_after: 8,
        },
        &MiniCards,
        store,
        717321,
    );
    t.atomic_regret_updates = true;
    t.guard_average_count = true;
    t.pl_recording = Some(PlRecorder::formal());
    t.batch_size = 32;
    t.street_stats = Some(StreetStats::for_store(&t.store, 0, 0).unwrap());
    t
}
fn persist(t: &Trainer<'_, MiniCards>, dir: &Path, at: u64) {
    fs::create_dir(dir).unwrap();
    io::save_verified(&t.store, &dir.join("blueprint.bin")).unwrap();
    t.street_stats
        .as_ref()
        .unwrap()
        .save(&dir.join("streets"), &t.store, at)
        .unwrap();
    t.pl_recording
        .as_ref()
        .unwrap()
        .save_formal(&dir.join("fill"))
        .unwrap();
    snapshot::accumulate_into(&t.store, &dir.join("absent"), &dir.join("sum")).unwrap();
}
fn load(dir: &Path, work: Option<&Path>, at: u64) -> Trainer<'static, MiniCards> {
    let src = dir.join("blueprint.bin");
    let store = match work {
        Some(p) => io::load_v7_disk(&src, p).unwrap(),
        None => io::load_packed(&src, 1 << 20, 1 << 19, true).unwrap(),
    };
    let mut t = fixture(store);
    t.street_stats = Some(StreetStats::load(&dir.join("streets"), &t.store, at).unwrap());
    t.pl_recording = Some(PlRecorder::load_formal(&dir.join("fill"), &t.store).unwrap());
    t
}
fn verify(expected: &Store, actual: &Store) {
    assert_eq!(
        (expected.infosets(), expected.used_slots()),
        (actual.infosets(), actual.used_slots())
    );
    for (key, s) in expected.entries() {
        let other = actual.lookup_raw_key(key).unwrap();
        assert_eq!(
            (s.offset, s.n_actions, s.with_avg),
            (other.offset, other.n_actions, other.with_avg)
        );
        for (c, d) in expected
            .raw(s.offset, s.len() as usize)
            .iter()
            .zip(actual.raw(other.offset, other.len() as usize))
        {
            assert_eq!(c.load(Relaxed), d.load(Relaxed));
        }
    }
}
fn folder(s: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!(
        "v7-disk-real-{s}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&p).unwrap();
    p
}

#[test]
fn same_serial_traversals_from_published_state_match_every_cell_flag_and_snapshot() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let dir = folder("serial");
            let first = fixture(Store::with_packed_index(1 << 20, 1 << 19));
            first.run(0, 4, |_, _, _| {});
            let source = dir.join("source");
            persist(&first, &source, 4);
            drop(first);
            let mem = load(&source, None, 4);
            let disk = load(&source, Some(&dir.join("work")), 4);
            mem.run(4, 18, |_, _, _| {});
            disk.run(4, 18, |_, _, _| {});
            assert_eq!(disk.iterations.load(Relaxed), 14);
            assert!(disk.visits_by_street.iter().all(|n| n.load(Relaxed) > 0));
            assert!(disk.average_triggers.load(Relaxed) > 0);
            assert_eq!(disk.nodes.load(Relaxed), mem.nodes.load(Relaxed));
            verify(&mem.store, &disk.store);
            let a = dir.join("mem");
            let b = dir.join("disk");
            persist(&mem, &a, 18);
            persist(&disk, &b, 18);
            assert!(
                fs::metadata(b.join("fill")).unwrap().len() > 16,
                "fixture must exercise real preflop supplementary counts"
            );
            assert_eq!(snapshot::snapshot_count(&b.join("sum")).unwrap(), 1);
            for name in ["streets", "fill", "sum"] {
                assert_eq!(
                    fs::read(a.join(name)).unwrap(),
                    fs::read(b.join(name)).unwrap(),
                    "{name}"
                );
            }
            eprintln!(
                "serial rows={} cells={} nodes={} average_calls={}",
                disk.store.infosets(),
                disk.store.used_slots(),
                disk.nodes.load(Relaxed),
                disk.average_triggers.load(Relaxed)
            );
            drop(disk);
            fs::remove_dir_all(dir).unwrap();
        });
}
#[test]
fn actual_twenty_thread_batches_stop_publish_and_resume_from_same_boundary() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(20)
        .build()
        .unwrap()
        .install(|| {
            let dir = folder("parallel");
            let mut first = fixture(Store::with_disk(&dir.join("initial"), 0).unwrap());
            first.sched.avg_after = 40;
            first.sched.lcfr_until = 0;
            let mut stop = 0;
            first.run_while(0, 64, |_, t, _| {
                stop = t;
                false
            });
            assert_eq!(stop, 32);
            assert_eq!(first.iterations.load(Relaxed), 32);
            let saved = dir.join("saved");
            persist(&first, &saved, stop);
            let mut restarted = load(&saved, Some(&dir.join("again")), stop);
            verify(&first.store, &restarted.store);
            assert_eq!(
                first.street_stats.as_ref().unwrap().report(),
                restarted.street_stats.as_ref().unwrap().report()
            );
            restarted.sched.avg_after = 40;
            restarted.sched.lcfr_until = 0;
            restarted.run(stop, 64, |_, _, _| {});
            assert_eq!(restarted.iterations.load(Relaxed), 32);
            assert!(restarted.store.infosets() > first.store.infosets());
            assert!(!restarted.store.is_full() && !restarted.resource_halt.load(Relaxed));
            assert!(restarted
                .visits_by_street
                .iter()
                .all(|n| n.load(Relaxed) > 0));
            eprintln!(
                "parallel before={} after={} cells={}",
                first.store.infosets(),
                restarted.store.infosets(),
                restarted.store.used_slots()
            );
            drop(first);
            drop(restarted);
            fs::remove_dir_all(dir).unwrap();
        });
}
