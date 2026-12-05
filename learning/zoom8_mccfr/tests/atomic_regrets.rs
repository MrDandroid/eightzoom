use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Barrier};
use zoom8_mccfr::store::{Slot, Store, REGRET_FLOOR};
use zoom8_mccfr::trainer::add_regret_atomic;
fn increments(store: &Arc<Store>, slot: Slot, workers: usize, n: usize, atomic: bool) {
    let barrier = Arc::new(Barrier::new(workers));
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let s = Arc::clone(store);
            let b = Arc::clone(&barrier);
            scope.spawn(move || {
                b.wait();
                for _ in 0..n {
                    if atomic {
                        add_regret_atomic(&s, slot, 0, 1.);
                    } else {
                        s.add_regret(slot, 0, 1.);
                    }
                }
            });
        }
    });
}
#[test]
fn legacy_shared_cell_diagnostic_records_lost_updates() {
    for workers in [4, 8] {
        let s = Arc::new(Store::new(32));
        let slot = s.infoset(1, 0, 2, 1, false);
        let n = 200000;
        increments(&s, slot, workers, n, false);
        let actual = s.regrets(slot).at(0).load(Relaxed);
        let expected = (workers * n) as i32;
        println!(
            "legacy workers={workers} expected={expected} observed={actual} lost={}",
            expected - actual
        );
        assert!((1..=expected).contains(&actual));
    }
}
#[test]
fn atomic_shared_cell_retains_every_increment_at_1_2_4_8_workers() {
    for workers in [1, 2, 4, 8] {
        let s = Arc::new(Store::new(32));
        let slot = s.infoset(2, 0, 2, 1, false);
        let n = 100000;
        increments(&s, slot, workers, n, true);
        assert_eq!(
            s.regrets(slot).at(0).load(Relaxed),
            (workers * n) as i32,
            "workers={workers}"
        );
    }
}
#[test]
fn serial_rounding_and_clamps_equal_legacy() {
    let s = Store::new(32);
    let old = s.infoset(3, 0, 2, 1, false);
    let atomic = s.infoset(4, 0, 2, 1, false);
    for initial in [REGRET_FLOOR, -1, 0, 1, i32::MAX] {
        for delta in [
            -1e12,
            -310000000.,
            -2.5,
            -0.5,
            -0.49,
            0.,
            0.49,
            0.5,
            2.5,
            310000000.,
            1e12,
            f32::NAN,
        ] {
            s.regrets(old).at(0).store(initial, Relaxed);
            s.regrets(atomic).at(0).store(initial, Relaxed);
            s.add_regret(old, 0, delta);
            add_regret_atomic(&s, atomic, 0, delta);
            assert_eq!(
                s.regrets(old).at(0).load(Relaxed),
                s.regrets(atomic).at(0).load(Relaxed),
                "initial={initial} delta={delta}"
            );
        }
    }
}
#[test]
fn concurrent_allocation_has_one_slot_and_persists_exact_updates() {
    let s = Arc::new(Store::new(128));
    let barrier = Arc::new(Barrier::new(8));
    let mut slots = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..8 {
            let s = Arc::clone(&s);
            let b = Arc::clone(&barrier);
            handles.push(scope.spawn(move || {
                b.wait();
                let slot = s.infoset(5, 0, 2, 1, true);
                for _ in 0..10000 {
                    add_regret_atomic(&s, slot, 1, 1.);
                }
                slot
            }));
        }
        for h in handles {
            slots.push(h.join().unwrap());
        }
    });
    assert!(slots.iter().all(|slot| *slot == slots[0]));
    assert_eq!(s.infosets(), 1);
    assert_eq!(s.used_slots(), 4);
    assert_eq!(s.regrets(slots[0]).at(1).load(Relaxed), 80000);
    let dir = std::env::var_os("ZOOM8_TEST_OUTPUT_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let p = dir.join(format!("atomic-regrets-{}.bin", std::process::id()));
    zoom8_mccfr::io::save(&s, &p).unwrap();
    let loaded = blueprint::io::load(&p, 128, 64).unwrap();
    let slot = loaded.lookup(5, 0).unwrap();
    assert_eq!(slot, slots[0]);
    assert_eq!(loaded.regrets(slot)[1].load(Relaxed), 80000);
    std::fs::remove_file(p).unwrap();
}

#[test]
fn legacy_default_and_atomic_opt_in_have_identical_serial_traversals() {
    use zoom8_mccfr::game::{BetSizing, GameConfig, Street};
    use zoom8_mccfr::trainer::{Bucketer, Schedule, Trainer};
    struct OneBucket;
    impl Bucketer for OneBucket {
        fn bucket(&self, _: Street, _: [u8; 2], _: &[u8]) -> u32 {
            0
        }
        fn n_buckets(&self, _: Street) -> u32 {
            1
        }
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let mut sizing = BetSizing::default();
            sizing.max_raises = [0; 4];
            let schedule = Schedule {
                discount_interval: 4,
                lcfr_until: 12,
                prune_after: 0,
                prune_prob: 0.95,
                prune_threshold: -300000000,
                strategy_interval: 2,
                avg_after: 0,
            };
            let old = Trainer::new(
                GameConfig::default(),
                sizing.clone(),
                schedule.clone(),
                &OneBucket,
                1 << 18,
                751,
            );
            let mut atomic = Trainer::new(
                GameConfig::default(),
                sizing,
                schedule,
                &OneBucket,
                1 << 18,
                751,
            );
            assert!(!old.atomic_regret_updates);
            assert!(!atomic.atomic_regret_updates);
            atomic.atomic_regret_updates = true;
            old.run(0, 12, |_, _, _| {});
            atomic.run(0, 12, |_, _, _| {});
            assert!(!old.resource_halt.load(Relaxed));
            assert!(!atomic.resource_halt.load(Relaxed));
            let rows = |store: &Store| {
                let mut rows: Vec<_> = store
                    .entries()
                    .into_iter()
                    .map(|(key, slot)| {
                        (
                            key,
                            slot.offset,
                            slot.n_actions,
                            slot.with_avg,
                            store
                                .raw(slot.offset, slot.len() as usize)
                                .iter()
                                .map(|v| v.load(Relaxed))
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect();
                rows.sort_by_key(|r| r.0);
                rows
            };
            assert_eq!(rows(&old.store), rows(&atomic.store));
            assert_eq!(old.nodes.load(Relaxed), atomic.nodes.load(Relaxed));
            assert_eq!(
                old.average_triggers.load(Relaxed),
                atomic.average_triggers.load(Relaxed)
            );
            assert_eq!(
                old.iterations.load(Relaxed),
                atomic.iterations.load(Relaxed)
            );
        });
}
