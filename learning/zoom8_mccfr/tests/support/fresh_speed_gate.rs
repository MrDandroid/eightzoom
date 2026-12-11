//! Fresh, fixed-workload throughput gate. Only present in the opt-in native test executable.
use super::*;

#[cfg(target_os = "linux")]
#[path = "split_pool_profile.rs"]
mod split_pool_profile;

pub(super) fn requested() -> bool { std::env::var_os("ZOOM8_SPEED_GATE_DIR").is_some() }

fn directory() -> PathBuf {
    let path = fs::canonicalize(std::env::var_os("ZOOM8_SPEED_GATE_DIR").unwrap()).unwrap();
    assert_eq!(path.parent().unwrap().join("frozen-plan.json").is_file(), true);
    path
}

pub(super) fn measure(trainer: &mut Trainer<'_, Tables>, config: &Config, run: &Path, runtime: RuntimeStore) {
    assert_eq!(fs::canonicalize(run).unwrap(), directory());
    let normal = match std::env::var("ZOOM8_SPEED_GATE_MODE").unwrap().as_str() {
        "normal" => true, "growth" => false, _ => panic!("unknown gate mode")
    };
    let batch = if normal {65_536} else {4_096};
    let warm = if normal { 65_536 } else { 81_920 };
    let count = if normal { 262_144 } else { 131_072 };
    assert_eq!(config.seed, 11);
    assert_eq!(config.planned_iterations, 30_000_000_000);
    assert_eq!(config.batch_size, 256);
    assert_eq!(trainer.iterations.load(Relaxed), 0);
    assert_eq!(trainer.store.infosets(), 0);
    assert!(matches!(runtime.threads, 112 | 224));
    assert_eq!(rayon::current_num_threads(), runtime.threads);
    // With a reduced initial table the stress case must compare equal-size real
    // batches even when it grows. No other training or resource setting changes.
    let mut bench_config = config.clone();
    if !normal { bench_config.batch_size = batch; trainer.batch_size = batch; }
    assert_eq!(trainer.batch_size, batch, "fresh normal run did not qualify for the common large batch");
    let mut cp = TrainingCheckpoints::new(&bench_config, run, &trainer.store, None, runtime);
    cp.guard_timed_store = true;
    cp.compressed = true;
    assert!(cp.preflight(trainer), "preflight: {:?}", cp.disk_stop);
    let initial = (trainer.store.index_capacity(), trainer.store.capacity());
    let warmup = timed(trainer, &mut cp, 0, warm, "warm");
    assert_eq!(warmup["batches"], warm / batch);
    #[cfg(target_os = "linux")]
    if std::env::var("ZOOM8_POOL_SPLIT_PROFILE").as_deref() == Ok("1") {
        assert!(!normal && runtime.threads == 224 && trainer.store.is_online());
        split_pool_profile::run(trainer, run);
        return;
    }
    let cap = trainer.store.index_capacity();
    let window = timed(trainer, &mut cp, warm, count, if normal { "normal" } else { "growth" });
    assert_eq!(window["batches"], count / batch);
    assert_eq!(trainer.batch_size, batch);
    let final_cap = trainer.store.index_capacity();
    assert!(run.join("config.json").is_file() && latest(run).is_none());
    let report = json!({"batch":batch,"workers":runtime.threads,"online":trainer.store.is_online(),"initial":initial,
                        "warm":warmup,"measure":window,"index_before":cap,"index_after":final_cap});
    write_new(&run.join("speed-gate.json"), &report);
}

#[test]
#[ignore = "requires the trained-table release environment and exclusive server CPUs"]
fn server_run() {
    let run = directory();
    assert_eq!(fs::read_dir(&run).unwrap().count(), 1);
    train_backend(&run.join("config.json"), &run, 30_000_000_000, None, None, false, false);
    assert!(run.join("speed-gate.json").exists());
}
