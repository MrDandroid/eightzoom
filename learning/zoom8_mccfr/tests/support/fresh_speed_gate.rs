//! Fresh, fixed-workload throughput gate. Only present in the opt-in native test executable.
use super::*;

pub(super) fn requested() -> bool { std::env::var_os("ZOOM8_SPEED_GATE_DIR").is_some() }

fn directory() -> PathBuf {
    let path = fs::canonicalize(std::env::var_os("ZOOM8_SPEED_GATE_DIR").unwrap()).unwrap();
    assert_eq!(path.parent().unwrap().join("frozen-plan.json").is_file(), true);
    path
}

pub(super) fn measure(trainer: &mut Trainer<'_, Tables>, config: &Config, run: &Path, runtime: RuntimeStore) {
    assert_eq!(fs::canonicalize(run).unwrap(), directory());
    let mode = std::env::var("ZOOM8_SPEED_GATE_MODE").unwrap();
    let normal = mode == "normal";
    let (batch, warm, count) = match mode.as_str() {
        "normal" => (65_536,65_536,262_144),
        "growth" => (4_096,81_920,131_072),
        // Fresh supplementary case; use a common stream, a small initial online
        // index, and a fixed ample index on the fixed-reference arm. The original
        // two gates above are unchanged.
        "multigrowth" => (4_096,8_192,524_288),
        _ => panic!("unknown gate mode"),
    };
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
    let cap = trainer.store.index_capacity();
    let window = timed(trainer, &mut cp, warm, count, &mode);
    assert_eq!(window["batches"], count / batch);
    assert_eq!(trainer.batch_size, batch);
    let final_cap = trainer.store.index_capacity();
    assert!(run.join("config.json").is_file() && latest(run).is_none());
    let times = window["batch_times"].as_array().unwrap();
    let changes = times.iter().enumerate().filter_map(|(i,b)| (b[2] == true).then_some(i)).collect::<Vec<_>>();
    let post = changes.last().and_then(|&last| times.get(last+1)).map(|b| {
        let start = b[0].as_u64().unwrap();
        let seconds = window["seconds"].as_f64().unwrap() - b[1].as_f64().unwrap();
        json!({"start":start,"iterations":warm+count-start,"seconds":seconds})
    });
    let report = json!({"mode":mode,"sealed":std::env::var("ZOOM8_SEALED_GENERATIONS").as_deref()==Ok("1"),
                        "growth_batches":changes.len(),"post_last_growth":post,"batch":batch,"workers":runtime.threads,"online":trainer.store.is_online(),"initial":initial,
                        "warm":warmup,"measure":window,"index_before":cap,"index_after":final_cap});
    write_new(&run.join("speed-gate.json"), &report);
    if mode == "multigrowth" && trainer.store.is_online() {
        assert!(changes.len() >= 3, "supplementary gate did not span three actual index growth batches");
        assert!(post.and_then(|p|p["iterations"].as_u64()).unwrap_or(0) >= batch*4,
                "fewer than four measured batches after last growth");
    }
}

#[test]
#[ignore = "requires the trained-table release environment and exclusive server CPUs"]
fn server_run() {
    let run = directory();
    assert_eq!(fs::read_dir(&run).unwrap().count(), 1);
    train_backend(&run.join("config.json"), &run, 30_000_000_000, None, None, false, false);
    assert!(run.join("speed-gate.json").exists());
}
