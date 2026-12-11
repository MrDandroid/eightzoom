//! Isolated from production. Run from a newly-created directory containing only the frozen config.
use super::*;
use std::sync::OnceLock;

static START: OnceLock<Instant> = OnceLock::new();

#[test]
#[ignore = "real local training benchmark; requires frozen config, real bucket files and isolated run directory"]
fn run() {
    let run = PathBuf::from(std::env::var_os("ZOOM8_LOCAL_AB_DIR").expect("new isolated run directory"));
    assert_eq!(fs::read_dir(&run).unwrap().count(), 1, "require only config.json before launch");
    assert!(run.join("config.json").is_file());
    START.set(Instant::now()).unwrap();
    train_backend(&run.join("config.json"), &run, 30_000_000_000, None, None, false, false);
    assert!(run.join("measurement.json").is_file(), "admission or training failed");
}

pub(super) fn measure(trainer: &mut Trainer<'_, Tables>, config: &Config, run: &Path, runtime: RuntimeStore) {
    let iters: u64 = std::env::var("ZOOM8_LOCAL_AB_ITERS").unwrap().parse().unwrap();
    let clock = START.get().unwrap();
    assert_eq!(config.planned_iterations, 30_000_000_000);
    assert_eq!(config.seed, 11);
    assert!(iters > 0 && iters < config.schedule.discount_interval);
    assert!(trainer.store.is_online());
    assert_eq!(trainer.batch_size, 256);
    assert_eq!(trainer.store.infosets(), 0);
    let portable_flags = std::env::var("ZOOM8_LOCAL_AB_PRODUCTION_FLAGS").as_deref() == Ok("1");
    if portable_flags {
        for name in ["ZOOM8_FAST_CLAIMS", "ZOOM8_COMBINE_CLAIMS", "ZOOM8_PARALLEL_LEDGER"] {
            assert_eq!(std::env::var(name).as_deref(), Ok("1"));
        }
        // Linux's native startup has already performed these three operations.
        // Invoke the identical implementations in this isolated Windows test.
        #[cfg(windows)]
        {
            let store = std::sync::Arc::get_mut(&mut trainer.store).expect("fresh exclusive index");
            store.enable_parallel_claims();
            store.enable_chunk_preparation();
            trainer.pl_recording.as_mut().unwrap().partition(store.capacity());
        }
    }
    let mut cp = TrainingCheckpoints::new(config, run, &trainer.store, None, runtime);
    cp.guard_timed_store = true;
    assert!(cp.preflight(trainer), "{:?}", cp.disk_stop);
    let initial_rows = trainer.store.index_capacity();
    let started = clock.elapsed().as_secs_f64();
    let mut samples = Vec::new();
    let mut at = 0;
    while at < iters {
        let from = at;
        let cap = trainer.store.index_capacity();
        let t0 = clock.elapsed().as_secs_f64();
        assert!(cp.prepare_online(trainer, from, None), "{:?}", cp.disk_stop);
        let t1 = clock.elapsed().as_secs_f64();
        let grew = trainer.store.index_capacity() != cap;
        trainer.run_while(from, iters, |trainer, completed, _| {
            at = completed;
            assert!(cp.observe(trainer, at, config.planned_iterations), "{:?}", cp.disk_stop);
            false
        });
        assert!(at > from && at - from <= 256);
        // Buffer until the measurement has ended. t0/t1 include the admission of this batch.
        samples.push((at, clock.elapsed().as_secs_f64(), t0, t1, grew));
    }
    let end = clock.elapsed().as_secs_f64();
    assert_eq!(trainer.iterations.load(Relaxed), iters);
    assert_eq!(trainer.store.collisions(), 0);
    assert!(!trainer.store.is_full() && !trainer.resource_halt.load(Relaxed));
    let report = json!({"iterations":iters,"end":end,"training_start":started,
        "workers":rayon::current_num_threads(),"batch":trainer.batch_size,"nodes":trainer.nodes.load(Relaxed),
        "portable_production_flags":portable_flags,
        "rows":trainer.store.infosets(),"slots":trainer.store.used_slots(),"initial_capacity":initial_rows,
        "final_capacity":trainer.store.index_capacity(),"config_sha256":hash(&run.join("config.json")),
        "samples":samples,"street_stats":trainer.street_stats.as_ref().unwrap().report()});
    write_new(&run.join("measurement.json"), &report);
    if std::env::var("ZOOM8_LOCAL_AB_SAVE").as_deref() == Ok("1") {
        io::save(&trainer.store, &run.join("blueprint.bin")).unwrap();
    }
    if std::env::var("ZOOM8_LOCAL_AB_DIGEST").as_deref() == Ok("1") {
        write_new(&run.join("logical.json"), &json!({"index":digest::index(&trainer.store),
            "arena":digest::arena(&trainer.store),"stats":trainer.street_stats.as_ref().unwrap().report()}));
    }
}
