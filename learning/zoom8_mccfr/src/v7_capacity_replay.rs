//! Controlled record replay for the V7 capacity checkpoint. Never starts self-play.
use super::*;
use std::sync::{atomic::AtomicUsize, Barrier};
use zoom8_mccfr::game::{abstract_actions, Action, ActionList, HistKey, State};
use zoom8_mccfr::trainer::PlRecorder;

const WORKERS: usize = 20;
const BATCHES: usize = 12;

struct Decision {
    state: State,
    history: HistKey,
    actions: usize,
}

fn four_streets(config: &Config, tables: &Tables) -> Vec<Decision> {
    let mut game = config.game.clone();
    game.stacks = profile_stacks(&game, true, config.seed, 42);
    let mut state = State::new(&game);
    let mut history = HistKey::new();
    let mut decisions = Vec::new();
    while decisions.len() < 4 {
        let mut menu = ActionList::new();
        abstract_actions(&state, &config.sizing, &mut menu);
        if decisions.len() == state.street().idx() {
            decisions.push(Decision {
                state: state.clone(),
                history,
                actions: menu.len(),
            });
        }
        let i = menu
            .as_slice()
            .iter()
            .position(|a| *a == Action::CheckCall)
            .unwrap();
        history = tables.advance_history(&state, history, &menu, i);
        state.apply(Action::CheckCall);
    }
    decisions
}

// Distinct allocated offsets have a fixed order. Within each row, workers race on insertion
// and on the real atomic regret adder. Include shared existing rows, fractional no-op
// writes, previously read-only rows first changed after resume, and permanently read-only rows.
fn replay_batch(trainer: &Trainer<'_, Tables>, decisions: &[Decision], batch: usize) {
    let barrier = Barrier::new(WORKERS);
    let failures = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for id in 0..WORKERS {
            let barrier = &barrier;
            let failures = &failures;
            scope.spawn(move || {
                for (street, d) in decisions.iter().enumerate() {
                    for operation in 0..if batch == 0 { 3 } else { 5 } {
                        barrier.wait();
                        if operation == 2 && id > street {
                            continue;
                        }
                        let (source, kind, delta) = match operation {
                            0 => (batch, 0, Some(2.0)),
                            1 => (batch, 1, Some(0.2)),
                            2 => (batch, 2, None),
                            3 => (batch - 1, 0, Some(2.0)),
                            _ => (batch - 1, 1, Some(2.0)),
                        };
                        // All bucket IDs are valid, deliberately fixed to select exact rows.
                        let bucket = (source * 3 + kind) as u32;
                        let slot = trainer.slot_for_bucket(
                            &d.state,
                            &d.history,
                            bucket,
                            d.actions,
                            d.state.to_act().unwrap(),
                        );
                        let Some(slot) = slot else {
                            failures.fetch_add(1, Relaxed);
                            continue;
                        };
                        if let Some(delta) = delta {
                            let changed = trainer.update_regret(d.state.street(), slot, 0, delta);
                            if changed != (delta >= 1.) {
                                failures.fetch_add(1, Relaxed);
                            }
                            if slot.with_avg && changed {
                                trainer.store.avg(slot).at(1).fetch_add(1, Relaxed);
                            }
                        }
                    }
                }
            });
        }
    });
    assert_eq!(
        failures.load(Relaxed),
        0,
        "dropped fixed record or incorrect no-op result"
    );
}

// Use a non-empty, known fill counter in the real supplementary ledger. Supplying a
// controlled observation avoids walking a training trajectory to obtain a fill count.
fn seed_fill(trainer: &mut Trainer<'_, Tables>, run: &Path, first: &Decision) {
    let history = trainer
        .bucketer
        .history_key(&first.state, &first.history, &trainer.sizing);
    let slot = trainer.store.lookup(history, 0).unwrap();
    assert!(slot.with_avg);
    let mut bytes = b"Z8FILL1\0".to_vec();
    for value in [1u64, slot.offset, 31] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let path = run.join("controlled-fill-input.bin");
    fs::write(&path, bytes).unwrap();
    trainer.pl_recording = Some(PlRecorder::load_formal(&path, &trainer.store).unwrap());
}

#[test]
#[ignore = "requires an isolated output directory, run tests/v7_capacity_replay.py"]
fn fixed_records() {
    let mode = std::env::var("ZOOM8_V7_REPLAY_MODE").unwrap();
    let run = PathBuf::from(std::env::var_os("ZOOM8_V7_REPLAY_DIR").unwrap());
    let config: Config =
        serde_json::from_reader(File::open(run.join("config.json")).unwrap()).unwrap();
    config.validate_training_profile().unwrap();
    assert_eq!(config.format, mixed::FORMAT_V7);
    let committed = latest(&run);
    if let Some((_, path)) = &committed {
        verify_checkpoint(path);
        let marker =
            serde_json::from_reader(File::open(path.join("complete.json")).unwrap()).unwrap();
        config.check_checkpoint_profile(&marker).unwrap();
        verify_formal_average(&config, path, &marker);
        assert_eq!(marker["config_sha256"], hash(&run.join("config.json")));
    }
    let batch_clock = |count: usize| {
        if count == 0 {
            0
        } else {
            config.schedule.avg_after + (count as u64 - 1) * config.snapshot_every / 3
        }
    };
    let start = committed.as_ref().map_or(0, |x| x.0);
    let start_batch = (0..=BATCHES).find(|&n| batch_clock(n) == start).unwrap();
    let small = matches!(mode.as_str(), "small" | "unchanged");
    let index_bytes: usize = if small { 16 * 128 } else { 16 * 4096 };
    let arena_bytes: usize = if mode == "arena" { 4 * 900 } else { 100_000 };
    let runtime = RuntimeStore::resolve(
        &config,
        WORKERS,
        0.001,
        Some(index_bytes as f64 / 1e9),
        Some(arena_bytes as f64 / 1e9),
        65,
    )
    .unwrap();
    rayon::ThreadPoolBuilder::new()
        .num_threads(WORKERS)
        .build_global()
        .unwrap();
    let tables = Tables {
        cards: BucketTables::load(&config.buckets).unwrap(),
        public: PublicProfile::new(&config.format),
        stop_file: None,
        cpu_budget: None,
    };
    let source = committed.as_ref().map(|(_, p)| p.as_path());
    let raw = source.map(|p| p.join("blueprint.bin"));
    let mut trainer = Trainer::with_store(
        config.game.clone(),
        config.sizing.clone(),
        config.schedule.native(),
        &tables,
        runtime.load(raw.as_deref()).unwrap(),
        config.seed,
    );
    trainer.atomic_regret_updates = true;
    trainer.guard_average_count = true;
    trainer.index_guard_pct = runtime.index_guard_pct;
    trainer.pl_recording = Some(match source {
        Some(p) => PlRecorder::load_formal(&p.join(FILL_FILE), &trainer.store).unwrap(),
        None => PlRecorder::formal(),
    });
    restore_street_stats(&mut trainer, &config, source, start);
    let decisions = four_streets(&config, &tables);
    let mut checkpoints =
        TrainingCheckpoints::new(&config, &run, &trainer.store, committed, runtime);
    let mut batches = start_batch;
    let allowed = checkpoints.preflight(&trainer);
    if mode == "midbatch" {
        assert!(allowed && start_batch > 0);
        // Simulate an abrupt process exit after half a batch has actually mutated memory.
        // This deliberately bypasses the completed-batch callback and Rust destructors.
        let existing_rows = trainer.store.infosets();
        replay_batch(&trainer, &decisions[..2], start_batch);
        assert_eq!(trainer.store.infosets(), existing_rows + 6);
        println!("fixture: 20 workers joined, six new rows in a partial batch, exiting before publication");
        std::io::stdout().flush().unwrap();
        std::process::exit(72);
    }
    if allowed {
        assert_ne!(
            mode, "unchanged",
            "already capacity-stopped run started another batch"
        );
        for batch in start_batch..BATCHES {
            replay_batch(&trainer, &decisions, batch);
            if batch == 0 {
                seed_fill(&mut trainer, &run, &decisions[0]);
            }
            batches = batch + 1;
            if !checkpoints.observe(&trainer, batch_clock(batches), batch_clock(BATCHES)) {
                break;
            }
        }
    }
    assert_eq!(
        trainer.iterations.load(Relaxed),
        0,
        "no self-play is allowed in this fixture"
    );
    assert!(
        !trainer.store.is_full() && !trainer.resource_halt.load(Relaxed),
        "hard capacity hit"
    );
    assert_eq!(batches * 12, trainer.store.infosets());
    let (last, checkpoint) = latest(&run).unwrap();
    assert_eq!(
        last,
        batch_clock(batches),
        "last completed batch was not published"
    );
    verify_checkpoint(&checkpoint);
    let marker =
        serde_json::from_reader(File::open(checkpoint.join("complete.json")).unwrap()).unwrap();
    verify_formal_average(&config, &checkpoint, &marker);
    let report = trainer.street_stats.as_ref().unwrap().report();
    write_new(
        &run.join(format!("result-{mode}.json")),
        &json!({
            "process_id":std::process::id(),"mode":mode,"worker_threads":WORKERS,"self_play_iterations":0,
            "fixture_batch_start":start_batch,"fixture_batches_complete":batches,"fixture_target":BATCHES,
            "first_batch_allowed":allowed,"checkpoint":checkpoint.file_name().unwrap().to_str().unwrap(),
            "store_rows":trainer.store.infosets(),"slots":trainer.store.used_slots(),
            "guard":marker["capacity_guard"],"street_stats":report,"snapshot_count":marker["snapshot_count"],
            "arena_capacity":trainer.store.capacity(),"index_capacity":trainer.store.index_capacity(),
        }),
    );
}
