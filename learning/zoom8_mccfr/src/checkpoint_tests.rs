use super::*;
use sha_cards::preflop_class;

struct VisibleCards;

impl Bucketer for VisibleCards {
    fn bucket(&self, street: Street, hole: [u8; 2], board: &[u8]) -> u32 {
        assert_eq!(board.len(), street.board_len());
        if street == Street::Preflop {
            preflop_class(hole[0], hole[1]) as u32
        } else {
            sha_cards::category(sha_cards::evaluate(
                sha_cards::mask_of(board) | sha_cards::mask_of(&hole),
            )) as u32
        }
    }

    fn n_buckets(&self, street: Street) -> u32 {
        if street == Street::Preflop { 169 } else { 9 }
    }
}

fn config(resident_snapshots: bool, checkpoint_every: u64) -> Config {
    let mut sizing = BetSizing::default();
    sizing.max_raises = [0; 4];
    Config {
        format: "zoom8-selfplay-config-v3".into(),
        game: GameConfig::default(),
        sizing,
        seed: 7351,
        planned_iterations: 33,
        threads: 1,
        memory_gb: 1.0,
        schedule: ScheduleConfig {
            discount_interval: 8,
            lcfr_until: 24,
            prune_after: u64::MAX,
            prune_prob: 0.95,
            prune_threshold: -300_000_000,
            strategy_interval: 1000,
            avg_after: 9,
        },
        snapshot_every: 8,
        batch_size: 5,
        buckets: PathBuf::new(),
        bucket_hashes: Default::default(),
        checkpoint_every,
        checkpoint_seconds: 0,
        extra_average_interval: Some(10),
        resident_snapshots,
        streamed_sparse_snapshots: false,
        mixed_depth:None,
    }
}

fn fixture_trainer<'a, B: Bucketer>(
    config: &Config, runtime: RuntimeStore, committed: Option<&Path>, bucketer: &'a B,
) -> Trainer<'a, B> {
    if let Some(checkpoint) = committed {
        verify_checkpoint(checkpoint);
    }
    let source = committed.map(|path| path.join("blueprint.bin"));
    let mut trainer = Trainer::with_store(
        config.game.clone(), config.sizing.clone(), config.schedule.native(),
        bucketer, runtime.load(source.as_deref()).unwrap(), config.seed,
    );
    trainer.batch_size = config.batch_size;
    trainer.snapshot_after = config.schedule.avg_after;
    trainer.snapshot_every = config.snapshot_every;
    trainer.extra_average_interval = config.extra_average_interval;
    trainer.index_guard_pct = runtime.index_guard_pct;
    trainer
}

fn default_runtime(config: &Config) -> RuntimeStore {
    RuntimeStore::resolve(config, 1, 0.004, None, None, DEFAULT_INDEX_GUARD_PCT).unwrap()
}

fn stage_with_runtime(run: &Path, config: &Config, runtime: RuntimeStore, target: u64) {
    fs::create_dir_all(run).unwrap();
    let committed = latest(run);
    let mut trainer = fixture_trainer(config, runtime, committed.as_ref().map(|(_, p)| p.as_path()), &VisibleCards);
    let mut checkpoints = TrainingCheckpoints::new(config, run, &trainer.store, committed, runtime);
    checkpoints.run(&mut trainer, target);
    assert!(!trainer.resource_halt.load(Relaxed));
    assert!(trainer.visits_by_street.iter().all(|x| x.load(Relaxed) > 0));
}

fn stage(run: &Path, config: &Config, target: u64) {
    stage_with_runtime(run, config, default_runtime(config), target);
}

fn checkpoint_rows(store: &Store) -> Vec<(u64, u64, u8, bool, Vec<i32>)> {
    let mut rows: Vec<_> = store.entries().into_iter().map(|(key, slot)| {
        let values = store.raw(slot.offset, slot.len() as usize)
            .iter().map(|cell| cell.load(Relaxed)).collect();
        (key, slot.offset, slot.n_actions, slot.with_avg, values)
    }).collect();
    rows.sort_unstable_by_key(|row| row.0);
    rows
}

fn metadata(checkpoint: &Path) -> serde_json::Value {
    serde_json::from_reader(File::open(checkpoint.join("complete.json")).unwrap()).unwrap()
}

#[test]
fn v7_rejects_new_marker_with_missing_street_stats_sidecar() {
    let dir = temp_root("v7-missing-metrics");
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("blueprint.bin"), b"raw").unwrap();
    fs::write(dir.join(FILL_FILE), b"fill").unwrap();
    let mut marker = json!({"rules":mixed::FORMAT_V7, "checkpoint_sha256":hash(&dir.join("blueprint.bin")),
        "mixed_depth":{"preflop_fill":"sampled-empty-only-v1"}, "preflop_fill_sha256":hash(&dir.join(FILL_FILE)),
        "infosets":0, "slots":0});
    assert!(verify_payload(&dir, &marker).is_ok(), "legacy V7 is readable without street history");
    marker["v7_checkpoint_schema"] = json!(1);
    marker["capacity_guard"] = json!({"rows":0,"slots":0,"max_batch_new_rows":0,"max_batch_new_slots":0});
    marker["street_stats"] = json!({});
    marker["street_stats_sha256"] = json!("missing");
    assert!(verify_payload(&dir, &marker).is_err());
    fs::write(dir.join(STREET_FILE), b"test data").unwrap();
    marker["street_stats_sha256"] = json!(hash(&dir.join(STREET_FILE)));
    assert!(verify_payload(&dir, &marker).is_ok());
    for field in ["v7_checkpoint_schema", "street_stats_sha256", "street_stats", "capacity_guard"] {
        let mut incomplete = marker.clone();
        incomplete.as_object_mut().unwrap().remove(field);
        assert!(verify_payload(&dir, &incomplete).is_err(), "{field}");
    }
    fs::write(dir.join(STREET_FILE), b"corrupt").unwrap();
    assert!(verify_payload(&dir, &marker).is_err());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn v7_soft_capacity_leaves_room_for_a_complete_batch() {
    assert_eq!(BatchCapacity::soft_limit(100, 2), 90);
    assert_eq!(BatchCapacity::soft_limit(100, 14), 72);
    assert_eq!(BatchCapacity::soft_limit(100, 60), 0);
    assert_eq!(BatchCapacity::soft_limit(11, 0), 9);
}

/// Exercise the production outer driver through real absolute discount, fold
/// and save boundaries. All assertions compare the mathematical records and
/// the actual exported policy using the same one-worker sequence of updates.
#[cfg(all(target_os="linux", feature="server-ram64", feature="online-qa"))]
#[test]
fn native_online_batch_driver_matches_fixed_through_nonempty_average() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let root = temp_root("online-driver-parity");
        fs::create_dir(&root).unwrap();
        let mut config = config(false,18);
        config.format = mixed::FORMAT_V7.into();
        config.mixed_depth = Some(initial_profile(&config.format));
        config.extra_average_interval = None;
        config.checkpoint_seconds = FORMAL_CHECKPOINT_SECONDS;
        let runtime = default_runtime(&config);
        let run_arm = |online:bool| {
            let run = root.join(if online {"online"} else {"fixed"});
            fs::create_dir(&run).unwrap();
            write_new(&run.join("config.json"), &config);
            let store = if online {
                Store::with_online_packed_index(runtime.arena_slots,runtime.max_infosets)
            } else { runtime.load(None).unwrap() };
            let mut trainer = Trainer::with_store(config.game.clone(),config.sizing.clone(),
                config.schedule.native(),&VisibleCards,store,config.seed);
            trainer.atomic_regret_updates = true;
            trainer.guard_average_count = true;
            trainer.batch_size = config.batch_size;
            trainer.snapshot_after = config.schedule.avg_after;
            trainer.snapshot_every = config.snapshot_every;
            trainer.pl_recording = Some(zoom8_mccfr::trainer::PlRecorder::formal());
            restore_street_stats(&mut trainer, &config, None, 0);
            let mut cp = TrainingCheckpoints::new(&config,&run,&trainer.store,None,runtime);
            cp.guard_timed_store = true;
            cp.run_metered(&mut trainer,33,None,None);
            let (i, anchor) = latest(&run).unwrap();
            assert_eq!(i,33);
            let marker = metadata(&anchor);
            assert!(marker["snapshot_count"].as_u64().unwrap() > 0);
            let rows = checkpoint_rows(&trainer.store);
            let sums = fs::read(anchor.join("snapshots.sum")).unwrap();
            let expected_stats = trainer.street_stats.as_ref().unwrap().report();
            trainer.pl_recording.as_ref().unwrap().with_fill_counts(|fill|
                snapshot::export_average_with_preflop_fill(&trainer.store,Some(&anchor.join("snapshots.sum")),fill)).unwrap();
            (rows,sums,expected_stats,checkpoint_rows(&trainer.store))
        };
        assert_eq!(run_arm(false),run_arm(true));
        fs::remove_dir_all(root).unwrap();
    });
}


#[test]
fn v7_hard_halt_does_not_publish_a_partial_batch_with_or_without_an_anchor() {
    let run = temp_root("v7-hard-halt");
    fs::create_dir(&run).unwrap();
    let mut cfg = config(false, 0);
    cfg.format = mixed::FORMAT_V7.into();
    cfg.mixed_depth = Some(initial_profile(&cfg.format));
    cfg.checkpoint_seconds = FORMAL_CHECKPOINT_SECONDS;
    write_new(&run.join("config.json"), &cfg);
    let runtime = default_runtime(&cfg);
    let mut trainer = fixture_trainer(&cfg, runtime, None, &VisibleCards);
    trainer.pl_recording = Some(zoom8_mccfr::trainer::PlRecorder::formal());
    restore_street_stats(&mut trainer, &cfg, None, 0);
    let mut checks = TrainingCheckpoints::new(&cfg, &run, &trainer.store, None, runtime);
    trainer.resource_halt.store(true, Relaxed);
    assert!(!checks.observe(&trainer, 1, 2));
    checks.run_metered(&mut trainer, 2, None, None);
    assert!(latest(&run).is_none(), "no invented restart point");
    trainer.resource_halt.store(false, Relaxed);
    // Supply a completed synthetic boundary without running any training iteration.
    assert!(checks.observe(&trainer, 1, 1));
    let anchor = latest(&run).unwrap();
    let before = fs::read(anchor.1.join("complete.json")).unwrap();
    trainer.resource_halt.store(true, Relaxed);
    assert!(!checks.observe(&trainer, 2, 2));
    checks.run_metered(&mut trainer, 2, None, None);
    assert_eq!(latest(&run), Some(anchor.clone()));
    assert_eq!(fs::read(anchor.1.join("complete.json")).unwrap(), before);
    assert!(!run.join("checkpoint-2").exists());
    assert_eq!(trainer.iterations.load(Relaxed), 0);
    fs::remove_dir_all(run).unwrap();
}

#[test]
fn authenticated_fill_bundle_rejects_missing_unclaimed_or_corrupted_evidence() {
    let dir = temp_root("fill-auth");
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("blueprint.bin"), b"raw").unwrap();
    let mut marker = json!({"rules":mixed::FORMAT_V6, "checkpoint_sha256":hash(&dir.join("blueprint.bin")),
        "mixed_depth":{"preflop_fill":"sampled-empty-only-v1"}});
    assert!(verify_payload(&dir, &marker).is_err(), "new V6 checkpoints require a fill ledger even before the first sample");
    let fill = dir.join("preflop-fill.bin");
    fs::write(&fill, b"samples").unwrap();
    marker["preflop_fill_sha256"] = json!(hash(&fill));
    assert!(verify_payload(&dir, &marker).is_ok());
    fs::write(&fill, b"altered").unwrap();
    assert!(verify_payload(&dir, &marker).is_err());
    marker["mixed_depth"].as_object_mut().unwrap().remove("preflop_fill");
    marker.as_object_mut().unwrap().remove("preflop_fill_sha256");
    assert!(verify_payload(&dir, &marker).is_err(), "old bundles cannot claim stray evidence");
    fs::remove_file(fill).unwrap();
    assert!(verify_payload(&dir, &marker).is_ok(), "original V6 remains readable");
    fs::remove_dir_all(dir).unwrap();
}

fn temp_root(label: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    std::env::temp_dir().join(format!("zoom8-{label}-{}-{nonce}", std::process::id()))
}

fn checkpoint_state(path: &Path) -> (Vec<(u64, u64, u8, bool, Vec<i32>)>, Vec<u8>) {
    verify_checkpoint(path);
    let raw = io::load(&path.join("blueprint.bin"), 0, 0).unwrap();
    (checkpoint_rows(&raw), fs::read(path.join("snapshots.sum")).unwrap())
}

#[test]
fn formal_averaging_uses_the_published_integer_schedule() {
    assert_eq!(formal_averaging(183_000_000_000), (12_708_332_800, 3_177_083_200));
    assert_eq!(formal_averaging(11_519), (800, 200));
    assert_eq!(formal_averaging(23_039), (800, 200));
    assert_eq!(formal_averaging(23_040), (1600, 400));
}

#[test]
fn formal_time_and_fold_commits_survive_split_and_only_retain_two_anchors() {
    for format in [mixed::FORMAT_V4, mixed::FORMAT_V5, mixed::FORMAT_V6] {
        check_formal_split_save(format);
    }
}

fn check_formal_split_save(format: &str) {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let base = temp_root(format);
        let uninterrupted = base.join("uninterrupted");
        let split = base.join("split");
        let mut profile = config(false, 0);
        profile.format = format.into();
        profile.game.cap_bb = mixed::profile_rake_cap_bb(format);
        profile.mixed_depth = Some(profile_for(format));
        profile.sizing = mixed::formal_sizing(format).unwrap();
        profile.checkpoint_seconds = 6 * 3600;
        // Reduce only the fixture boundaries so every transition executes quickly.
        profile.schedule.avg_after = 16;
        profile.snapshot_every = 8;
        profile.extra_average_interval = None;
        for run in [&uninterrupted, &split] {
            fs::create_dir_all(run).unwrap();
            write_new(&run.join("config.json"), &profile);
        }
        stage(&uninterrupted, &profile, 37);
        stage(&split, &profile, 17);
        assert_eq!(metadata(&split.join("checkpoint-16"))["snapshot_count"], 1);
        let anchor = split.join("checkpoint-17");
        let runtime = default_runtime(&profile);
        let trainer = fixture_trainer(&profile, runtime, Some(&anchor), &VisibleCards);
        let mut manager = TrainingCheckpoints::new(&profile, &split, &trainer.store, latest(&split), runtime);
        manager.last_save_at = Instant::now() - Duration::from_secs(21_601);
        trainer.run_while(17, 22, |t, n, _| manager.observe(t, n, 37));
        assert_eq!(latest(&split).unwrap().0, 22, "time checkpoint between folds");
        let check = metadata(&split.join("checkpoint-22"));
        assert_eq!(check["snapshot_count"], 1);
        assert_eq!(check["last_snapshot_iteration"], 16);
        drop(manager);
        drop(trainer);
        stage(&split, &profile, 37);
        for run in [&uninterrupted, &split] {
            let mut retained: Vec<_> = fs::read_dir(run).unwrap().flatten()
                .map(|f| f.file_name().to_string_lossy().into_owned())
                .filter(|name| name.starts_with("checkpoint-")).collect();
            retained.sort();
            assert_eq!(retained, ["checkpoint-32", "checkpoint-37"]);
            let last = metadata(&run.join("checkpoint-37"));
            assert_eq!(last["snapshot_count"], 3);
            assert_eq!(last["last_snapshot_iteration"], 32);
        }
        assert_eq!(checkpoint_state(&uninterrupted.join("checkpoint-37")),
                   checkpoint_state(&split.join("checkpoint-37")));
        fs::remove_dir_all(base).unwrap();
    });
}

struct StopDuringFirstBatch(std::sync::atomic::AtomicBool);

impl Bucketer for StopDuringFirstBatch {
    fn stop_before_batch(&self) -> bool { self.0.load(Relaxed) }
    fn bucket(&self, street: Street, hole: [u8; 2], board: &[u8]) -> u32 {
        self.0.store(true, Relaxed);
        VisibleCards.bucket(street, hole, board)
    }
    fn n_buckets(&self, street: Street) -> u32 { VisibleCards.n_buckets(street) }
}

#[test]
fn formal_manual_stop_saves_only_the_completed_batch_without_creating_a_fold() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let base = temp_root("v4-manual-stop");
        let uninterrupted = base.join("uninterrupted");
        let stopped = base.join("stopped");
        let mut profile = config(false, 0);
        profile.format = mixed::FORMAT_V4.to_owned();
        profile.schedule.avg_after = 16;
        profile.snapshot_every = 8;
        profile.extra_average_interval = None;
        profile.checkpoint_seconds = FORMAL_CHECKPOINT_SECONDS;
        for run in [&uninterrupted, &stopped] {
            fs::create_dir_all(run).unwrap();
            write_new(&run.join("config.json"), &profile);
        }
        let runtime = default_runtime(&profile);
        let bucketer = StopDuringFirstBatch(false.into());
        let mut trainer = fixture_trainer(&profile, runtime, None, &bucketer);
        TrainingCheckpoints::new(&profile, &stopped, &trainer.store, None, runtime).run(&mut trainer, 33);
        let (iteration, anchor) = latest(&stopped).unwrap();
        assert_eq!(iteration, profile.batch_size);
        let marker = metadata(&anchor);
        verify_formal_average(&profile, &anchor, &marker);
        assert!(!anchor.join("snapshots.sum").exists());
        stage(&stopped, &profile, 33);
        stage(&uninterrupted, &profile, 33);
        assert_eq!(checkpoint_state(&stopped.join("checkpoint-33")),
                   checkpoint_state(&uninterrupted.join("checkpoint-33")));
        fs::remove_dir_all(base).unwrap();
    });
}

#[test]
fn formal_rotation_keeps_older_restorable_anchor_if_backup_is_corrupt_or_readers_are_active() {
    let root = temp_root("v4-retention");
    fs::create_dir_all(&root).unwrap();
    let make = |iteration: u64| {
        let p = root.join(format!("checkpoint-{iteration}"));
        fs::create_dir(&p).unwrap();
        fs::write(p.join("blueprint.bin"), iteration.to_le_bytes()).unwrap();
        let marker = json!({"rules": mixed::FORMAT_V4, "seed": 11, "config_sha256": "same",
            "iteration": iteration, "checkpoint_sha256": hash(&p.join("blueprint.bin")), "snapshot_sha256": null});
        write_new(&p.join("complete.json"), &marker);
        marker
    };
    make(1);
    make(2);
    let newest = make(3);
    fs::write(root.join("checkpoint-2/blueprint.bin"), b"bad").unwrap();
    assert!(rotate_formal_checkpoints(&root, &newest).is_err());
    assert!(root.join("checkpoint-1/complete.json").is_file());
    fs::write(root.join("checkpoint-2/blueprint.bin"), 2u64.to_le_bytes()).unwrap();
    let export = File::open(root.join(ROTATION_LOCK)).unwrap();
    export.lock_shared().unwrap();
    rotate_formal_checkpoints(&root, &newest).unwrap();
    assert!(root.join("checkpoint-1/complete.json").is_file());
    drop(export);
    rotate_formal_checkpoints(&root, &newest).unwrap();
    assert!(!root.join("checkpoint-1").exists());
    assert!(root.join("checkpoint-2/complete.json").is_file());
    assert!(root.join("checkpoint-3/complete.json").is_file());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn sparse_resident_checkpoints_match_streamed_and_replay_only_committed_state() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let base = temp_root("sparse-training");
        let streamed = base.join("streamed");
        let resident = base.join("resident");
        let resumed = base.join("resumed");
        let sparse = config(true, 18);
        stage(&streamed, &config(false, 8), 33);
        stage(&resident, &sparse, 33);
        stage(&resumed, &sparse, 21);
        let before_resume = resumed.join("checkpoint-21");
        let before_marker = metadata(&before_resume);
        assert_eq!(before_marker["iteration"], 21);
        assert_eq!(before_marker["last_snapshot_iteration"], 16);
        assert_eq!(before_marker["snapshot_count"], 2);
        assert_eq!(before_marker["new_snapshot"], false);

        // Simulate files left by an uncommitted stage. A resume must use the 21 bundle.
        let uncommitted = resumed.join("checkpoint-24");
        fs::create_dir(&uncommitted).unwrap();
        fs::write(uncommitted.join("snapshots.sum"), b"uncommitted sums").unwrap();
        stage(&resumed, &sparse, 33);
        assert_eq!(metadata(&before_resume), before_marker);
        verify_checkpoint(&before_resume);
        assert!(!uncommitted.join("complete.json").exists());

        for iteration in [9, 16, 24, 32] {
            assert!(streamed.join(format!("checkpoint-{iteration}/complete.json")).exists());
            assert!(!resident.join(format!("checkpoint-{iteration}")).exists());
        }
        assert_eq!(fs::read_dir(&resident).unwrap().count(), 2);
        let raw = |run: &Path| io::load(&run.join("checkpoint-33/blueprint.bin"), 0, 0).unwrap();
        let baseline = raw(&streamed);
        assert!(baseline.entries().iter().any(|(_, slot)| !slot.with_avg));
        assert!(baseline.entries().iter().any(|(_, slot)| {
            slot.with_avg && baseline.avg(*slot).iter().any(|cell| cell.load(Relaxed) > 0)
        }));
        let expected_rows = checkpoint_rows(&baseline);
        let expected_sums = fs::read(streamed.join("checkpoint-33/snapshots.sum")).unwrap();
        for run in [&resident, &resumed] {
            let (iteration, final_checkpoint) = latest(run).unwrap();
            assert_eq!(iteration, 33);
            verify_checkpoint(&final_checkpoint);
            assert_eq!(checkpoint_rows(&raw(run)), expected_rows);
            assert_eq!(fs::read(final_checkpoint.join("snapshots.sum")).unwrap(), expected_sums);
            let marker = metadata(&final_checkpoint);
            assert_eq!(marker["resident_snapshots"], true);
            assert_eq!(marker["snapshot_count"], 4);
            assert_eq!(marker["last_snapshot_iteration"], 32);
            assert_eq!(marker["snapshots_since_last_checkpoint"], 2);
            assert_eq!(marker["new_snapshot"], false);
        }
        fs::remove_dir_all(base).unwrap();
    });
}

#[test]
fn streamed_sparse_resumes_only_committed_sums_and_matches_both_older_modes() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let base = temp_root("streamed-sparse");
        let frequent = base.join("frequent");
        let resident = base.join("resident");
        let sparse = base.join("sparse");
        let resumed = base.join("resumed");
        let mut profile = config(false, 18);
        profile.streamed_sparse_snapshots = true;
        stage(&frequent, &config(false, 8), 33);
        stage(&resident, &config(true, 18), 33);
        stage(&sparse, &profile, 33);

        // Restore a legacy-schema bundle whose commit is between snapshot boundaries.
        let legacy = base.join("legacy");
        stage(&legacy, &config(true, 18), 21);
        let source = legacy.join("checkpoint-21");
        let anchor = resumed.join("checkpoint-21");
        fs::create_dir_all(&anchor).unwrap();
        for file in ["blueprint.bin", "snapshots.sum"] {
            fs::hard_link(source.join(file), anchor.join(file)).unwrap();
        }
        let mut legacy_marker = metadata(&source);
        for field in [
            "streamed_sparse_snapshots", "snapshot_storage_mode", "snapshot_working_path_scope", "snapshot_working_path",
            "runtime_index_gb", "runtime_arena_gb", "runtime_allocated_index_gb", "runtime_allocated_arena_gb",
            "runtime_index_guard_pct",
        ] {
            legacy_marker.as_object_mut().unwrap().remove(field).unwrap();
        }
        write_new(&anchor.join("complete.json"), &legacy_marker);
        let anchor_before = checkpoint_state(&anchor);
        let anchor_marker = metadata(&anchor);
        assert_eq!(anchor_marker["last_snapshot_iteration"], 16);
        assert_eq!(anchor_marker["snapshot_count"], 2);
        let runtime = default_runtime(&profile);
        let trainer = fixture_trainer(&profile, runtime, Some(&anchor), &VisibleCards);
        let mut interrupted = TrainingCheckpoints::new(&profile, &resumed, &trainer.store, latest(&resumed), runtime);
        trainer.run_while(21, 24, |trainer, iteration, _| interrupted.observe(trainer, iteration, 33));
        let stale_path = interrupted.working_sums.take().unwrap();
        let stale_bytes = fs::read(&stale_path).unwrap();
        assert_eq!(snapshot::snapshot_count(&stale_path).unwrap(), 3);
        assert_eq!(latest(&resumed).unwrap().0, 21);
        drop(interrupted);
        drop(trainer);

        stage(&resumed, &profile, 33);
        assert_eq!(fs::read(&stale_path).unwrap(), stale_bytes);
        assert_eq!(checkpoint_state(&anchor), anchor_before);
        assert_eq!(metadata(&anchor), anchor_marker);
        let expected = checkpoint_state(&frequent.join("checkpoint-33"));
        assert_eq!(checkpoint_state(&resident.join("checkpoint-33")), expected);
        for run in [&sparse, &resumed] {
            for iteration in [9, 16, 24, 32] {
                assert!(!run.join(format!("checkpoint-{iteration}")).exists());
            }
            let final_checkpoint = run.join("checkpoint-33");
            assert_eq!(checkpoint_state(&final_checkpoint), expected);
            let marker = metadata(&final_checkpoint);
            assert_eq!(marker["snapshot_storage_mode"], "streamed_sparse");
            assert_eq!(marker["last_snapshot_iteration"], 32);
            assert_eq!(marker["snapshot_count"], 4);
            assert_eq!(marker["new_snapshot"], false);
            assert_eq!(marker["snapshot_working_path_scope"], "run_relative_process_nonce");
            let owned = run.join(marker["snapshot_working_path"].as_str().unwrap());
            assert_ne!(owned, stale_path);
            assert!(!owned.exists());
        }
        fs::remove_dir_all(base).unwrap();
    });
}

#[test]
fn v7_uses_a_smaller_resident_index_without_changing_the_logical_keys() {
    let mut profile = config(false, 18);
    profile.format = mixed::FORMAT_V7.to_owned();
    let runtime = RuntimeStore::resolve(&profile, 20, 0.032, None, None, 65).unwrap();
    let store = runtime.load(None).unwrap();
    for history in 1..=4096 {
        let slot = store.infoset(history, 41, 3, 200, true);
        assert_eq!(store.lookup(history, 41), Some(slot));
    }
    assert!(store.bytes_used() < store.index_capacity() as u64 * 16,
            "V7 must actually select compact storage through the normal runtime");
}

#[test]
fn serial_custom_index_geometry_preserves_pruned_dense_training() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let base = temp_root("store-geometry");
        let roomy = base.join("roomy");
        let tight = base.join("tight");
        let tight_default = base.join("tight-default-guard");
        let no_pruning = base.join("no-pruning");
        let mut profile = config(false, 18);
        profile.streamed_sparse_snapshots = true;
        profile.sizing.max_raises = [1, 0, 0, 0];
        profile.schedule.prune_after = 12;
        profile.schedule.prune_threshold = 0;
        let standard = default_runtime(&profile);
        let custom = RuntimeStore::resolve(&profile, 1, 0.004, Some(0.00008), Some(0.001), 80).unwrap();
        stage_with_runtime(&roomy, &profile, standard, 33);
        stage_with_runtime(&tight, &profile, custom, 33);
        let roomy_checkpoint = roomy.join("checkpoint-33");
        let tight_checkpoint = tight.join("checkpoint-33");
        let expected = checkpoint_state(&roomy_checkpoint);
        assert_eq!(checkpoint_state(&tight_checkpoint), expected);
        let roomy_marker = metadata(&roomy_checkpoint);
        let tight_marker = metadata(&tight_checkpoint);
        assert_eq!(roomy_marker["runtime_index_guard_pct"], 65);
        assert_eq!(roomy_marker["runtime_index_gb"], 0.00256);
        assert_eq!(roomy_marker["runtime_arena_gb"], 0.00144);
        assert_eq!(tight_marker["runtime_index_guard_pct"], 80);
        assert_eq!(tight_marker["runtime_index_gb"], 0.00008);
        assert_eq!(tight_marker["runtime_arena_gb"], 0.001);
        assert_eq!(tight_marker["runtime_allocated_index_gb"], 0.00008);
        assert_eq!(tight_marker["runtime_allocated_arena_gb"], 0.001);
        assert_eq!(tight_marker["extra_average_trigger_calls"], 24);
        assert!(expected.0.iter().any(|(_, _, actions, with_avg, values)| {
            *with_avg && values[*actions as usize..].iter().any(|&v| v > 0)
        }));
        let final_occupancy = expected.0.len() as f64 / 5_000.;
        assert!((0.65..0.80).contains(&final_occupancy));
        let default_guard = RuntimeStore { index_guard_pct: DEFAULT_INDEX_GUARD_PCT, ..custom };
        fs::create_dir_all(&tight_default).unwrap();
        let mut trainer = fixture_trainer(&profile, default_guard, None, &VisibleCards);
        let mut limited = TrainingCheckpoints::new(&profile, &tight_default, &trainer.store, None, default_guard);
        limited.run(&mut trainer, 33);
        assert!(trainer.resource_halt.load(Relaxed));
        let (iteration, anchor) = latest(&tight_default).unwrap();
        assert_eq!(iteration, 21);
        assert_eq!(checkpoint_state(&anchor), checkpoint_state(&roomy.join("checkpoint-21")));

        let undersized = RuntimeStore::resolve(&profile, 1, 0.004, Some(0.000001), Some(0.000001), 80).unwrap();
        let raw = roomy_checkpoint.join("blueprint.bin");
        assert_eq!(undersized.load(Some(&raw)).err().unwrap().kind(), std::io::ErrorKind::InvalidInput);
        assert!(io::load(&raw, undersized.arena_slots, undersized.max_infosets).is_ok());

        // Keep the pruning draws in the primary RNG, but set a threshold that never prunes.
        profile.schedule.prune_threshold = i32::MIN;
        stage_with_runtime(&no_pruning, &profile, standard, 33);
        assert_ne!(checkpoint_state(&no_pruning.join("checkpoint-33")).0, expected.0);
        fs::remove_dir_all(base).unwrap();
    });
}

struct FinishAfterDeadline {
    deadline: std::sync::OnceLock<Instant>,
    waited: std::sync::atomic::AtomicBool,
}

impl Bucketer for FinishAfterDeadline {
    fn bucket(&self, street: Street, hole: [u8; 2], board: &[u8]) -> u32 {
        if !self.waited.swap(true, Relaxed) {
            std::thread::sleep(self.deadline.get().unwrap().saturating_duration_since(Instant::now()) + Duration::from_millis(1));
        }
        VisibleCards.bucket(street, hole, board)
    }
    fn n_buckets(&self, street: Street) -> u32 {
        VisibleCards.n_buckets(street)
    }
}

#[test]
fn streamed_sparse_deadline_commits_a_complete_nonfold_and_resource_halt_preserves_it() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let base = temp_root("streamed-stop");
        let stopped = base.join("stopped");
        let expected = base.join("expected");
        let mut profile = config(false, 18);
        profile.streamed_sparse_snapshots = true;
        profile.batch_size = 2;
        stage(&stopped, &profile, 21);
        stage(&expected, &profile, 23);
        let runtime = default_runtime(&profile);
        let start = stopped.join("checkpoint-21");
        let bucketer = FinishAfterDeadline {
            deadline: Default::default(),
            waited: Default::default(),
        };
        let mut trainer = fixture_trainer(&profile, runtime, Some(&start), &bucketer);
        let mut checkpoints = TrainingCheckpoints::new(&profile, &stopped, &trainer.store, latest(&stopped), runtime);
        let deadline = Instant::now() + Duration::from_millis(500);
        bucketer.deadline.set(deadline).unwrap();
        trainer.deadline = Some(deadline);
        checkpoints.run(&mut trainer, 33);
        assert!(bucketer.waited.load(Relaxed));
        assert_eq!(latest(&stopped).unwrap().0, 23);
        let deadline_anchor = stopped.join("checkpoint-23");
        let before = checkpoint_state(&deadline_anchor);
        let before_marker = metadata(&deadline_anchor);
        assert_eq!(before_marker["last_snapshot_iteration"], 16);
        assert_eq!(before_marker["new_snapshot"], false);
        assert_eq!(before, checkpoint_state(&expected.join("checkpoint-23")));
        assert!(checkpoints.working_sums.as_ref().unwrap().exists());
        drop(trainer);
        drop(checkpoints);

        // Fits the saved arena exactly, but any next training batch trips arena headroom.
        let arena_gb = before_marker["slots"].as_u64().unwrap() as f64 * 4. / 1e9 + 4e-9;
        let constrained = RuntimeStore::resolve(&profile, 1, 0.004, Some(0.002), Some(arena_gb), 80).unwrap();
        let mut trainer = fixture_trainer(&profile, constrained, Some(&deadline_anchor), &VisibleCards);
        let mut checkpoints = TrainingCheckpoints::new(&profile, &stopped, &trainer.store, latest(&stopped), constrained);
        checkpoints.run(&mut trainer, 33);
        assert!(trainer.resource_halt.load(Relaxed));
        assert!(trainer.iterations.load(Relaxed) > 0);
        assert_eq!(latest(&stopped).unwrap().0, 23);
        assert_eq!(metadata(&deadline_anchor), before_marker);
        assert_eq!(checkpoint_state(&deadline_anchor), before);
        assert!(!stopped.join("checkpoint-24").exists());
        fs::remove_dir_all(base).unwrap();
    });
}
#[test]
fn v7_timed_keeps_folds_between_full_checkpoints() {
    let run = temp_root("v7-timed-averages");
    fs::create_dir_all(&run).unwrap();
    let mut cfg = config(false, 0);
    cfg.format = mixed::FORMAT_V7.into();
    cfg.schedule.avg_after = 16;
    cfg.snapshot_every = 8;
    cfg.checkpoint_seconds = 21_600;
    cfg.mixed_depth = Some(initial_profile(mixed::FORMAT_V7));
    write_new(&run.join("config.json"), &cfg);
    let runtime = default_runtime(&cfg);
    let mut trainer = fixture_trainer(&cfg, runtime, None, &VisibleCards);
    restore_street_stats(&mut trainer, &cfg, None, 0);
    trainer.pl_recording=Some(zoom8_mccfr::trainer::PlRecorder::formal());
    let mut manager = TrainingCheckpoints::new(&cfg, &run, &trainer.store, None, runtime);
    manager.observe(&trainer, 16, 64);
    assert!(latest(&run).is_none(), "a fold alone must not publish a checkpoint");
    manager.last_save_at=Instant::now()-Duration::from_secs(21_601);
    manager.observe(&trainer, 24, 64);
    let p=run.join("checkpoint-24");
    assert_eq!(metadata(&p)["snapshot_count"],2);
    verify_formal_average(&cfg,&p,&metadata(&p));
    drop(manager);
    fs::remove_dir_all(run).unwrap();
}

#[test]
fn v7_long_horizon_accepts_existing_schedule_but_v6_remains_bounded() {
    let mut cfg=config(false,0);
    cfg.planned_iterations=100_000_000;
    (cfg.schedule.avg_after,cfg.snapshot_every)=formal_averaging(cfg.planned_iterations);
    cfg.format=mixed::FORMAT_V7.into();
    cfg.mixed_depth=Some(initial_profile(mixed::FORMAT_V7));
    extension::validate_end(&cfg,100_000_000_000);
    cfg.format=mixed::FORMAT_V6.into();
    cfg.mixed_depth=Some(initial_profile(mixed::FORMAT_V6));
    assert!(std::panic::catch_unwind(||extension::validate_end(&cfg,100_000_000_000)).is_err());
}

#[test]
fn timed_v7_checkpoint_restores_and_exports_after_u16_boundary() {
    let run = temp_root("v7-timed-overflow");
    fs::create_dir_all(&run).unwrap();
    let mut cfg = config(false, 0);
    cfg.format = mixed::FORMAT_V7.into();
    cfg.schedule.avg_after = 1;
    cfg.snapshot_every = 1;
    cfg.checkpoint_seconds = 21_600;
    cfg.mixed_depth = Some(initial_profile(mixed::FORMAT_V7));
    write_new(&run.join("config.json"), &cfg);
    let runtime = default_runtime(&cfg);
    let mut trainer = fixture_trainer(&cfg, runtime, None, &VisibleCards);
    let row = trainer.store.infoset(91, 2, 2, 1, false);
    let filled = trainer.store.infoset(92, 3, 2, 1, true);
    trainer.store.add_regret(row, 0, 1.);
    restore_street_stats(&mut trainer, &cfg, None, 0);
    trainer.pl_recording = Some(zoom8_mccfr::trainer::PlRecorder::formal());
    let mut cp = TrainingCheckpoints::new(&cfg, &run, &trainer.store, None, runtime);
    for it in 1..=256 { cp.observe(&trainer, it, 256); }
    verify_checkpoint(&run.join("checkpoint-256"));
    cp.observe(&trainer, 257, 257);
    let old = run.join("checkpoint-257");
    verify_formal_average(&cfg, &old, &metadata(&old));
    drop(cp);
    drop(trainer);
    let mut trainer = fixture_trainer(&cfg, runtime, Some(&old), &VisibleCards);
    restore_street_stats(&mut trainer, &cfg, Some(&old), 257);
    trainer.pl_recording = Some(zoom8_mccfr::trainer::PlRecorder::load_formal(
        &old.join(FILL_FILE), &trainer.store,
    ).unwrap());
    let mut cp = TrainingCheckpoints::new(&cfg, &run, &trainer.store, latest(&run), runtime);
    cp.observe(&trainer, 258, 258);
    drop(cp);
    let wide = run.join("checkpoint-258");
    verify_checkpoint(&wide);
    verify_formal_average(&cfg, &wide, &metadata(&wide));
    let data = fs::read(wide.join("snapshots.sum")).unwrap();
    assert_eq!(&data[..8], b"PLSA2\0\0\0");
    let pos = 24 + 258 * 8 + row.offset as usize * 8;
    assert_eq!(u64::from_le_bytes(data[pos..pos+8].try_into().unwrap()), 65_790);
    assert!(!run.join("checkpoint-256").exists() && !old.exists(),
        "only the newly published V7 checkpoint may remain");
    let mut counts = std::collections::BTreeMap::new();
    counts.insert(filled.offset + 1, 3);
    let store = runtime.load(Some(&wide.join("blueprint.bin"))).unwrap();
    let report = snapshot::export_average_with_preflop_fill(&store, Some(&wide.join("snapshots.sum")), &counts).unwrap();
    assert_eq!(report.preflop.supplement_filled, 1);
    assert_eq!(store.regrets(filled).at(1).load(Relaxed), 1_000_000);
    assert_eq!(store.regrets(row).at(0).load(Relaxed), 1_000_000);
    fs::remove_dir_all(run).unwrap();
}

#[test]
fn single_generation_interruption_cannot_be_mistaken_for_a_fresh_run() {
    let root = temp_root("v7-interrupted-rotation");
    fs::create_dir_all(&root).unwrap();
    assert!(check_v7_resume(&root, None).is_ok());
    fs::create_dir(root.join("checkpoint-12")).unwrap();
    assert!(check_v7_resume(&root, latest(&root).as_ref()).is_err());
    write_new(&root.join("checkpoint-12/complete.json"), &json!({"iteration":12}));
    assert!(check_v7_resume(&root, latest(&root).as_ref()).is_ok());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn v7_removes_both_legacy_generations_before_publishing_the_replacement() {
    let root = temp_root("v7-single-generation");
    fs::create_dir_all(&root).unwrap();
    let mut cfg = config(false, 0);
    cfg.format = mixed::FORMAT_V7.into();
    cfg.mixed_depth = Some(initial_profile(&cfg.format));
    cfg.checkpoint_seconds = FORMAL_CHECKPOINT_SECONDS;
    write_new(&root.join("config.json"), &cfg);
    let runtime = default_runtime(&cfg);
    let mut trainer = fixture_trainer(&cfg, runtime, None, &VisibleCards);
    restore_street_stats(&mut trainer, &cfg, None, 0);
    trainer.pl_recording = Some(zoom8_mccfr::trainer::PlRecorder::formal());
    let mut checkpoints = TrainingCheckpoints::new(&cfg, &root, &trainer.store, None, runtime);
    checkpoints.save(&trainer, 1, false, "target");
    // Recreate the two genuine committed bundles produced by the previous release.
    let first = root.join("checkpoint-1");
    let backup = root.join("saved-fixture");
    fs::create_dir(&backup).unwrap();
    for file in fs::read_dir(&first).unwrap() {
        let file = file.unwrap();
        fs::copy(file.path(), backup.join(file.file_name())).unwrap();
    }
    checkpoints.save(&trainer, 2, false, "target");
    if !first.exists() { fs::rename(&backup, &first).unwrap(); }
    let second = root.join("checkpoint-2");
    verify_checkpoint(&first);
    verify_checkpoint(&second);
    drop(checkpoints);

    let mut resumed = TrainingCheckpoints::new(&cfg, &root, &trainer.store, latest(&root), runtime);
    // Simulate a writer failure after the new main table has actually reached disk,
    // but before all required sidecars and the completion marker can be published.
    trainer.pl_recording = None;
    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        resumed.save(&trainer, 3, false, "target");
    }));
    assert!(failure.is_err());
    let partial = root.join("checkpoint-3");
    assert!(partial.join("blueprint.bin").is_file());
    assert!(!partial.join("complete.json").exists());
    assert!(!first.exists() && !second.exists(), "old generations remained during the replacement write");
    assert!(latest(&root).is_none(), "an interrupted replacement must not be resumable");
    drop(resumed);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn v7_save_waits_for_a_pinned_export_before_removing_its_checkpoint() {
    let root = temp_root("v7-single-generation-export");
    fs::create_dir_all(&root).unwrap();
    let mut cfg = config(false, 0);
    cfg.format = mixed::FORMAT_V7.into();
    cfg.mixed_depth = Some(initial_profile(&cfg.format));
    cfg.checkpoint_seconds = FORMAL_CHECKPOINT_SECONDS;
    write_new(&root.join("config.json"), &cfg);
    let runtime = default_runtime(&cfg);
    let mut trainer = fixture_trainer(&cfg, runtime, None, &VisibleCards);
    restore_street_stats(&mut trainer, &cfg, None, 0);
    trainer.pl_recording = Some(zoom8_mccfr::trainer::PlRecorder::formal());
    let mut cp = TrainingCheckpoints::new(&cfg, &root, &trainer.store, None, runtime);
    cp.save(&trainer, 1, false, "target");

    let reader = File::open(root.join(ROTATION_LOCK)).unwrap();
    reader.lock_shared().unwrap();
    std::thread::scope(|scope| {
        let (started, writing) = std::sync::mpsc::sync_channel(0);
        let (finished, completion) = std::sync::mpsc::channel();
        scope.spawn(move || {
            started.send(()).unwrap();
            cp.save(&trainer, 2, false, "target");
            finished.send(()).unwrap();
        });
        writing.recv().unwrap();
        let blocked = matches!(completion.recv_timeout(Duration::from_millis(250)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout));
        let source = root.join("checkpoint-1");
        let source_still_valid = source.join("complete.json").is_file()
            && verify_payload(&source, &metadata(&source)).is_ok();
        let replacement_started = root.join("checkpoint-2").exists();
        drop(reader);
        assert!(blocked && source_still_valid && !replacement_started,
            "the existing export must finish before rotation and replacement writing");
        completion.recv_timeout(Duration::from_secs(20)).unwrap();
    });
    assert!(!root.join("checkpoint-1").exists());
    verify_checkpoint(&root.join("checkpoint-2"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn runtime_batch_scales_only_for_eligible_resident_jobs() {
    for (threads, batch) in [(1,256), (5,256), (10,512), (20,1024), (40,2048), (63,2048), (64,32768), (80,65536), (112,65536), (224,65536)] {
        assert_eq!(resident_batch(256, threads, true, 10_000_000_000, 100_000_000_000), batch);
    }
    assert_eq!(resident_batch(256, 112, false, u64::MAX, u64::MAX), 256);
    assert_eq!(resident_batch(71, 112, true, u64::MAX, u64::MAX), 71);
    assert_eq!(resident_batch(256, 112, true, 1_000_000, u64::MAX), 256);
    let (rows, slots) = (4096 * 4096, 4096 * 65536);
    assert_eq!(resident_batch(256, 112, true, rows, slots), 4096);
    assert_eq!(resident_batch(256, 112, true, rows - 1, slots), 256);
    assert_eq!(resident_batch(256, 112, true, rows, slots - 1), 256);
    assert_eq!(resident_batch(256, 112, true, u64::MAX, 100_000), 256);
}

#[test]
fn roomy_worker_pools_avoid_excess_barriers_without_displacing_capacity_guards() {
    let large = resident_batch(256, 112, true, u64::MAX, u64::MAX);
    assert!(large > 4096 && large <= 65536 && large.is_power_of_two());
    let rows = large * 4096;
    let slots = large * 65536;
    assert_eq!(resident_batch(256, 112, true, rows, slots), large);
    assert_eq!(resident_batch(256, 112, true, rows - 1, slots), 4096);
    assert_eq!(resident_batch(256, 112, true, rows, slots - 1), 4096);
    assert_eq!(resident_batch(256, 112, false, rows, slots), 256);
    assert_eq!(resident_batch(8192, 112, true, rows, slots), 8192);
    assert_eq!(resident_batch(256, 20, true, rows, slots), 1024);
}
