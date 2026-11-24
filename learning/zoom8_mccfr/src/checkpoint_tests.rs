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
        extra_average_interval: Some(10),
        resident_snapshots,
    }
}

const CAPACITY: usize = 1 << 19;

fn stage(run: &Path, config: &Config, target: u64) {
    fs::create_dir_all(run).unwrap();
    let committed = latest(run);
    let mut trainer = Trainer::new(
        config.game.clone(), config.sizing.clone(), config.schedule.native(),
        &VisibleCards, CAPACITY, config.seed,
    );
    if let Some((_, checkpoint)) = &committed {
        verify_checkpoint(checkpoint);
        trainer.store = Arc::new(io::load(&checkpoint.join("blueprint.bin"), CAPACITY, CAPACITY / 2).unwrap());
    }
    trainer.batch_size = config.batch_size;
    trainer.snapshot_after = config.schedule.avg_after;
    trainer.snapshot_every = config.snapshot_every;
    trainer.extra_average_interval = config.extra_average_interval;
    let mut checkpoints = TrainingCheckpoints::new(config, run, &trainer.store, committed, (1.0, 1));
    checkpoints.run(&trainer, target);
    assert!(!trainer.resource_halt.load(Relaxed));
    assert!(trainer.visits_by_street.iter().all(|x| x.load(Relaxed) > 0));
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
fn sparse_resident_checkpoints_match_streamed_and_replay_only_committed_state() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let base = std::env::temp_dir().join(format!("zoom8-sparse-training-{}-{nonce}", std::process::id()));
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
