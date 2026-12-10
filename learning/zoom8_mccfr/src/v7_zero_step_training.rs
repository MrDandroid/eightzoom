use super::*;
use zoom8_mccfr::game::{Action, ActionList, HistKey, State};

#[path = "../tests/support/v7_control_states.rs"]
mod controls;

#[test]
#[ignore = "run via tests/v7_zero_step_e2e.py with real card buckets and a new scratch directory"]
fn inject_two_controlled_training_rows() {
    let run = PathBuf::from(std::env::var_os("ZOOM8_V7_ZERO_STEP_DIR").unwrap());
    let config: Config =
        serde_json::from_reader(File::open(run.join("config.json")).unwrap()).unwrap();
    config.validate_training_profile().unwrap();
    assert_eq!(config.format, mixed::FORMAT_V7);
    let tables = Tables {
        cards: BucketTables::load(&config.buckets).unwrap(),
        public: PublicProfile::new(&config.format),
        stop_file: None,
        cpu_budget: None,
    };
    let trainer = Trainer::with_store(
        config.game.clone(),
        config.sizing.clone(),
        config.schedule.native(),
        &tables,
        RuntimeStore::resolve(&config, config.threads, 0.002, None, None, 65).unwrap().load(None).unwrap(),
        config.seed,
    );
    let history =
        |s: &State, h: HistKey, m: &ActionList, i: usize| tables.advance_history(s, h, m, i);
    let mut keys = Vec::new();
    let mut slots = Vec::new();
    let mut buckets = Vec::new();
    let mut witnesses = Vec::new();
    let mut legacy = Vec::new();
    for (line, desired) in [
        (controls::FlopLine::FirstBets, Action::Fold),
        (controls::FlopLine::SecondBets, Action::CheckCall),
    ] {
        let (s, h) = controls::turn_decision(&config.sizing, line, history);
        let actor = s.to_act().unwrap();
        let hand = s.hand();
        let menu = controls::menu(&s, &config.sizing);
        let hole = hand.hole(actor);
        let bucket = tables.bucket(s.street(), hole, hand.board());
        let key = tables.history_key(&s, &h, &config.sizing);
        let slot = trainer
            .slot_for_bucket(&s, &h, bucket, menu.len(), actor)
            .expect("production trainer slot allocation");
        assert_eq!(
            trainer.store.lookup(key, bucket).unwrap().offset,
            slot.offset
        );
        let choice = menu.as_slice().iter().position(|a| *a == desired).unwrap();
        witnesses.push((
            actor,
            hole,
            hand.board().to_vec(),
            hand.pot(),
            hand.to_call(),
            hand.current_bet(),
            hand.raise_bounds(),
            hand.raise_rights_mask(),
            std::array::from_fn::<_, 8, _>(|p| {
                (hand.stack(p), hand.hand_commit(p), hand.street_commit(p), hand.folded(p), hand.all_in(p))
            }),
            menu.as_slice().to_vec(),
        ));
        legacy.push(mixed::history_key_v5(&s, &h, &config.sizing));
        buckets.push(bucket);
        keys.push(key);
        slots.push((slot, choice));
    }
    assert_eq!(witnesses[0], witnesses[1]);
    assert_eq!(buckets[0], buckets[1]);
    assert_eq!(
        legacy[0], legacy[1],
        "V6 coarse negative control must merge the two visible histories"
    );
    assert_ne!(keys[0], keys[1], "V7 must separate the merged V6 rows");
    assert_ne!(slots[0].0.offset, slots[1].0.offset);
    for &(slot, action) in &slots {
        trainer.store.regrets(slot).at(action).store(100, Relaxed);
    }

    // The formal writer verifies scheduled snapshot counts. This label is synthetic and is
    // confined to the temporary fixture. No training iteration is executed or claimed.
    let boundary = config.schedule.avg_after;
    let checkpoint = run.join(format!("checkpoint-{boundary}"));
    fs::create_dir(&checkpoint).unwrap();
    let sums = checkpoint.join("snapshots.sum");
    snapshot::accumulate(&trainer.store, &sums).unwrap();
    // Reverse the current preference after accumulating. Inference can pass only by reading the average.
    for &(slot, selected) in &slots {
        trainer.store.regrets(slot).at(selected).store(0, Relaxed);
        trainer.store.regrets(slot).at((selected + 1) % slot.n_actions as usize).store(100, Relaxed);
    }
    let raw = checkpoint.join("blueprint.bin");
    io::save(&trainer.store, &raw).unwrap();
    let fill = zoom8_mccfr::trainer::PlRecorder::formal()
        .save_formal(&checkpoint.join(FILL_FILE))
        .unwrap();
    write_new(
        &checkpoint.join("complete.json"),
        &json!({"rules":config.format,"iteration":boundary,
        "infosets":trainer.store.infosets(),"slots":trainer.store.used_slots(),
        "mixed_depth":config.mixed_depth,"seed":config.seed,"bucket_hashes":config.bucket_hashes,
        "config_sha256":hash(&run.join("config.json")),"checkpoint_sha256":hash(&raw),"snapshot_sha256":hash(&sums),
        "last_snapshot_iteration":boundary,"snapshot_count":1,"preflop_fill_sha256":fill,
        "controlled_fixture":true,"executed_iterations":0}),
    );
    assert!(trainer
        .visits_by_street
        .iter()
        .all(|v| v.load(Relaxed) == 0));
    write_new(
        &run.join("zero-step-training.json"),
        &json!({"executed_iterations":0,"snapshots":1,
        "v6_keys":legacy,"v7_keys":keys,"buckets":buckets,"assigned_offsets":[slots[0].0.offset,slots[1].0.offset],
        "snapshot_actions":[slots[0].1,slots[1].1],"all_visible_decision_inputs_equal_except_prior_betting":true}),
    );
}
