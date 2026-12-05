use super::*;

#[path = "../../../tests/support/v7_control_states.rs"]
mod controls;

#[test]
#[ignore = "run via tests/v7_zero_step_e2e.py after the controlled native export"]
fn reopen_native_export_and_choose_opposite_actions() {
    let dir = std::path::PathBuf::from(std::env::var_os("ZOOM8_V7_ZERO_STEP_DIR").unwrap());
    let cfg: Config =
        serde_json::from_reader(File::open(dir.join("config.json")).unwrap()).unwrap();
    let bucket_dir = std::path::PathBuf::from(std::env::var_os("ZOOM8_REAL_BUCKETS").unwrap());
    cfg.check_inputs(&bucket_dir).unwrap();
    let tables = BucketTables::load(&bucket_dir).unwrap();
    let path = dir.join("test-only-policy.bin");
    let digest = file_hash(&path).unwrap();
    cfg.check_export(&path, &digest).unwrap();
    let store = model_io::load_policy(&path, mixed::FORMAT_V7).unwrap();
    assert!(store.is_packed());
    let arm = Arm::Model(&store);
    let training: Value =
        serde_json::from_reader(File::open(dir.join("zero-step-training.json")).unwrap()).unwrap();
    assert_eq!(training["executed_iterations"], 0);
    let mut d = Diagnostics::default();
    let mut results = Vec::new();
    let advance = |s: &State, h: HistKey, m: &ActionList, i: usize| {
        mixed::advance_menu_history(&cfg.format, s, h, m, i)
    };
    for (j, (line, expected)) in [
        (controls::FlopLine::FirstBets, Action::Fold),
        (controls::FlopLine::SecondBets, Action::CheckCall),
    ]
    .into_iter()
    .enumerate()
    {
        let (state, hist) = controls::turn_decision(&cfg.sizing, line, advance);
        let menu = controls::menu(&state, &cfg.sizing);
        let key = cfg.key(&state, &hist);
        let expected_index = menu.as_slice().iter().position(|a| *a == expected).unwrap();
        let mut distribution = Vec::new();
        assert_eq!(Some(key), training["v7_keys"][j].as_u64());
        for quantile in [0.0, 0.25, 0.5, 0.999999] {
            let choice = hero_action(
                &arm,
                &state,
                &hist,
                &tables,
                menu.as_slice(),
                quantile,
                &mut d,
                UnknownPolicy::Uniform,
                None,
                &cfg,
            )
            .unwrap();
            assert_eq!(choice.source, Source::Matched);
            assert_eq!(
                choice.bucket.map(u64::from),
                training["buckets"][j].as_u64()
            );
            assert_eq!(choice.index, expected_index);
            distribution = choice.weights.unwrap();
            for (i, &p) in distribution.iter().enumerate() {
                assert_eq!(p, if i == expected_index { 1.0 } else { 0.0 });
            }
        }
        results.push(
            json!({"key":key,"source":"matched","action":format!("{expected:?}"),
            "menu_index":expected_index,"probabilities":distribution,"checked_quantiles":4}),
        );
    }
    let (unseen, h) = controls::turn_decision(&cfg.sizing, controls::FlopLine::BothCheck, advance);
    let menu = controls::menu(&unseen, &cfg.sizing);
    let missing = hero_action(
        &arm,
        &unseen,
        &h,
        &tables,
        menu.as_slice(),
        0.7,
        &mut d,
        UnknownPolicy::Uniform,
        None,
        &cfg,
    )
    .unwrap();
    assert_eq!(missing.source, Source::Missing);
    assert!(missing.index < menu.len());
    d.validate_shapes().unwrap();
    let out = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(dir.join("zero-step-inference.json"))
        .unwrap();
    serde_json::to_writer_pretty(
        out,
        &json!({"training_iterations":0,"pure_export_sha256":digest,
        "observed":results,"unexpected_history_source":"MISSING_KEY","used_teacher":false}),
    )
    .unwrap();
}
