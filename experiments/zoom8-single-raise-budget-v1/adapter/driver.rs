const FIELD: usize = 1;
const FOCUS: &str = "single_raise";
const HISTORIC_SEED: u64 = 4752006954444339622;

fn evaluate(name: &str, n: u64, seed: u64, outdir: &Path, consumed: &BTreeMap<String,String>,
            early: &mut Policy, late: &mut Policy) -> Res<()> {
    eprintln!("Preparing {name} ({n} deals)");
    for model in [&mut *early, &mut *late] {
        model.pre.prepare(&model.checkpoint, n, seed, None, None)?;
    }
    late.pre.prepare(&late.checkpoint, n, seed, Some(&early.pre), Some(FOCUS))?;
    let mut out = create(&outdir.join(format!("{name}.jsonl")))?;
    row(&mut out, json!({"type":"protocol","version":"zoom8-single-raise-budget-v1","phase":name,
        "clusters":n,"deck_seed":seed,"selected_group":FOCUS,"early_manifest":early.manifest,
        "late_manifest":late.manifest,"consumed_sha256":consumed,"fields":[FIELDS[FIELD]],"field_index":FIELD,
        "hero_rotations":8,"game":late.checkpoint.game,"sizing":late.checkpoint.sizing}))?;
    let start = Instant::now();
    let mut divergences = 0;
    let mut applied = 0;
    for cluster in 0..n {
        let deal = Deal::random(&mut Rng::new(mix(seed ^ mix(cluster))));
        let mut hands = Vec::with_capacity(8);
        for hero in 0..8 {
            let id = HandId {seed,cluster,field:FIELD,hero};
            let (record, forked, swapped) = hand(&id, &deal, early, late, Some(FOCUS))?;
            divergences += u64::from(forked);
            applied += u64::from(swapped);
            hands.push(record);
        }
        row(&mut out, json!({"type":"cluster","field":FIELD,"cluster":cluster,"hands":hands}))?;
    }
    row(&mut out, json!({"type":"summary","clusters":n,"fields":1,"hands":n*8,
        "divergences":divergences,"applied":applied,"illegal_count":0,"conservation_failures":0,
        "replay_seconds":start.elapsed().as_secs_f64()}))?;
    durable(&mut out)?;
    eprintln!("Completed {name} replay");
    Ok(())
}

fn main() -> Res<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 7 {
        return Err("EARLY_MANIFEST LATE_MANIFEST BUCKETS CLUSTERS FRESH_DECK_SEED NEW_RAW_DIR".into());
    }
    let n: u64 = args[4].parse()?;
    let seed: u64 = args[5].parse()?;
    if n == 0 || seed == HISTORIC_SEED { return Err("new deck and positive count required".into()); }
    let directory = Path::new(&args[6]);
    std::fs::create_dir(directory)?;
    let mut early = Policy::open(&args[1], Path::new(&args[3]), false)?;
    let mut late = Policy::open(&args[2], Path::new(&args[3]), true)?;
    if early.checkpoint.game != late.checkpoint.game || early.checkpoint.sizing != late.checkpoint.sizing {
        return Err("model configurations differ".into());
    }
    let mut consumed = early.checkpoint.consumed.clone();
    for (path, hash) in &late.checkpoint.consumed {
        if consumed.insert(path.clone(),hash.clone()).is_some_and(|old| old != *hash) {
            return Err("digest conflict".into());
        }
    }
    evaluate("parity", 16, HISTORIC_SEED, directory, &consumed, &mut early, &mut late)?;
    evaluate("fresh", n, seed, directory, &consumed, &mut early, &mut late)?;
    eprintln!("Rechecking all consumed model inputs");
    early.checkpoint.verify_inputs()?;
    late.checkpoint.verify_inputs()?;
    write_json(&directory.join("integrity.json"), json!({"unchanged_after_evaluation":true,"consumed_sha256":consumed}))
}
