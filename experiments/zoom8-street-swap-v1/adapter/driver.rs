mod batch;
use std::collections::BTreeMap;
use std::error::Error;
use zoom8_average_v2::checkpoint_reader::{load_for_play, Checkpoint};

// The two inputs and all bucket hashes are checked again inside the native reader.
const FROZEN: [&str; 2] = [
    "52d7520cde83379525300f2f8ca73693df34d25cc0608aece20ceb50af8ca920",
    "d5eaebdb84f7b00c2d5c3bb1a57ecd77ed3eea1e3066c149f4757aa216b89436",
];

struct Policy {
    manifest: String,
    checkpoint: Checkpoint,
    preflop: batch::Cache,
}

impl Policy {
    fn open(manifest: &str, buckets: &Path, late: bool) -> Result<Self, Box<dyn Error>> {
        eprintln!("load {}", manifest);
        let checkpoint = load_for_play(Path::new(manifest), buckets, late)?;
        if checkpoint.consumed.get(manifest).map(String::as_str) != Some(FROZEN[usize::from(late)]) {
            return Err("unexpected checkpoint identity".into());
        }
        let preflop = batch::Cache::new(manifest)?;
        Ok(Self { manifest: manifest.to_owned(), checkpoint, preflop })
    }
}

struct Study {
    clusters: u64,
    seed: u64,
    consumed: BTreeMap<String, String>,
}

fn evaluate(
    label: &str, pre: &Policy, post: &Policy, study: &Study, directory: &Path,
) -> Result<(), Box<dyn Error>> {
    let game = &pre.checkpoint.game;
    let sizing = &pre.checkpoint.sizing;
    let tables = &pre.checkpoint.tables;
    let preflop = &pre.preflop;
    let store = &post.checkpoint.store;
    let clusters = study.clusters;
    let seed = study.seed;
    let passthrough = false;
    let trace = false;
    let mut out = BufWriter::new(OpenOptions::new().write(true).create_new(true)
        .open(directory.join(format!("{label}.jsonl")))?);
    row(&mut out, json!({
        "type":"protocol", "version":"zoom8-street-swap-v1", "arm":label,
        "deck_seed":seed, "clusters_per_field":clusters, "fields":3, "hero_rotations":8,
        "game":game, "sizing":sizing, "passthrough":false, "search":false,
        "preflop_manifest":pre.manifest, "postflop_manifest":post.manifest,
        "consumed_sha256":study.consumed,
    }))?;
    // NATIVE_GAME_LOOP
    out.flush()?;
    out.get_ref().sync_all()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if !(7..=8).contains(&args.len()) {
        return Err("use EARLY_MANIFEST LATE_MANIFEST BUCKETS CLUSTERS DECK_SEED NEW_OUT_DIR [late_pre|late_post]".into());
    }
    let select = args.get(7).map(String::as_str);
    if !matches!(select, None | Some("late_pre" | "late_post")) {
        return Err("unknown hybrid".into());
    }
    let buckets = Path::new(&args[3]);
    let clusters = args[4].parse::<u64>()?;
    let seed = args[5].parse::<u64>()?;
    let directory = Path::new(&args[6]);
    if clusters == 0 { return Err("positive cluster count required".into()); }
    std::fs::create_dir(directory)?;
    let mut early = Policy::open(&args[1], buckets, false)?;
    let mut late = Policy::open(&args[2], buckets, true)?;
    if early.checkpoint.game != late.checkpoint.game || early.checkpoint.sizing != late.checkpoint.sizing {
        return Err("rules or sizing changed between arms".into());
    }
    let mut consumed = early.checkpoint.consumed.clone();
    for (file, hash) in &late.checkpoint.consumed {
        if consumed.insert(file.clone(), hash.clone()).is_some_and(|previous| previous != *hash) {
            return Err(format!("input SHA mismatch for shared file {file}").into());
        }
    }
    let study = Study { clusters, seed, consumed };
    for model in [&mut early, &mut late] {
        eprintln!("prepare {}", model.manifest);
        model.preflop.prepare(&model.checkpoint, clusters, seed)?;
    }
    let mut finished = Vec::new();
    for (label, pre, post) in [
        ("early", &early, &early), ("late_pre", &late, &early),
        ("late_post", &early, &late), ("late", &late, &late),
    ] {
        if matches!(label, "late_pre" | "late_post") && select.is_some_and(|s| s != label) {
            continue;
        }
        eprintln!("replay {label} {clusters} clusters per source");
        evaluate(label, pre, post, &study, directory)?;
        finished.push(label);
    }
    eprintln!("verifying saved model inputs after all replays");
    early.checkpoint.verify_inputs()?;
    late.checkpoint.verify_inputs()?;
    for label in finished {
        let mut out = BufWriter::new(OpenOptions::new().append(true)
            .open(directory.join(format!("{label}.jsonl")))?);
        row(&mut out, json!({"type":"model_integrity", "arm":label,
            "unchanged_after_evaluation":true, "consumed_sha256":study.consumed}))?;
        out.flush()?;
        out.get_ref().sync_all()?;
    }
    Ok(())
}
