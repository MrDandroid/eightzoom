mod batch;
use std::error::Error;
use zoom8_average_v2::checkpoint_reader::{load_for_play, Checkpoint};

const OLD_DECK: u64 = 4778403065257416241;
const MATCHED: [(u64, u64, &str); 6] = [
    (11, 500000, "610ece2842fd9ab9aa7a93f614c02e4ebbd3adc3e8b1a22859378a686e6c763a"),
    (11, 1000000, "52d7520cde83379525300f2f8ca73693df34d25cc0608aece20ceb50af8ca920"),
    (22, 500000, "7f1f4f812e3a5151d21abc89947969958b10e41d27079d81952dcbf412806c65"),
    (22, 1000000, "028834e6746ccbae1487be332f92a23b1de72f434ee4b8b349852f9c3f057eb3"),
    (33, 500000, "97f9668d23ff7699f19a90ff390187ab674272ad8072fd2b83049fbbe29021f6"),
    (33, 1000000, "a8aa6fdae4d2adf0c8351123176938bb394c46b9086064e8b39db9afd2141f7b"),
];

fn output(path: &Path) -> Result<BufWriter<File>, std::io::Error> {
    Ok(BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?))
}

struct Arm<'a> {
    manifest: &'a str,
    training_seed: u64,
    stage: u64,
    checkpoint: Checkpoint,
    cache: batch::Cache,
}

impl Arm<'_> {
    fn play(&mut self, phase: &str, clusters: u64, seed: u64, path: &Path) -> Result<(),Box<dyn Error>> {
        let Self { manifest, training_seed, stage, checkpoint, cache } = self;
        let Checkpoint { game, sizing, tables, store, consumed, .. } = &*checkpoint;
        let manifest = *manifest;
        let passthrough = false;
        let trace = false;
        eprintln!("Preparing {phase}: {clusters} deal clusters");
        cache.prepare(checkpoint, clusters, seed)?;
        let mut out = output(path)?;
        row(&mut out,json!({"type":"protocol","version":"zoom8-multiseed-payoff-v1","phase":phase,
            "deck_seed":seed,"clusters_per_field":clusters,"fields":3,"hero_rotations":8,"arm":manifest,
            "training_seed":training_seed,"stage":stage,"passthrough":false,"search":false,
            "consumed_sha256":consumed,"game":game,"sizing":sizing}))?;
    // NATIVE_GAME_LOOP
        out.flush()?;
        out.get_ref().sync_all()?;
        eprintln!("Completed {phase}");
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 6 {
        return Err("MANIFEST BUCKETS CLUSTERS FRESH_DECK_SEED NEW_OUT_DIR".into());
    }
    let manifest = &args[1];
    let clusters = args[3].parse::<u64>()?;
    let seed = args[4].parse::<u64>()?;
    if clusters == 0 || seed == OLD_DECK {
        return Err("need a fresh seed and positive cluster count".into());
    }
    let directory = Path::new(&args[5]);
    std::fs::create_dir(directory)?;
    eprintln!("Binding frozen checkpoint {manifest}");
    let checkpoint = load_for_play(Path::new(manifest), Path::new(&args[2]), false)?;
    let hash = checkpoint.consumed.get(manifest).ok_or("unbound checkpoint")?;
    let &(training_seed, stage, _) = MATCHED.iter().find(|m| m.2 == hash).ok_or("unknown checkpoint")?;
    let mut arm = Arm {manifest, training_seed, stage, cache:batch::Cache::new(manifest)?, checkpoint};
    arm.play("parity", 32, OLD_DECK, &directory.join("parity.jsonl"))?;
    arm.play("fresh", clusters, seed, &directory.join("fresh.jsonl"))?;
    eprintln!("Rechecking all bound inputs for {training_seed}/{stage}");
    arm.checkpoint.verify_inputs()?;
    let mut out = output(&directory.join("integrity.json"))?;
    row(&mut out, json!({"arm":manifest,"unchanged_after_evaluation":true,"consumed_sha256":arm.checkpoint.consumed}))?;
    out.flush()?;
    out.get_ref().sync_all()?;
    Ok(())
}
