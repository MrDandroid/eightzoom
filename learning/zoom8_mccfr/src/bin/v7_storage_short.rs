//! Isolated, finite V7 storage pilot. No formal checkpoint is written.
#[path = "support/pilot_codec.rs"]
mod pilot_codec;
use abstraction::tables::BucketTables;
use ring::digest::{Context, SHA256};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    env,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{atomic::Ordering::Relaxed, Arc},
    time::Instant,
};
use zoom8_mccfr::{
    game::{ActionList, BetSizing, GameConfig, HistKey, State, Street},
    mixed,
    pilot_values::Values,
    store::Store,
    street_stats::{StreetStats, FILE_NAME},
    trainer::{Bucketer, PlRecorder, Schedule, Trainer},
};
const START: u64 = 2_571_670;
const STEPS: u64 = 8192;
const THREADS: usize = 20;
const CACHE: usize = 128 << 20;
const FILL: &str = "preflop-fill.bin";
const CONFIG_SHA: &str = "d7ac564c3f90d9c8fd0e2339531c8b95d1770a3d73d8397a6934b063e3b454ef";
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Cfg {
    game: GameConfig,
    sizing: BetSizing,
    format: String,
    seed: u64,
    threads: usize,
    batch_size: u64,
    schedule: CfgSchedule,
    buckets: PathBuf,
    bucket_hashes: BTreeMap<String, String>,
    snapshot_every: u64,
}
#[derive(Deserialize)]
struct CfgSchedule {
    discount_interval: u64,
    lcfr_until: u64,
    prune_after: u64,
    prune_prob: f32,
    prune_threshold: i32,
    strategy_interval: u64,
    avg_after: u64,
}
impl CfgSchedule {
    fn native(&self) -> Schedule {
        Schedule {
            discount_interval: self.discount_interval,
            lcfr_until: self.lcfr_until,
            prune_after: self.prune_after,
            prune_prob: self.prune_prob,
            prune_threshold: self.prune_threshold,
            strategy_interval: self.strategy_interval,
            avg_after: self.avg_after,
        }
    }
}
struct Tables(BucketTables);
impl Bucketer for Tables {
    fn iteration_root(&self, g: &GameConfig, seed: u64, t: u64) -> State {
        mixed::root(g, seed, t)
    }
    fn history_key(&self, s: &State, h: &HistKey, z: &BetSizing) -> u64 {
        mixed::history_key_v7(s, h, z)
    }
    fn advance_history(&self, s: &State, h: HistKey, m: &ActionList, i: usize) -> HistKey {
        mixed::advance_menu_history(mixed::FORMAT_V7, s, h, m, i)
    }
    fn bucket(&self, _: Street, h: [u8; 2], b: &[u8]) -> u32 {
        self.0.bucket(h, b)
    }
    fn n_buckets(&self, s: Street) -> u32 {
        if s == Street::Preflop {
            169
        } else {
            self.0.buckets[s.idx() - 1] as u32
        }
    }
}
fn sha(path: &Path) -> io::Result<String> {
    let mut r = File::open(path)?;
    let mut buf = vec![0; 1 << 20];
    let mut hash = Context::new(&SHA256);
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(hash
        .finish()
        .as_ref()
        .iter()
        .map(|v| format!("{v:02x}"))
        .collect())
}
fn read_json(path: &Path) -> Result<Value> {
    Ok(serde_json::from_reader(File::open(path)?)?)
}
fn write_result(path: &Path, v: &Value) -> Result<()> {
    let temp = path.with_extension("pending");
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temp)?;
    serde_json::to_writer_pretty(&mut f, v)?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    drop(f);
    if path.exists() {
        return Err("result already exists".into());
    }
    fs::rename(temp, path)?;
    println!("{v}");
    Ok(())
}
fn finite_window(t: &Trainer<'_, Tables>, start: u64, n: u64) -> Result<()> {
    let end = start + n;
    if n > STEPS
        || end >= t.snapshot_after
        || start / t.sched.discount_interval != end / t.sched.discount_interval
        || start / t.sched.strategy_interval != end / t.sched.strategy_interval
    {
        return Err("out of the frozen, update-only test window".into());
    }
    let before = t.iterations.load(Relaxed);
    let mut finished = start;
    t.run(start, end, |_, i, _| finished = i);
    if finished != end
        || t.resource_halt.load(Relaxed)
        || t.iterations.load(Relaxed) - before != n
        || t.store.collisions() != 0
        || t.average_triggers.load(Relaxed) != 0
    {
        return Err(
            format!("incomplete or incompatible run {start}..{finished}, expected {end}").into(),
        );
    }
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() != 6 {
        return Err("run|verify raw|compressed original-run-dir compact-state-dir encoded-arena-path output-dir".into());
    }
    let verify = match args[0].to_str() {
        Some("verify") => true,
        Some("run") => false,
        _ => return Err("mode".into()),
    };
    let compressed = match args[1].to_str() {
        Some("compressed") => true,
        Some("raw") => false,
        _ => return Err("arm".into()),
    };
    let setup = Instant::now();
    let run = fs::canonicalize(&args[2])?;
    let state = fs::canonicalize(&args[3])?;
    let cp = run.join(format!("checkpoint-{START}"));
    let out = PathBuf::from(&args[5]);
    if !out.exists() {
        fs::create_dir(&out)?;
    }
    let out = fs::canonicalize(&out)?;
    if out.starts_with(&run) || out.starts_with(&state) {
        return Err("output within frozen input".into());
    }
    if !verify && fs::read_dir(&out)?.next().is_some() {
        return Err("run requires empty isolated output".into());
    }
    let config_path = run.join("config.json");
    assert_eq!(sha(&config_path)?, CONFIG_SHA);
    let cfg: Cfg = serde_json::from_reader(File::open(config_path)?)?;
    let marker = read_json(&cp.join("complete.json"))?;
    let state_meta = read_json(&state.join("state.json"))?;
    assert_eq!(state_meta["source_marker"], marker);
    assert_eq!(marker["iteration"], START);
    assert_eq!(marker["seed"], 11);
    assert_eq!(marker["snapshot_count"], 0);
    assert_eq!(cfg.format, mixed::FORMAT_V7);
    assert_eq!(cfg.threads, THREADS);
    assert_eq!(cfg.batch_size, 256);
    assert_eq!(cfg.seed, 11);
    assert_eq!(marker["config_sha256"], CONFIG_SHA);
    let cnt = |field: &str| {
        marker[field]
            .as_u64()
            .ok_or_else(|| io::Error::other(format!("missing {field}")))
    };
    let base_rows = cnt("infosets")?;
    let base_slots = cnt("slots")?;
    let stop = START + STEPS;
    let base_stats = cp.join(FILE_NAME);
    assert_eq!(
        sha(&base_stats)?,
        marker["street_stats_sha256"].as_str().unwrap()
    );
    assert_eq!(
        sha(&cp.join(FILL))?,
        marker["preflop_fill_sha256"].as_str().unwrap()
    );
    for (name, h) in &cfg.bucket_hashes {
        assert_eq!(sha(&cfg.buckets.join(name))?, *h);
    }
    let values = Arc::new(Values::open(
        &state.join("arena.i32"),
        compressed.then(|| Path::new(&args[4])),
        CACHE,
    )?);
    rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build_global()?;
    assert_eq!(rayon::current_num_threads(), THREADS);
    let tables = Tables(BucketTables::load(&cfg.buckets)?);
    let store = Store::with_pilot(&state.join("index"), values.clone(), base_rows, base_slots)?;
    let mut t = Trainer::with_store(
        cfg.game,
        cfg.sizing,
        cfg.schedule.native(),
        &tables,
        store,
        cfg.seed,
    );
    t.atomic_regret_updates = true;
    t.guard_average_count = true;
    t.batch_size = cfg.batch_size;
    t.snapshot_every = cfg.snapshot_every;
    t.snapshot_after = cfg.schedule.avg_after;
    let arm = args[1].to_str().unwrap();
    let identity = state_meta["source_marker"]["checkpoint_sha256"].clone();
    let delta = out.join("delta.bin");
    let stats_work = out.join("stats.native.tmp");
    let stats_patch = out.join("stats.patch");
    let packed = out.join("delta.pack");
    let fill = out.join(FILL);
    if verify {
        let saved = read_json(&out.join("result.json"))?;
        assert_eq!(saved["arm"], arm);
        assert_eq!(saved["source_checkpoint_sha256"], identity);
        assert_eq!(saved["end"], stop);
        assert_eq!(saved["threads"], THREADS);
        let restore_clock = Instant::now();
        if compressed {
            assert_eq!(sha(&packed)?, saved["delta_pack_sha256"].as_str().unwrap());
            pilot_codec::transform(&packed, &delta, None, false)?;
        }
        assert_eq!(sha(&delta)?, saved["delta_sha256"].as_str().unwrap());
        let restored = t.store.pilot_restore(&delta)?;
        let checked = t.store.pilot_verify_saved(&delta)?;
        assert_eq!(
            sha(&stats_patch)?,
            saved["stats_patch_sha256"].as_str().unwrap()
        );
        pilot_codec::transform(&stats_patch, &stats_work, Some(&base_stats), false)?;
        assert_eq!(sha(&stats_work)?, saved["stats_sha256"].as_str().unwrap());
        t.street_stats = Some(StreetStats::load(&stats_work, &t.store, stop)?);
        assert_eq!(
            t.street_stats.as_ref().unwrap().report(),
            saved["street_stats"]
        );
        assert_eq!(sha(&fill)?, saved["fill_sha256"].as_str().unwrap());
        t.pl_recording = Some(PlRecorder::load_formal(&fill, &t.store)?);
        let restore_seconds = restore_clock.elapsed().as_secs_f64();
        fs::remove_file(&stats_work)?;
        let re_delta = out.join("verify-delta.tmp");
        t.store.pilot_save(&re_delta)?;
        assert_eq!(sha(&re_delta)?, saved["delta_sha256"].as_str().unwrap());
        fs::remove_file(re_delta)?;
        t.street_stats
            .as_ref()
            .unwrap()
            .save(&stats_work, &t.store, stop)?;
        assert_eq!(sha(&stats_work)?, saved["stats_sha256"].as_str().unwrap());
        fs::remove_file(&stats_work)?;
        let re_fill = out.join("verify-fill.tmp");
        assert_eq!(
            t.pl_recording.as_ref().unwrap().save_formal(&re_fill)?,
            saved["fill_sha256"].as_str().unwrap()
        );
        fs::remove_file(re_fill)?;
        if compressed {
            fs::remove_file(&delta)?;
        }
        finite_window(&t, stop, 128)?;
        return write_result(
            &out.join("verify.json"),
            &json!({
                "fresh_process":true,"arm":arm,"restored":restored,"verified_live_rows":checked,
                "reexport_delta_sha_match":true,"reexport_street_stats_sha_match":true,"reexport_fill_sha_match":true,
                "resume_iterations_discarded":128,"restore_verify_seconds":restore_seconds,"no_formal_checkpoint":true
            }),
        );
    }
    t.street_stats = Some(StreetStats::load(&base_stats, &t.store, START)?);
    assert_eq!(
        t.street_stats.as_ref().unwrap().report(),
        marker["street_stats"]
    );
    t.pl_recording = Some(PlRecorder::load_formal(&cp.join(FILL), &t.store)?);
    let setup_seconds = setup.elapsed().as_secs_f64();
    let metrics_before = values.metrics();
    let store_before = t.store.pilot_metrics();
    println!(
        "{}",
        json!({"phase":"restored","arm":arm,"threads":THREADS,"start":START,"steps":STEPS})
    );
    let clock = Instant::now();
    finite_window(&t, START, STEPS)?;
    let seconds = clock.elapsed().as_secs_f64();
    let metrics = values.metrics();
    let store_metrics = t.store.pilot_metrics();
    let new_rows = t.store.infosets() as u64 - base_rows;
    let new_slots = t.store.used_slots() - base_slots;
    let save_clock = Instant::now();
    let stored = t.store.pilot_save(&delta)?;
    let delta_hash = sha(&delta)?;
    let delta_raw_bytes = fs::metadata(&delta)?.len();
    let checked = t.store.pilot_verify_saved(&delta)?;
    let delta_pack_hash = if compressed {
        pilot_codec::transform(&delta, &packed, None, true)?;
        let hash = sha(&packed)?;
        fs::remove_file(&delta)?;
        Some(hash)
    } else {
        None
    };
    t.street_stats
        .as_ref()
        .unwrap()
        .save(&stats_work, &t.store, stop)?;
    let stats_bytes = fs::metadata(&stats_work)?.len();
    let stats_hash = sha(&stats_work)?;
    pilot_codec::transform(&stats_work, &stats_patch, Some(&base_stats), true)?;
    let patch_hash = sha(&stats_patch)?;
    fs::remove_file(stats_work)?;
    let fill_hash = t.pl_recording.as_ref().unwrap().save_formal(&fill)?;
    let save_seconds = save_clock.elapsed().as_secs_f64();
    write_result(
        &out.join("result.json"),
        &json!({
            "start":START,"end":stop,"iterations":STEPS,"threads":THREADS,"arm":arm,"source_checkpoint_sha256":identity,
            "seconds_setup":setup_seconds,"seconds_traversal":seconds,"iterations_per_s":STEPS as f64/seconds,"seconds_save_and_verify":save_seconds,
            "cached_bytes":CACHE,"frozen_values_before":metrics_before,"frozen_values_after":metrics,
            "store_before":store_before,"store_after":store_metrics,"new_rows":new_rows,"new_slots":new_slots,
            "nodes":t.nodes.load(Relaxed),"visits_by_street":t.visits_by_street.each_ref().map(|x| x.load(Relaxed)),
            "regret_updates":t.regret_updates.each_ref().map(|x| x.load(Relaxed)),
            "street_stats":t.street_stats.as_ref().unwrap().report(),"stored":stored,"verified_live_rows":checked,
            "delta_sha256":delta_hash,"delta_pack_sha256":delta_pack_hash,"stats_sha256":stats_hash,"stats_patch_sha256":patch_hash,
            "fill_sha256":fill_hash,"delta_native_bytes":delta_raw_bytes,"stats_native_bytes":stats_bytes,"no_formal_checkpoint":true
        }),
    )
}
