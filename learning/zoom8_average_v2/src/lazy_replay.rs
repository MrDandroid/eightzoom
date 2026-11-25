//! Exact native legacy seed11 replay, with sparse frozen policies and no Overlay work.
mod scale_memory;
mod warmup;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};
use zoom8_average_v2::{lazy_average::save_snapshot_new, FrozenPolicy, Profile};
use zoom8_mccfr::{
    game::{BetSizing, GameConfig},
    sha_abstraction::tables::BucketTables,
    store::Store,
    trainer::{Bucketer, Schedule, Trainer},
};
const STEP: u64 = 1000;
const END: u64 = 50000;
const OUTPUT_CAP: u64 = 3 * 1024u64.pow(3) / 2;
const SLOTS: usize = 1 << 26;
const FROZEN: &str = "E:/eightzoom/outputs/zoom8-50k-growth-v1/run";
fn valid_target(target: u64) -> bool {
    matches!(target, 1000 | 10000 | 50000)
}
fn forecast(latest: u64, boundary: u64, written: u64, raw_reserve: u64) -> Result<u64, String> {
    if boundary == 0 || boundary % STEP != 0 || boundary > END {
        return Err("invalid forecast boundary".into());
    }
    let n = boundary / STEP;
    let remaining = (n + 1..=END / STEP).sum::<u64>();
    latest
        .checked_mul(remaining)
        .and_then(|v| v.checked_add(n - 1))
        .map(|v| v / n)
        .and_then(|v| v.checked_add(written))
        .and_then(|v| v.checked_add(raw_reserve))
        .ok_or("size forecast overflow".into())
}
fn sha256(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| e.to_string())?;
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = [0; 1 << 16];
    loop {
        let n = file.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        ctx.update(&buf[..n]);
    }
    Ok(ctx
        .finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}
fn read_json(path: &Path) -> Result<Value, String> {
    serde_json::from_reader(File::open(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}
fn write_new(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    serde_json::to_writer_pretty(&mut file, value).map_err(|e| e.to_string())?;
    file.write_all(b"\n").map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())
}
fn schedule() -> Schedule {
    Schedule {
        discount_interval: 1000,
        lcfr_until: 10000,
        prune_after: 5000,
        prune_prob: 0.95,
        prune_threshold: -300_000_000,
        strategy_interval: 1000,
        avg_after: 10000,
    }
}
fn native<B: Bucketer>(
    game: GameConfig,
    sizing: BetSizing,
    buckets: &B,
    store: Store,
    deadline: Instant,
) -> Trainer<'_, B> {
    let mut t = Trainer::with_store(game, sizing, schedule(), buckets, store, 11);
    t.batch_size = 1000;
    t.atomic_regret_updates = true;
    t.snapshot_after = 10000;
    t.snapshot_every = 10000;
    t.deadline = Some(deadline);
    t
}
#[derive(Deserialize)]
struct NativeConfig {
    game: GameConfig,
    sizing: BetSizing,
    seed: u64,
    bucket_sha256: BTreeMap<String, String>,
    loaded_table_sha256: String,
    slots: usize,
    average_every: u64,
    snapshot_every: u64,
    native_schedule: Value,
    extra_average_interval: Option<u64>,
    threads: u8,
    atomic_regret_updates: bool,
}
impl NativeConfig {
    fn validate(&self) -> Result<(), String> {
        let mut game = GameConfig::default();
        game.cap_bb = 10;
        let s = schedule();
        let sched = json!({"discount_interval":s.discount_interval,"lcfr_until":s.lcfr_until,"prune_after":s.prune_after,"prune_prob":s.prune_prob,"prune_threshold":s.prune_threshold,"strategy_interval":s.strategy_interval,"avg_after":s.avg_after});
        if self.game != game
            || self.sizing != BetSizing::default()
            || self.seed != 11
            || self.slots != SLOTS
            || self.average_every != 1000
            || self.snapshot_every != 10000
            || self.native_schedule != sched
            || self.extra_average_interval.is_some()
            || self.threads != 1
            || !self.atomic_regret_updates
        {
            return Err(
                "frozen native configuration differs from admitted legacy seed11 replay".into(),
            );
        }
        Ok(())
    }
}
fn absolute(path: &Path) -> Result<PathBuf, String> {
    fs::canonicalize(path).map_err(|e| e.to_string())
}
fn raw_proof<B: Bucketer>(
    trainer: &Trainer<B>,
    run: &Path,
    frozen: &Path,
    boundary: u64,
) -> Result<Value, String> {
    let path = run.join(format!("raw-{boundary}.bin"));
    if path.exists() {
        return Err("raw proof path already exists".into());
    }
    zoom8_mccfr::io::save(&trainer.store, &path).map_err(|e| e.to_string())?;
    let hash = sha256(&path)?;
    let mut proof = json!({"boundary":boundary,"path":absolute(&path)?,"sha256":hash,"file_bytes":fs::metadata(&path).map_err(|e|e.to_string())?.len()});
    if [10000, 50000].contains(&boundary) {
        let reference = frozen.join(format!("checkpoint-{boundary}/raw.bin"));
        let reference_hash = sha256(&reference)?;
        proof["reference_path"] = json!(absolute(&reference)?);
        proof["reference_sha256"] = json!(reference_hash);
        proof["matched"] = json!(hash == reference_hash);
        eprintln!("{}", json!({"event":"lazy-native-raw-proof","proof":proof}));
        if hash != reference_hash {
            return Err(format!(
                "native raw checkpoint differs at {boundary}; frozen postflop reuse forbidden"
            ));
        }
    }
    Ok(proof)
}
fn publish(run: &Path, manifest: &Value, boundary: u64) -> Result<(), String> {
    write_new(&run.join(format!("manifest-{boundary}.json")), manifest)?;
    let tmp = run.join("manifest.json.tmp");
    write_new(&tmp, manifest)?;
    fs::rename(tmp, run.join("manifest.json")).map_err(|e| e.to_string())
}
fn execute(
    config: &NativeConfig,
    buckets: &warmup::Tables,
    run: &Path,
    frozen: &Path,
    native_config_sha: &str,
    target: u64,
    resume: bool,
    deadline: Instant,
) -> Result<Value, String> {
    if !resume {
        fs::create_dir(run).map_err(|e| e.to_string())?;
    }
    let lock_path = run.join("lazy.lock");
    let lock = if resume {
        OpenOptions::new().read(true).write(true).open(&lock_path)
    } else {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&lock_path)
    }
    .map_err(|e| e.to_string())?;
    lock.try_lock().map_err(|e| e.to_string())?;
    let raw_reserve = [10000, 50000]
        .iter()
        .map(|n| {
            fs::metadata(frozen.join(format!("checkpoint-{n}/raw.bin")))
                .map(|m| m.len())
                .map_err(|e| e.to_string())
        })
        .collect::<Result<Vec<_>, _>>()?
        .iter()
        .sum::<u64>()
        + 32 * 1024 * 1024;
    let mut manifest = if resume {
        read_json(&run.join("manifest.json"))?
    } else {
        json!({"format":"zoom8-lazy-preflop-average-v1","seed":11,"game":config.game,"sizing":config.sizing,"information_mode":"legacy","native_config_sha256":native_config_sha,"bucket_sha256":config.bucket_sha256,"snapshot_every":1000,"snapshots":[],"raw_proofs":{},"post_model":null,"completed_boundary":0,"snapshot_bytes":0,"raw_reserve_bytes":raw_reserve,"output_cap_bytes":OUTPUT_CAP,"native_restart_boundary":10000,"scope":"exact own-reach mean of selected frozen preflop current strategies; frozen postflop model reused only after identical raw proof"})
    };
    if manifest["native_config_sha256"] != native_config_sha
        || manifest["seed"] != 11
        || manifest["bucket_sha256"] != json!(config.bucket_sha256)
    {
        return Err("incompatible lazy replay manifest".into());
    }
    let mut completed = manifest["completed_boundary"]
        .as_u64()
        .ok_or("invalid completed boundary")?;
    if completed > target || (!resume && completed != 0) {
        return Err("invalid resume boundary".into());
    }
    for snap in manifest["snapshots"]
        .as_array()
        .ok_or("invalid snapshot list")?
    {
        let path = Path::new(snap["path"].as_str().ok_or("missing snapshot path")?);
        if sha256(path)? != snap["sha256"].as_str().ok_or("missing snapshot hash")? {
            return Err("snapshot changed before resume".into());
        }
    }
    let store = if completed > 0 {
        let resume = &manifest["resume_checkpoint"];
        if resume["boundary"] != completed {
            return Err("resume raw boundary mismatch".into());
        }
        let path = Path::new(resume["path"].as_str().ok_or("missing resume raw")?);
        if sha256(path)? != resume["sha256"].as_str().ok_or("missing resume raw hash")? {
            return Err("resume raw changed".into());
        }
        zoom8_mccfr::io::load_with_fixed_geometry(path, SLOTS, SLOTS / 2)
            .map_err(|e| e.to_string())?
    } else {
        Store::new(SLOTS)
    };
    let mut trainer = native(
        config.game.clone(),
        config.sizing.clone(),
        buckets,
        store,
        deadline,
    );
    let origin = format!("zoom8-scale-from-empty-store/config-sha256-{native_config_sha}");
    let profile = Profile::training(&trainer, &origin, 1000, 1000)?;
    if resume && manifest["profile"] != json!(profile) {
        return Err("resume frozen policy profile mismatch".into());
    }
    manifest["profile"] = json!(profile);
    let mut offset = completed;
    let started = Instant::now();
    while completed < target {
        if Instant::now() >= deadline {
            return Err("lazy replay deadline".into());
        }
        let end = completed + STEP;
        let mut boundary_seen = None;
        let native_started = Instant::now();
        trainer.run(completed, end, |_, b, _| boundary_seen = Some(b));
        if boundary_seen != Some(end)
            || trainer.resource_halt.load(Relaxed)
            || trainer.store.is_full()
        {
            return Err("native batch interrupted or store guard".into());
        }
        let capture_started = Instant::now();
        let source = FrozenPolicy::capture_resumed(&trainer, end, &origin, &profile, offset)?;
        let next_upper = (trainer.store.infosets() as u64)
            .checked_mul(16 + 4 * zoom8_mccfr::game::MAX_ACTIONS as u64)
            .and_then(|v| v.checked_add(2 * 1024 * 1024))
            .ok_or("next snapshot bound overflow")?;
        let previous_bytes = manifest["snapshot_bytes"]
            .as_u64()
            .ok_or("invalid snapshot bytes")?;
        if previous_bytes
            .checked_add(raw_reserve)
            .and_then(|v| v.checked_add(next_upper))
            .is_none_or(|v| v > OUTPUT_CAP)
        {
            return Err("insufficient 1.5GiB artifact headroom for conservative next snapshot and all raw proofs".into());
        }
        let path = run.join(format!("policy-{end}.bin"));
        let metadata = save_snapshot_new(&path, &source)?;
        let capture_seconds = capture_started.elapsed().as_secs_f64();
        let mut row = serde_json::to_value(&metadata).map_err(|e| e.to_string())?;
        row["path"] = json!(absolute(&path)?);
        manifest["snapshots"].as_array_mut().unwrap().push(row);
        let written = manifest["snapshot_bytes"]
            .as_u64()
            .ok_or("invalid snapshot bytes")?
            .checked_add(metadata.file_bytes)
            .ok_or("snapshot byte overflow")?;
        let projected = forecast(metadata.file_bytes, end, written, raw_reserve)?;
        manifest["snapshot_bytes"] = json!(written);
        manifest["projected_final_bytes"] = json!(projected);
        manifest["completed_boundary"] = json!(end);
        eprintln!(
            "{}",
            json!({"event":"lazy-boundary","boundary":end,"native_and_snapshot_seconds":native_started.elapsed().as_secs_f64(),"capture_and_write_seconds":capture_seconds,"snapshot_rows":metadata.rows,"snapshot_bytes":metadata.file_bytes,"all_snapshot_bytes":written,"projected_final_bytes":projected,"output_cap_bytes":OUTPUT_CAP,"infosets":trainer.store.infosets(),"native_nodes_local":trainer.nodes.load(Relaxed)})
        );
        io::stderr().flush().map_err(|e| e.to_string())?;
        if written
            .checked_add(raw_reserve)
            .is_none_or(|v| v > OUTPUT_CAP)
        {
            return Err(
                "cumulative lazy artifacts plus reserved raw proofs exceed1.5GiB cap".into(),
            );
        }
        completed = end;
        if completed == target || completed == 10000 {
            let proof = raw_proof(&trainer, run, frozen, completed)?;
            manifest["resume_checkpoint"] = proof.clone();
            if [10000, 50000].contains(&completed) {
                manifest["raw_proofs"][completed.to_string()] = proof;
                let model = frozen.join(format!("checkpoint-{completed}/average.bin"));
                manifest["post_model"] = json!({"path":absolute(&model)?,"sha256":sha256(&model)?,"verified_native_boundary":completed,"scope":"postflop only"});
            }
            publish(run, &manifest, completed)?;
            if completed == 10000 && completed < target {
                drop(source);
                drop(trainer);
                let raw = run.join("raw-10000.bin");
                let store = zoom8_mccfr::io::load_with_fixed_geometry(&raw, SLOTS, SLOTS / 2)
                    .map_err(|e| e.to_string())?;
                trainer = native(
                    config.game.clone(),
                    config.sizing.clone(),
                    buckets,
                    store,
                    deadline,
                );
                offset = 10000;
                eprintln!(
                    "{}",
                    json!({"event":"lazy-native-restart","boundary":10000})
                );
            }
        }
    }
    eprintln!(
        "{}",
        json!({"event":"lazy-replay-complete","boundary":completed,"seconds":started.elapsed().as_secs_f64(),"manifest":run.join("manifest.json")})
    );
    Ok(manifest)
}
fn cli() -> Result<(), String> {
    if cfg!(feature = "public-state") || cfg!(feature = "compact-average") {
        return Err(
            "lazy_replay requires default features; public-state/compact-average are not admitted"
                .into(),
        );
    }
    let mut args = std::env::args().skip(1);
    let mut buckets = None;
    let mut out = None;
    let mut target = 1000;
    let mut seconds = 3600;
    let mut resume = false;
    let mut frozen = PathBuf::from(FROZEN);
    while let Some(flag) = args.next() {
        if flag == "--resume" {
            resume = true;
            continue;
        }
        let value = args.next().ok_or("missing lazy replay argument")?;
        match flag.as_str() {
            "--buckets" => buckets = Some(PathBuf::from(value)),
            "--out-dir" => out = Some(PathBuf::from(value)),
            "--target" => target = value.parse().map_err(|_| "invalid target")?,
            "--seconds" => seconds = value.parse().map_err(|_| "invalid seconds")?,
            "--frozen-run" => frozen = PathBuf::from(value),
            _ => return Err(format!("unknown lazy replay flag {flag}")),
        }
    }
    if !valid_target(target) || !(1..=5400).contains(&seconds) {
        return Err("target must be1000,10000,50000; seconds1..=5400".into());
    }
    let path = buckets.ok_or("requires --buckets")?;
    let run = out.ok_or("requires --out-dir")?;
    let deadline = Instant::now() + Duration::from_secs(seconds);
    scale_memory::check(SLOTS, scale_memory::available_bytes()?)?;
    let native_path = frozen.join("config.json");
    let config: NativeConfig =
        serde_json::from_reader(File::open(&native_path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    config.validate()?;
    let native_sha = sha256(&native_path)?;
    for (name, hash) in &config.bucket_sha256 {
        if sha256(&path.join(name))? != *hash {
            return Err(format!("bucket hash mismatch: {name}"));
        }
    }
    let tables = warmup::Tables(BucketTables::load(&path).map_err(|e| e.to_string())?);
    if warmup::table_digest(&tables.0)? != config.loaded_table_sha256 {
        return Err("loaded bucket content mismatch".into());
    }
    let result = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .map_err(|e| e.to_string())?
        .install(|| {
            execute(
                &config,
                &tables,
                &run,
                &frozen,
                &native_sha,
                target,
                resume,
                deadline,
            )
        })?;
    println!(
        "{}",
        json!({"status":"completed","boundary":result["completed_boundary"],"manifest":run.join("manifest.json"),"snapshot_bytes":result["snapshot_bytes"],"projected_final_bytes":result["projected_final_bytes"]})
    );
    Ok(())
}
fn main() {
    if let Err(error) = cli() {
        eprintln!("{}", json!({"status":"halted","reason":error}));
        std::process::exit(1);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projected_snapshots_include_all_fifty_boundaries_and_raw_reserve() {
        // Linear growth from 10 bytes at boundary1000: 10*(1+...+50)+256.
        assert_eq!(forecast(10, 1000, 10, 256).unwrap(), 13006);
        assert_eq!(forecast(500, 50000, 12750, 256).unwrap(), 13006);
        assert!(forecast(u64::MAX, 1000, 1, 256).is_err());
    }
    #[test]
    fn only_admitted_immutable_preflight_and_proof_targets() {
        for n in [1000, 10000, 50000] {
            assert!(valid_target(n));
        }
        for n in [0, 1001, 2000, 100000] {
            assert!(!valid_target(n));
        }
    }
}

#[cfg(test)]
mod native_replay_tests {
    use super::*;
    use zoom8_mccfr::{game::Street, sha_cards::preflop_class};
    struct Cards;
    impl Bucketer for Cards {
        fn bucket(&self, s: Street, h: [u8; 2], _: &[u8]) -> u32 {
            if s == Street::Preflop {
                preflop_class(h[0], h[1]) as u32
            } else {
                0
            }
        }
        fn n_buckets(&self, s: Street) -> u32 {
            if s == Street::Preflop {
                169
            } else {
                1
            }
        }
    }
    fn identity(t: &Trainer<Cards>) -> Vec<(usize, u64, u64, u8, bool, Vec<i32>)> {
        (0..t.store.table_len())
            .filter_map(|i| {
                t.store.entry_at(i).map(|(k, s)| {
                    (
                        i,
                        k,
                        s.offset,
                        s.n_actions,
                        s.with_avg,
                        t.store
                            .raw(s.offset, s.len() as usize)
                            .iter()
                            .map(|v| v.load(Relaxed))
                            .collect(),
                    )
                })
            })
            .collect()
    }
    #[test]
    fn frozen_boundary_observation_consumes_no_native_rng_or_store_updates() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                let mut game = GameConfig::default();
                game.cap_bb = 10;
                game.stacks = [800; 8];
                let mut sizing = BetSizing::default();
                sizing.max_raises = [0; 4];
                let deadline = Instant::now() + Duration::from_secs(30);
                let plain = native(
                    game.clone(),
                    sizing.clone(),
                    &Cards,
                    Store::new(1 << 18),
                    deadline,
                );
                let observed = native(game, sizing, &Cards, Store::new(1 << 18), deadline);
                let profile = Profile::training(&observed, "observation-fixture", 1, 1).unwrap();
                plain.run(0, 12, |_, _, _| {});
                for i in 0..12 {
                    observed.run(i, i + 1, |t, b, _| {
                        FrozenPolicy::capture(t, b, "observation-fixture", &profile).unwrap();
                    });
                }
                assert_eq!(identity(&plain), identity(&observed));
                assert_eq!(observed.seed, 11);
                assert!(observed.atomic_regret_updates);
                assert_eq!(observed.batch_size, 1000);
                assert_eq!(observed.sched.discount_interval, 1000);
                assert_eq!(observed.sched.lcfr_until, 10000);
                assert_eq!(observed.snapshot_every, 10000);
            });
    }
    #[test]
    fn frozen_native_config_rejects_seed_schedule_units_or_geometry_changes() {
        let s = schedule();
        let mut game = GameConfig::default();
        game.cap_bb = 10;
        let value = json!({"game":game,"sizing":BetSizing::default(),"seed":11,"bucket_sha256":{},"loaded_table_sha256":"test","slots":SLOTS,"average_every":1000,"snapshot_every":10000,"native_schedule":{"discount_interval":s.discount_interval,"lcfr_until":s.lcfr_until,"prune_after":s.prune_after,"prune_prob":s.prune_prob,"prune_threshold":s.prune_threshold,"strategy_interval":s.strategy_interval,"avg_after":s.avg_after},"extra_average_interval":null,"threads":1,"atomic_regret_updates":true});
        let native: NativeConfig = serde_json::from_value(value.clone()).unwrap();
        assert!(native.validate().is_ok());
        for (field, changed) in [
            ("seed", json!(22)),
            ("slots", json!(1 << 24)),
            ("threads", json!(2)),
            ("atomic_regret_updates", json!(false)),
            ("snapshot_every", json!(1000)),
        ] {
            let mut bad = value.clone();
            bad[field] = changed;
            let bad: NativeConfig = serde_json::from_value(bad).unwrap();
            assert!(bad.validate().is_err(), "accepted changed {field}");
        }
    }
}

#[cfg(test)]
mod restart_tests {
    use super::*;
    use zoom8_mccfr::{game::Street, sha_cards::preflop_class};
    struct Cards;
    impl Bucketer for Cards {
        fn bucket(&self, s: Street, h: [u8; 2], _: &[u8]) -> u32 {
            if s == Street::Preflop {
                preflop_class(h[0], h[1]) as u32
            } else {
                0
            }
        }
        fn n_buckets(&self, s: Street) -> u32 {
            if s == Street::Preflop {
                169
            } else {
                1
            }
        }
    }
    fn raw(t: &Trainer<Cards>) -> Vec<(usize, u64, u64, u8, bool, Vec<i32>)> {
        (0..t.store.table_len())
            .filter_map(|i| {
                t.store.entry_at(i).map(|(k, s)| {
                    (
                        i,
                        k,
                        s.offset,
                        s.n_actions,
                        s.with_avg,
                        t.store
                            .raw(s.offset, s.len() as usize)
                            .iter()
                            .map(|v| v.load(Relaxed))
                            .collect(),
                    )
                })
            })
            .collect()
    }
    #[test]
    fn absolute_rng_and_capture_offset_survive_thousand_iteration_checkpoint_restart() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                let mut game = GameConfig::default();
                game.cap_bb = 10;
                game.stacks = [400; 8];
                let mut sizing = BetSizing::default();
                sizing.max_raises = [0; 4];
                let deadline = Instant::now() + Duration::from_secs(60);
                let slots = 1 << 20;
                let full = native(
                    game.clone(),
                    sizing.clone(),
                    &Cards,
                    Store::new(slots),
                    deadline,
                );
                for from in (0..10000).step_by(1000) {
                    full.run(from, from + 1000, |_, _, _| {});
                }
                let prefix = native(
                    game.clone(),
                    sizing.clone(),
                    &Cards,
                    Store::new(slots),
                    deadline,
                );
                prefix.run(0, 1000, |_, _, _| {});
                let profile = Profile::training(&prefix, "resume1000-fixture", 1000, 1000).unwrap();
                FrozenPolicy::capture(&prefix, 1000, "resume1000-fixture", &profile).unwrap();
                let path = std::env::temp_dir().join(format!(
                    "zoom8-lazy-replay-resume-{}-{}.bin",
                    std::process::id(),
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_nanos()
                ));
                zoom8_mccfr::io::save(&prefix.store, &path).unwrap();
                drop(prefix);
                let store =
                    zoom8_mccfr::io::load_with_fixed_geometry(&path, slots, slots / 2).unwrap();
                let resumed = native(game, sizing, &Cards, store, deadline);
                for from in (1000..10000).step_by(1000) {
                    resumed.run(from, from + 1000, |t, b, _| {
                        FrozenPolicy::capture_resumed(t, b, "resume1000-fixture", &profile, 1000)
                            .unwrap();
                    });
                }
                assert_eq!(resumed.iterations.load(Relaxed), 9000);
                assert_eq!(raw(&full), raw(&resumed));
                let a =
                    FrozenPolicy::capture(&full, 10000, "resume1000-fixture", &profile).unwrap();
                let b = FrozenPolicy::capture_resumed(
                    &resumed,
                    10000,
                    "resume1000-fixture",
                    &profile,
                    1000,
                )
                .unwrap();
                assert_eq!(a.fingerprint(), b.fingerprint());
                std::fs::remove_file(path).unwrap();
            });
    }
}
