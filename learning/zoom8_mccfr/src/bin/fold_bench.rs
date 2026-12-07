//! Time one fold on a frozen boundary with the same absolute slot offsets as training.
//! The original-source build uses --features bench-original-fold and accepts only "legacy".
//! A successful output directory can be passed to the normal verify-average-export command.
use ring::digest::{Context, SHA256};
use serde_json::{json, Value};
use std::{
    env, fs,
    fs::File,
    io::{self, Read},
    path::Path,
    time::Instant,
};
use zoom8_mccfr::{checkpoint_io, wide_snapshot::DiskSnapshots};

fn require(ok: bool, message: &str) -> io::Result<()> {
    if ok { Ok(()) } else { Err(io::Error::new(io::ErrorKind::InvalidData, message)) }
}

fn sha(path: &Path) -> io::Result<String> {
    let mut input = File::open(path)?;
    let mut context = Context::new(&SHA256);
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = input.read(&mut buf)?;
        if n == 0 { break; }
        context.update(&buf[..n]);
    }
    Ok(context.finish().as_ref().iter().map(|b| format!("{b:02x}")).collect())
}

fn marker(dir: &Path) -> io::Result<Value> {
    Ok(serde_json::from_reader(File::open(dir.join("complete.json"))?)?)
}

fn field(marker: &Value, key: &str) -> io::Result<u64> {
    marker[key].as_u64().ok_or_else(|| io::Error::other(format!("missing unsigned field {key}")))
}

fn status_bytes(field: &str) -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let value = status.lines().find_map(|line| line.strip_prefix(field))?;
    value.split_whitespace().next()?.parse::<u64>().ok()?.checked_mul(1024)
}

fn geometry() -> io::Result<(usize, usize, bool)> {
    let index = env::var_os("ZOOM8_INDEX_GB");
    let arena = env::var_os("ZOOM8_ARENA_GB");
    match (index, arena) {
        (None, None) => Ok((0, 0, false)),
        (Some(index), Some(arena)) => {
            let parse = |x: std::ffi::OsString| -> io::Result<f64> {
                let v = x.to_str().and_then(|s| s.parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v > 0. && *v < isize::MAX as f64 / 1e9)
                    .ok_or_else(|| io::Error::other("invalid store geometry"))?;
                Ok(v * 1e9)
            };
            Ok(((parse(arena)? / 4.) as usize, (parse(index)? / 16. * 0.7) as usize, true))
        }
        _ => Err(io::Error::other("ZOOM8_INDEX_GB and ZOOM8_ARENA_GB must be set together")),
    }
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    require(args.len() == 4, "fold_bench legacy|adaptive PREVIOUS_CKPT BOUNDARY_CKPT NEW_RUN_DIR")?;
    let mode = args[0].to_str().unwrap_or_default();
    require(matches!(mode, "legacy" | "adaptive"), "unknown fold mode")?;
    require(!cfg!(feature = "bench-original-fold") || mode == "legacy", "original build supports only legacy mode")?;
    let before = Path::new(&args[1]);
    let boundary = Path::new(&args[2]);
    let work = Path::new(&args[3]);
    let a = marker(before)?;
    let b = marker(boundary)?;
    let iteration = field(&b, "iteration")?;
    let prior_count = field(&a, "snapshot_count")?;
    let expected_count = field(&b, "snapshot_count")?;
    require(field(&a, "seed")? == field(&b, "seed")? && a["config_sha256"].is_string()
        && a["config_sha256"] == b["config_sha256"], "checkpoints have different lineage")?;
    require(field(&a, "iteration")? < iteration && field(&b, "last_snapshot_iteration")? == iteration
        && prior_count.checked_add(1) == Some(expected_count), "expected one fold between checkpoints")?;
    let (arena_slots, max_infosets, fixed) = geometry()?;
    let prior_sums = before.join("snapshots.sum");
    require(a["snapshot_sha256"].as_str() == Some(&sha(&prior_sums)?), "prior snapshot hash mismatch")?;
    let blueprint = boundary.join("blueprint.bin");
    require(b["checkpoint_sha256"].as_str() == Some(&sha(&blueprint)?), "boundary blueprint hash mismatch")?;
    let config = boundary.parent().ok_or_else(|| io::Error::other("missing boundary parent"))?.join("config.json");
    require(b["config_sha256"].as_str() == Some(&sha(&config)?), "incorrect boundary config")?;
    fs::create_dir(work)?;
    let dest = work.join(format!("checkpoint-{iteration}"));
    fs::create_dir(&dest)?;
    let load_start = Instant::now();
    let store = checkpoint_io::load_packed(&blueprint, arena_slots, max_infosets, fixed)?;
    require(store.infosets() as u64 == field(&b, "infosets")? && store.used_slots() == field(&b, "slots")?,
        "restored boundary shape differs from manifest")?;
    let mut sums = DiskSnapshots::load(&store, Some(&prior_sums), work)?;
    require(sums.count() as u64 == prior_count, "loaded prior count mismatch")?;
    let load_seconds = load_start.elapsed().as_secs_f64();
    let restore_peak = status_bytes("VmHWM:");
    let baseline = status_bytes("VmRSS:");
    // Linux resets only this process's RSS high-water mark, giving a separate fold peak.
    let reset = cfg!(target_os = "linux") && fs::write("/proc/self/clear_refs", b"5\n").is_ok();
    println!("{}", json!({"phase":"fold_start","mode":mode,"iteration":iteration,
        "rows":store.infosets(),"slots":store.used_slots(),"index_capacity":store.table_len(),
        "threads":rayon::current_num_threads(),"load_seconds":load_seconds,
        "fold_begin_rss_bytes":baseline,"restore_peak_rss_bytes":restore_peak,"fold_hwm_reset":reset}));
    let start = Instant::now();
    #[cfg(feature = "bench-original-fold")]
    let stats = {
        sums.fold(&store)?;
        json!({"implementation":"original-source"})
    };
    #[cfg(not(feature = "bench-original-fold"))]
    let stats = serde_json::to_value(sums.fold_with_stats(&store, mode == "legacy")?)?;
    let fold_seconds = start.elapsed().as_secs_f64();
    let after_peak = status_bytes("VmHWM:");
    let fold_peak = if reset { after_peak } else { None };
    let process_peak = restore_peak.zip(after_peak).map(|(a,b)| a.max(b));
    println!("{}", json!({"phase":"fold_finished","mode":mode,"iteration":iteration,
        "fold_seconds":fold_seconds,"fold_begin_rss_bytes":baseline,"fold_peak_rss_bytes":fold_peak,
        "process_peak_rss_bytes":process_peak,"stats":stats}));
    require(sums.count() as u64 == expected_count, "replayed fold count mismatch")?;
    let output = dest.join("snapshots.sum");
    sums.publish_checkpoint(&output)?;
    let sync = Instant::now();
    File::options().read(true).write(true).open(&output)?.sync_all()?;
    let sync_seconds = sync.elapsed().as_secs_f64();
    drop(sums);
    drop(store);
    let digest = sha(&output)?;
    require(b["snapshot_sha256"].as_str() == Some(&digest), "replayed sums differ from boundary manifest")?;
    require(sha(&boundary.join("snapshots.sum"))? == digest, "frozen boundary sums differ from replay")?;
    fs::hard_link(config, work.join("config.json"))?;
    fs::hard_link(blueprint, dest.join("blueprint.bin"))?;
    for name in ["preflop-fill.bin", "v7-street-stats.bin"] {
        let src = boundary.join(name);
        if src.is_file() { fs::hard_link(src, dest.join(name))?; }
    }
    fs::hard_link(boundary.join("complete.json"), dest.join("complete.json"))?;
    println!("{}", json!({"phase":"verified","mode":mode,"iteration":iteration,"snapshot_count":expected_count,
        "snapshot_sha256":digest,"snapshot_bytes":fs::metadata(output)?.len(),"sync_seconds":sync_seconds,
        "fold_plus_sync_seconds":fold_seconds + sync_seconds,"output_checkpoint":dest}));
    Ok(())
}

