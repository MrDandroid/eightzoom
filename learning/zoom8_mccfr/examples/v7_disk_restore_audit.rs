//! Zero-training acceptance for the actual mutable V7 disk store.
//! PLBP4 offsets are immutable identities for average-strategy and street sidecars.
use rayon::prelude::*;
use ring::digest::{Context, SHA256};
use serde_json::{json, Value};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Write};
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;
use zoom8_mccfr::{checkpoint_io, snapshot, store::Store, street_stats, trainer::PlRecorder};

fn check(ok: bool, message: &str) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::new(io::ErrorKind::InvalidData, message))
    }
}

fn sha(path: &Path) -> io::Result<String> {
    let mut hash = Context::new(&SHA256);
    let mut file = File::open(path)?;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(hash
        .finish()
        .as_ref()
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect())
}

fn u64le(b: &[u8]) -> u64 {
    u64::from_le_bytes(b.try_into().unwrap())
}

/// Parse the source independently from the loader. For every source key, test the
/// actual training index lookup, including its original offset and legal action width.
/// Then compare all arena values at those same stable offsets, including zeros.
fn compare_all(path: &Path, store: &Store) -> io::Result<(u64, u64)> {
    let mut input = BufReader::with_capacity(1 << 20, File::open(path)?);
    let mut header = [0; 24];
    input.read_exact(&mut header)?;
    let rows = u64le(&header[8..16]);
    let slots = u64le(&header[16..]);
    check(
        &header[..8] == b"PLBP4\0\0\0"
            && rows == store.infosets() as u64
            && slots == store.used_slots(),
        "restored dimensions differ",
    )?;
    let mut buf = vec![0u8; 18 * (1 << 16)];
    let mut inspected = 0;
    while inspected < rows {
        let n = (rows - inspected).min((buf.len() / 18) as u64) as usize;
        let bytes = &mut buf[..n * 18];
        input.read_exact(bytes)?;
        bytes.par_chunks_exact(18).try_for_each(|r| {
            let key = u64le(&r[..8]);
            let slot = store.lookup_raw_key(key).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("missing key {key}"))
            })?;
            check(
                slot.offset == u64le(&r[8..16])
                    && slot.n_actions == r[16]
                    && u8::from(slot.with_avg) == r[17],
                "restored row metadata differs",
            )
        })?;
        inspected += n as u64;
    }
    let mut at = 0;
    while at < slots {
        let n = (slots - at).min((buf.len() / 4) as u64) as usize;
        let bytes = &mut buf[..n * 4];
        input.read_exact(bytes)?;
        let cells = store.raw(at, n);
        bytes
            .par_chunks_exact(4)
            .enumerate()
            .try_for_each(|(i, b)| {
                check(
                    cells.at(i).load(Relaxed) == i32::from_le_bytes(b.try_into().unwrap()),
                    "restored training counter differs",
                )
            })?;
        at += n as u64;
    }
    check(
        input.read(&mut buf[..1])? == 0,
        "unexpected trailing checkpoint data",
    )?;
    Ok((rows, slots))
}

fn audit(origin: &Path, scratch: &Path, report: &Path) -> io::Result<()> {
    let started = Instant::now();
    check(
        !scratch.exists() && !report.exists(),
        "a fresh work directory and result path are required",
    )?;
    fs::create_dir(scratch)?;
    let marker_file = origin.join("complete.json");
    let marker: Value = serde_json::from_reader(File::open(&marker_file)?)?;
    let iteration = marker["iteration"]
        .as_u64()
        .ok_or_else(|| io::Error::other("missing iteration"))?;
    let config_path = origin
        .parent()
        .ok_or_else(|| io::Error::other("missing run root"))?
        .join("config.json");
    let config: Value = serde_json::from_reader(File::open(&config_path)?)?;
    check(
        marker["rules"] == "zoom8-mixed-depth-v7"
            && config["format"] == marker["rules"]
            && config["seed"] == marker["seed"]
            && marker["config_sha256"] == sha(&config_path)?,
        "source config differs",
    )?;
    let mut digests = serde_json::Map::new();
    for (file, field) in [
        ("blueprint.bin", "checkpoint_sha256"),
        ("preflop-fill.bin", "preflop_fill_sha256"),
        (street_stats::FILE_NAME, "street_stats_sha256"),
    ] {
        let hash = sha(&origin.join(file))?;
        check(marker[field] == hash, "source checksum mismatch")?;
        digests.insert(file.into(), json!(hash));
    }
    let snapshot_path = origin.join("snapshots.sum");
    let snapshots = if marker["snapshot_sha256"].is_string() {
        let hash = sha(&snapshot_path)?;
        check(
            marker["snapshot_sha256"] == hash,
            "snapshot checksum mismatch",
        )?;
        digests.insert("snapshots.sum".into(), json!(hash));
        snapshot::snapshot_count(&snapshot_path)? as u64
    } else {
        check(!snapshot_path.try_exists()?, "unclaimed snapshot file")?;
        0
    };
    check(
        marker["snapshot_count"].as_u64() == Some(snapshots),
        "snapshot count differs",
    )?;
    let blueprint = origin.join("blueprint.bin");
    let store_path = scratch.join("store");
    eprintln!("Verified source hashes, restoring physical V7 index and counters");
    let load_start = Instant::now();
    let store = checkpoint_io::load_v7_disk(&blueprint, &store_path)?;
    let load_s = load_start.elapsed().as_secs_f64();
    check(store.is_disk(), "trainer did not instantiate disk storage")?;
    eprintln!(
        "Restored {} rows; starting full key/offset/value pass",
        store.infosets()
    );
    let (rows, slots) = compare_all(&blueprint, &store)?;
    check(
        marker["infosets"] == rows && marker["slots"] == slots,
        "manifest count mismatch",
    )?;
    let stats =
        street_stats::StreetStats::load(&origin.join(street_stats::FILE_NAME), &store, iteration)?;
    check(
        stats.report() == marker["street_stats"],
        "street totals differ",
    )?;
    let stats_copy = scratch.join(street_stats::FILE_NAME);
    stats.save(&stats_copy, &store, iteration)?;
    check(
        json!(sha(&stats_copy)?) == marker["street_stats_sha256"],
        "street flag roundtrip differs",
    )?;
    let ledger = PlRecorder::load_formal(&origin.join("preflop-fill.bin"), &store)?;
    let fill_hash = ledger.save_formal(&scratch.join("preflop-fill.bin"))?;
    check(
        json!(fill_hash) == marker["preflop_fill_sha256"],
        "preflop fill roundtrip differs",
    )?;
    let result = json!({"passed":true,"seed":marker["seed"],"iteration":iteration,"rows":rows,
        "slots":slots,"verified_keys":rows,"verified_shape_and_offset":rows,"verified_i32_counters":slots,
        "source":origin,"source_complete_sha256":sha(&marker_file)?,"config_sha256":marker["config_sha256"],
        "source_sha256":marker["checkpoint_sha256"],"source_file_sha256":digests,"snapshot_count":snapshots,
        "street_totals_match":true,"street_flags_reencoded_sha256":marker["street_stats_sha256"],
        "preflop_fill_reencoded_sha256":fill_hash,"threads":rayon::current_num_threads(),"training_iterations":0,
        "disk_import_seconds":load_s,"verify_and_import_seconds":started.elapsed().as_secs_f64()});
    let pending = report.with_extension("pending");
    let mut out = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&pending)?;
    serde_json::to_writer_pretty(&mut out, &result)?;
    out.write_all(b"\n")?;
    out.sync_all()?;
    drop(out);
    fs::rename(pending, report)?;
    println!("{result}");
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 3 {
        return Err(io::Error::other(
            "usage: v7_disk_restore_audit CHECKPOINT FRESH_SCRATCH FRESH_RESULT",
        ));
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(20)
        .build_global()
        .map_err(io::Error::other)?;
    audit(
        Path::new(&args[0]),
        Path::new(&args[1]),
        Path::new(&args[2]),
    )
}
