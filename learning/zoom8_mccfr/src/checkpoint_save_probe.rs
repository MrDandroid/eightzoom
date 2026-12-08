//! Offline, zero-iteration probe. Set ZOOM8_IO_INPUT to a real PLBP4 and
//! ZOOM8_IO_SCRATCH to an existing directory on the target volume.
use super::*;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn digest(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 { break; }
        hash.update(&buf[..n]);
    }
    Ok(hash.finish().as_ref().iter().map(|b|format!("{b:02x}")).collect())
}

#[test]
#[ignore = "requires a real checkpoint and scratch space for one complete copy"]
fn compare_checkpoint_writers() -> io::Result<()> {
    let input = std::env::var_os("ZOOM8_IO_INPUT").expect("set ZOOM8_IO_INPUT");
    let scratch = std::env::var_os("ZOOM8_IO_SCRATCH").expect("set ZOOM8_IO_SCRATCH");
    let root = Path::new(&scratch).join(format!("checkpoint-io-{}-{}", std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir(&root)?;
    let input = Path::new(&input);
    let output = root.join("checkpoint.bin");
    let tmp = output.with_extension("tmp");
    let input_hash = digest(input)?;
    let store = load_packed(input, 0, 0, false)?;
    let mut reference_digest = String::new();
    let mut timings = Vec::new();
    // Same restored table in memory, alternating first/last positions.
    for batch in [false, true, true, false] {
        let begin = Instant::now();
        let mut out = BufWriter::with_capacity(1 << 24, File::create_new(&tmp)?);
        write_index(&store, &mut out)?;
        let index_seconds = begin.elapsed().as_secs_f64();
        if batch { write_arena(&store, &mut out)?; } else { write_arena_scalar(&store, &mut out)?; }
        out.flush()?;
        drop(out);
        std::fs::rename(&tmp, &output)?;
        let encoded = begin.elapsed().as_secs_f64();
        File::options().read(true).write(true).open(&output)?.sync_all()?;
        let synced = begin.elapsed().as_secs_f64();
        let actual = digest(&output)?;
        let total = begin.elapsed().as_secs_f64();
        if reference_digest.is_empty() { reference_digest = actual.clone(); }
        assert_eq!(actual, reference_digest);
        let timing = serde_json::json!({"writer":if batch {"page"} else {"scalar"},
            "index_s":index_seconds, "arena_and_flush_s":encoded-index_seconds,
            "sync_s":synced-encoded,"readback_s":total-synced,"total_s":total});
        println!("{timing}");
        timings.push(timing);
        if timings.len() != 4 { std::fs::remove_file(&output)?; }
    }
    // Digests matched for all four outputs. Use the normal restore path, then
    // check every original key and action slot in the original file order.
    drop(store);
    let restored = load_packed(&output, 0, 0, false)?;
    std::fs::remove_file(&output)?;
    save_in_reference_order(&restored, input, &output)?;
    assert_eq!(digest(&output)?, input_hash);
    let result = serde_json::json!({"input": input,"bytes":input.metadata()?.len(),
        "input_sha256":input_hash,"saved_sha256":reference_digest,"rows":restored.infosets(),
        "slots":restored.used_slots(),"threads":rayon::current_num_threads(),
        "source_order_roundtrip_verified":true,"timings":timings});
    println!("RESULT {result}");
    std::fs::remove_file(output)?;
    std::fs::remove_dir(root)
}
