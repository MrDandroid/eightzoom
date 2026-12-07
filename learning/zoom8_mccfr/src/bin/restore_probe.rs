//! Zero-iteration disk restore and byte-for-byte checkpoint round-trip proof.
use std::{fs::File, io::{self, Read}, path::Path, sync::atomic::Ordering::Relaxed, time::Instant};
use ring::digest::{Context, SHA256};
use serde_json::json;
use zoom8_mccfr::checkpoint_io;

fn sha(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut context = Context::new(&SHA256);
    let mut bytes = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut bytes)?;
        if n == 0 { break; }
        context.update(&bytes[..n]);
    }
    Ok(context.finish().as_ref().iter().map(|b| format!("{b:02x}")).collect())
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert_eq!(args.len(), 3, "restore_probe CHECKPOINT NEW_WORKDIR NEW_OUTPUT");
    let source = Path::new(&args[0]);
    let work = Path::new(&args[1]);
    let output = Path::new(&args[2]);
    assert!(!work.exists() && !output.exists(), "probe requires new paths");
    let started = Instant::now();
    let source_sha = sha(source)?;
    let store = checkpoint_io::load_v7_disk(source, work)?;
    let loaded = started.elapsed().as_secs_f64();
    let mut queries = 0_u64;
    for index in (0..store.table_len()).step_by((store.table_len()/1000).max(1)) {
        if let Some((_key, slot)) = store.entry_at(index) {
            for action in 0..slot.n_actions as usize {
                let _ = store.regrets(slot).at(action).load(Relaxed);
            }
            queries += 1;
        }
    }
    checkpoint_io::save_in_reference_order(&store, source, output)?;
    let output_sha = sha(output)?;
    assert_eq!(source_sha, output_sha, "restored index or counter differs");
    println!("{}",json!({"passed":true,"executed_iterations":0,"rows":store.infosets(),
        "slots":store.used_slots(),"sampled_counter_reads":queries,"source_sha256":source_sha,
        "roundtrip_sha256":output_sha,"hash_and_restore_seconds":loaded,
        "total_seconds":started.elapsed().as_secs_f64()}));
    Ok(())
}
