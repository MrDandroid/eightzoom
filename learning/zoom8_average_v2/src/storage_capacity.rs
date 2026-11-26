//! Read-only geometry migration check; no Trainer and no traversals.
mod scale_memory;
use serde_json::json;
use std::{
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::Path,
    sync::atomic::Ordering::Relaxed,
    time::Instant,
};
use zoom8_mccfr::{io, store::Store};
fn hash(path: &Path) -> String {
    let mut f = File::open(path).unwrap();
    let mut h = ring::digest::Context::new(&ring::digest::SHA256);
    let mut b = [0; 65536];
    loop {
        let n = f.read(&mut b).unwrap();
        if n == 0 {
            break;
        }
        h.update(&b[..n]);
    }
    h.finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn projection(s: &Store) -> String {
    let mut entries: Vec<_> = (0..s.table_len()).filter_map(|i| s.entry_at(i)).collect();
    entries.sort_unstable_by_key(|e| e.0);
    let mut h = ring::digest::Context::new(&ring::digest::SHA256);
    h.update(&(entries.len() as u64).to_le_bytes());
    h.update(&s.used_slots().to_le_bytes());
    for (key, slot) in entries {
        h.update(&key.to_le_bytes());
        h.update(&slot.offset.to_le_bytes());
        h.update(&[slot.n_actions, u8::from(slot.with_avg)]);
    }
    for lo in (0..s.used_slots() as usize).step_by(65536) {
        let hi = (lo + 65536).min(s.used_slots() as usize);
        let mut bytes = Vec::with_capacity((hi - lo) * 4);
        for v in s.raw(lo as u64, hi - lo) {
            bytes.extend(v.load(Relaxed).to_le_bytes());
        }
        h.update(&bytes);
    }
    h.finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if !(a.len()==5||(a.len()==6&&a[5]=="--serial")) {
        return Err("storage_capacity RAW SLOTS SAVED_COPY REPORT".into());
    }
    let slots: usize = a[2].parse()?;
    if ![1 << 26, 1 << 27, 1 << 28].contains(&slots) {
        return Err("unadmitted geometry".into());
    }
    let raw = Path::new(&a[1]);
    let output = Path::new(&a[3]);
    let report = Path::new(&a[4]);
    if output.exists() || report.exists() {
        return Err("output exists".into());
    }
    scale_memory::check(slots, scale_memory::available_bytes()?)?;
    let started = Instant::now();
    let original = hash(raw);
    let threads=if a.len()==6{1}else{2};
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let row=pool.install(||->Result<_,Box<dyn std::error::Error+Send+Sync>>{
        let t=Instant::now();let store=io::load_with_fixed_geometry(raw,slots,slots/2)?;let load=t.elapsed().as_secs_f64();let before=projection(&store);
        let geometry=json!({"arena_capacity":store.capacity(),"arena_used":store.used_slots(),"infosets":store.infosets(),"index_capacity":store.index_capacity(),"arena_stop_80pct":store.capacity()*4/5,"index_stop_65pct":store.index_capacity()*65/100});
        let t=Instant::now();io::save(&store,output)?;let save=t.elapsed().as_secs_f64();drop(store);
        let copy=io::load_with_fixed_geometry(output,slots,slots/2)?;let after=projection(&copy);if before!=after{return Err("semantic projection changed after reload".into());}
        Ok(json!({"status":"passed","threads":threads,"slots":slots,"source_sha256":original,"saved_sha256":hash(output),"projection_sha256":before,"reloaded_projection_sha256":after,"geometry":geometry,"load_seconds":load,"save_seconds":save,"seconds":started.elapsed().as_secs_f64(),"traversals":0}))
    }).map_err(|e|e.to_string())?;
    if hash(raw) != original {
        return Err("source changed".into());
    }
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(report)?;
    serde_json::to_writer_pretty(&mut f, &row)?;
    f.write_all(b"\n")?;
    Ok(())
}
