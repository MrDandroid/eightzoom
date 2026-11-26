//! Conversion and independent byte/query checks only. Never invokes training.
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use zoom8_average_v2::{
    lazy_average::{
        temporal::{Archive, Builder},
        LazyAverage,
    },
    Profile,
};
use zoom8_mccfr::{
    game::{HistKey, State},
    sha_cards::preflop_class,
};
fn read(p: &Path) -> Result<Value, Box<dyn std::error::Error>> {
    Ok(serde_json::from_reader(File::open(p)?)?)
}
fn write(p: &Path, v: &Value) -> Result<(), Box<dyn std::error::Error>> {
    let mut f = OpenOptions::new().write(true).create_new(true).open(p)?;
    serde_json::to_writer_pretty(&mut f, v)?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    Ok(())
}
fn sha(p: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let mut f = File::open(p)?;
    let mut h = ring::digest::Context::new(&ring::digest::SHA256);
    let mut b = [0; 65536];
    loop {
        let n = f.read(&mut b)?;
        if n == 0 {
            break;
        }
        h.update(&b[..n]);
    }
    Ok(h.finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}
fn paths(m: &Value) -> Result<Vec<PathBuf>, Box<dyn std::error::Error>> {
    Ok(m["snapshots"]
        .as_array()
        .ok_or("snapshots")?
        .iter()
        .map(|r| r["path"].as_str().map(PathBuf::from).ok_or("snapshot path"))
        .collect::<Result<_, _>>()?)
}
fn pack(manifest: &Path, dst: &Path, report: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let m = read(manifest)?;
    if m["information_mode"] != "legacy" {
        return Err("only unchanged legacy policies admitted".into());
    }
    let profile: Profile = serde_json::from_value(m["profile"].clone())?;
    let paths = paths(&m)?;
    let half = paths.len() / 2;
    if half == 0 {
        return Err("need at least2snapshots for resume validation".into());
    }
    let prefix = dst.with_extension("prefix.pack");
    let resumed_path = dst.with_extension("resumed.pack");
    let mut b = Builder::new(profile.clone())?;
    for (i, p) in paths.iter().enumerate() {
        b.push_file(p, 512 * 1024 * 1024)?;
        if i + 1 == half {
            b.save_new(&prefix)?;
        }
        if (i + 1) % 10 == 0 {
            eprintln!(
                "{}",
                json!({"event":"packed-source","frames":i+1,"seconds":start.elapsed().as_secs_f64()})
            );
        }
    }
    let stats = b.save_new(dst)?;
    drop(b);
    let full = Archive::load(dst, &profile, 4 * 1024 * 1024 * 1024)?;
    if full.frame_count() != paths.len() {
        return Err("archive count".into());
    }
    for (i, s) in m["snapshots"].as_array().unwrap().iter().enumerate() {
        if full.frame_sha(i) != s["sha256"].as_str() {
            return Err("archive source file differs from manifest".into());
        }
    }
    let prefix_a = Archive::load(&prefix, &profile, 4 * 1024 * 1024 * 1024)?;
    let mut resumed = Builder::resume(&prefix_a)?;
    drop(prefix_a);
    for p in &paths[half..] {
        resumed.push_file(p, 512 * 1024 * 1024)?;
    }
    resumed.save_new(&resumed_path)?;
    drop(resumed);
    let full_sha = sha(dst)?;
    let resumed_sha = sha(&resumed_path)?;
    if full_sha != resumed_sha {
        return Err("resumed archive not byte-identical".into());
    }
    write(
        report,
        &json!({"status":"passed","report":stats,"original_snapshot_bytes":m["snapshot_bytes"],"sha256":full_sha,"resume_sha256":resumed_sha,"seconds":start.elapsed().as_secs_f64(),"scope":"lossless conversion and durable builder resume; no training"}),
    )?;
    Ok(())
}
fn verify(
    manifest: &Path,
    archive: &Path,
    trace: &Path,
    report: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let m = read(manifest)?;
    let profile: Profile = serde_json::from_value(m["profile"].clone())?;
    let files = paths(&m)?;
    let a = Archive::load(archive, &profile, 4 * 1024 * 1024 * 1024)?;
    let mut restored = 0;
    for i in 0..a.frame_count() {
        let hash = a.restore_into(i, std::io::sink())?;
        if Some(hash.as_str()) != m["snapshots"][i]["sha256"].as_str() {
            return Err("restored source SHA differs".into());
        }
        restored += 1;
        if (i + 1) % 10 == 0 {
            eprintln!(
                "{}",
                json!({"event":"restored-exact","frames":i+1,"seconds":start.elapsed().as_secs_f64()})
            );
        }
    }
    for i in [0, a.frame_count() / 2, a.frame_count() - 1] {
        let p = report.with_extension(format!("restored-{i}.bin"));
        a.restore_new(i, &p)?;
        if sha(&p)? != a.frame_sha(i).unwrap() {
            return Err("actual restored file SHA".into());
        }
    }
    let mut checks = vec![];
    for frames in [10, 50, 100] {
        if frames > files.len() {
            continue;
        }
        let loaded = Instant::now();
        let old = LazyAverage::load(&files[..frames], &profile, 4 * 1024 * 1024 * 1024)?;
        let old_load = loaded.elapsed().as_secs_f64();
        let loaded = Instant::now();
        let new = LazyAverage::load_archive(archive, &profile, 4 * 1024 * 1024 * 1024, frames)?;
        let packed_load = loaded.elapsed().as_secs_f64();
        let mut count = 0u64;
        let mut lat_old = vec![];
        let mut lat_new = vec![];
        let mut compare = |path: &[usize], hero: usize, bucket: u8| -> Result<(), String> {
            let t = Instant::now();
            let q = old.query(path, hero, bucket)?;
            lat_old.push(t.elapsed().as_nanos() as u64);
            let t = Instant::now();
            let p = new.query(path, hero, bucket)?;
            lat_new.push(t.elapsed().as_nanos() as u64);
            if q != p {
                return Err("query fields/probability bits differ".into());
            }
            count += 1;
            Ok(())
        };
        let hero = State::new(&profile.game).to_act().unwrap();
        for bucket in 0..169 {
            compare(&[], hero, bucket)?;
        }
        let mut histories: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for line in BufReader::new(File::open(trace)?).lines() {
            let r: Value = serde_json::from_str(&line?)?;
            if r["type"] != "decision" {
                continue;
            }
            let id = format!("{}:{}:{}:{}", r["arm"], r["field"], r["cluster"], r["hero"]);
            let path = histories.entry(id).or_default();
            if r["step"].as_u64() != Some(path.len() as u64 + 1) {
                return Err("trace discontinuity".into());
            }
            let hero = r["hero"].as_u64().ok_or("hero")? as usize;
            if r["actor"].as_u64() == Some(hero as u64)
                && r["board"].as_array().ok_or("board")?.is_empty()
            {
                let h: [u8; 2] = serde_json::from_value(r["hero_hole"].clone())?;
                let hist = path.iter().fold(HistKey::new(), |h, &i| h.pushed(i));
                if Some(hist.key()) != r["history"].as_u64() {
                    return Err("trace history mismatch".into());
                }
                compare(path, hero, u8::try_from(preflop_class(h[0], h[1]))?)?;
            }
            path.push(r["action_index"].as_u64().ok_or("action index")? as usize);
        }
        drop(compare);
        lat_old.sort_unstable();
        lat_new.sort_unstable();
        let quantiles = |a: &Vec<u64>| json!({"p50":a[(a.len()-1)/2],"p95":a[(a.len()-1)*95/100],"p99":a[(a.len()-1)*99/100],"max":a.last()});
        checks.push(json!({"frames":frames,"queries":count,"all_query_fields_exact":true,"old_load_seconds":old_load,"archive_load_seconds":packed_load,"old_latency_ns":quantiles(&lat_old),"archive_latency_ns":quantiles(&lat_new)}));
    }
    write(
        report,
        &json!({"status":"passed","original_snapshot_sha_verified":restored,"actual_files_restored":3,"checks":checks,"seconds":start.elapsed().as_secs_f64(),"archive_sha256":sha(archive)?}),
    )?;
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    match a.get(1).map(String::as_str) {
        Some("pack") if a.len() == 5 => pack(Path::new(&a[2]), Path::new(&a[3]), Path::new(&a[4])),
        Some("verify") if a.len() == 6 => verify(
            Path::new(&a[2]),
            Path::new(&a[3]),
            Path::new(&a[4]),
            Path::new(&a[5]),
        ),
        _ => Err(
            "snapshot_storage pack MANIFEST ARCHIVE REPORT | verify MANIFEST ARCHIVE TRACE REPORT"
                .into(),
        ),
    }
}
