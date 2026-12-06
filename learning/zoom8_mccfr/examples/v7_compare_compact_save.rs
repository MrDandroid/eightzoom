//! Independent full comparison. This executable does not link the new index codec.
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

const ROW: usize = 18;
const PARTS: usize = 256;
const BLOCK: usize = 1 << 16;
const SIDES: [&str; 3] = ["v7-street-stats.bin", "preflop-fill.bin", "snapshots.sum"];

fn bad(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
fn key(row: &[u8]) -> u64 {
    u64::from_le_bytes(row[0..8].try_into().unwrap())
}
fn phase(name: &str) {
    println!("{}", json!({"phase":name}));
}

fn native(path: &Path) -> io::Result<(File, u64, u64)> {
    let mut f = File::open(path.join("blueprint.bin"))?;
    let mut hdr = [0; 24];
    f.read_exact(&mut hdr)?;
    let n = key(&hdr[8..16]);
    let slots = key(&hdr[16..24]);
    let len = n
        .checked_mul(18)
        .and_then(|v| v.checked_add(24))
        .and_then(|v| v.checked_add(slots.checked_mul(4)?));
    if &hdr[..8] != b"PLBP4\0\0\0" || Some(f.metadata()?.len()) != len {
        return Err(bad("invalid PLBP4 header/length"));
    }
    Ok((f, n, slots))
}

fn reference(original: &Path, dir: &Path) -> io::Result<()> {
    let (mut input, n, slots) = native(original)?;
    fs::create_dir(dir)?;
    phase("partition_original_rows");
    let mut groups = Vec::with_capacity(PARTS);
    for i in 0..PARTS {
        groups.push(BufWriter::with_capacity(
            256 << 10,
            File::create_new(dir.join(format!("part-{i}")))?,
        ));
    }
    let mut batch = vec![0; BLOCK * ROW];
    let mut left = n;
    while left > 0 {
        let count = left.min(BLOCK as u64) as usize;
        let bytes = &mut batch[..count * ROW];
        input.read_exact(bytes)?;
        for row in bytes.chunks_exact(ROW) {
            groups[row[7] as usize].write_all(row)?;
        }
        left -= count as u64;
    }
    for mut w in groups {
        w.flush()?;
    }
    phase("sort_original_rows");
    let mut sorted = BufWriter::with_capacity(2 << 20, File::create_new(dir.join("exact-rows"))?);
    let mut previous = None;
    for i in 0..PARTS {
        let path = dir.join(format!("part-{i}"));
        let bytes = fs::metadata(&path)?.len();
        if bytes > 128 << 20 || bytes % ROW as u64 != 0 {
            return Err(bad("reference bucket outside bounded sort size"));
        }
        let mut records: Vec<[u8; ROW]> = vec![[0; ROW]; bytes as usize / ROW];
        File::open(&path)?.read_exact(records.as_flattened_mut())?;
        records.sort_unstable_by_key(|r| key(r));
        for record in &records {
            let k = key(record);
            if previous.is_some_and(|p| p >= k) {
                return Err(bad("duplicate or out-of-order original key"));
            }
            previous = Some(k);
        }
        sorted.write_all(records.as_flattened())?;
        fs::remove_file(path)?;
    }
    sorted.flush()?;
    sorted.get_ref().sync_all()?;
    if sorted.get_ref().metadata()?.len() != n * ROW as u64 {
        return Err(bad("missing reference rows"));
    }
    let mut report = File::create_new(dir.join("ready.json"))?;
    serde_json::to_writer(&mut report, &json!({"rows":n,"slots":slots}))?;
    report.sync_all()?;
    Ok(())
}

fn same_bytes(a: &mut impl Read, b: &mut impl Read, len: u64, label: &str) -> io::Result<()> {
    let mut p = vec![0; 2 << 20];
    let mut q = vec![0; 2 << 20];
    let mut pos = 0;
    while pos < len {
        let size = (len - pos).min(p.len() as u64) as usize;
        a.read_exact(&mut p[..size])?;
        b.read_exact(&mut q[..size])?;
        if p[..size] != q[..size] {
            let at = p[..size]
                .iter()
                .zip(&q[..size])
                .position(|(a, b)| a != b)
                .unwrap();
            return Err(bad(&format!("{label} differs at byte {}", pos + at as u64)));
        }
        pos += size as u64;
    }
    Ok(())
}

fn compare(original: &Path, new: &Path, reference: &Path) -> io::Result<Value> {
    let ready: Value = serde_json::from_reader(File::open(reference.join("ready.json"))?)?;
    let (mut old, n, slots) = native(original)?;
    let (mut candidate, m, t) = native(new)?;
    if (n, slots) != (m, t) || ready["rows"] != n || ready["slots"] != slots {
        return Err(bad("counts differ"));
    }
    phase("compare_every_index_row");
    let mut rows = BufReader::with_capacity(2 << 20, File::open(reference.join("exact-rows"))?);
    if rows.get_ref().metadata()?.len() != n * ROW as u64 {
        return Err(bad("bad reference size"));
    }
    same_bytes(&mut rows, &mut candidate, n * ROW as u64, "index")?;
    phase("compare_every_counter");
    old.seek(SeekFrom::Start(24 + n * ROW as u64))?;
    same_bytes(&mut old, &mut candidate, slots * 4, "i32 arena")?;
    phase("compare_auxiliaries");
    let mut sides = serde_json::Map::new();
    for name in SIDES {
        let a = original.join(name);
        let b = new.join(name);
        if name == "snapshots.sum" && !a.try_exists()? && !b.try_exists()? {
            continue;
        }
        let mut x = File::open(a)?;
        let mut y = File::open(b)?;
        let len = x.metadata()?.len();
        if len != y.metadata()?.len() {
            return Err(bad("sidecar length differs"));
        }
        same_bytes(&mut x, &mut y, len, name)?;
        sides.insert(name.into(), json!(len));
    }
    Ok(
        json!({"verified_rows":n,"verified_counters":slots,"verified_sidecar_bytes":sides,"mismatches":0}),
    )
}

fn main() -> io::Result<()> {
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    match a.first().and_then(|v| v.to_str()) {
        Some("reference") if a.len() == 3 => reference(Path::new(&a[1]), Path::new(&a[2])),
        Some("compare") if a.len() == 4 => {
            println!(
                "{}",
                compare(Path::new(&a[1]), Path::new(&a[2]), Path::new(&a[3]))?
            );
            Ok(())
        }
        _ => Err(bad(
            "reference ORIGINAL NEW_REFERENCE | compare ORIGINAL REGENERATED REFERENCE",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn put_checkpoint(dir: &Path, rows: &[(u64, u64, u8, u8)], counters: &[i32]) {
        fs::create_dir(dir).unwrap();
        let mut f = File::create(dir.join("blueprint.bin")).unwrap();
        f.write_all(b"PLBP4\0\0\0").unwrap();
        f.write_all(&(rows.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&(counters.len() as u64).to_le_bytes()).unwrap();
        for &(k, o, n, a) in rows {
            f.write_all(&k.to_le_bytes()).unwrap();
            f.write_all(&o.to_le_bytes()).unwrap();
            f.write_all(&[n, a]).unwrap();
        }
        for v in counters {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        for n in ["preflop-fill.bin", "v7-street-stats.bin"] {
            fs::write(dir.join(n), [1, 0, 28]).unwrap();
        }
    }

    #[test]
    fn reordered_rows_match_and_any_changed_field_fails() {
        let root = std::env::temp_dir().join(format!(
            "v7-compare-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let old = root.join("old");
        let sorted = root.join("sorted");
        let work = root.join("ref");
        let a = (7, 2, 1, 0);
        let b = (3, 0, 2, 0);
        let counters = [-17, 0, 563];
        put_checkpoint(&old, &[a, b], &counters);
        put_checkpoint(&sorted, &[b, a], &counters);
        reference(&old, &work).unwrap();
        assert!(compare(&old, &sorted, &work).is_ok());
        for (name, rows, values) in [
            ("key", vec![b, (9, 2, 1, 0)], counters),
            ("offset", vec![b, (7, 1, 1, 0)], counters),
            ("shape", vec![(3, 0, 1, 1), a], counters),
            ("value", vec![b, a], [-17, 0, -3]),
        ] {
            let damaged = root.join(name);
            put_checkpoint(&damaged, &rows, &values);
            assert!(compare(&old, &damaged, &work).is_err());
        }
        fs::write(sorted.join("preflop-fill.bin"), [1, 2, 28]).unwrap();
        assert!(compare(&old, &sorted, &work).is_err());
        fs::remove_dir_all(&root).unwrap();
    }
}
