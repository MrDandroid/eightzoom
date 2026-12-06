//! Bound the independent oracle to one replay window. Sealed shards arrive in hash order.
//! The store's stable arena offsets identify window boundaries independently of key generation.
use super::*;
use std::io::{BufReader, BufWriter};

struct Scratch {
    dir: PathBuf,
    bins: usize,
}
impl Scratch {
    fn new(run: &Path, bins: usize) -> io::Result<Self> {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = run.join(format!("verify-scratch-{}-{nonce}", std::process::id()));
        fs::create_dir(&dir)?;
        Ok(Self { dir, bins })
    }
    fn file(&self, bin: usize) -> PathBuf {
        self.dir.join(format!("window-{bin}.rows"))
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        for n in 0..self.bins {
            let _ = fs::remove_file(self.file(n));
        }
        let _ = fs::remove_dir(&self.dir);
    }
}

fn write_row(w: &mut impl Write, r: Row, counters: &[i32]) -> io::Result<()> {
    let mut buf = [0u8; 82];
    buf[..18].copy_from_slice(&r.plbp4());
    for (v, out) in counters.iter().zip(buf[18..].chunks_exact_mut(4)) {
        out.copy_from_slice(&v.to_le_bytes());
    }
    w.write_all(&buf[..18 + counters.len() * 4])
}
fn rows(path: &Path, mut visit: impl FnMut(Row, &[i32]) -> io::Result<()>) -> io::Result<()> {
    let file = File::open(path)?;
    let mut bytes = file.metadata()?.len();
    let mut r = BufReader::with_capacity(1 << 20, file);
    let mut row = [0; 18];
    let mut raw = [0u8; 64];
    while bytes > 0 {
        r.read_exact(&mut row)?;
        let item = Row {
            key: word(&row),
            offset: word(&row[8..]),
            actions: row[16],
            average: row[17] != 0,
        };
        check(
            item.key & 1 == 1 && (1..=8).contains(&item.actions) && row[17] <= 1,
            "bad scratch row",
        )?;
        let width = item.actions as usize * (1 + usize::from(item.average));
        bytes = bytes
            .checked_sub(18 + 4 * width as u64)
            .ok_or_else(|| error("partial verified row"))?;
        r.read_exact(&mut raw[..width * 4])?;
        let mut values = [0; 16];
        for (v, src) in values.iter_mut().zip(raw[..width * 4].chunks_exact(4)) {
            *v = i32::from_le_bytes(src.try_into().unwrap());
        }
        visit(item, &values[..width])?;
    }
    Ok(())
}
fn match_counter_row(
    expected: Expected,
    actual: Row,
    observed: &[i32],
    source: &mut File,
    n: u64,
) -> io::Result<()> {
    let width = expected.shape as usize * (1 + usize::from(expected.avg));
    check(
        expected.shape == actual.actions
            && expected.avg == actual.average
            && observed.len() == width,
        "incorrect saved row shape",
    )?;
    let mut raw = [0; 64];
    if let Some(original) = expected.original {
        check(original.offset == actual.offset, "changed old offset")?;
        source.seek(SeekFrom::Start(24 + n * 18 + original.offset * 4))?;
        source.read_exact(&mut raw[..width * 4])?;
    }
    for (i, &value) in observed.iter().enumerate() {
        let start = i32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap());
        let delta = expected.adds.get(i).copied().unwrap_or(0);
        check(
            value
                == start.saturating_add(
                    i32::try_from(delta).map_err(|_| error("expected delta overflow"))?,
                ),
            "incorrect saved counter",
        )?;
    }
    Ok(())
}
fn merge_base(total: &mut HashMap<u64, Expected>, key: u64, expected: Expected) -> io::Result<()> {
    use std::collections::hash_map::Entry;
    match total.entry(key) {
        Entry::Vacant(v) => {
            v.insert(expected);
        }
        Entry::Occupied(mut v) => {
            let x = v.get_mut();
            check(
                x.original == expected.original
                    && x.shape == expected.shape
                    && x.avg == expected.avg,
                "inconsistent base descriptor across windows",
            )?;
            for (old, more) in x.adds.iter_mut().zip(expected.adds) {
                *old = old
                    .checked_add(more)
                    .ok_or_else(|| error("oracle overflow"))?;
            }
        }
    }
    Ok(())
}
pub(super) fn full(
    m: &Mix,
    bank: &Samples,
    source: &Path,
    state: &Path,
    run: &Path,
    marker: &Value,
    step: u64,
    blocks: usize,
) -> io::Result<Value> {
    check(
        blocks <= 1024,
        "verify-stream supports up to 1024 windows per measurement",
    )?;
    let base_slots = num(&marker["slots"])?;
    let base_rows = num(&marker["infosets"])?;
    let ends: Vec<_> = (1..=blocks)
        .map(|k| base_slots + scaled(m.delta_slots, k as u64 * step, m.iterations))
        .collect();
    let tmp = Scratch::new(run, blocks + 1)?;
    let mut writers = Vec::new();
    for i in 0..=blocks {
        writers.push(BufWriter::with_capacity(
            64 << 10,
            File::create_new(tmp.file(i))?,
        ));
    }
    println!(
        "{}",
        json!({"phase":"validate_and_partition_every_sealed_row"})
    );
    let (actual_touched, actual_added, actual_slots) =
        Overlay::visit_saved(state, &run.join("delta"), |row, v| {
            let idx = if row.offset < base_slots {
                blocks
            } else {
                let idx = ends.partition_point(|&end| end <= row.offset);
                check(
                    idx < blocks && row.offset + v.len() as u64 <= ends[idx],
                    "row outside window or crosses a batch boundary",
                )?;
                idx
            };
            write_row(&mut writers[idx], row, v)
        })?;
    for mut w in writers {
        w.flush()?;
    }
    let scratch_bytes = (0..=blocks).try_fold(0u64, |s, i| -> io::Result<_> {
        Ok(s + fs::metadata(tmp.file(i))?.len())
    })?;
    let mut old_oracle = HashMap::new();
    let mut counter = 0u64;
    let mut added = 0u64;
    let mut native = File::open(source.join("blueprint.bin"))?;
    let mut cursor = base_slots;
    for k in 0..blocks {
        let mut oracle = Ref::default();
        let w = window(m, bank, k, step)?;
        for lane in 0..THREADS {
            play(&w, bank, lane, &mut oracle)?;
        }
        let mut offsets = Vec::with_capacity(w.shapes.iter().map(Vec::len).sum());
        let file = tmp.file(k);
        rows(&file, |row, values| {
            let expected = oracle
                .rows
                .remove(&row.key)
                .ok_or_else(|| error("unexpected, repeated or out-of-window new key"))?;
            check(
                expected.original.is_none(),
                "base key received a new offset",
            )?;
            match_counter_row(expected, row, values, &mut native, base_rows)?;
            offsets.push((row.offset, values.len() as u8));
            counter += values.len() as u64;
            added += 1;
            Ok(())
        })?;
        fs::remove_file(file)?;
        for (key, remain) in oracle.rows {
            check(
                remain.original.is_some(),
                "expected new key absent from saved window",
            )?;
            merge_base(&mut old_oracle, key, remain)?;
        }
        offsets.sort_unstable_by_key(|v| v.0);
        for (offset, width) in offsets {
            check(offset == cursor, "new key offsets overlap or leave a gap")?;
            cursor += u64::from(width);
        }
        check(cursor == ends[k], "wrong appended window length")?;
        if k % 10 == 0 || k + 1 == blocks {
            println!(
                "{}",
                json!({"phase":"compare_sealed_rows","windows_compared":k+1,"new_rows_verified":added})
            );
        }
    }
    let modified = old_oracle.len();
    rows(&tmp.file(blocks), |row, values| {
        let expected = old_oracle
            .remove(&row.key)
            .ok_or_else(|| error("unexpected or repeated modified base key"))?;
        check(
            expected.original.is_some(),
            "old offset belongs to synthetic key",
        )?;
        match_counter_row(expected, row, values, &mut native, base_rows)?;
        counter += values.len() as u64;
        Ok(())
    })?;
    check(
        old_oracle.is_empty()
            && added == actual_added
            && cursor - base_slots == actual_slots
            && actual_touched == added + modified as u64,
        "missing sealed row or incorrect generation dimensions",
    )?;
    Ok(
        json!({"passed":true,"verified_touched_rows":actual_touched,"new_rows":added,"modified_base_rows":modified,"verified_row_counters":counter,"mismatches":0,"contiguous_new_offsets":true,"training_iterations":0,"windowed_oracle":true,"scratch_bytes_released":scratch_bytes}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn streamed_and_resident_oracles_agree_then_reject_changed_source() {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp =
            std::env::temp_dir().join(format!("v7-stream-oracle-{}-{nonce}", std::process::id()));
        fs::create_dir(&tmp).unwrap();
        let state = tmp.join("state");
        fs::create_dir(&state).unwrap();
        let bp = tmp.join("blueprint.bin");
        let mut f = File::create(&bp).unwrap();
        f.write_all(b"PLBP4\0\0\0").unwrap();
        f.write_all(&4u64.to_le_bytes()).unwrap();
        f.write_all(&10u64.to_le_bytes()).unwrap();
        let base: [Vec<Row>; 4] = std::array::from_fn(|s| {
            vec![Row {
                key: 2 * s as u64 + 1,
                offset: [0, 4, 6, 8][s],
                actions: 2,
                average: s == 0,
            }]
        });
        for rows in &base {
            f.write_all(&rows[0].plbp4()).unwrap();
        }
        let bytes: Vec<_> = (0..10).flat_map(|i| (17i32 - i).to_le_bytes()).collect();
        f.write_all(&bytes).unwrap();
        drop(f);
        fs::write(state.join("arena.i32"), bytes).unwrap();
        fs::write(state.join("state.json"), b"oracle-test").unwrap();
        compact_disk_index::CompactIndex::build(&bp, &state.join("index")).unwrap();
        let m = Mix {
            ins: [1200; 4],
            repeats: [2400; 4],
            ops: [4500; 4],
            fresh_repeat: [1000; 4],
            fresh_changed: [1100; 4],
            iterations: 300,
            delta_slots: 12000,
        };
        let bank = Samples {
            base,
            added_shapes: [vec![2], vec![2]],
        };
        let marker = json!({"infosets":4,"slots":10});
        let delta = tmp.join("delta");
        let store = Overlay::create(&state, &delta, 5000).unwrap();
        let mut oracle = Ref::default();
        for k in 0..3 {
            let w = window(&m, &bank, k, 100).unwrap();
            for lane in 0..THREADS {
                play(&w, &bank, lane, &mut Real(&store)).unwrap();
                play(&w, &bank, lane, &mut oracle).unwrap();
            }
        }
        store.save().unwrap();
        drop(store);
        let reopened = Overlay::open(&state, &delta).unwrap();
        let small = verify(&reopened, &tmp, 4, &mut oracle).unwrap();
        drop(reopened);
        let streamed = full(&m, &bank, &tmp, &state, &tmp, &marker, 100, 3).unwrap();
        for field in [
            "verified_touched_rows",
            "new_rows",
            "modified_base_rows",
            "verified_row_counters",
        ] {
            assert_eq!(streamed[field], small[field]);
        }
        assert_eq!(streamed["modified_base_rows"], 4);
        let mut f = fs::OpenOptions::new().write(true).open(&bp).unwrap();
        f.seek(SeekFrom::Start(24 + 4 * 18)).unwrap();
        f.write_all(&(-93i32).to_le_bytes()).unwrap();
        drop(f);
        assert!(full(&m, &bank, &tmp, &state, &tmp, &marker, 100, 3).is_err());
        assert!(fs::read_dir(&tmp).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with("verify-scratch")));
        fs::remove_dir_all(tmp).unwrap();
    }
}
