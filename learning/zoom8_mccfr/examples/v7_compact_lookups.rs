#[allow(dead_code)]
#[path = "../src/compact_disk_index.rs"]
mod compact_disk_index;

use compact_disk_index::CompactIndex;
use serde_json::json;
use std::{
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::Barrier,
    thread,
    time::Instant,
};

const THREADS: usize = 20;
const QUERIES: u64 = 8192;
const SEED: u64 = 0x73c991ff4611058b;

fn word(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().unwrap())
}

fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let z = (*state ^ (*state >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn source_sample(path: &Path, index: &CompactIndex) -> io::Result<Vec<(u64, [u8; 18])>> {
    let mut original = File::open(path)?;
    let mut header = [0; 24];
    original.read_exact(&mut header)?;
    let (rows, slots) = (word(&header[8..16]), word(&header[16..]));
    if &header[..8] != b"PLBP4\0\0\0"
        || rows != index.rows()
        || slots != index.slots()
        || rows == 0
        || 24 + 18 * u128::from(rows) + 4 * u128::from(slots)
            != u128::from(original.metadata()?.len())
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "native header, length or dimensions differ",
        ));
    }
    let count = QUERIES.min(rows);
    let mut state = SEED;
    let mut expected = Vec::with_capacity(count as usize);
    for i in 0..count {
        let boundary = |p: u64| (u128::from(p) * u128::from(rows) / u128::from(count)) as u64;
        let lo = boundary(i);
        let pos = lo + random(&mut state) % (boundary(i + 1) - lo);
        original.seek(SeekFrom::Start(24 + 18 * pos))?;
        let mut raw = [0; 18];
        original.read_exact(&mut raw)?;
        expected.push((pos, raw));
    }
    Ok(expected)
}

fn probe(checkpoint: &Path, dir: &Path) -> io::Result<serde_json::Value> {
    let index = CompactIndex::open(dir)?;
    let start = Instant::now();
    let expected = source_sample(&checkpoint.join("blueprint.bin"), &index)?;
    let sample_seconds = start.elapsed().as_secs_f64();
    let begin = Barrier::new(THREADS);
    let lookups = Instant::now();
    thread::scope(|scope| -> io::Result<()> {
        let mut workers = Vec::with_capacity(THREADS);
        for lane in 0..THREADS {
            let (dataset, index, begin) = (&expected, &index, &begin);
            workers.push(scope.spawn(move || -> io::Result<()> {
                begin.wait();
                for &(position, raw) in dataset.iter().skip(lane).step_by(THREADS) {
                    let key = word(&raw[0..8]);
                    let row = index.lookup(key)?;
                    if row.map(|r| (r.key, r.offset, r.actions, u8::from(r.average)))
                        != Some((key, word(&raw[8..16]), raw[16], raw[17]))
                    {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "compact query differs at native row {position}, key {key:#018x}"
                            ),
                        ));
                    }
                    if index.lookup(key & !1)?.is_some() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "unexpected even key",
                        ));
                    }
                }
                Ok(())
            }));
        }
        for worker in workers {
            worker
                .join()
                .map_err(|_| io::Error::other("query worker panicked"))??;
        }
        Ok(())
    })?;
    Ok(
        json!({"passed":true, "threads":THREADS, "source_rows":index.rows(),
              "source_slots":index.slots(), "sample_seed":SEED, "sample_seconds":sample_seconds,
              "matched_native_queries":expected.len(), "absent_even_queries":expected.len(),
              "lookup_seconds_including_even_tests":lookups.elapsed().as_secs_f64(),
              "cache_state":"default Windows file cache, uncontrolled",
              "training_iterations":0}),
    )
}

fn main() -> io::Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [source, index] = args.as_slice() else {
        return Err(io::Error::other(
            "usage: v7_compact_lookups ORIGINAL_CHECKPOINT COMPACT_INDEX_DIR",
        ));
    };
    println!("{}", probe(source, index)?);
    Ok(())
}

#[cfg(test)]
mod probe_tests {
    use super::*;
    use std::{
        fs,
        time::{SystemTime, UNIX_EPOCH},
    };

    #[test]
    fn matches_native_rows_and_detects_wrong_native_descriptor() {
        let tag = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("v7-lookups-{}-{tag}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let native = root.join("blueprint.bin");
        let mut bytes = b"PLBP4\0\0\0".to_vec();
        bytes.extend(20u64.to_le_bytes());
        bytes.extend(80u64.to_le_bytes());
        for i in (0..20u64).rev() {
            bytes.extend((i * 2 + 1).to_le_bytes());
            bytes.extend((i * 4).to_le_bytes());
            bytes.extend([2, 1]);
        }
        bytes.extend([0; 320]);
        fs::write(&native, &bytes).unwrap();
        let compact = root.join("compact");
        compact_disk_index::CompactIndex::build(&native, &compact).unwrap();
        let result = probe(&root, &compact).unwrap();
        assert_eq!(result["matched_native_queries"], 20);
        assert_eq!(result["absent_even_queries"], 20);
        assert_eq!(result["threads"], 20);
        bytes[24 + 16] = 1;
        fs::write(&native, &bytes).unwrap();
        assert!(probe(&root, &compact).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
