//! Read-only native counters for the isolated seed-11 storage experiment.
//! Packed files start with one little-endian 64-bit payload offset per page
//! plus a final sentinel. Pages of original length are verbatim.
use memmap2::Mmap;
use serde_json::{json, Value};
use std::{
    fs::File,
    io,
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering::Relaxed},
        Mutex,
    },
};

const PAGE_BYTES: usize = 65536;
const WAYS: usize = 4;
fn invalid(s: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}

struct Entry {
    page: usize,
    last_use: u64,
    bytes: Vec<u8>,
}
#[derive(Default)]
struct Set {
    entries: Vec<Entry>,
    clock: u64,
}

struct Packed {
    file: Mmap,
    offsets: Vec<usize>,
    sets: Vec<Mutex<Set>>,
    max_pages: usize,
    occupied: AtomicU64,
}

pub struct Values {
    data: Data,
    len: usize,
    requests: AtomicU64,
    misses: AtomicU64,
    inflated: AtomicU64,
    decoded: AtomicU64,
    verbatim: AtomicU64,
}
enum Data {
    Plain(Mmap),
    Compressed(Packed),
}

fn read_values(bytes: &[u8], target: &mut [i32]) {
    for (output, b) in target.iter_mut().zip(bytes.chunks_exact(4)) {
        *output = i32::from_le_bytes(b.try_into().unwrap());
    }
}

fn decode(encoded: &[u8], len: usize) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; len];
    let (decoded, status) =
        zlib_rs::decompress_slice(&mut bytes, encoded, zlib_rs::InflateConfig::default());
    if status != zlib_rs::ReturnCode::Ok || decoded.len() != len {
        return Err(invalid("invalid zlib stream or unexpected decoded length"));
    }
    Ok(bytes)
}

impl Values {
    pub fn open(
        raw_path: &Path,
        compressed_path: Option<&Path>,
        cache_bytes: usize,
    ) -> io::Result<Self> {
        let raw = File::open(raw_path)?;
        let len = usize::try_from(raw.metadata()?.len()).map_err(|_| invalid("arena too large"))?;
        if len == 0 || len % 4 != 0 {
            return Err(invalid("arena length is not a positive multiple of four"));
        }
        let data = if let Some(path) = compressed_path {
            // The immutable experiment files must never be truncated during a run.
            let file = unsafe { Mmap::map(&File::open(path)?)? };
            let pages = len.div_ceil(PAGE_BYTES);
            let header = (pages + 1)
                .checked_mul(8)
                .ok_or(invalid("invalid page count"))?;
            let offsets = file
                .get(..header)
                .ok_or(invalid("incomplete page offsets"))?
                .chunks_exact(8)
                .map(|v| {
                    usize::try_from(u64::from_le_bytes(v.try_into().unwrap()))
                        .ok()
                        .and_then(|x| header.checked_add(x))
                        .ok_or(invalid("invalid page offset"))
                })
                .collect::<io::Result<Vec<_>>>()?;
            if offsets[0] != header || offsets[pages] != file.len() {
                return Err(invalid("wrong payload boundaries"));
            }
            for (page, pair) in offsets.windows(2).enumerate() {
                let n = pair[1]
                    .checked_sub(pair[0])
                    .ok_or(invalid("decreasing page offset"))?;
                if n == 0 || n > (len - page * PAGE_BYTES).min(PAGE_BYTES) {
                    return Err(invalid("invalid page length"));
                }
            }
            let max_pages = (cache_bytes / PAGE_BYTES).min(pages);
            let sets = (0..max_pages.div_ceil(WAYS))
                .map(|_| Mutex::new(Set::default()))
                .collect();
            Data::Compressed(Packed {
                file,
                offsets,
                sets,
                max_pages,
                occupied: 0.into(),
            })
        } else {
            Data::Plain(unsafe { Mmap::map(&raw)? })
        };
        Ok(Self {
            data,
            len,
            requests: 0.into(),
            misses: 0.into(),
            inflated: 0.into(),
            decoded: 0.into(),
            verbatim: 0.into(),
        })
    }

    pub fn read(&self, slot_offset: u64, out: &mut [i32]) -> io::Result<()> {
        let start = usize::try_from(slot_offset)
            .ok()
            .and_then(|x| x.checked_mul(4))
            .ok_or(invalid("invalid counter offset"))?;
        let end = out
            .len()
            .checked_mul(4)
            .and_then(|n| start.checked_add(n))
            .filter(|&x| x <= self.len)
            .ok_or(invalid("read outside frozen arena"))?;
        if out.is_empty() {
            return Ok(());
        }
        self.requests.fetch_add(1, Relaxed);
        match &self.data {
            Data::Plain(file) => read_values(&file[start..end], out),
            Data::Compressed(p) => {
                let mut pos = start;
                let mut miss = false;
                while pos < end {
                    let page = pos / PAGE_BYTES;
                    let first = pos % PAGE_BYTES;
                    let take = (end - pos).min(PAGE_BYTES - first);
                    let dst = &mut out[(pos - start) / 4..(pos - start + take) / 4];
                    let encoded = &p.file[p.offsets[page]..p.offsets[page + 1]];
                    let original = (self.len - page * PAGE_BYTES).min(PAGE_BYTES);
                    if encoded.len() == original {
                        self.verbatim.fetch_add(1, Relaxed);
                        read_values(&encoded[first..first + take], dst);
                    } else if p.max_pages == 0 {
                        let bytes = decode(encoded, original)?;
                        self.inflated.fetch_add(1, Relaxed);
                        self.decoded.fetch_add(original as u64, Relaxed);
                        miss = true;
                        read_values(&bytes[first..first + take], dst);
                    } else {
                        let set_id = page % p.sets.len();
                        let ways = (p.max_pages - set_id * WAYS).min(WAYS);
                        let mut set = p.sets[set_id]
                            .lock()
                            .map_err(|_| invalid("poisoned page cache"))?;
                        set.clock += 1;
                        let now = set.clock;
                        let idx = if let Some(i) = set.entries.iter().position(|e| e.page == page) {
                            i
                        } else {
                            let bytes = decode(encoded, original)?;
                            self.inflated.fetch_add(1, Relaxed);
                            self.decoded.fetch_add(original as u64, Relaxed);
                            miss = true;
                            let entry = Entry {
                                page,
                                last_use: now,
                                bytes,
                            };
                            if set.entries.len() < ways {
                                set.entries.push(entry);
                                p.occupied.fetch_add(1, Relaxed);
                                set.entries.len() - 1
                            } else {
                                let i = set
                                    .entries
                                    .iter()
                                    .enumerate()
                                    .min_by_key(|(_, e)| e.last_use)
                                    .unwrap()
                                    .0;
                                set.entries[i] = entry;
                                i
                            }
                        };
                        set.entries[idx].last_use = now;
                        read_values(&set.entries[idx].bytes[first..first + take], dst);
                    }
                    pos += take;
                }
                if miss {
                    self.misses.fetch_add(1, Relaxed);
                }
            }
        }
        Ok(())
    }

    pub fn metrics(&self) -> Value {
        let (cached, max) = match &self.data {
            Data::Plain(_) => (0, 0),
            Data::Compressed(p) => (p.occupied.load(Relaxed), p.max_pages),
        };
        json!({"frozen_value_queries":self.requests.load(Relaxed),"queries_with_decompression":self.misses.load(Relaxed),
            "blocks_decompressed":self.inflated.load(Relaxed),"decoded_bytes":self.decoded.load(Relaxed),
            "raw_passthrough_blocks":self.verbatim.load(Relaxed),"cache_blocks":cached,"cache_capacity_pages":max})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    #[test]
    fn shared_compressed_pages_tail_raw_and_cross_page_counters() {
        let path = std::env::temp_dir().join(format!("v7-values-test-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        let raw = path.join("raw");
        let enc = path.join("comp");
        let mut bytes = vec![13u8; PAGE_BYTES];
        bytes.extend(vec![32u8; PAGE_BYTES]);
        bytes.extend([1, 2, 3, 4]);
        fs::write(&raw, &bytes).unwrap();
        let mut body = vec![];
        let mut index = vec![0u64];
        for part in bytes.chunks(PAGE_BYTES) {
            let mut tmp = vec![0; PAGE_BYTES + 1024];
            let (out, rc) =
                zlib_rs::compress_slice(&mut tmp, part, zlib_rs::DeflateConfig::default());
            assert_eq!(rc, zlib_rs::ReturnCode::Ok);
            if out.len() < part.len() {
                body.extend_from_slice(out)
            } else {
                body.extend_from_slice(part)
            }
            index.push(body.len() as u64);
        }
        let mut packed: Vec<u8> = index.iter().flat_map(|x| x.to_le_bytes()).collect();
        packed.extend_from_slice(&body);
        fs::write(&enc, &packed).unwrap();
        {
            let v = Values::open(&raw, Some(&enc), 4 * PAGE_BYTES).unwrap();
            std::thread::scope(|s| {
                for _ in 0..20 {
                    s.spawn(|| {
                        let mut a = [0; 2];
                        v.read((PAGE_BYTES / 4 - 1) as u64, &mut a).unwrap();
                        assert_eq!(
                            a,
                            [i32::from_le_bytes([13; 4]), i32::from_le_bytes([32; 4])]
                        );
                    });
                }
            });
            let mut a = [0];
            v.read(2 * (PAGE_BYTES / 4) as u64, &mut a).unwrap();
            assert_eq!(a, [i32::from_le_bytes([1, 2, 3, 4])]);
            assert_eq!(v.metrics()["blocks_decompressed"], 2);
            let q = v.metrics()["queries_with_decompression"].as_u64().unwrap();
            assert!((1..=2).contains(&q));
            assert_eq!(v.metrics()["frozen_value_queries"], 21);
            assert_eq!(v.metrics()["raw_passthrough_blocks"], 1);
            assert!(v.read((bytes.len() / 4) as u64, &mut a).is_err());
        }
        {
            let v = Values::open(&raw, None, PAGE_BYTES).unwrap();
            let mut a = [0; 2];
            v.read((PAGE_BYTES / 4 - 1) as u64, &mut a).unwrap();
            assert_eq!(
                a,
                [i32::from_le_bytes([13; 4]), i32::from_le_bytes([32; 4])]
            );
            assert_eq!(v.metrics()["queries_with_decompression"], 0);
        }
        packed[0] = 1;
        fs::write(&enc, &packed).unwrap();
        assert!(Values::open(&raw, Some(&enc), PAGE_BYTES).is_err());
        fs::remove_file(raw).unwrap();
        fs::remove_file(enc).unwrap();
        fs::remove_dir(path).unwrap();
    }
}
