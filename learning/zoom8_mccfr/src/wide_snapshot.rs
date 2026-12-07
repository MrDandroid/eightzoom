//! Wide postflop snapshots and the lossless disk-backed PLSA1/PLSA2 accumulator.
//! PLSA2 layout: 8-byte magic, little-endian u64 count, count x u64 arena
//! coverages, u64 payload length, then length x u64 quantized strategy sums.
//! Preserves round(255*p) and legacy export semantics. Use between quiescent
//! training batches; storage grows with actual coverage, not arena capacity.
pub use crate::snapshot::{AverageCounts, ExportMode, ExportReport, EXPORT_SCALE};
use crate::store::{Slot, Store};
#[cfg(windows)]
use crate::windows_compat::FileExt;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const MAGIC: &[u8; 8] = b"PLSA2\0\0\0";
const COMPACT_MAGIC: &[u8; 8] = b"PLSA1\0\0\0";
#[path = "disk_snapshot.rs"]
mod disk;
pub use disk::DiskSnapshots;
/// Slots per pass; each pass is one parallel scan of the whole index.
const CHUNK: u64 = 1 << 26;
const SLACK: u64 = 64;
const IO_SLOTS: usize = 1 << 19;

pub(crate) struct Header {
    pub(crate) used: Vec<u64>,
    pub(crate) n: u64,
    data_start: u64,
    width: usize,
}

fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub(crate) fn read_header(f: &File) -> io::Result<Header> {
    let bytes = f.metadata()?.len();
    let mut r = BufReader::new(f);
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    let width = match &b {
        m if m == MAGIC => 8,
        m if m == COMPACT_MAGIC => 2,
        _ => return Err(invalid_data("not a snapshot-sum file")),
    };
    let mut u = || -> io::Result<u64> {
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    };
    let k = u()?;
    if k > bytes
        .checked_sub(24)
        .ok_or_else(|| invalid_data("truncated snapshot header"))?
        / 8
    {
        return Err(invalid_data("invalid snapshot count"));
    }
    let data_start = k
        .checked_mul(8)
        .and_then(|n| n.checked_add(24))
        .ok_or_else(|| invalid_data("snapshot header overflow"))?;
    let data_bytes = bytes - data_start;
    let mut used = Vec::new();
    for _ in 0..k {
        let next = u()?;
        if next > data_bytes / width || used.last().is_some_and(|&prior| next < prior) {
            return Err(invalid_data("invalid snapshot coverage"));
        }
        used.try_reserve(1).map_err(io::Error::other)?;
        used.push(next);
    }
    let n = u()?;
    if n != used.last().copied().unwrap_or(0) || n != data_bytes / width || data_bytes % width != 0 {
        return Err(invalid_data(
            "snapshot payload does not match coverage or file size",
        ));
    }
    Ok(Header {
        data_start,
        used,
        n,
        width: width as usize,
    })
}

pub fn snapshot_count(path: &Path) -> io::Result<usize> {
    Ok(read_header(&File::open(path)?)?.used.len())
}

/// Sums for slots `[lo, hi)` (zeros past the end of the file's coverage).
pub(crate) fn read_sums(f: &File, h: &Header, lo: u64, hi: u64) -> io::Result<Vec<u64>> {
    let mut out = zeros(
        hi.checked_sub(lo)
            .ok_or_else(|| invalid_data("invalid range"))?,
    )?;
    let have = h.n.saturating_sub(lo).min(hi - lo) as usize;
    read_payload(f, h.data_start + lo.min(h.n) * h.width as u64, &mut out[..have], h.width)?;
    Ok(out)
}

fn read_payload(f: &File, mut offset: u64, sums: &mut [u64], width: usize) -> io::Result<()> {
    let mut bytes = vec![0u8; sums.len().min(IO_SLOTS) * width];
    for chunk in sums.chunks_mut(IO_SLOTS) {
        let buffer = &mut bytes[..chunk.len() * width];
        f.read_exact_at(buffer, offset)?;
        for (o, c) in chunk.iter_mut().zip(buffer.chunks_exact(width)) {
            *o = if width == 2 { u16::from_le_bytes(c.try_into().unwrap()) as u64 }
                else { u64::from_le_bytes(c.try_into().unwrap()) };
        }
        offset += buffer.len() as u64;
    }
    Ok(())
}

fn write_header(w: &mut (impl Write + ?Sized), used: &[u64], next: Option<u64>) -> io::Result<()> {
    write_header_format(w, used, next, MAGIC)
}
fn write_header_format(w: &mut (impl Write + ?Sized), used: &[u64], next: Option<u64>, magic: &[u8; 8]) -> io::Result<()> {
    w.write_all(magic)?;
    let count = (used.len() as u64)
        .checked_add(u64::from(next.is_some()))
        .ok_or_else(|| invalid_data("snapshot count overflow"))?;
    w.write_all(&count.to_le_bytes())?;
    for u in used.iter().copied().chain(next) {
        w.write_all(&u.to_le_bytes())?;
    }
    w.write_all(
        &next
            .or_else(|| used.last().copied())
            .unwrap_or(0)
            .to_le_bytes(),
    )
}

fn write_payload(w: &mut (impl Write + ?Sized), sums: &[u64]) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(sums.len().min(IO_SLOTS) * 8);
    for chunk in sums.chunks(IO_SLOTS) {
        bytes.clear();
        bytes.extend(chunk.iter().flat_map(|sum| sum.to_le_bytes()));
        w.write_all(&bytes)?;
    }
    Ok(())
}

fn zeros(n: u64) -> io::Result<Vec<u64>> {
    let n = usize::try_from(n)
        .map_err(|_| invalid_data("snapshot allocation exceeds address space"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(io::Error::other)?;
    out.resize(n, 0);
    Ok(out)
}
#[derive(Clone, Copy)]
struct Out(*mut u64);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

// Preflight potentially overflowing sums before writes, avoiding a second arena copy.
fn fold_sums(store: &Store, lo: u64, sums: &mut [u64]) -> io::Result<()> {
    let hi = lo + sums.len() as u64;
    let needs_check = sums.iter().any(|&sum| sum > u64::MAX - 255);
    let overflow = std::sync::atomic::AtomicBool::new(false);
    let out = Out(sums.as_mut_ptr());
    for apply in if needs_check {
        &[false, true][..]
    } else {
        &[true][..]
    } {
        store.par_scan(0, store.table_len(), |_, s: Slot| {
            if s.with_avg || s.offset >= hi || s.offset + u64::from(s.n_actions) <= lo {
                return;
            }
            let out = out;
            let n = s.n_actions as usize;
            let mut p = [0f32; 32];
            store.strategy(s, &mut p[..n]);
            for (a, &pa) in p.iter().enumerate().take(n) {
                let slot = s.offset + a as u64;
                if slot < lo || slot >= hi { continue; }
                // SAFETY: quiescent Store assigns disjoint offsets to infosets;
                // the bounds above restrict each write to this chunk. Parallel passes join.
                unsafe {
                    let cell = out.0.add((slot - lo) as usize);
                    match cell.read().checked_add((pa * 255.0).round() as u64) {
                        Some(sum) if *apply => cell.write(sum),
                        Some(_) => {}
                        None => {
                            overflow.store(true, Relaxed);
                        }
                    }
                }
            }
        });
        if overflow.load(Relaxed) {
            return Err(invalid_data("snapshot sum overflow"));
        }
    }
    Ok(())
}

pub struct ResidentSnapshots {
    sums: Vec<u64>,
    used: Vec<u64>,
}
impl ResidentSnapshots {
    pub fn load(store: &Store, path: Option<&Path>) -> io::Result<Self> {
        match path {
            Some(path) => {
                let file = File::open(path)?;
                let h = read_header(&file)?;
                if h.n > store.used_slots() || h.n > store.capacity() as u64 {
                    return Err(invalid_data(
                        "snapshot covers slots outside the checkpoint arena",
                    ));
                }
                let mut sums = zeros(h.n)?;
                read_payload(&file, h.data_start, &mut sums, h.width)?;
                Ok(Self { sums, used: h.used })
            }
            None => Ok(Self {
                sums: Vec::new(),
                used: Vec::new(),
            }),
        }
    }
    pub fn count(&self) -> usize {
        self.used.len()
    }
    /// Reserve virtual capacity once while the restored state is still small.
    /// Length, values, coverage, quantization and serialization are unchanged.
    /// Subsequent folds up to the admitted Store arena cannot reallocate sums.
    pub fn reserve_arena(&mut self, capacity: usize) -> io::Result<()> {
        if capacity < self.sums.len() {
            return Err(invalid_data("snapshot reservation smaller than coverage"));
        }
        self.sums.try_reserve_exact(capacity-self.sums.len()).map_err(io::Error::other)
    }
    pub fn reserved_slots(&self) -> usize { self.sums.capacity() }
    pub fn fold(&mut self, store: &Store) -> io::Result<()> {
        let used = store.used_slots();
        if used < self.sums.len() as u64 || used > store.capacity() as u64 {
            return Err(invalid_data(
                "snapshot fold is outside the checkpoint arena",
            ));
        }
        let n = usize::try_from(used)
            .map_err(|_| invalid_data("snapshot arena exceeds address space"))?;
        let old_len = self.sums.len();
        self.sums
            .try_reserve_exact(n - old_len)
            .map_err(io::Error::other)?;
        self.used.try_reserve(1).map_err(io::Error::other)?;
        self.sums.resize(n, 0);
        if let Err(error) = fold_sums(store, 0, &mut self.sums) {
            self.sums.truncate(old_len);
            return Err(error);
        }
        self.used.push(used);
        Ok(())
    }
    pub fn save(&self, path: &Path) -> io::Result<()> {
        write_snapshot(path, |w| {
            write_header(w, &self.used, None)?;
            write_payload(w, &self.sums)
        })
    }
    pub fn save_verified(&self, path: &Path) -> io::Result<String> {
        crate::io::verified_file(path, |w| {
            write_header(w, &self.used, None)?;
            write_payload(w, &self.sums)
        })
    }
}
fn write_snapshot(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    let mut w = BufWriter::with_capacity(1 << 20, File::create(&tmp)?);
    write(&mut w)?;
    w.flush()?;
    drop(w);
    std::fs::rename(tmp, path)
}
pub fn export_in_place(store: &Store, sums_path: Option<&Path>) -> io::Result<()> {
    export_with_mode(store, sums_path, ExportMode::UpstreamAverageOrCurrent).map(|_| ())
}
// Each worker updates a separate cache-line-aligned shard. Keep atomics even though the
// normal par_scan path owns a worker index: unexpected pool/index reuse remains race-free.
#[repr(align(128))]
struct ReportShard([[AtomicU64; 7]; 2]);

impl ReportShard {
    fn new() -> Self {
        Self(std::array::from_fn(|_| {
            std::array::from_fn(|_| AtomicU64::new(0))
        }))
    }
}

/// Modify only a loaded export copy. Empty averages remain zero in the pure mode.
pub fn export_with_mode(
    store: &Store,
    sums_path: Option<&Path>,
    mode: ExportMode,
) -> io::Result<ExportReport> {
    // Rayon uses the caller's active pool, or the global pool outside a worker. Each
    // export invocation owns its shards; separate pools/invocations never share them.
    let counters: Vec<ReportShard> = (0..rayon::current_num_threads())
        .map(|_| ReportShard::new())
        .collect();
    let fallback = ReportShard::new();
    let used = store.used_slots();
    let f = match sums_path {
        Some(p) => Some(File::open(p)?),
        _ => None,
    };
    let hdr = match &f {
        Some(f) => read_header(f)?,
        None => Header {
            used: vec![],
            n: 0,
            data_start: 0,
            width: 8,
        },
    };
    if hdr.n > used {
        return Err(invalid_data(
            "snapshot covers slots outside the export arena",
        ));
    }
    if hdr.width == 2 {
        // Both versions use sequential reads for header parsing. Rewind the
        // validated file handle to avoid racing a path replacement on reopen.
        use std::io::Seek;
        let mut file = f.expect("a compact header is always read from a file");
        file.rewind()?;
        return crate::snapshot::export_with_mode_file(store, Some(file), mode);
    }
    let mut lo = 0u64;
    while lo < used {
        let hi = (lo + CHUNK).min(used);
        // Infosets are owned by the chunk holding their first slot; SLACK covers their tails.
        let sums = match &f {
            Some(f) => read_sums(f, &hdr, lo, hi + SLACK)?,
            None => zeros(hi + SLACK - lo)?,
        };
        store.par_scan(0, store.table_len(), |_, s: Slot| {
            if s.offset < lo || s.offset >= hi {
                return;
            }
            let n = s.n_actions as usize;
            let base = (s.offset - lo) as usize;
            let mut p = [0f32; 32];
            let covered = !s.with_avg
                && hdr.used.iter().any(|&u| u > s.offset)
                && (0..n).any(|a| sums[base + a] > 0);
            let phi_nonempty = s.with_avg
                && store
                    .avg(s)
                    .iter()
                    .map(|v| i64::from(v.load(Relaxed)))
                    .sum::<i64>()
                    > 0;
            // Checked lookup also supports a non-worker callback or a foreign pool with
            // a larger index. Such callbacks share the safe atomic fallback shard.
            let shard = rayon::current_thread_index()
                .and_then(|i| counters.get(i))
                .unwrap_or(&fallback);
            let group = &shard.0[usize::from(!s.with_avg)];
            group[0].fetch_add(1, Relaxed);
            group[if covered || phi_nonempty { 1 } else { 2 }].fetch_add(1, Relaxed);
            if phi_nonempty {
                group[3].fetch_add(1, Relaxed);
            }
            if covered {
                group[4].fetch_add(1, Relaxed);
            }
            if !covered && !phi_nonempty {
                let current_positive = store.regrets(s).iter().any(|v| v.load(Relaxed) > 0);
                let fallback = mode == ExportMode::UpstreamAverageOrCurrent && current_positive;
                group[if fallback { 5 } else { 6 }].fetch_add(1, Relaxed);
            }
            if covered {
                let tot: f32 = (0..n).map(|a| sums[base + a] as f32).sum();
                for a in 0..n {
                    p[a] = sums[base + a] as f32 / tot;
                }
            } else if phi_nonempty || mode == ExportMode::UpstreamAverageOrCurrent {
                // Preserve the existing normalization and current-strategy fallback exactly.
                store.average(s, &mut p[..n]);
            }
            let regrets = store.regrets(s);
            for a in 0..n {
                regrets.at(a).store((p[a] * EXPORT_SCALE).round() as i32, Relaxed);
            }
            if s.with_avg {
                store.avg(s).iter().for_each(|x| x.store(0, Relaxed));
            }
        });
        lo = hi;
    }
    let read_counts = |row: usize| {
        // Every par_scan has joined before reduction, so all callbacks are complete.
        let c: [u64; 7] = std::array::from_fn(|column| {
            counters
                .iter()
                .chain(std::iter::once(&fallback))
                .map(|shard| shard.0[row][column].load(Relaxed))
                .sum()
        });
        AverageCounts {
            infosets: c[0],
            average_nonempty: c[1],
            average_empty: c[2],
            phi_nonempty: c[3],
            snapshot_nonempty: c[4],
            supplement_filled: 0,
            current_positive_fallback: c[5],
            uniform_empty: c[6],
        }
    };
    Ok(ExportReport {
        preflop: read_counts(0),
        postflop_unknown_street: read_counts(1),
    })
}

/// Export only accumulated averages; empty averages are represented by zero weights.
pub fn export_average_in_place(
    store: &Store,
    sums_path: Option<&Path>,
) -> io::Result<ExportReport> {
    export_with_mode(store, sums_path, ExportMode::AverageOrUniform)
}

#[cfg(test)]
mod reservation_tests {
    use super::*;
    #[test]
    fn reserved_growth_preserves_pointer_and_exact_snapshot_bytes() {
        let store=Store::new(1024);
        let first=store.infoset(1,1,2,1,false);
        store.regrets(first).at(0).store(3,Relaxed);
        store.regrets(first).at(1).store(1,Relaxed);
        let mut control=ResidentSnapshots::load(&store,None).unwrap();
        let mut reserved=ResidentSnapshots::load(&store,None).unwrap();
        reserved.reserve_arena(store.capacity()).unwrap();
        let ptr=reserved.sums.as_ptr();
        for h in 2..32 {
            let slot=store.infoset(h,1,3,1,false);
            store.regrets(slot).at(1).store(h as i32,Relaxed);
            control.fold(&store).unwrap();reserved.fold(&store).unwrap();
            assert_eq!(reserved.sums.as_ptr(),ptr);
            assert_eq!(reserved.sums,control.sums);assert_eq!(reserved.used,control.used);
        }
        let mut a=Vec::new();let mut b=Vec::new();
        write_header(&mut a,&control.used,None).unwrap();write_payload(&mut a,&control.sums).unwrap();
        write_header(&mut b,&reserved.used,None).unwrap();write_payload(&mut b,&reserved.sums).unwrap();
        assert_eq!(a,b);
        assert!(reserved.reserve_arena(reserved.sums.len()-1).is_err());
        assert!(reserved.reserve_arena(usize::MAX).is_err());
        assert_eq!(reserved.sums,control.sums);assert_eq!(reserved.used,control.used);
    }
}
