//! Bounded-memory I/O copy of pinned upstream6a11d9; binary formats and math retained.
//! Postflop strategy snapshots and blueprint export.
//!
//! Paper: "For situations after the first betting round, a snapshot of the current strategy
//! was taken every 200 minutes after the initial 800 minutes of training. The blueprint
//! strategy after the first betting round was constructed by averaging together these
//! snapshots", kept on disk to halve memory. The first betting round uses the average φ.
//!
//! Instead of one file per snapshot (≈ one byte per regret slot each — too much disk at
//! paper scale) we fold every snapshot into one running-sum file as it is taken:
//! `PLSA1\0\0\0`, u64 snapshot count k, k × u64 `used_j` (arena size when snapshot j was
//! taken), u64 n, then n × u16 sums of `round(255 · p)`. Slot `i` was covered by the
//! snapshots with `used_j > i` (the arena is append-only, so offsets are stable). Updates
//! stream in chunks by default. Between durable checkpoints, sparse modes keep the
//! same sums in memory or in a private working file.
//!
//! `export_in_place` then overwrites the trained store's regrets with the final action
//! probabilities × `EXPORT_SCALE` (φ preflop, snapshot average postflop), so regret matching
//! (`Store::strategy`) reproduces the blueprint and every consumer reads it unchanged.

use crate::store::{Slot, Store};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(windows)]
use crate::windows_compat::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use serde::Serialize;

const MAGIC: &[u8; 8] = b"PLSA1\0\0\0";
pub const EXPORT_SCALE: f32 = 1_000_000.0;
/// Slots per pass; each pass is one parallel scan of the whole index.
const CHUNK: u64 = 1 << 26;
const SLACK: u64 = 64;
const IO_SLOTS: usize = 1 << 19;

struct Header {
    used: Vec<u64>,
    n: u64,
    data_start: u64,
}

fn invalid_data(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn read_header(f: &File) -> io::Result<Header> {
    let bytes = f.metadata()?.len();
    let mut r = BufReader::new(f);
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    if &b != MAGIC {
        return Err(invalid_data("not a snapshot-sum file"));
    }
    let mut u = || -> io::Result<u64> {
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    };
    let k = u()?;
    if k > bytes.checked_sub(24).ok_or_else(|| invalid_data("truncated snapshot header"))? / 8 {
        return Err(invalid_data("invalid snapshot count"));
    }
    let data_start = 24 + 8 * k;
    let data_bytes = bytes - data_start;
    let mut used = Vec::new();
    for _ in 0..k {
        let next = u()?;
        if next > data_bytes / 2 || used.last().is_some_and(|&prior| next < prior) {
            return Err(invalid_data("invalid snapshot coverage"));
        }
        used.push(next);
    }
    let n = u()?;
    if n != used.last().copied().unwrap_or(0) || n != data_bytes / 2 || data_bytes % 2 != 0 {
        return Err(invalid_data("snapshot payload does not match coverage or file size"));
    }
    Ok(Header { data_start, used, n })
}

pub fn snapshot_count(path: &Path) -> io::Result<usize> {
    Ok(read_header(&File::open(path)?)?.used.len())
}

/// Sums for slots `[lo, hi)` (zeros past the end of the file's coverage).
fn read_sums(f: &File, h: &Header, lo: u64, hi: u64) -> io::Result<Vec<u16>> {
    let mut out = vec![0u16; (hi - lo) as usize];
    let have = h.n.saturating_sub(lo).min(hi - lo) as usize;
    read_payload(f, h.data_start + lo.min(h.n) * 2, &mut out[..have])?;
    Ok(out)
}

pub(crate) fn read_payload(f: &File, mut offset: u64, sums: &mut [u16]) -> io::Result<()> {
    let mut bytes = vec![0u8; sums.len().min(IO_SLOTS) * 2];
    for chunk in sums.chunks_mut(IO_SLOTS) {
        let buffer = &mut bytes[..chunk.len() * 2];
        f.read_exact_at(buffer, offset)?;
        for (o, c) in chunk.iter_mut().zip(buffer.chunks_exact(2)) {
            *o = u16::from_le_bytes([c[0], c[1]]);
        }
        offset += buffer.len() as u64;
    }
    Ok(())
}

fn write_header(w: &mut impl Write, used: &[u64], next: Option<u64>) -> io::Result<()> {
    w.write_all(MAGIC)?;
    w.write_all(&(used.len() as u64 + u64::from(next.is_some())).to_le_bytes())?;
    for u in used.iter().copied().chain(next) {
        w.write_all(&u.to_le_bytes())?;
    }
    w.write_all(&next.or_else(|| used.last().copied()).unwrap_or(0).to_le_bytes())
}

pub(crate) fn write_payload(w: &mut impl Write, sums: &[u16]) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(sums.len().min(IO_SLOTS) * 2);
    for chunk in sums.chunks(IO_SLOTS) {
        bytes.clear();
        bytes.extend(chunk.iter().flat_map(|sum| sum.to_le_bytes()));
        w.write_all(&bytes)?;
    }
    Ok(())
}

/// Raw pointer wrapper so disjoint per-infoset writes can happen from the parallel scan.
#[derive(Clone, Copy)]
struct Out(*mut u16);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

fn fold_sums(store: &Store, lo: u64, sums: &mut [u16]) {
    fold_compact::<false>(store, lo, sums);
}

/// A checked fold into scratch may be discarded and retried with wider counters.
pub(crate) fn fold_compact<const CHECK: bool>(store: &Store, lo: u64, sums: &mut [u16]) -> bool {
    let hi = lo + sums.len() as u64;
    let overflow = std::sync::atomic::AtomicBool::new(false);
    let out = Out(sums.as_mut_ptr());
    store.par_scan(0, store.table_len(), |_, s: Slot| {
        if s.with_avg || s.offset >= hi || s.offset + s.n_actions as u64 <= lo {
            return;
        }
        let out = out;
        let n = s.n_actions as usize;
        let mut p = [0f32; 32];
        store.strategy(s, &mut p[..n]);
        for (a, &pa) in p.iter().enumerate().take(n) {
            let i = s.offset + a as u64;
            if i >= lo && i < hi {
                // SAFETY: every slot belongs to exactly one infoset → disjoint writes.
                unsafe {
                    let cell = out.0.add((i - lo) as usize);
                    let (sum, did_overflow) = cell.read().overflowing_add((pa * 255.0).round() as u16);
                    if CHECK && did_overflow { overflow.store(true, Relaxed); }
                    cell.write(if did_overflow { u16::MAX } else { sum });
                }
            }
        }
    });
    !overflow.load(Relaxed)
}

/// PLSA1 accumulator for use between quiescent training batches. The arena-sized
/// allocation is reserved once. Only the prefix covered by previous folds is initialized.
pub struct ResidentSnapshots {
    sums: Vec<u16>,
    used: Vec<u64>,
}

impl ResidentSnapshots {
    pub fn load(store: &Store, path: Option<&Path>) -> io::Result<Self> {
        let previous = path.map(|path| {
            let file = File::open(path)?;
            let header = read_header(&file)?;
            if header.n > store.used_slots() || header.n > store.capacity() as u64 {
                return Err(invalid_data("snapshot covers slots outside the checkpoint arena"));
            }
            Ok((file, header))
        }).transpose()?;
        let mut sums = Vec::new();
        sums.try_reserve_exact(store.capacity()).map_err(io::Error::other)?;
        let used = match previous {
            Some((file, header)) => {
                sums.resize(header.n as usize, 0);
                read_payload(&file, header.data_start, &mut sums)?;
                header.used
            }
            None => Vec::new(),
        };
        Ok(Self { sums, used })
    }

    pub fn count(&self) -> usize {
        self.used.len()
    }

    pub fn fold(&mut self, store: &Store) -> io::Result<()> {
        let used = store.used_slots();
        if used < self.sums.len() as u64 || used > self.sums.capacity() as u64 {
            return Err(invalid_data("snapshot fold is outside the reserved arena"));
        }
        self.sums.resize(used as usize, 0);
        fold_sums(store, 0, &mut self.sums);
        self.used.push(used);
        Ok(())
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        write_snapshot(path, |w| {
            write_header(w, &self.used, None)?;
            write_payload(w, &self.sums)
        })
    }
}

fn write_snapshot(path: &Path, write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    let mut w = BufWriter::with_capacity(1 << 20, File::create(&tmp)?);
    write(&mut w)?;
    w.flush()?;
    drop(w);
    std::fs::rename(tmp, path)
}

/// Fold the store's current postflop strategy into the running-sum file at `path`.
pub fn accumulate(store: &Store, path: &Path) -> io::Result<()> {
    accumulate_into(store, path, path)
}

/// Like `accumulate`, but reads the sums so far from `old` and writes the result to `new`
/// (`old` is left untouched), so the fold can be committed together with a checkpoint.
pub fn accumulate_into(store: &Store, old: &Path, new: &Path) -> io::Result<()> {
    let used = store.used_slots();
    let old = if old.exists() { Some(File::open(old)?) } else { None };
    let hdr = match &old {
        Some(f) => read_header(f)?,
        None => Header { used: vec![], n: 0, data_start: 0 },
    };
    if hdr.n > used {
        return Err(invalid_data("snapshot covers slots outside the current arena"));
    }
    // Own the old handle in the closure so it is closed before an in-place rename.
    write_snapshot(new, move |w| {
        write_header(w, &hdr.used, Some(used))?;
        let mut lo = 0u64;
        while lo < used {
            let hi = (lo + CHUNK).min(used);
            let mut sums = match &old {
                Some(f) => read_sums(f, &hdr, lo, hi)?,
                None => vec![0u16; (hi - lo) as usize],
            };
            fold_sums(store, lo, &mut sums);
            write_payload(w, &sums)?;
            lo = hi;
        }
        Ok(())
    })
}

/// Make a sums file consistent with a checkpoint whose arena holds `used` slots: slots past
/// `used` were allocated after the checkpoint and get other offsets when training resumes,
/// so every snapshot's coverage is capped at `used` and their sums dropped (in place).
/// Returns (snapshots, snapshots that were capped).
pub fn trim(path: &Path, used: u64) -> io::Result<(usize, usize)> {
    let f = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
    let h = read_header(&f)?;
    let capped = h.used.iter().filter(|&&u| u > used).count();
    for (j, &u) in h.used.iter().enumerate() {
        f.write_all_at(&u.min(used).to_le_bytes(), 16 + 8 * j as u64)?;
    }
    let n = h.n.min(used);
    f.write_all_at(&n.to_le_bytes(), 16 + 8 * h.used.len() as u64)?;
    f.set_len(h.data_start + 2 * n)?;
    f.sync_all()?;
    Ok((h.used.len(), capped))
}

/// Overwrite regrets with final blueprint probabilities × `EXPORT_SCALE`: φ for first-round
/// infosets, the snapshot average postflop (current strategy where no snapshot covers it).
pub fn export_in_place(store: &Store, sums_path: Option<&Path>) -> io::Result<()> {
    export_with_mode(store, sums_path, ExportMode::UpstreamAverageOrCurrent).map(|_| ())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum ExportMode {
    #[serde(rename = "upstream_average_or_current")]
    UpstreamAverageOrCurrent,
    #[serde(rename = "average_or_uniform")]
    AverageOrUniform,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct AverageCounts {
    pub infosets: u64,
    pub average_nonempty: u64,
    pub average_empty: u64,
    pub phi_nonempty: u64,
    pub supplement_filled: u64,
    pub snapshot_nonempty: u64,
    pub current_positive_fallback: u64,
    pub uniform_empty: u64,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct ExportReport {
    pub preflop: AverageCounts,
    pub postflop_unknown_street: AverageCounts,
}

// Each worker updates a separate cache-line-aligned shard. Keep atomics even though the
// normal par_scan path owns a worker index: unexpected pool/index reuse remains race-free.
#[repr(align(128))]
struct ReportShard([[AtomicU64; 8]; 2]);

impl ReportShard {
    fn new() -> Self {
        Self(std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))))
    }
}

#[cfg(test)]
#[test]
fn before_first_snapshot_export_scans_the_index_once() {
    let used = CHUNK * 1536 + 7;
    assert_eq!(export_chunk_end(0, used, false), used);
    assert_eq!(export_chunk_end(0, used, true), CHUNK);
    assert_eq!(export_chunk_end(CHUNK, CHUNK + 7, true), CHUNK + 7);
}

fn export_chunk_end(lo: u64, used: u64, has_sums: bool) -> u64 {
    if has_sums { (lo + CHUNK).min(used) } else { used }
}

/// Modify only a loaded export copy. Empty averages remain zero in the pure mode.
pub fn export_with_mode(store: &Store, sums_path: Option<&Path>, mode: ExportMode) -> io::Result<ExportReport> {
    let file = open_optional_sums(sums_path)?;
    export_with_mode_file(store, file, mode)
}

// Checkpoints before the first postflop average have no snapshot payload yet.
fn open_optional_sums(path: Option<&Path>) -> io::Result<Option<File>> {
    match path.map(File::open).transpose() {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        other => other,
    }
}

pub(crate) fn export_with_mode_file(store: &Store, f: Option<File>, mode: ExportMode) -> io::Result<ExportReport> {
    export_rows(store, f, mode, None)
}

/// Extra own-action samples use the base export's f32 normalization and quantization.
/// Each action count fits in u64; their sum across a legal action menu may exceed u64.
fn supplemental_probabilities(counts: &BTreeMap<u64, u64>, slot: Slot, out: &mut [f32]) -> bool {
    let actions = counts.range(slot.offset..slot.offset + u64::from(slot.n_actions));
    let total: u128 = actions.clone().map(|(_, &count)| u128::from(count)).sum();
    if total == 0 {
        return false;
    }
    for (&offset, &count) in actions {
        out[(offset - slot.offset) as usize] = count as f32 / total as f32;
    }
    true
}

fn export_rows(store: &Store, f: Option<File>, mode: ExportMode, fill: Option<&BTreeMap<u64, u64>>) -> io::Result<ExportReport> {
    // Rayon uses the caller's active pool, or the global pool outside a worker. Each
    // export invocation owns its shards; separate pools/invocations never share them.
    let counters: Vec<ReportShard> = (0..rayon::current_num_threads()).map(|_| ReportShard::new()).collect();
    let fallback = ReportShard::new();
    let used = store.used_slots();
    // Share the validated legacy/wide decoder, including for supplemental action counts.
    let hdr = f.as_ref().map(crate::wide_snapshot::read_header).transpose()?;
    if hdr.as_ref().is_some_and(|h| h.n > used) {
        return Err(invalid_data("snapshot covers slots outside the export arena"));
    }
    let mut lo = 0u64;
    while lo < used {
        let hi = export_chunk_end(lo, used, hdr.is_some());
        // Infosets are owned by the chunk holding their first slot; SLACK covers their tails.
        let sums = match f.as_ref().zip(hdr.as_ref()) {
            Some((f, h)) => crate::wide_snapshot::read_sums(f, h, lo, hi + SLACK)?,
            None => Vec::new(),
        };
        store.par_scan(0, store.table_len(), |_, s: Slot| {
            if s.offset < lo || s.offset >= hi {
                return;
            }
            let n = s.n_actions as usize;
            let base = (s.offset - lo) as usize;
            let mut p = [0f32; 32];
            let covered = !s.with_avg && hdr.as_ref().is_some_and(|h| h.n > s.offset) && (0..n).any(|a| sums[base + a] > 0);
            let phi_nonempty = s.with_avg && store.avg(s).iter().map(|v| i64::from(v.load(Relaxed))).sum::<i64>() > 0;
            let filled = s.with_avg && !phi_nonempty
                && fill.is_some_and(|counts| supplemental_probabilities(counts, s, &mut p[..n]));
            // Checked lookup also supports a non-worker callback or a foreign pool with
            // a larger index. Such callbacks share the safe atomic fallback shard.
            let shard = rayon::current_thread_index().and_then(|i| counters.get(i)).unwrap_or(&fallback);
            let group = &shard.0[usize::from(!s.with_avg)];
            group[0].fetch_add(1, Relaxed);
            let has_average = covered || phi_nonempty || filled;
            group[if has_average { 1 } else { 2 }].fetch_add(1, Relaxed);
            if phi_nonempty { group[3].fetch_add(1, Relaxed); }
            if covered { group[4].fetch_add(1, Relaxed); }
            if filled { group[7].fetch_add(1, Relaxed); }
            if !has_average {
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
        let c: [u64; 8] = std::array::from_fn(|column| counters.iter().chain(std::iter::once(&fallback))
            .map(|shard| shard.0[row][column].load(Relaxed)).sum());
        AverageCounts {
            infosets: c[0], average_nonempty: c[1],
            average_empty: c[2], phi_nonempty: c[3],
            snapshot_nonempty: c[4], current_positive_fallback: c[5],
            uniform_empty: c[6], supplement_filled: c[7],
        }
    };
    Ok(ExportReport { preflop: read_counts(0), postflop_unknown_street: read_counts(1) })
}

/// Export only accumulated averages; empty averages are represented by zero weights.
pub fn export_average_in_place(store: &Store, sums_path: Option<&Path>) -> io::Result<ExportReport> {
    export_with_mode(store, sums_path, ExportMode::AverageOrUniform)
}

/// Like the pure export, with extra sampled actions available for empty preflop rows.
pub fn export_average_with_preflop_fill(
    store: &Store,
    sums_path: Option<&Path>,
    counts: &BTreeMap<u64, u64>,
) -> io::Result<ExportReport> {
    export_rows(store, open_optional_sums(sums_path)?, ExportMode::AverageOrUniform, Some(counts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absent_snapshot_matches_valid_empty_snapshot_in_both_export_modes() {
        let path = std::env::temp_dir().join(format!("v7-empty-snapshot-{}.sum",std::process::id()));
        write_header(&mut File::create(&path).unwrap(), &[], None).unwrap();
        for mode in [ExportMode::AverageOrUniform, ExportMode::UpstreamAverageOrCurrent] {
            let export = |sums| {
                let table = Store::new(256);
                let base = table.infoset(1, 0, 3, 1, true);
                let extra = table.infoset(2, 0, 3, 1, true);
                let post = table.infoset(3, 0, 3, 1, false);
                table.bump_avg(base, 2);
                table.add_regret(post, 1, 25.);
                let fill = BTreeMap::from([(extra.offset, 2), (extra.offset+2, 3)]);
                let report = export_rows(&table, sums, mode, Some(&fill)).unwrap();
                let values: Vec<_> = table.raw(0,table.used_slots() as usize).iter()
                    .map(|c|c.load(Relaxed)).collect();
                (serde_json::to_value(report).unwrap(),values)
            };
            assert_eq!(export(None), export(Some(File::open(&path).unwrap())));
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn fill_export_changes_only_sampled_empty_preflop_rows() {
        let st = Store::new(128);
        let known = st.infoset(11, 0, 2, 1, true);
        let sampled = st.infoset(12, 0, 3, 1, true);
        let empty = st.infoset(13, 0, 2, 1, true);
        let post = st.infoset(14, 0, 2, 1, false);
        st.bump_avg(known, 0);
        st.add_regret(sampled, 2, 33.);
        st.add_regret(empty, 1, 42.);
        st.add_regret(post, 1, 42.);
        let path = std::env::temp_dir().join(format!("zoom8-fill-export-{}.sum", std::process::id()));
        let _ = std::fs::remove_file(&path);
        accumulate(&st, &path).unwrap();
        let late_post = st.infoset(15, 0, 2, 1, false);
        st.add_regret(late_post, 0, 66.);
        let counts = std::collections::BTreeMap::from([
            (known.offset + 1, 100), (sampled.offset, 1), (sampled.offset + 1, 3),
        ]);
        let report = export_average_with_preflop_fill(&st, Some(&path), &counts).unwrap();
        std::fs::remove_file(path).unwrap();
        let weights = |slot| st.regrets(slot).iter().map(|cell| cell.load(Relaxed)).collect::<Vec<_>>();
        assert_eq!(weights(known), [1_000_000, 0]);
        assert_eq!(weights(sampled), [250_000, 750_000, 0]);
        assert_eq!(weights(empty), [0, 0]);
        assert_eq!(weights(post), [0, 1_000_000]);
        assert_eq!(weights(late_post), [0, 0]);
        assert_eq!(st.infosets(), 5);
        assert_eq!(report.preflop.phi_nonempty, 1);
        assert_eq!(report.preflop.supplement_filled, 1);
        assert_eq!(report.preflop.average_nonempty, 2);
        assert_eq!(report.preflop.average_empty, 1);
        assert_eq!(report.preflop.uniform_empty, 1);
        assert_eq!(report.postflop_unknown_street.snapshot_nonempty, 1);
        assert_eq!(report.postflop_unknown_street.supplement_filled, 0);
        assert_eq!(report.postflop_unknown_street.uniform_empty, 1);
    }

    #[test]
    fn fill_export_normalizes_full_width_counts_without_overflow() {
        let st = Store::new(16);
        let sampled = st.infoset(17, 0, 2, 1, true);
        let counts = std::collections::BTreeMap::from([
            (sampled.offset, u64::MAX), (sampled.offset + 1, u64::MAX),
        ]);
        export_average_with_preflop_fill(&st, None, &counts).unwrap();
        assert_eq!(st.regrets(sampled).at(0).load(Relaxed), 500_000);
        assert_eq!(st.regrets(sampled).at(1).load(Relaxed), 500_000);
    }

    #[test]
    fn resident_sums_match_streamed_bytes_through_growth_and_reload() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("zoom8-resident-snapshot-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let streamed = dir.join("streamed.sum");
        let resident_path = dir.join("resident.sum");
        let resumed_path = dir.join("resumed.sum");
        let st = Store::new(1000);
        let pre = st.infoset(1, 0, 2, 1, true);
        st.add_regret(pre, 0, 70.);
        st.bump_avg(pre, 1);
        let early = st.infoset(2, 0, 2, 1, false);
        st.add_regret(early, 0, 10.);
        st.add_regret(early, 1, 30.);
        let mut resident = ResidentSnapshots::load(&st, None).unwrap();
        assert!(resident.sums.capacity() >= st.capacity());
        assert!(resident.sums.is_empty());
        let initial_ptr = resident.sums.as_ptr();
        accumulate(&st, &streamed).unwrap();
        resident.fold(&st).unwrap();
        resident.save(&resident_path).unwrap();
        let first = std::fs::read(&streamed).unwrap();
        assert_eq!(std::fs::read(&resident_path).unwrap(), first);
        assert_eq!(resident.sums, [0, 0, 0, 0, 64, 191]);
        let mut resumed = ResidentSnapshots::load(&st, Some(&resident_path)).unwrap();
        let resumed_ptr = resumed.sums.as_ptr();
        for key in 3..6 {
            let late = st.infoset(key, 0, 3, 1, false);
            st.add_regret(late, 2, 40.);
            st.add_regret(early, 0, 11.);
            accumulate(&st, &streamed).unwrap();
            resident.fold(&st).unwrap();
            resumed.fold(&st).unwrap();
            resident.save(&resident_path).unwrap();
            resumed.save(&resumed_path).unwrap();
            assert_eq!(resident.sums.as_ptr(), initial_ptr);
            assert_eq!(resumed.sums.as_ptr(), resumed_ptr);
            let expected = std::fs::read(&streamed).unwrap();
            assert_eq!(std::fs::read(&resident_path).unwrap(), expected);
            assert_eq!(std::fs::read(&resumed_path).unwrap(), expected);
        }
        assert_eq!(resident.count(), 4);
        let too_small = Store::new(1000);
        assert!(ResidentSnapshots::load(&too_small, Some(&resident_path)).is_err());
        assert!(resident.fold(&too_small).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn malformed_headers_are_rejected_before_an_in_place_trim() {
        let path = std::env::temp_dir().join(format!("zoom8-bad-snapshot-{}.sum", std::process::id()));
        let make = |words: &[u64], sums: &[u8]| {
            let mut bytes = MAGIC.to_vec();
            bytes.extend(words.iter().flat_map(|n| n.to_le_bytes()));
            bytes.extend_from_slice(sums);
            bytes
        };
        for invalid in [
            make(&[u64::MAX, 0], &[]),
            make(&[1, 1, 1], &[0]),
            make(&[2, 2, 1, 2], &[0; 4]),
            make(&[1, 2, 1], &[0; 2]),
            make(&[1, 1, 1], &[0; 3]),
        ] {
            std::fs::write(&path, &invalid).unwrap();
            assert!(trim(&path, 1).is_err(), "accepted malformed PLSA1 header");
            assert_eq!(std::fs::read(&path).unwrap(), invalid);
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn average_only_never_substitutes_positive_current_regret_for_missing_average() {
        let st = Store::new(32);
        let pre = st.infoset(501, 0, 2, 1, true);
        let post = st.infoset(502, 0, 2, 1, false);
        st.add_regret(pre, 1, 19.);
        st.add_regret(post, 0, 37.);
        export_average_in_place(&st, None).unwrap();
        for slot in [pre, post] {
            assert!(st.regrets(slot).iter().all(|v| v.load(Relaxed) == 0));
            let mut p = [0.; 2];
            st.strategy(slot, &mut p);
            assert_eq!(p, [0.5, 0.5]);
        }
    }

    #[test]
    fn average_only_preserves_nonempty_phi_and_snapshot_probabilities_bit_for_bit() {
        let make_store = || {
            let st = Store::new(64);
            let pre = st.infoset(511, 0, 2, 1, true);
            let post = st.infoset(512, 0, 2, 1, false);
            for _ in 0..3 { st.bump_avg(pre, 0); }
            st.bump_avg(pre, 1);
            st.add_regret(pre, 1, 91.);
            st.add_regret(post, 0, 20.);
            (st, pre, post)
        };
        let (hybrid, hp, hs) = make_store();
        let (pure, pp, ps) = make_store();
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("zoom8-average-export-{}-{nonce}.sum",std::process::id()));
        accumulate(&hybrid, &path).unwrap();
        hybrid.add_regret(hs, 0, -40.);
        hybrid.add_regret(hs, 1, 20.);
        accumulate(&hybrid, &path).unwrap();
        // Current regrets now disagree with both recorded snapshot and phi averages.
        hybrid.add_regret(hs, 0, 1000.);
        pure.add_regret(ps, 0, 1000.);
        let old_report = export_with_mode(&hybrid, Some(&path), ExportMode::UpstreamAverageOrCurrent).unwrap();
        let new_report = export_average_in_place(&pure, Some(&path)).unwrap();
        let weights = |st: &Store, s| st.regrets(s).iter().map(|v|v.load(Relaxed)).collect::<Vec<_>>();
        assert_eq!(weights(&hybrid,hp), vec![750_000,250_000]);
        assert_eq!(weights(&hybrid,hs), vec![500_000,500_000]);
        assert_eq!(weights(&hybrid,hp), weights(&pure,pp));
        assert_eq!(weights(&hybrid,hs), weights(&pure,ps));
        assert_eq!(old_report.preflop.phi_nonempty, 1);
        assert_eq!(new_report.preflop.phi_nonempty, 1);
        assert_eq!(new_report.postflop_unknown_street.snapshot_nonempty, 1);
        assert_eq!(new_report.postflop_unknown_street.average_empty, 0);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn snapshots_average_postflop_and_phi_preflop() {
        let st = Store::new(1000);
        let pre = st.infoset(1, 0, 2, 1, true);
        let post = st.infoset(2, 0, 2, 1, false);
        st.add_regret(pre, 1, 100.0);
        for _ in 0..3 {
            st.bump_avg(pre, 0);
        }
        st.bump_avg(pre, 1);
        let path = std::env::temp_dir().join("plsa_test.bin");
        let _ = std::fs::remove_file(&path);
        // Snapshot 1: current = [1, 0]; snapshot 2: current = [0, 1] → average [0.5, 0.5].
        st.add_regret(post, 0, 10.0);
        accumulate(&st, &path).unwrap();
        st.add_regret(post, 0, -20.0);
        st.add_regret(post, 1, 10.0);
        // A new infoset appears between snapshots: only covered by the second.
        let late = st.infoset(3, 0, 2, 1, false);
        st.add_regret(late, 1, 5.0);
        accumulate(&st, &path).unwrap();
        st.add_regret(late, 0, 1000.0); // current strategy changes after the last snapshot
        export_in_place(&st, Some(&path)).unwrap();
        let mut p = [0f32; 2];
        st.strategy(post, &mut p);
        assert!((p[0] - 0.5).abs() < 0.01 && (p[1] - 0.5).abs() < 0.01, "{p:?}");
        st.strategy(pre, &mut p);
        assert!((p[0] - 0.75).abs() < 1e-4, "{p:?}");
        st.strategy(late, &mut p);
        assert!(p[1] > 0.99, "{p:?}");
    }

    #[test]
    fn trim_drops_coverage_past_the_checkpoint() {
        let st = Store::new(1000);
        let a = st.infoset(1, 0, 2, 1, false);
        st.add_regret(a, 0, 10.0);
        let path = std::env::temp_dir().join("plsa_trim_test.bin");
        let _ = std::fs::remove_file(&path);
        accumulate(&st, &path).unwrap();
        let used = st.used_slots();
        let b = st.infoset(2, 0, 2, 1, false); // allocated after the "checkpoint"
        st.add_regret(b, 1, 10.0);
        accumulate(&st, &path).unwrap();
        assert_eq!(trim(&path, used).unwrap(), (2, 1));
        let f = File::open(&path).unwrap();
        let h = read_header(&f).unwrap();
        assert_eq!((h.used.clone(), h.n), (vec![used, used], used));
        assert_eq!(std::fs::metadata(&path).unwrap().len(), h.data_start + 2 * used);
        assert_eq!(read_sums(&f, &h, 0, used).unwrap(), vec![510, 0]);
        assert_eq!(trim(&path, used).unwrap(), (2, 0)); // idempotent
    }
}
