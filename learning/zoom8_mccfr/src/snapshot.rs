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
//! stream in chunks so no extra RAM proportional to the store is needed.
//!
//! `export_in_place` then overwrites the trained store's regrets with the final action
//! probabilities × `EXPORT_SCALE` (φ preflop, snapshot average postflop), so regret matching
//! (`Store::strategy`) reproduces the blueprint and every consumer reads it unchanged.

use crate::store::{Slot, Store};
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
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

struct Header {
    used: Vec<u64>,
    n: u64,
    data_start: u64,
}

fn read_header(f: &File) -> io::Result<Header> {
    let mut r = f;
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    if &b != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a snapshot-sum file"));
    }
    let mut u = || -> io::Result<u64> {
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    };
    let k = u()?;
    let used = (0..k).map(|_| u()).collect::<io::Result<Vec<_>>>()?;
    let n = u()?;
    Ok(Header { data_start: 8 * (3 + k), used, n })
}

/// Sums for slots `[lo, hi)` (zeros past the end of the file's coverage).
fn read_sums(f: &File, h: &Header, lo: u64, hi: u64) -> io::Result<Vec<u16>> {
    let mut out = vec![0u16; (hi - lo) as usize];
    let have = h.n.saturating_sub(lo).min(hi - lo) as usize;
    if have > 0 {
        let mut bytes = vec![0u8; have * 2];
        f.read_exact_at(&mut bytes, h.data_start + lo * 2)?;
        for (o, c) in out.iter_mut().zip(bytes.chunks_exact(2)) {
            *o = u16::from_le_bytes([c[0], c[1]]);
        }
    }
    Ok(out)
}

/// Raw pointer wrapper so disjoint per-infoset writes can happen from the parallel scan.
#[derive(Clone, Copy)]
struct Out(*mut u16);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

/// Fold the store's current postflop strategy into the running-sum file at `path`.
pub fn accumulate(store: &Store, path: &Path) -> io::Result<()> {
    accumulate_into(store, path, path)
}

/// Like `accumulate`, but reads the sums so far from `old` and writes the result to `new`
/// (`old` is left untouched), so the fold can be committed together with a checkpoint.
pub fn accumulate_into(store: &Store, old: &Path, new: &Path) -> io::Result<()> {
    let used = store.used_slots();
    let path = new;
    let old = if old.exists() { Some(File::open(old)?) } else { None };
    let hdr = match &old {
        Some(f) => read_header(f)?,
        None => Header { used: vec![], n: 0, data_start: 0 },
    };
    let tmp = path.with_extension("tmp");
    let mut w = BufWriter::with_capacity(1 << 24, File::create(&tmp)?);
    w.write_all(MAGIC)?;
    w.write_all(&(hdr.used.len() as u64 + 1).to_le_bytes())?;
    for u in hdr.used.iter().chain(std::iter::once(&used)) {
        w.write_all(&u.to_le_bytes())?;
    }
    w.write_all(&used.to_le_bytes())?;
    let mut lo = 0u64;
    while lo < used {
        let hi = (lo + CHUNK).min(used);
        let mut sums = match &old {
            Some(f) => read_sums(f, &hdr, lo, hi)?,
            None => vec![0u16; (hi - lo) as usize],
        };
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
                        *cell = cell.read().saturating_add((pa * 255.0).round() as u16);
                    }
                }
            }
        });
        let bytes: Vec<u8> = sums.iter().flat_map(|s| s.to_le_bytes()).collect();
        w.write_all(&bytes)?;
        lo = hi;
    }
    w.flush()?;
    drop(w);
    std::fs::rename(tmp, path)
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
struct ReportShard([[AtomicU64; 7]; 2]);

impl ReportShard {
    fn new() -> Self {
        Self(std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))))
    }
}

/// Modify only a loaded export copy. Empty averages remain zero in the pure mode.
pub fn export_with_mode(store: &Store, sums_path: Option<&Path>, mode: ExportMode) -> io::Result<ExportReport> {
    // Rayon uses the caller's active pool, or the global pool outside a worker. Each
    // export invocation owns its shards; separate pools/invocations never share them.
    let counters: Vec<ReportShard> = (0..rayon::current_num_threads()).map(|_| ReportShard::new()).collect();
    let fallback = ReportShard::new();
    let used = store.used_slots();
    let f = match sums_path {
        Some(p) if p.exists() => Some(File::open(p)?),
        _ => None,
    };
    let hdr = match &f {
        Some(f) => read_header(f)?,
        None => Header { used: vec![], n: 0, data_start: 0 },
    };
    let mut lo = 0u64;
    while lo < used {
        let hi = (lo + CHUNK).min(used);
        // Infosets are owned by the chunk holding their first slot; SLACK covers their tails.
        let sums = match &f {
            Some(f) => read_sums(f, &hdr, lo, hi + SLACK)?,
            None => vec![0u16; (hi + SLACK - lo) as usize],
        };
        store.par_scan(0, store.table_len(), |_, s: Slot| {
            if s.offset < lo || s.offset >= hi {
                return;
            }
            let n = s.n_actions as usize;
            let base = (s.offset - lo) as usize;
            let mut p = [0f32; 32];
            let covered = !s.with_avg && hdr.used.iter().any(|&u| u > s.offset) && (0..n).any(|a| sums[base + a] > 0);
            let phi_nonempty = s.with_avg && store.avg(s).iter().map(|v| i64::from(v.load(Relaxed))).sum::<i64>() > 0;
            // Checked lookup also supports a non-worker callback or a foreign pool with
            // a larger index. Such callbacks share the safe atomic fallback shard.
            let shard = rayon::current_thread_index().and_then(|i| counters.get(i)).unwrap_or(&fallback);
            let group = &shard.0[usize::from(!s.with_avg)];
            group[0].fetch_add(1, Relaxed);
            group[if covered || phi_nonempty { 1 } else { 2 }].fetch_add(1, Relaxed);
            if phi_nonempty { group[3].fetch_add(1, Relaxed); }
            if covered { group[4].fetch_add(1, Relaxed); }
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
                regrets[a].store((p[a] * EXPORT_SCALE).round() as i32, Relaxed);
            }
            if s.with_avg {
                store.avg(s).iter().for_each(|x| x.store(0, Relaxed));
            }
        });
        lo = hi;
    }
    let read_counts = |row: usize| {
        // Every par_scan has joined before reduction, so all callbacks are complete.
        let c: [u64; 7] = std::array::from_fn(|column| counters.iter().chain(std::iter::once(&fallback))
            .map(|shard| shard.0[row][column].load(Relaxed)).sum());
        AverageCounts {
            infosets: c[0], average_nonempty: c[1],
            average_empty: c[2], phi_nonempty: c[3],
            snapshot_nonempty: c[4], current_positive_fallback: c[5],
            uniform_empty: c[6],
        }
    };
    Ok(ExportReport { preflop: read_counts(0), postflop_unknown_street: read_counts(1) })
}

/// Export only accumulated averages; empty averages are represented by zero weights.
pub fn export_average_in_place(store: &Store, sums_path: Option<&Path>) -> io::Result<ExportReport> {
    export_with_mode(store, sums_path, ExportMode::AverageOrUniform)
}

#[cfg(test)]
mod tests {
    use super::*;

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
