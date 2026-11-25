//! Native PLBP4 inference weights, written from the three verified checkpoint parents.
use crate::Overlay;
use std::{
    fs::OpenOptions,
    io::{self, BufWriter, Seek, SeekFrom, Write},
    path::Path,
    sync::atomic::Ordering::Relaxed,
};
use zoom8_mccfr::{
    wide_snapshot as snapshot,
    store::{Slot, Store},
};

enum Weights<'a> {
    Post(Slot),
    Uniform(usize),
    Corrected(&'a crate::count_row::CountRow),
}
impl Weights<'_> {
    fn shape(&self) -> (usize, bool) {
        match self {
            Self::Post(s) => (s.n_actions.into(), false),
            Self::Uniform(n) => (*n, true),
            Self::Corrected(c) => (c.count_len(), true),
        }
    }
    fn write(&self, store: &Store, w: &mut impl Write) -> io::Result<()> {
        match self {
            Self::Post(slot) => {
                for x in store.regrets(*slot) {
                    w.write_all(&x.load(Relaxed).to_le_bytes())?;
                }
            }
            Self::Uniform(n) => {
                for _ in 0..(2 * n) {
                    w.write_all(&0i32.to_le_bytes())?;
                }
            }
            Self::Corrected(counts) => {
                let sum: u128 = counts.counts().map(u128::from).sum();
                for x in counts.counts() {
                    let scaled = if sum == 0 {
                        0
                    } else {
                        ((u128::from(x) * 1_000_000 + sum / 2) / sum) as i32
                    };
                    w.write_all(&scaled.to_le_bytes())?;
                }
                for _ in 0..counts.count_len() {
                    w.write_all(&0i32.to_le_bytes())?;
                }
            }
        }
        Ok(())
    }
}
fn rows(
    store: &Store,
    overlay: &Overlay,
    mut emit: impl FnMut(u64, Weights) -> io::Result<()>,
) -> io::Result<()> {
    let corrected = overlay.witnessed_counts();
    for i in 0..store.table_len() {
        if let Some((key, s)) = store.entry_at(i) {
            if let Some(row) = corrected.get(&key) {
                if !s.with_avg || row.count_len() != usize::from(s.n_actions) {
                    return Err(io::Error::other("native / witnessed row collision"));
                }
                // Every corrected row, including intersections, is emitted once below.
            } else if s.with_avg {
                emit(key, Weights::Uniform(s.n_actions.into()))?;
            } else {
                emit(key, Weights::Post(s))?;
            }
        }
    }
    for (&k, r) in corrected {
        emit(k, Weights::Corrected(r))?;
    }
    Ok(())
}
/// The checkpoint owner verifies all parent hashes and the absolute snapshot lineage first.
pub fn write_hybrid(raw: &Path, sums: &Path, overlay: &Overlay, path: &Path) -> io::Result<()> {
    // A count0 readiness checkpoint explicitly exports uniform postflop weights.
    // Snapshot count stays0 in the manifest; this is not learned postflop support.
    snapshot::snapshot_count(sums)?;
    let started=std::time::Instant::now();
    let store = zoom8_mccfr::io::load(raw, 0, 0)?;
    eprintln!("{}",serde_json::json!({"event":"scale-phase","phase":"export-raw-load","seconds":started.elapsed().as_secs_f64()}));
    // Only the private export copy changes. The pure native snapshot exporter supplies
    // postflop rows; every preflop weight from this copy is discarded.
    let started=std::time::Instant::now();
    snapshot::export_average_in_place(&store, Some(sums))?;
    eprintln!("{}",serde_json::json!({"event":"scale-phase","phase":"export-normalize","seconds":started.elapsed().as_secs_f64()}));
    let started=std::time::Instant::now();
    let mut out = BufWriter::with_capacity(
        1 << 20,
        OpenOptions::new().write(true).create_new(true).open(path)?,
    );
    out.write_all(b"PLBP4\0\0\0")?;
    out.write_all(&[0; 16])?;
    let mut infosets = 0u64;
    let mut offset = 0u64;
    rows(&store, overlay, |key, weights| {
        let (n, pre) = weights.shape();
        let n = u8::try_from(n).map_err(io::Error::other)?;
        out.write_all(&key.to_le_bytes())?;
        out.write_all(&offset.to_le_bytes())?;
        out.write_all(&[n, u8::from(pre)])?;
        infosets = infosets
            .checked_add(1)
            .ok_or_else(|| io::Error::other("infoset overflow"))?;
        offset = offset
            .checked_add(u64::from(n) * (1 + u64::from(pre)))
            .ok_or_else(|| io::Error::other("arena overflow"))?;
        Ok(())
    })?;
    rows(&store, overlay, |_, weights| {
        weights.write(&store, &mut out)
    })?;
    out.seek(SeekFrom::Start(8))?;
    out.write_all(&infosets.to_le_bytes())?;
    out.write_all(&offset.to_le_bytes())?;
    out.flush()?;
    out.get_ref().sync_all()?;
    eprintln!("{}",serde_json::json!({"event":"scale-phase","phase":"export-write","seconds":started.elapsed().as_secs_f64()}));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FrozenPolicy, Limits, Profile};
    use zoom8_mccfr::{
        game::{BetSizing, GameConfig, HistKey},
        wide_snapshot::ResidentSnapshots,
        store::Store,
    };
    #[test]
    fn native_reader_gets_only_corrected_preflop_and_snapshot_postflop() {
        let p = Profile::initial(
            GameConfig::default(),
            BetSizing {
                max_raises: [0; 4],
                ..Default::default()
            },
            22,
        )
        .unwrap();
        let source = FrozenPolicy::initial(&p).unwrap();
        let mut overlay = Overlay::new(p).unwrap();
        let report = overlay
            .cycle(&source, Limits::new(5000, 5).unwrap())
            .unwrap();
        assert!(report.committed);
        let observed = report.passes[3].preflop_class as u32;
        let missing = (observed + 1) % 169;
        let dir = std::env::temp_dir().join(format!("zoom8-scale-hybrid-fixture-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let store = Store::new(512);
        let hist = HistKey::new().key();
        // Observed corrected root is absent from raw. Another root class has only legacy phi.
        let legacy = store.infoset(hist, missing, 2, 169, true);
        store.bump_avg(legacy, 0);
        store.add_regret(legacy, 0, 1000.0);
        // Existing raw and corrected row with deliberately opposing legacy mass.
        let overlap = overlay
            .witnessed_counts()
            .values()
            .find(|r| !r.history().is_empty() && r.count_len() == 2 && r.counts().any(|x| x == 0))
            .unwrap();
        let overlap_hist = overlap
            .history()
            .iter()
            .fold(HistKey::new(), |h, &i| h.pushed(i.into()))
            .key();
        let overlap_bucket = u32::from(overlap.bucket());
        let conflict = store.infoset(overlap_hist, overlap_bucket, 2, 169, true);
        let old_action = overlap.counts().position(|v| v == 0).unwrap();
        store.bump_avg(conflict, old_action);
        store.add_regret(conflict, old_action, 900.0);
        let post = store.infoset(8421, 0, 2, 1, false);
        store.add_regret(post, 0, 100.0);
        let mut snapshots = ResidentSnapshots::load(&store, None).unwrap();
        snapshots.fold(&store).unwrap();
        store.add_regret(post, 0, -100.0);
        store.add_regret(post, 1, 100.0);
        snapshots.fold(&store).unwrap();
        let late = store.infoset(8422, 0, 2, 1, false);
        store.add_regret(late, 1, 971.0);
        let sums = dir.join("post.sum");
        snapshots.save(&sums).unwrap();
        let raw = dir.join("raw.bin");
        zoom8_mccfr::io::save(&store, &raw).unwrap();
        let path = dir.join("average.bin");
        write_hybrid(&raw, &sums, &overlay, &path).unwrap();
        let model = zoom8_mccfr::io::load(&path, 0, 0).unwrap();
        let probs = |history, bucket| {
            let s = model.lookup(history, bucket).unwrap();
            if s.with_avg {
                assert!(model
                    .avg(s)
                    .iter()
                    .all(|v| v.load(std::sync::atomic::Ordering::Relaxed) == 0));
            }
            let mut p = vec![0.0; s.n_actions as usize];
            model.strategy(s, &mut p);
            p
        };
        let expected = overlay.query(&[], report.passes[3].hole).unwrap();
        assert_eq!(
            probs(hist, observed),
            expected.iter().map(|r| r.1 as f32).collect::<Vec<_>>()
        );
        assert_eq!(probs(overlap_hist, overlap_bucket)[old_action], 0.0);
        assert_eq!(probs(hist, missing), [0.5, 0.5]);
        assert_eq!(probs(8421, 0), [0.5, 0.5]);
        assert_eq!(probs(8422, 0), [0.5, 0.5]);
        assert!(write_hybrid(&raw, &sums, &overlay, &path).is_err());
        for file in [path, raw, sums] {
            std::fs::remove_file(file).unwrap();
        }
        std::fs::remove_dir(dir).unwrap();
    }
}
