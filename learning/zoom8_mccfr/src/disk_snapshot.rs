//! Working files are private to this run. The previous sum file stays valid until
//! the complete next fold has been written and renamed. Only checkpoints are durable.
use super::*;
use crate::snapshot;
use std::fs;
use std::path::PathBuf;

pub struct DiskSnapshots {
    dir: PathBuf,
    _lease: File,
    count: usize,
    wide: bool,
}

impl DiskSnapshots {
    pub fn load(store: &Store, source: Option<&Path>, work_dir: &Path) -> io::Result<Self> {
        // The OS releases the lease on process death. On next use reclaim
        // only our known scratch names; frozen checkpoints are never opened
        // for writing. Multiple live accumulators can use the same work_dir.
        let mut index = 0u32;
        let (dir, lease) = loop {
            let dir = work_dir.join(format!(".snapshot-work-{index}"));
            fs::create_dir_all(&dir)?;
            let lease = fs::OpenOptions::new().read(true).write(true).create(true)
                .truncate(false).open(dir.join("lease"))?;
            match lease.try_lock() {
                Ok(()) => break (dir, lease),
                Err(fs::TryLockError::WouldBlock) => index = index.checked_add(1)
                    .ok_or_else(|| invalid_data("too many concurrent snapshot accumulators"))?,
                Err(fs::TryLockError::Error(e)) => return Err(e),
            }
        };
        let mut result = Self { dir, _lease: lease, count: 0, wide: false };
        for name in ["current.sum", "next.sum"] {
            match fs::remove_file(result.dir.join(name)) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        let dst = result.path();
        let Some(source) = source else {
            write_header_format(&mut File::create(dst)?, &[], None, COMPACT_MAGIC)?;
            return Ok(result);
        };
        let file = File::open(source)?;
        let h = read_header(&file)?;
        if h.n > store.used_slots() || h.n > store.capacity() as u64 {
            return Err(invalid_data("snapshot covers slots outside the checkpoint arena"));
        }
        result.count = h.used.len();
        if h.width == 8 {
            // Convert an old checkpoint only when every actual value fits in u16.
            // This reads a few MiB at a time and never modifies the checkpoint.
            let mut w = BufWriter::with_capacity(1 << 20, File::create(&dst)?);
            write_header_format(&mut w, &h.used, None, COMPACT_MAGIC)?;
            let mut lo = 0;
            while lo < h.n {
                let hi = (lo + IO_SLOTS as u64).min(h.n);
                let values = read_sums(&file, &h, lo, hi)?;
                let compact: Result<Vec<u16>, _> = values.into_iter().map(u16::try_from).collect();
                match compact {
                    Ok(sums) => snapshot::write_payload(&mut w, &sums)?,
                    Err(_) => { result.wide = true; break; }
                }
                lo = hi;
            }
            if !result.wide { w.flush()?; return Ok(result); }
            drop(w);
            fs::remove_file(&dst)?;
        }
        // A subsequent fold replaces the working directory entry; it never
        // writes into this inode. A link can safely outlive checkpoint rotation.
        if fs::hard_link(source, &dst).is_err() { fs::copy(source, dst)?; }
        Ok(result)
    }

    fn path(&self) -> PathBuf { self.dir.join("current.sum") }
    pub fn count(&self) -> usize { self.count }
    pub fn is_wide(&self) -> bool { self.wide }

    pub fn fold(&mut self, store: &Store) -> io::Result<()> {
        let current = self.path();
        let input = File::open(&current)?;
        let header = read_header(&input)?;
        let used = store.used_slots();
        if header.n > used || used > store.capacity() as u64 {
            return Err(invalid_data("snapshot fold is outside the checkpoint arena"));
        }
        let staging = self.dir.join("next.sum");
        let mut wide = self.wide;
        if !wide {
            wide = !compact_fold(store, &input, &header, &staging)?;
        }
        if wide {
            let mut w = BufWriter::with_capacity(1 << 20, File::create(&staging)?);
            write_header(&mut w, &header.used, Some(used))?;
            let mut lo = 0;
            while lo < used {
                let hi = (lo + CHUNK / 4).min(used);
                let mut sums = read_sums(&input, &header, lo, hi)?;
                fold_sums(store, lo, &mut sums)?;
                write_payload(&mut w, &sums)?;
                lo = hi;
            }
            w.flush()?;
        }
        drop(input);
        fs::rename(staging, current)?;
        self.count = header.used.len() + 1;
        self.wide = wide;
        Ok(())
    }

    /// Working folds replace their inode. A checkpoint can pin the current inode
    /// and avoid rewriting the same sum file on the training volume.
    pub fn publish_checkpoint(&self, path: &Path) -> io::Result<()> {
        match fs::hard_link(self.path(), path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => Err(err),
            Err(_) => self.save(path),
        }
    }
    pub fn save(&self, path: &Path) -> io::Result<()> {
        write_snapshot(path, |w| io::copy(&mut File::open(self.path())?, w).map(|_| ()))
    }

    pub fn save_verified(&self, path: &Path) -> io::Result<String> {
        crate::io::verified_file(path, |w| io::copy(&mut File::open(self.path())?, w).map(|_| ()))
    }
}

/// false means an actual cell overflowed. The caller then reruns the same
/// quiescent fold from the untouched input, widening the output to PLSA2.
fn compact_fold(store: &Store, input: &File, h: &Header, target: &Path) -> io::Result<bool> {
    debug_assert_eq!(h.width, 2);
    let used = store.used_slots();
    let mut w = BufWriter::with_capacity(1 << 20, File::create(target)?);
    write_header_format(&mut w, &h.used, Some(used), COMPACT_MAGIC)?;
    let mut lo = 0;
    while lo < used {
        let hi = (lo + CHUNK).min(used);
        let mut sums = vec![0; (hi - lo) as usize];
        let have = (h.n.saturating_sub(lo)).min(hi - lo) as usize;
        snapshot::read_payload(input, h.data_start + lo.min(h.n) * 2, &mut sums[..have])?;
        if !snapshot::fold_compact::<true>(store, lo, &mut sums) { return Ok(false); }
        snapshot::write_payload(&mut w, &sums)?;
        lo = hi;
    }
    w.flush()?;
    Ok(true)
}

impl Drop for DiskSnapshots {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.path());
        let _ = fs::remove_file(self.dir.join("next.sum"));
    }
}
