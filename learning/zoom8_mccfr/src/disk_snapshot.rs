//! Working files are private to this run. The previous sum file stays valid until
//! the complete next fold has been written and renamed. Only checkpoints are durable.
use super::*;
use crate::snapshot;
use std::fs;
use std::path::PathBuf;

const LEGACY_BUFFER_BYTES: u64 = CHUNK * 2;

#[derive(Debug, Default, serde::Serialize)]
pub struct FoldStats {
    pub available_bytes: Option<u64>,
    pub peak_buffer_bytes: u64,
    pub compact_chunks: u64,
    pub wide_chunks: u64,
    pub widened: bool,
}

#[cfg(target_os = "linux")]
#[path = "linux_resources.rs"]
mod linux;

#[cfg(target_os = "linux")]
fn available_memory(dir: &Path) -> Option<u64> {
    // Includes the enclosing cgroup memory limits used by the resource guard.
    linux::resources(dir).ok().map(|(available, _)| available)
}

#[cfg(windows)]
fn available_memory(_: &Path) -> Option<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatus {
        length: u32, load: u32, total_physical: u64, available_physical: u64,
        total_commit: u64, available_commit: u64, total_virtual: u64,
        available_virtual: u64, extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    }
    let mut status = MemoryStatus { length: std::mem::size_of::<MemoryStatus>() as u32, ..Default::default() };
    // SAFETY: Windows fills a correctly sized caller-owned MEMORYSTATUSEX.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0)
        .then(|| status.available_physical.min(status.available_commit).min(status.available_virtual))
}

#[cfg(not(any(target_os = "linux", windows)))]
fn available_memory(_: &Path) -> Option<u64> { None }

fn fold_buffer_budget(legacy: bool, available: Option<u64>) -> u64 {
    match available {
        Some(bytes) if !legacy => {
            // Leave the training guard's system reserve and 16 MiB for codecs. Keep at least
            // three quarters of the remaining headroom for other users and file IO.
            // Even at a stop boundary we must finish the pending fold to save it.
            (bytes.saturating_sub(crate::AVAILABLE_RAM_FLOOR_BYTES + (16 << 20)) / 4).max(1 << 20)
        }
        _ => LEGACY_BUFFER_BYTES,
    }
}

fn allocate_chunk<T: Default + Clone>(remaining: u64, budget: &mut u64) -> io::Result<Vec<T>> {
    let width = std::mem::size_of::<T>() as u64;
    let mut n = remaining.min((*budget / width).max(1)).min(isize::MAX as u64 / width) as usize;
    debug_assert_ne!(n, 0);
    let mut data = Vec::new();
    loop {
        match data.try_reserve_exact(n) {
            Ok(()) => {
                data.resize(n, T::default());
                return Ok(data);
            }
            Err(e) if n <= 1 => return Err(io::Error::other(e)),
            Err(_) => {
                n /= 2;
                *budget = n as u64 * width;
            }
        }
    }
}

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
        self.fold_with_stats(store, false).map(|_| ())
    }

    /// Uses the same frozen strategy at every stripe size. The fixed-size option
    /// reproduces the previous evaluation schedule for controlled timing runs.
    pub fn fold_with_stats(&mut self, store: &Store, legacy_fixed: bool) -> io::Result<FoldStats> {
        let available = available_memory(&self.dir);
        self.fold_with_budget(store, available, fold_buffer_budget(legacy_fixed, available))
    }

    fn fold_with_budget(&mut self, store: &Store, available: Option<u64>, mut budget: u64) -> io::Result<FoldStats> {
        let mut stats = FoldStats { available_bytes: available, ..Default::default() };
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
            wide = !compact_fold(store, &input, &header, &staging, &mut budget, &mut stats)?;
            stats.widened = wide;
        }
        if wide {
            let mut w = BufWriter::with_capacity(1 << 20, File::create(&staging)?);
            write_header(&mut w, &header.used, Some(used))?;
            let mut lo = 0;
            while lo < used {
                let mut sums = allocate_chunk::<u64>(used - lo, &mut budget)?;
                let hi = lo + sums.len() as u64;
                let have = header.n.saturating_sub(lo).min(hi - lo) as usize;
                if have > 0 {
                    read_payload(&input, header.data_start + lo * header.width as u64, &mut sums[..have], header.width)?;
                }
                fold_sums(store, lo, &mut sums)?;
                write_payload(&mut w, &sums)?;
                stats.wide_chunks += 1;
                stats.peak_buffer_bytes = stats.peak_buffer_bytes.max(sums.len() as u64 * 8);
                lo = hi;
            }
            w.flush()?;
        }
        drop(input);
        fs::rename(staging, current)?;
        self.count = header.used.len() + 1;
        self.wide = wide;
        Ok(stats)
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
fn compact_fold(store: &Store, input: &File, h: &Header, target: &Path, budget: &mut u64,
                stats: &mut FoldStats) -> io::Result<bool> {
    debug_assert_eq!(h.width, 2);
    let used = store.used_slots();
    let mut w = BufWriter::with_capacity(1 << 20, File::create(target)?);
    write_header_format(&mut w, &h.used, Some(used), COMPACT_MAGIC)?;
    let mut lo = 0;
    while lo < used {
        let mut sums = allocate_chunk::<u16>(used - lo, budget)?;
        let hi = lo + sums.len() as u64;
        stats.compact_chunks += 1;
        stats.peak_buffer_bytes = stats.peak_buffer_bytes.max(sums.len() as u64 * 2);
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

#[cfg(test)]
mod adaptive_tests {
    use super::*;

    #[test]
    fn v7_ram_reserve_applies_to_fold_buffer() {
        let gib = 1u64 << 30;
        let floor = if cfg!(all(target_os = "linux", feature = "server-ram64")) { 64 * gib } else { 4 * gib };
        assert_eq!(fold_buffer_budget(false, Some(floor)), 1 << 20);
        assert_eq!(fold_buffer_budget(false, Some(floor + (16 << 20) + 4 * gib)), gib);
    }

    #[test]
    fn buffer_scales_with_headroom_and_preserves_legacy_when_requested() {
        let gib = 1u64 << 30;
        assert_eq!(fold_buffer_budget(true, Some(1024 * gib)), 128 << 20);
        assert_eq!(fold_buffer_budget(false, None), 128 << 20);
        assert!(fold_buffer_budget(false, Some(1024 * gib)) >= 30 * gib);
        assert!(fold_buffer_budget(false, Some(5 * gib)) < gib);
        assert!(fold_buffer_budget(false, Some(4 * gib)) <= 1 << 20);
    }

    #[test]
    fn small_stripes_and_single_scan_match_through_growth_and_promotion() {
        let dir = std::env::temp_dir().join(format!("zoom8-fold-stripes-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        fs::create_dir(&dir).unwrap();
        let source = dir.join("source.sum");
        let store = Store::new(128);
        store.infoset(1, 0, 2, 1, true);
        let first = store.infoset(2, 0, 3, 1, false);
        store.add_regret(first, 2, 3.);
        let used = store.used_slots();
        let mut bytes = Vec::new();
        write_header_format(&mut bytes, &vec![used; 257], None, COMPACT_MAGIC).unwrap();
        let mut values = vec![0u16; used as usize];
        values[first.offset as usize + 2] = 65_000;
        snapshot::write_payload(&mut bytes, &values).unwrap();
        fs::write(&source, &bytes).unwrap();
        let mut full = DiskSnapshots::load(&store, Some(&source), &dir).unwrap();
        let mut striped = DiskSnapshots::load(&store, Some(&source), &dir).unwrap();
        let next = store.infoset(3, 0, 3, 1, false);
        store.add_regret(next, 0, 1.);
        store.add_regret(next, 1, 7.);
        for round in 0..4 {
            let a = full.fold_with_budget(&store, None, 1 << 20).unwrap();
            let b = striped.fold_with_budget(&store, None, 8).unwrap();
            assert_eq!(a.widened, round == 2);
            assert_eq!(b.widened, a.widened);
            if round < 3 {
                assert_eq!(a.compact_chunks, 1);
                assert!(b.compact_chunks > 1);
            }
            if round >= 2 {
                assert_eq!(a.wide_chunks, 1);
                assert!(b.wide_chunks > 1);
            }
            assert!(b.peak_buffer_bytes <= 8);
            assert_eq!(fs::read(full.path()).unwrap(), fs::read(striped.path()).unwrap());
        }
        assert_eq!(fs::read(source).unwrap(), bytes);
        drop((full, striped));
        fs::remove_dir_all(dir).unwrap();
    }
}
