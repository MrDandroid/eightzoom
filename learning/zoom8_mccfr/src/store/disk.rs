//! Disposable file-backed working store. PLBP4, at a joined batch boundary, is
//! the durable state. Offsets are stable from import through the last update.
use super::Slot;
use memmap2::MmapRaw;
use std::fs::OpenOptions;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{OnceLock, RwLock};

const SHARDS: usize = 1024;
const MAX_ENTRIES: usize = 1 << 20;
const PAGE_BYTES: usize = 4 << 20;
const LEAVES: usize = 1024;
pub(super) const LIMIT: usize = 1usize << 44;

fn create_map(path: &Path, bytes: usize) -> io::Result<MmapRaw> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(path)?;
    file.set_len(bytes as u64)?;
    // The path is exclusively created in private, disposable session scratch.
    // It is never truncated, resized, used by another process, or unmapped
    // while a cell handle is live. All accesses to shared bytes are atomic.
    MmapRaw::map_raw(&file)
}

struct Paged {
    dir: PathBuf,
    prefix: String,
    // A page directory, not one heap allocation per training row. Mapping
    // objects stay in their original OnceLock even while other pages grow.
    roots: Box<[OnceLock<Box<[OnceLock<MmapRaw>]>>]>,
    pages: AtomicUsize,
}
impl Paged {
    fn new(dir: &Path, prefix: &str, max_bytes: usize) -> Self {
        let count = max_bytes.div_ceil(PAGE_BYTES * LEAVES);
        Self {
            dir: dir.to_owned(),
            prefix: prefix.into(),
            roots: (0..count).map(|_| OnceLock::new()).collect(),
            pages: 0.into(),
        }
    }
    fn ptr(&self, byte: usize) -> *const u8 {
        let p = byte / PAGE_BYTES;
        let leaf =
            self.roots[p / LEAVES].get_or_init(|| (0..LEAVES).map(|_| OnceLock::new()).collect());
        let map = leaf[p % LEAVES].get_or_init(|| {
            let file = self.dir.join(format!("{}-{p}.bin", self.prefix));
            let map = create_map(&file, PAGE_BYTES)
                .unwrap_or_else(|e| panic!("cannot allocate disk scratch {}: {e}", file.display()));
            self.pages.fetch_add(1, Relaxed);
            map
        });
        unsafe { map.as_ptr().add(byte % PAGE_BYTES) }
    }
}

/// Two-bit street observation flags and page presence use the same bounded pager.
pub(crate) struct DiskWords(Paged);
impl DiskWords {
    pub(crate) fn new(dir: &Path, prefix: &str) -> Self {
        Self(Paged::new(dir, prefix, LIMIT.div_ceil(32) * 8))
    }
    pub(crate) fn at(&self, i: usize) -> &AtomicU64 {
        // PAGE_BYTES and every byte offset are aligned to the atomic width.
        unsafe { &*self.0.ptr(i * 8).cast::<AtomicU64>() }
    }
}

pub struct DiskCells(Paged);
impl DiskCells {
    pub(super) fn at(&self, i: usize) -> &AtomicI32 {
        unsafe { &*self.0.ptr(i * 4).cast::<AtomicI32>() }
    }
    pub(super) fn allocated(&self) -> usize {
        self.0.pages.load(Relaxed) * PAGE_BYTES
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Store;
    use std::collections::BTreeMap;
    use std::sync::{Arc, Barrier};
    fn temp(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "v7-disk-store-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }
    #[test]
    fn atomic_update_visible_across_twenty_threads_and_exportable() {
        let dir = temp("20");
        let store = Store::with_disk(&dir, 0).unwrap();
        let barrier = Arc::new(Barrier::new(20));
        std::thread::scope(|sc| {
            let jobs: Vec<_> = (0..20)
                .map(|_| {
                    let b = Arc::clone(&barrier);
                    let s = &store;
                    sc.spawn(move || {
                        let (slot, first) = s.try_packed_infoset_status(12, 33, 3, true).unwrap();
                        s.regrets(slot).at(0).fetch_add(1, Relaxed);
                        s.avg(slot)
                            .at(2)
                            .try_update(Relaxed, Relaxed, |x| x.checked_add(1))
                            .unwrap();
                        b.wait();
                        assert_eq!(s.regrets(slot).at(0).load(Relaxed), 20);
                        assert_eq!(s.avg(slot).at(2).load(Relaxed), 20);
                        (slot.offset, first)
                    })
                })
                .collect();
            let values: Vec<_> = jobs.into_iter().map(|j| j.join().unwrap()).collect();
            assert!(values.iter().all(|v| v.0 == 0));
            assert_eq!(values.iter().filter(|v| v.1).count(), 1);
        });
        assert!(store.try_packed_infoset_status(12, 33, 2, true).is_none());
        assert_eq!(store.collisions(), 1);
        store.discount(0.5);
        let file = dir.join("out.bin");
        crate::checkpoint_io::save_verified(&store, &file).unwrap();
        let loaded = crate::checkpoint_io::load_packed(&file, 0, 0, false).unwrap();
        let restored = loaded.lookup(12, 33).unwrap();
        assert_eq!(loaded.avg(restored).at(2).load(Relaxed), 10);
        assert_eq!(loaded.regrets(restored).at(0).load(Relaxed), 10);
        drop(store);
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn aliased_keys_with_independent_tags_survive_wrap_and_rollover() {
        let dir = temp("tagged");
        let disk = DiskStore::new(&dir, 0).unwrap();
        // Start probes at the final bucket of the first segment.
        let key = (1u64..).step_by(2).find(|k| DiskStore::parts(*k).1 % 256 == 255).unwrap();
        // Cover all 9 discriminator bits, including zero (legacy checkpoint).
        let rows: Vec<_> = (0..512u64).map(|tag| Slot {
            offset: (tag << 46) | (LIMIT as u64 - 1 - tag),
            n_actions: (tag % 8 + 1) as u8,
            with_avg: tag % 2 == 0,
        }).collect();
        std::thread::scope(|scope| {
            let disk = &disk;
            for chunk in rows.chunks(32) {
                scope.spawn(move || {
                    for &row in chunk {
                        let accept = |s: Slot| s.offset >> 46 == row.offset >> 46;
                        assert_eq!(disk.get_or_insert_matching(key, accept, || row), (row, true));
                        assert_eq!(disk.get_or_insert_matching(key, accept, || panic!("duplicate")), (row, false));
                    }
                });
            }
        });
        assert_eq!(disk.rows.load(Relaxed), 512);
        assert_eq!(disk.max_levels.load(Relaxed), 2);
        for &row in &rows {
            assert_eq!(disk.find_matching(key, |s| s.offset >> 46 == row.offset >> 46), Some(row));
        }
        let mut seen = Vec::new();
        disk.scan(0, disk.table_len(), |k, row| { assert_eq!(k, key); seen.push(row) });
        seen.sort_by_key(|s| s.offset);
        assert_eq!(seen, rows);
        let shard = DiskStore::parts(key).0;
        let mut seen = Vec::new();
        for (base, size) in [(0, 256), (SHARDS * 256, 512)] {
            for i in 0..size {
                if let Some((k, s)) = disk.at(base + shard * size + i) {
                    assert_eq!(k, key);
                    seen.push(s);
                }
            }
        }
        seen.sort_by_key(|s| s.offset);
        assert_eq!(seen, rows);
        drop(disk);
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn shard_overflow_enumerates_exactly_once_and_old_offsets_are_stable() {
        let dir = temp("rollover");
        let disk = DiskStore::new(&dir, 0).unwrap();
        let keys: Vec<_> = (1u64..)
            .step_by(2)
            .filter(|k| DiskStore::parts(*k).0 == 17)
            .take(850)
            .collect();
        for (i, &key) in keys.iter().enumerate() {
            let slot = Slot {
                offset: (i * 3) as u64,
                n_actions: 3,
                with_avg: false,
            };
            assert!(disk.get_or_insert(key, || slot).1);
        }
        assert_eq!(disk.max_levels.load(Relaxed), 3);
        let mut seen = BTreeMap::new();
        disk.scan(0, disk.table_len(), |k, s| {
            assert!(seen.insert(k, s.offset).is_none());
        });
        assert_eq!(seen.len(), keys.len());
        for (i, &key) in keys.iter().enumerate() {
            assert_eq!(seen[&key], (i * 3) as u64);
            assert_eq!(disk.find(key).unwrap().offset, seen[&key]);
            assert!(!disk.get_or_insert(key, || panic!("duplicate")).1);
        }
        drop(disk);
        assert!(DiskStore::new(&dir, 0).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }
}

// 16 bytes/physical bucket: key (nonzero odd), then stable offset and shape.
struct Segment {
    map: MmapRaw,
    entries: usize,
    used: usize,
}
impl Segment {
    fn cell(&self, i: usize, desc: bool) -> &AtomicU64 {
        unsafe {
            &*self
                .map
                .as_ptr()
                .add(16 * i + 8 * usize::from(desc))
                .cast::<AtomicU64>()
        }
    }
    fn lookup_index(&self, key: u64, hash: u64, accept: &impl Fn(Slot) -> bool) -> (usize, bool) {
        let mut i = (hash as usize) % self.entries;
        loop {
            let k = self.cell(i, false).load(Relaxed);
            if k == 0 { return (i, false); }
            if k == key && accept(self.slot(i)) { return (i, true); }
            i += 1;
            if i == self.entries {
                i = 0;
            }
        }
    }
    fn slot(&self, i: usize) -> Slot {
        let v = self.cell(i, true).load(Relaxed);
        Slot {
            offset: v >> 5,
            n_actions: (v & 15) as u8,
            with_avg: v & 16 != 0,
        }
    }
}
type Shard = Vec<Segment>;
pub(super) struct DiskStore {
    pub(super) dir: PathBuf,
    pub(super) cells: DiskCells,
    pub(super) rows: AtomicUsize,
    pub(super) used: AtomicU64,
    pub(super) collisions: AtomicU64,
    index_bytes: AtomicUsize,
    max_levels: AtomicUsize,
    base: usize,
    shards: Vec<RwLock<Shard>>,
}
impl DiskStore {
    pub(super) fn new(dir: &Path, rows: usize) -> io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        if std::fs::read_dir(dir)?.next().is_some() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "disk scratch must be empty",
            ));
        }
        let base = (rows.div_ceil(SHARDS).saturating_mul(10).div_ceil(7))
            .clamp(256, MAX_ENTRIES)
            .next_multiple_of(256);
        Ok(Self {
            dir: dir.into(),
            cells: DiskCells(Paged::new(dir, "cells", LIMIT * 4)),
            used: 0.into(),
            rows: 0.into(),
            collisions: 0.into(),
            index_bytes: 0.into(),
            max_levels: 0.into(),
            base,
            shards: (0..SHARDS).map(|_| RwLock::new(Vec::new())).collect(),
        })
    }
    fn geometry(&self, level: usize) -> usize {
        (self.base << level.min(20)).min(MAX_ENTRIES)
    }
    fn parts(key: u64) -> (usize, u64) {
        let h = (key ^ (key >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let h = (h ^ (h >> 27)).wrapping_mul(0x94d049bb133111eb);
        let h = h ^ (h >> 31);
        (h as usize % SHARDS, h >> 10)
    }
    fn in_shard(shard: &Shard, key: u64, h: u64, accept: &impl Fn(Slot) -> bool) -> Option<Slot> {
        for seg in shard.iter().rev() {
            let (idx, found) = seg.lookup_index(key, h, accept);
            if found {
                return Some(seg.slot(idx));
            }
        }
        None
    }
    pub(super) fn bind_legacy(&self, key: u64, old: Slot, tag: u64) -> bool {
        let (p, h) = Self::parts(key);
        let shard = self.shards[p].write().unwrap();
        for seg in shard.iter().rev() {
            let (idx, found) = seg.lookup_index(key, h, &|s| s == old);
            if found {
                seg.cell(idx, true).fetch_or(tag << 51, Relaxed);
                return true;
            }
        }
        false
    }
    #[cfg(test)]
    pub(super) fn find(&self, key: u64) -> Option<Slot> {
        self.find_matching(key, |_| true)
    }
    pub(super) fn find_matching(&self, key: u64, accept: impl Fn(Slot) -> bool) -> Option<Slot> {
        let (p, h) = Self::parts(key);
        Self::in_shard(&self.shards[p].read().unwrap(), key, h, &accept)
    }
    #[cfg(test)]
    pub(super) fn get_or_insert(&self, key: u64, make: impl FnOnce() -> Slot) -> (Slot, bool) {
        self.get_or_insert_matching(key, |_| true, make)
    }
    pub(super) fn get_or_insert_matching(
        &self,
        key: u64,
        accept: impl Fn(Slot) -> bool,
        make: impl FnOnce() -> Slot,
    ) -> (Slot, bool) {
        assert_ne!(key, 0);
        let (p, h) = Self::parts(key);
        let mut shard = self.shards[p].write().unwrap();
        if let Some(slot) = Self::in_shard(&shard, key, h, &accept) {
            return (slot, false);
        }
        if shard.last().is_none_or(|t| t.used >= t.entries * 4 / 5) {
            let level = shard.len();
            let entries = self.geometry(level);
            let path = self.dir.join(format!("disk-index-{p}-{level}.bin"));
            let map = create_map(&path, entries * 16)
                .unwrap_or_else(|e| panic!("cannot allocate disk index {}: {e}", path.display()));
            shard.push(Segment {
                map,
                entries,
                used: 0,
            });
            self.index_bytes.fetch_add(entries * 16, Relaxed);
            self.max_levels.fetch_max(level + 1, Relaxed);
        }
        let t = shard.last_mut().unwrap();
        let (i, found) = t.lookup_index(key, h, &accept);
        debug_assert!(!found);
        let slot = make();
        // Bits 46..55 discriminate rows with the same primary hash. The low
        // 46 address bits remain subject to the disk arena limit.
        let address = slot.offset & ((1u64 << 46) - 1);
        assert!(address < LIMIT as u64 && slot.offset >> 55 == 0 && (1..=8).contains(&slot.n_actions));
        let desc = (slot.offset << 5) | u64::from(slot.n_actions) | (u64::from(slot.with_avg) << 4);
        t.cell(i, true).store(desc, Relaxed);
        t.cell(i, false).store(key, Relaxed);
        t.used += 1;
        self.rows.fetch_add(1, Relaxed);
        (slot, true)
    }
    pub(super) fn index_bytes(&self) -> usize {
        self.index_bytes.load(Relaxed)
    }
    pub(super) fn table_len(&self) -> usize {
        (0..self.max_levels.load(Relaxed))
            .map(|l| SHARDS * self.geometry(l))
            .sum()
    }
    fn locate(&self, mut i: usize) -> Option<(usize, usize, usize, usize)> {
        for l in 0..self.max_levels.load(Relaxed) {
            let size = self.geometry(l);
            if i < size * SHARDS {
                return Some((l, i / size, i % size, size));
            }
            i -= size * SHARDS;
        }
        None
    }
    pub(super) fn scan(&self, mut a: usize, b: usize, mut f: impl FnMut(u64, Slot)) {
        while a < b {
            let Some((l, p, j, size)) = self.locate(a) else {
                break;
            };
            let end = size.min(j + b - a);
            let lock = self.shards[p].read().unwrap();
            if let Some(t) = lock.get(l) {
                for i in j..end {
                    let key = t.cell(i, false).load(Relaxed);
                    if key != 0 {
                        f(key, t.slot(i));
                    }
                }
            }
            a += end - j;
        }
    }
    pub(super) fn at(&self, i: usize) -> Option<(u64, Slot)> {
        let (l, p, j, _) = self.locate(i)?;
        let lock = self.shards[p].read().unwrap();
        let t = lock.get(l)?;
        let key = t.cell(j, false).load(Relaxed);
        (key != 0).then(|| (key, t.slot(j)))
    }
    pub(super) fn batch_headroom(&self) -> u64 {
        // Headroom for one new segment for EVERY shard plus data/flag pages.
        // The trainer checks this at batch boundaries. Reserve an additional
        // 16 bytes of index bucket per overflow row / 80% load for any shard
        // that could spill multiple times; 1M is larger than observed bursts.
        let possible: usize = self
            .shards
            .iter()
            .map(|s| {
                let s = s.read().unwrap();
                self.geometry(s.len()) * 16
            })
            .sum();
        possible as u64 + (128 << 20)
    }
}
