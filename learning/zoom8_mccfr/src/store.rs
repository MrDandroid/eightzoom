//! Training rows share the frozen hash and PLBP4 slot layout across both backends.
pub(crate) mod disk;
mod pilot;
use crate::{packed_arena::PackedArena, packed_index::PackedIndex};
use blueprint::store::Store as NativeStore;
pub use blueprint::store::{infoset_key, Slot, REGRET_FLOOR};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering, Ordering::Relaxed};

pub struct Store(Backend);
enum Backend {
    Native(NativeStore),
    Packed(PackedStore),
    Disk(disk::DiskStore),
    Pilot(pilot::Pilot),
}
struct PackedStore {
    index: PackedIndex,
    cells: PackedArena,
    capacity: usize,
    used: AtomicU64,
    rows: AtomicU64,
    collisions: AtomicU64,
    full: AtomicBool,
}

impl Store {
    pub fn with_pilot(
        index_dir: &std::path::Path,
        values: std::sync::Arc<crate::pilot_values::Values>,
        rows: u64,
        slots: u64,
    ) -> std::io::Result<Self> {
        Ok(Self(Backend::Pilot(pilot::Pilot::open(
            index_dir, values, rows, slots,
        )?)))
    }
    fn pilot(&self) -> &pilot::Pilot {
        let Backend::Pilot(pilot) = &self.0 else {
            panic!("requires isolated pilot store")
        };
        pilot
    }
    pub fn pilot_metrics(&self) -> serde_json::Value {
        self.pilot().metrics()
    }
    pub fn pilot_save(&self, file: &std::path::Path) -> std::io::Result<serde_json::Value> {
        self.pilot().save(file)
    }
    pub fn pilot_restore(&self, file: &std::path::Path) -> std::io::Result<serde_json::Value> {
        self.pilot().read_saved(file, true)
    }
    pub fn pilot_verify_saved(&self, file: &std::path::Path) -> std::io::Result<serde_json::Value> {
        self.pilot().read_saved(file, false)
    }
    pub fn with_disk(dir: &std::path::Path, expected_rows: usize) -> std::io::Result<Self> {
        Ok(Self(Backend::Disk(disk::DiskStore::new(
            dir,
            expected_rows,
        )?)))
    }
    pub fn is_disk(&self) -> bool {
        matches!(&self.0, Backend::Disk(_))
    }
    pub fn disk_dir(&self) -> Option<&std::path::Path> {
        if let Backend::Disk(s) = &self.0 {
            Some(&s.dir)
        } else {
            None
        }
    }
    pub fn disk_batch_headroom_bytes(&self) -> u64 {
        if let Backend::Disk(s) = &self.0 {
            s.batch_headroom()
        } else {
            0
        }
    }
    pub fn lookup_raw_key(&self, key: u64) -> Option<Slot> {
        match &self.0 {
            Backend::Disk(s) => s.find(key),
            Backend::Pilot(s) => s.resolve(key, None).map(|(slot, _)| slot),
            Backend::Packed(s) => s.index.find(key),
            Backend::Native(_) => panic!("V7 raw key lookup requires V7 storage"),
        }
    }
    pub fn new(capacity: usize) -> Self {
        Self(Backend::Native(NativeStore::new(capacity)))
    }
    pub fn with_index(capacity: usize, max_infosets: usize) -> Self {
        Self(Backend::Native(NativeStore::with_index(
            capacity,
            max_infosets,
        )))
    }
    pub fn with_packed_index(capacity: usize, max_infosets: usize) -> Self {
        let table = (max_infosets
            .checked_mul(10)
            .expect("index capacity overflow")
            / 7)
        .max(16);
        assert!(capacity as u64 <= 1u64 << 46);
        Self(Backend::Packed(PackedStore {
            index: PackedIndex::new(table),
            cells: PackedArena::new(capacity),
            capacity,
            used: 0.into(),
            rows: 0.into(),
            collisions: 0.into(),
            full: false.into(),
        }))
    }
    pub fn lookup(&self, history: u64, bucket: u32) -> Option<Slot> {
        match &self.0 {
            Backend::Native(s) => s.lookup(history, bucket),
            Backend::Packed(s) => s.index.find(infoset_key(history, bucket)),
            Backend::Disk(s) => s.find(infoset_key(history, bucket)),
            Backend::Pilot(s) => s
                .resolve(infoset_key(history, bucket), None)
                .map(|(slot, _)| slot),
        }
    }
    pub fn infoset(&self, history: u64, bucket: u32, n: usize, buckets: usize, avg: bool) -> Slot {
        self.try_infoset(history, bucket, n, buckets, avg)
            .expect("infoset store full or incompatible")
    }
    pub fn try_infoset(
        &self,
        history: u64,
        bucket: u32,
        n: usize,
        buckets: usize,
        avg: bool,
    ) -> Option<Slot> {
        match &self.0 {
            Backend::Native(s) => s.try_infoset(history, bucket, n, buckets, avg),
            Backend::Packed(_) | Backend::Disk(_) | Backend::Pilot(_) => self
                .try_packed_infoset_status(history, bucket, n, avg)
                .map(|r| r.0),
        }
    }

    /// Only the thread holding the packed-index reservation can allocate the row.
    pub(crate) fn try_packed_infoset_status(
        &self,
        history: u64,
        bucket: u32,
        n: usize,
        avg: bool,
    ) -> Option<(Slot, bool)> {
        if let Backend::Pilot(s) = &self.0 {
            return s.resolve(infoset_key(history, bucket), Some((n, avg)));
        }
        if let Backend::Disk(s) = &self.0 {
            assert!((1..=8).contains(&n));
            let (slot, fresh) = s.get_or_insert(infoset_key(history, bucket), || Slot {
                offset: s
                    .used
                    .fetch_add((n * (1 + usize::from(avg))) as u64, Relaxed),
                n_actions: n as u8,
                with_avg: avg,
            });
            if slot.n_actions as usize != n || slot.with_avg != avg {
                s.collisions.fetch_add(1, Relaxed);
                return None;
            }
            return Some((slot, fresh));
        }
        let Backend::Packed(s) = &self.0 else {
            panic!("V7 row statistics require a packed store")
        };
        let mut inserted = false;
        assert!((1..=8).contains(&n), "outside the frozen V7 menu");
        let len = (n * (1 + usize::from(avg))) as u64;
        let row = s
            .index
            .get_or_insert_with(infoset_key(history, bucket), || {
                if s.rows.load(Relaxed) >= (s.index.capacity() * 17 / 20) as u64 {
                    return None;
                }
                let offset = s
                    .used
                    .try_update(Relaxed, Relaxed, |used| {
                        (used + len <= s.capacity as u64).then_some(used + len)
                    })
                    .ok()?;
                s.rows.fetch_add(1, Relaxed);
                inserted = true;
                Some(Slot {
                    offset,
                    n_actions: n as u8,
                    with_avg: avg,
                })
            });
        match row {
            Some(slot) if slot.n_actions as usize != n || slot.with_avg != avg => {
                s.collisions.fetch_add(1, Relaxed);
                None
            }
            None => {
                s.full.store(true, Relaxed);
                None
            }
            Some(slot) => Some((slot, inserted)),
        }
    }
    pub fn raw(&self, offset: u64, len: usize) -> Cells<'_> {
        match &self.0 {
            Backend::Native(s) => Cells::Native(s.raw(offset, len)),
            Backend::Disk(s) => Cells::Disk(&s.cells, offset as usize, len),
            Backend::Pilot(s) => Cells::Native(s.cells(offset, len)),
            Backend::Packed(s) => {
                let start = usize::try_from(offset).expect("offset exceeds address space");
                assert!(start <= s.capacity && len <= s.capacity - start);
                Cells::Packed(&s.cells, start, len)
            }
        }
    }
    pub fn regrets(&self, s: Slot) -> Cells<'_> {
        self.raw(s.offset, s.n_actions as usize)
    }
    pub fn avg(&self, s: Slot) -> Cells<'_> {
        assert!(s.with_avg);
        self.raw(s.offset + u64::from(s.n_actions), s.n_actions as usize)
    }
    pub fn strategy(&self, slot: Slot, out: &mut [f32]) {
        if let Backend::Native(s) = &self.0 {
            return s.strategy(slot, out);
        }
        let mut sum = 0.;
        for (w, v) in out.iter_mut().zip(self.regrets(slot)) {
            *w = v.load(Relaxed).max(0) as f32;
            sum += *w;
        }
        if sum > 0. {
            for w in out {
                *w /= sum;
            }
        } else {
            out.fill(1. / slot.n_actions as f32);
        }
    }
    pub fn average(&self, slot: Slot, out: &mut [f32]) {
        if let Backend::Native(s) = &self.0 {
            return s.average(slot, out);
        }
        if slot.with_avg {
            let cells = self.avg(slot);
            let sum: i64 = cells.iter().map(|c| i64::from(c.load(Relaxed))).sum();
            if sum > 0 {
                for (w, c) in out.iter_mut().zip(cells) {
                    *w = c.load(Relaxed) as f32 / sum as f32;
                }
                return;
            }
        }
        self.strategy(slot, out);
    }
    pub fn add_regret(&self, slot: Slot, action: usize, delta: f32) {
        if let Backend::Native(s) = &self.0 {
            return s.add_regret(slot, action, delta);
        }
        let cell = self.regrets(slot).at(action);
        let next = (i64::from(cell.load(Relaxed)) + delta.round() as i64)
            .clamp(i64::from(REGRET_FLOOR), i64::from(i32::MAX));
        cell.store(next as i32, Relaxed);
    }
    pub fn bump_avg(&self, slot: Slot, action: usize) {
        if let Backend::Native(s) = &self.0 {
            return s.bump_avg(slot, action);
        }
        let cell = self.avg(slot).at(action);
        if cell.load(Relaxed) < i32::MAX {
            cell.fetch_add(1, Relaxed);
        }
    }
    pub fn discount(&self, d: f64) {
        if let Backend::Native(s) = &self.0 {
            return s.discount(d);
        }
        self.raw(0, self.used_slots() as usize)
            .par_iter()
            .for_each(|c| c.store((c.load(Relaxed) as f64 * d) as i32, Relaxed));
    }
    pub fn capacity(&self) -> usize {
        match &self.0 {
            Backend::Native(s) => s.capacity(),
            Backend::Pilot(s) => s.slot_capacity(),
            Backend::Disk(_) => disk::LIMIT,
            Backend::Packed(s) => s.capacity,
        }
    }
    pub fn index_capacity(&self) -> usize {
        match &self.0 {
            Backend::Native(s) => s.index_capacity(),
            Backend::Pilot(s) => s.index_capacity(),
            Backend::Disk(_) => disk::LIMIT,
            Backend::Packed(s) => s.index.capacity(),
        }
    }
    pub fn table_len(&self) -> usize {
        if let Backend::Disk(s) = &self.0 {
            return s.table_len();
        }
        self.index_capacity()
    }
    pub fn infosets(&self) -> usize {
        match &self.0 {
            Backend::Native(s) => s.infosets(),
            Backend::Disk(s) => s.rows.load(Relaxed),
            Backend::Pilot(s) => s.rows.load(Relaxed) as usize,
            Backend::Packed(s) => s.rows.load(Relaxed) as usize,
        }
    }
    pub fn used_slots(&self) -> u64 {
        match &self.0 {
            Backend::Native(s) => s.used_slots(),
            Backend::Disk(s) => s.used.load(Relaxed),
            Backend::Pilot(s) => s.used.load(Relaxed),
            Backend::Packed(s) => s.used.load(Relaxed),
        }
    }
    pub fn collisions(&self) -> u64 {
        match &self.0 {
            Backend::Native(s) => s.collisions(),
            Backend::Disk(s) => s.collisions.load(Relaxed),
            Backend::Pilot(s) => s.collisions.load(Relaxed),
            Backend::Packed(s) => s.collisions.load(Relaxed),
        }
    }
    pub fn is_full(&self) -> bool {
        match &self.0 {
            Backend::Native(s) => s.is_full(),
            Backend::Disk(_) | Backend::Pilot(_) => false,
            Backend::Packed(s) => s.full.load(Relaxed),
        }
    }
    pub fn is_packed(&self) -> bool {
        matches!(
            self.0,
            Backend::Packed(_) | Backend::Disk(_) | Backend::Pilot(_)
        )
    }
    pub fn allocated_index_bytes(&self) -> usize {
        match &self.0 {
            Backend::Native(s) => s.index_capacity() * 16,
            Backend::Disk(s) => s.index_bytes(),
            Backend::Pilot(_) => 0, // excludes shared read-only mapping and hash-map overhead
            Backend::Packed(s) => s.index.allocated_bytes(),
        }
    }
    pub fn allocated_arena_bytes(&self) -> usize {
        match &self.0 {
            Backend::Native(s) => s.capacity() * 4,
            Backend::Disk(s) => s.cells.allocated(),
            Backend::Pilot(s) => s.allocated_arena_bytes(),
            Backend::Packed(s) => s.cells.allocated_bytes(),
        }
    }
    pub fn logical_storage_bytes(&self) -> usize {
        self.allocated_index_bytes() + self.allocated_arena_bytes()
    }
    pub fn bytes_used(&self) -> u64 {
        match &self.0 {
            Backend::Native(s) => s.bytes_used(),
            Backend::Packed(_) | Backend::Disk(_) | Backend::Pilot(_) => {
                self.logical_storage_bytes() as u64
            }
        }
    }
    pub fn entry_at(&self, i: usize) -> Option<(u64, Slot)> {
        match &self.0 {
            Backend::Native(s) => s.entry_at(i),
            Backend::Disk(s) => s.at(i),
            Backend::Pilot(_) => panic!("short pilot does not scan immutable base"),
            Backend::Packed(s) => s.index.entry_at(i),
        }
    }
    pub fn par_scan(&self, a: usize, b: usize, f: impl Fn(u64, Slot) + Sync + Send) {
        if let Backend::Disk(s) = &self.0 {
            (a..b.min(self.table_len()))
                .into_par_iter()
                .step_by(1 << 14)
                .for_each(|i| s.scan(i, (i + (1 << 14)).min(b), &f));
            return;
        }
        if let Backend::Native(s) = &self.0 {
            return s.par_scan(a, b, f);
        }
        (a..b.min(self.table_len()))
            .into_par_iter()
            .with_min_len(1 << 14)
            .for_each(|i| {
                if let Some((k, s)) = self.entry_at(i) {
                    f(k, s)
                }
            });
    }
    pub fn entries(&self) -> Vec<(u64, Slot)> {
        if let Backend::Native(s) = &self.0 {
            return s.entries();
        }
        let mut rows: Vec<_> = (0..self.table_len())
            .into_par_iter()
            .filter_map(|i| self.entry_at(i))
            .collect();
        rows.par_sort_unstable_by_key(|r| r.1.offset);
        rows
    }
    /// Return false when restoring the same packed key more than once.
    pub(crate) fn restore_row(&self, key: u64, slot: Slot) -> bool {
        match &self.0 {
            Backend::Disk(s) => s.get_or_insert(key, || slot).1,
            Backend::Pilot(_) => panic!("use pilot_restore for overlay"),
            Backend::Native(s) => {
                s.insert_raw(key, slot);
                true
            }
            Backend::Packed(s) => {
                let mut inserted = false;
                s.index.get_or_insert_with(key, || {
                    s.rows.fetch_add(1, Relaxed);
                    inserted = true;
                    Some(slot)
                });
                inserted
            }
        }
    }
    pub fn set_arena_prefix(&self, start: usize, values: &[i32]) {
        match &self.0 {
            Backend::Native(s) => s.set_arena_prefix(start, values),
            Backend::Pilot(_) => panic!("use pilot_restore for overlay"),
            Backend::Disk(s) => {
                for (i, &v) in values.iter().enumerate() {
                    s.cells.at(start + i).store(v, Relaxed);
                }
                s.used.fetch_max((start + values.len()) as u64, Relaxed);
            }
            Backend::Packed(s) => {
                assert!(start <= s.capacity && values.len() <= s.capacity - start);
                values
                    .par_chunks(4096)
                    .enumerate()
                    .for_each(|(part, vals)| {
                        let base = start + part * 4096;
                        for (i, &v) in vals.iter().enumerate() {
                            s.cells.store(base + i, v);
                        }
                    });
                s.used.fetch_max((start + values.len()) as u64, Relaxed);
            }
        }
    }
}

/// A short-lived cell handle; a width change never invalidates the logical address.
#[derive(Clone, Copy)]
pub enum Cell<'a> {
    Native(&'a AtomicI32),
    Packed(&'a PackedArena, usize),
}
impl Cell<'_> {
    pub fn load(self, order: Ordering) -> i32 {
        match self {
            Self::Native(c) => c.load(order),
            Self::Packed(a, i) => a.load(i),
        }
    }
    pub fn store(self, v: i32, order: Ordering) {
        match self {
            Self::Native(c) => c.store(v, order),
            Self::Packed(a, i) => a.store(i, v),
        }
    }
    pub fn fetch_add(self, v: i32, order: Ordering) -> i32 {
        match self {
            Self::Native(c) => c.fetch_add(v, order),
            Self::Packed(a, i) => a.fetch_add(i, v),
        }
    }
    pub fn compare_exchange_weak(
        self,
        expected: i32,
        v: i32,
        ok: Ordering,
        fail: Ordering,
    ) -> Result<i32, i32> {
        match self {
            Self::Native(c) => c.compare_exchange_weak(expected, v, ok, fail),
            Self::Packed(a, i) => a.compare_exchange_weak(i, expected, v),
        }
    }
    pub fn try_update(
        self,
        ok: Ordering,
        fail: Ordering,
        f: impl FnMut(i32) -> Option<i32>,
    ) -> Result<i32, i32> {
        match self {
            Self::Native(cell) => cell.try_update(ok, fail, f),
            Self::Packed(arena, i) => arena.try_update(i, f),
        }
    }
    pub fn swap(self, v: i32, order: Ordering) -> i32 {
        self.try_update(order, Relaxed, |_| Some(v)).unwrap()
    }
}
#[derive(Clone, Copy)]
pub enum Cells<'a> {
    Native(&'a [AtomicI32]),
    Disk(&'a disk::DiskCells, usize, usize),
    Packed(&'a PackedArena, usize, usize),
}
impl<'a> Cells<'a> {
    pub fn len(self) -> usize {
        match self {
            Self::Native(s) => s.len(),
            Self::Disk(_, _, len) => len,
            Self::Packed(_, _, len) => len,
        }
    }
    pub fn at(self, i: usize) -> Cell<'a> {
        match self {
            Self::Native(s) => Cell::Native(&s[i]),
            Self::Disk(d, start, len) => {
                assert!(i < len);
                Cell::Native(d.at(start + i))
            }
            Self::Packed(a, start, len) => {
                assert!(i < len);
                Cell::Packed(a, start + i)
            }
        }
    }
    pub fn iter(self) -> impl ExactSizeIterator<Item = Cell<'a>> {
        (0..self.len()).map(move |i| self.at(i))
    }
    pub fn par_iter(self) -> impl IndexedParallelIterator<Item = Cell<'a>> {
        (0..self.len()).into_par_iter().map(move |i| self.at(i))
    }
}
impl<'a> IntoIterator for Cells<'a> {
    type Item = Cell<'a>;
    type IntoIter = CellsIter<'a>;
    fn into_iter(self) -> Self::IntoIter {
        CellsIter {
            cells: self,
            position: 0,
        }
    }
}
pub struct CellsIter<'a> {
    cells: Cells<'a>,
    position: usize,
}
impl<'a> Iterator for CellsIter<'a> {
    type Item = Cell<'a>;
    fn next(&mut self) -> Option<Self::Item> {
        if self.position == self.cells.len() {
            return None;
        }
        let i = self.position;
        self.position += 1;
        Some(self.cells.at(i))
    }
}
