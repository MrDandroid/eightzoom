//! Isolated short-run overlay. Immutable layers are opened read-only. Every visited
//! row keeps its canonical slot offset for the production street-statistics code.
use super::Slot;
use crate::{compact_disk_index::PilotIndexMap, pilot_values::Values};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufReader, BufWriter, Read, Write},
    path::Path,
    sync::{
        atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering::Relaxed},
        Arc, Mutex, OnceLock,
    },
};

const SHARDS: usize = 256;
const PAGE: usize = 16384;
const MAX_LOCAL: usize = 64 * 1024 * 1024;
const MAGIC: &[u8; 8] = b"V7PDEL01";
fn bad(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
fn width(slot: Slot) -> usize {
    slot.n_actions as usize * (1 + usize::from(slot.with_avg))
}
fn shard(n: u64) -> usize {
    (n.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as usize
}

struct Entry {
    slot: Slot,
    local: usize,
    original: Option<Box<[i32]>>,
}
pub(super) struct Pilot {
    index: PilotIndexMap,
    values: Arc<Values>,
    by_key: Vec<Mutex<HashMap<u64, Entry>>>,
    // Stable arena starts for regrets and (if present) the historical averages.
    by_offset: Vec<Mutex<HashMap<u64, (usize, usize)>>>,
    pages: Vec<OnceLock<Box<[AtomicI32]>>>,
    local_used: AtomicUsize,
    base_rows: u64,
    base_slots: u64,
    pub(super) rows: AtomicU64,
    pub(super) used: AtomicU64,
    pub(super) collisions: AtomicU64,
    queries: AtomicU64,
}
impl Pilot {
    pub(super) fn open(
        path: &Path,
        values: Arc<Values>,
        rows: u64,
        slots: u64,
    ) -> io::Result<Self> {
        Ok(Self {
            index: PilotIndexMap::open(path, rows, slots)?,
            values,
            by_key: (0..SHARDS).map(|_| Default::default()).collect(),
            by_offset: (0..SHARDS).map(|_| Default::default()).collect(),
            pages: (0..MAX_LOCAL / PAGE).map(|_| OnceLock::new()).collect(),
            local_used: 0.into(),
            base_rows: rows,
            base_slots: slots,
            rows: rows.into(),
            used: slots.into(),
            collisions: 0.into(),
            queries: 0.into(),
        })
    }
    pub(super) fn slot_capacity(&self) -> usize {
        self.base_slots as usize * 2 + MAX_LOCAL
    }
    pub(super) fn index_capacity(&self) -> usize {
        self.base_rows as usize * 2 + MAX_LOCAL
    }
    pub(super) fn allocated_arena_bytes(&self) -> usize {
        self.local_used.load(Relaxed).div_ceil(PAGE) * PAGE * 4
    }
    fn local(&self, start: usize, len: usize) -> &[AtomicI32] {
        &self.pages[start / PAGE].get().expect("row initialized")[start % PAGE..start % PAGE + len]
    }
    pub(super) fn cells(&self, offset: u64, len: usize) -> &[AtomicI32] {
        let (start, max) = *self.by_offset[shard(offset)]
            .lock()
            .unwrap()
            .get(&offset)
            .expect("pilot expects a resolved row");
        assert!(len <= max, "pilot cannot scan the full frozen arena");
        self.local(start, len)
    }
    fn insert(&self, slot: Slot, original: Option<Box<[i32]>>, loaded: Option<&[i32]>) -> Entry {
        let n = width(slot);
        // Rows fit inside one stable page, including the second half for average counts.
        let align = |p: usize| {
            if p % PAGE + n > PAGE {
                p.next_multiple_of(PAGE)
            } else {
                p
            }
        };
        let prev = self
            .local_used
            .try_update(Relaxed, Relaxed, |p| {
                (align(p) + n <= MAX_LOCAL).then_some(align(p) + n)
            })
            .expect("short-run pilot memory bound exceeded");
        let start = align(prev);
        self.pages[start / PAGE].get_or_init(|| (0..PAGE).map(|_| AtomicI32::new(0)).collect());
        if let Some(source) = loaded.or(original.as_deref()) {
            assert_eq!(source.len(), n);
            for (dst, &v) in self.local(start, n).iter().zip(source) {
                dst.store(v, Relaxed);
            }
        }
        let bind = |offset, position, len| {
            let prior = self.by_offset[shard(offset)]
                .lock()
                .unwrap()
                .insert(offset, (position, len));
            assert!(prior.is_none(), "duplicate native slot");
        };
        bind(slot.offset, start, n);
        if slot.with_avg {
            let actions = slot.n_actions as usize;
            bind(slot.offset + actions as u64, start + actions, actions);
        }
        Entry {
            slot,
            local: start,
            original,
        }
    }
    fn base(&self, key: u64) -> io::Result<Option<Slot>> {
        Ok(self.index.lookup(key)?.map(|r| Slot {
            offset: r.offset,
            n_actions: r.actions,
            with_avg: r.average,
        }))
    }
    fn original(&self, slot: Slot) -> io::Result<Box<[i32]>> {
        let mut vals = vec![0; width(slot)];
        self.values.read(slot.offset, &mut vals)?;
        Ok(vals.into_boxed_slice())
    }
    pub(super) fn resolve(&self, key: u64, shape: Option<(usize, bool)>) -> Option<(Slot, bool)> {
        self.queries.fetch_add(1, Relaxed);
        let mut map = self.by_key[shard(key)].lock().unwrap();
        let (slot, fresh) = if let Some(existing) = map.get(&key) {
            (existing.slot, false)
        } else {
            let base = self.base(key).expect("reading frozen V7 index failed");
            let (slot, original) = if let Some(slot) = base {
                (
                    slot,
                    Some(
                        self.original(slot)
                            .expect("reading frozen V7 counters failed"),
                    ),
                )
            } else {
                let (n, avg) = shape?;
                assert!((1..=8).contains(&n));
                let offset = self
                    .used
                    .fetch_add((n * (1 + usize::from(avg))) as u64, Relaxed);
                self.rows.fetch_add(1, Relaxed);
                (
                    Slot {
                        offset,
                        n_actions: n as u8,
                        with_avg: avg,
                    },
                    None,
                )
            };
            let entry = self.insert(slot, original, None);
            map.insert(key, entry);
            (slot, base.is_none())
        };
        if let Some((n, a)) = shape {
            if n != slot.n_actions as usize || a != slot.with_avg {
                self.collisions.fetch_add(1, Relaxed);
                return None;
            }
        }
        Some((slot, fresh))
    }
    pub(super) fn metrics(&self) -> Value {
        json!({"row_queries":self.queries.load(Relaxed),"new_rows":self.rows.load(Relaxed)-self.base_rows,
               "new_slots":self.used.load(Relaxed)-self.base_slots,"overlay_allocated_arena":self.allocated_arena_bytes(),
               "touched_rows":self.by_key.iter().map(|m|m.lock().unwrap().len()).sum::<usize>(),
               "frozen_values":self.values.metrics()})
    }
    fn keep(&self, e: &Entry) -> bool {
        e.original.as_ref().is_none_or(|orig| {
            self.local(e.local, width(e.slot))
                .iter()
                .zip(orig.iter())
                .any(|(a, b)| a.load(Relaxed) != *b)
        })
    }
    fn keys(&self) -> Vec<u64> {
        let mut keys = Vec::new();
        for m in &self.by_key {
            for (&k, e) in m.lock().unwrap().iter() {
                if self.keep(e) {
                    keys.push(k)
                }
            }
        }
        keys.sort_unstable();
        keys
    }
    pub(super) fn save(&self, path: &Path) -> io::Result<Value> {
        let keys = self.keys();
        let mut out = BufWriter::with_capacity(1 << 20, File::create_new(path)?);
        out.write_all(MAGIC)?;
        for n in [
            self.base_rows,
            self.base_slots,
            self.rows.load(Relaxed),
            self.used.load(Relaxed),
            keys.len() as u64,
        ] {
            out.write_all(&n.to_le_bytes())?;
        }
        let mut counters = 0u64;
        for &k in &keys {
            let map = self.by_key[shard(k)].lock().unwrap();
            let e = &map[&k];
            out.write_all(&k.to_le_bytes())?;
            out.write_all(&e.slot.offset.to_le_bytes())?;
            out.write_all(&[e.slot.n_actions, u8::from(e.slot.with_avg)])?;
            for v in self.local(e.local, width(e.slot)) {
                out.write_all(&v.load(Relaxed).to_le_bytes())?;
            }
            counters += width(e.slot) as u64;
        }
        out.flush()?;
        out.get_ref().sync_all()?;
        Ok(json!({"rows":keys.len(),"counters":counters,"bytes":out.get_ref().metadata()?.len()}))
    }
    pub(super) fn read_saved(&self, path: &Path, restore: bool) -> io::Result<Value> {
        let mut r = BufReader::with_capacity(1 << 20, File::open(path)?);
        fn readnum(r: &mut impl Read) -> io::Result<u64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        }
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC
            || readnum(&mut r)? != self.base_rows
            || readnum(&mut r)? != self.base_slots
        {
            return Err(bad("incompatible frozen base"));
        }
        let final_rows = readnum(&mut r)?;
        let final_slots = readnum(&mut r)?;
        let n = readnum(&mut r)?;
        if final_rows < self.base_rows
            || final_slots < self.base_slots
            || n > MAX_LOCAL as u64
            || final_slots - self.base_slots > MAX_LOCAL as u64
            || final_rows - self.base_rows > n
        {
            return Err(bad("bad pilot counters"));
        }
        if restore && self.by_key.iter().any(|m| !m.lock().unwrap().is_empty()) {
            return Err(bad("restore requires pristine store"));
        }
        let live_keys = if restore { Vec::new() } else { self.keys() };
        if !restore
            && (self.rows.load(Relaxed) != final_rows
                || self.used.load(Relaxed) != final_slots
                || live_keys.len() as u64 != n)
        {
            return Err(bad("incorrect live delta totals"));
        }
        let mut ext = Vec::new();
        let mut prev = 0u64;
        let mut counters = 0u64;
        for i in 0..n {
            let key = readnum(&mut r)?;
            let offset = readnum(&mut r)?;
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            if key & 1 == 0 || key <= prev || !(1..=8).contains(&b[0]) || b[1] > 1 {
                return Err(bad("invalid delta key/shape"));
            }
            prev = key;
            let slot = Slot {
                offset,
                n_actions: b[0],
                with_avg: b[1] != 0,
            };
            let len = width(slot);
            counters += len as u64;
            if offset
                .checked_add(len as u64)
                .is_none_or(|stop| stop > final_slots)
            {
                return Err(bad("out-of-bounds row"));
            }
            let mut vals = [0i32; 16];
            for v in &mut vals[..len] {
                let mut bytes = [0u8; 4];
                r.read_exact(&mut bytes)?;
                *v = i32::from_le_bytes(bytes);
            }
            if offset >= self.base_slots {
                ext.push((offset, len));
            }
            let mut m = self.by_key[shard(key)].lock().unwrap();
            if restore {
                let base = self.base(key)?;
                let original = if offset < self.base_slots {
                    if base != Some(slot) {
                        return Err(bad("base row shape or offset mismatch"));
                    }
                    Some(self.original(slot)?)
                } else {
                    if base.is_some() {
                        return Err(bad("new row already present in base"));
                    }
                    None
                };
                let e = self.insert(slot, original, Some(&vals[..len]));
                m.insert(key, e);
            } else {
                if live_keys[i as usize] != key {
                    return Err(bad("live delta key mismatch"));
                }
                let e = &m[&key];
                if slot != e.slot
                    || !self
                        .local(e.local, len)
                        .iter()
                        .zip(&vals[..len])
                        .all(|(c, v)| c.load(Relaxed) == *v)
                {
                    return Err(bad("live/restored counter mismatch"));
                }
            }
        }
        if r.read(&mut [0])? != 0 {
            return Err(bad("trailing delta bytes"));
        }
        ext.sort_unstable();
        let mut next = self.base_slots;
        for &(off, len) in &ext {
            if off != next {
                return Err(bad("new row offset gap"));
            }
            next += len as u64;
        }
        if next != final_slots || self.base_rows + ext.len() as u64 != final_rows {
            return Err(bad("new rows/slots do not reconcile"));
        }
        if restore {
            self.used.store(final_slots, Relaxed);
            self.rows.store(final_rows, Relaxed);
        }
        Ok(
            json!({"verified_rows":n,"verified_counters":counters,"new_rows":ext.len(),"new_slots":final_slots-self.base_slots}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compact_disk_index::{CompactIndex, Row};
    #[test]
    fn shares_native_offsets_and_restores_every_dirty_cell() {
        let dir = std::env::temp_dir().join(format!("v7-pilot-store-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let fixture = dir.join("blueprint");
        let frozen = dir.join("arena");
        let idx = dir.join("index");
        let mut b = b"PLBP4\0\0\0".to_vec();
        b.extend(2u64.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        for r in [
            Row {
                key: 3,
                offset: 0,
                actions: 1,
                average: true,
            },
            Row {
                key: 5,
                offset: 2,
                actions: 2,
                average: false,
            },
        ] {
            b.extend(r.plbp4());
        }
        let vals: Vec<u8> = [10i32, 12, 15, 17]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        b.extend(&vals);
        std::fs::write(&fixture, b).unwrap();
        std::fs::write(&frozen, vals).unwrap();
        CompactIndex::build(&fixture, &idx).unwrap();
        let open = || {
            Pilot::open(
                &idx,
                Arc::new(Values::open(&frozen, None, 1 << 20).unwrap()),
                2,
                4,
            )
            .unwrap()
        };
        let first = open();
        let old = first.resolve(3, Some((1, true))).unwrap();
        assert!(!old.1);
        assert_eq!(first.cells(old.0.offset + 1, 1)[0].load(Relaxed), 12);
        std::thread::scope(|scope| {
            for _ in 0..20 {
                scope.spawn(|| {
                    let (s, _) = first.resolve(7, Some((2, false))).unwrap();
                    first.cells(s.offset, 2)[1].fetch_add(1, Relaxed);
                    first.cells(old.0.offset, 1)[0].fetch_add(1, Relaxed);
                });
            }
        });
        assert!(!first.resolve(5, Some((2, false))).unwrap().1);
        assert_eq!(first.resolve(7, Some((2, false))).unwrap().0.offset, 4);
        let f = dir.join("delta");
        let f2 = dir.join("delta2");
        assert_eq!(first.save(&f).unwrap()["rows"], 2);
        first.read_saved(&f, false).unwrap();
        let second = open();
        second.read_saved(&f, true).unwrap();
        assert_eq!(second.cells(0, 2)[0].load(Relaxed), 30);
        assert_eq!(second.cells(4, 2)[1].load(Relaxed), 20);
        assert_eq!(
            second.read_saved(&f, false).unwrap()["verified_counters"],
            4
        );
        second.save(&f2).unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), std::fs::read(&f2).unwrap());
        // A changed live cell must fail verification even if keys/offsets match.
        second.cells(0, 1)[0].fetch_add(1, Relaxed);
        assert!(second.read_saved(&f, false).is_err());
        drop(second);
        drop(first);
        for file in [
            f,
            f2,
            fixture,
            frozen,
            idx.join("records.bin"),
            idx.join("directory.bin"),
            idx.join("complete.bin"),
        ] {
            std::fs::remove_file(file).unwrap();
        }
        std::fs::remove_dir(idx).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}
