//! Bounded-memory I/O copy of pinned upstream6a11d9; binary formats and math retained.
//! Checkpoint format for a `Store`: little-endian, streamed in chunks. V7 restores
//! temporarily use one bit per used slot while validating the index.
//!
//! `PLBP4\0\0\0` magic, u64 infoset count, u64 slot count, then infoset records
//! (table key u64, offset u64, n_actions u8, with_avg u8) in index order, then every slot
//! as i32. PLBP5 has the same byte length. Bits 46..54 of the stored
//! address preserve the bucket and original hash parity. Zero denotes a
//! legacy row. PLBP4-only readers must reject PLBP5, never strip its tags.

use crate::store::{Slot, Store};
use rayon::prelude::*;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

const MAGIC: &[u8; 8] = b"PLBP4\0\0\0";
pub(crate) const TAGGED_MAGIC: &[u8; 8] = b"PLBP5\0\0\0";
fn magic(store: &Store) -> &'static [u8; 8] {
    if store.tagged() { TAGGED_MAGIC } else { MAGIC }
}
const REC: usize = 18;
const SCAN: usize = 1 << 20;
const SLOTS: usize = 1 << 22;

pub fn save(store: &Store, path: &Path) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    let mut w = BufWriter::with_capacity(1 << 24, File::create(&tmp)?);
    write_store(store, &mut w)?;
    w.flush()?;
    drop(w);
    std::fs::rename(tmp, path)
}

pub fn save_zstd(store: &Store, dir: &Path, threads: usize) -> io::Result<crate::checkpoint_encoding::Encoded> {
    let size=crate::checkpoint_encoding::logical_length(store.infosets() as u64,store.used_slots())?;
    crate::checkpoint_encoding::save(dir,threads,size,|out|write_store(store,out))
}

/// Checkpoint a quiescent resident store without allocating a second store to verify it.
pub fn save_verified(store: &Store, path: &Path) -> io::Result<String> {
    verified_file(path, |w| write_store(store, w))
}

struct DigestWriter {
    file: BufWriter<File>,
    hash: ring::digest::Context,
}
impl Write for DigestWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let n = self.file.write(data)?;
        self.hash.update(&data[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> { self.file.flush() }
}

/// Bind an immutable checkpoint to the bytes supplied by its live encoder, including EOF.
/// A second sequential pass checks the flushed file with bounded scratch memory.
pub(crate) fn verified_file(path: &Path, emit: impl FnOnce(&mut dyn Write) -> io::Result<()>) -> io::Result<String> {
    let tmp = path.with_extension("tmp");
    let mut w = DigestWriter {
        file: BufWriter::with_capacity(1 << 20, File::create_new(&tmp)?),
        hash: ring::digest::Context::new(&ring::digest::SHA256),
    };
    emit(&mut w)?;
    w.flush()?;
    w.file.get_ref().sync_all()?;
    let expected = w.hash.finish();
    drop(w.file);
    verify_bytes(&tmp, expected.as_ref())?;
    std::fs::rename(tmp, path)?;
    Ok(expected.as_ref().iter().map(|b| format!("{b:02x}")).collect())
}

fn verify_bytes(path: &Path, expected: &[u8]) -> io::Result<()> {
    let mut file = File::open(path)?;
    let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 { break; }
        hash.update(&buf[..n]);
    }
    if hash.finish().as_ref() != expected {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "saved checkpoint differs from resident serialization"));
    }
    Ok(())
}

fn write_store(store: &Store, w: &mut (impl Write + ?Sized)) -> io::Result<()> {
    write_index(store, w)?;
    write_arena(store, w)
}

fn write_index(store: &Store, w: &mut (impl Write + ?Sized)) -> io::Result<()> {
    let used = store.used_slots();
    w.write_all(magic(store))?;
    w.write_all(&(store.infosets() as u64).to_le_bytes())?;
    w.write_all(&used.to_le_bytes())?;
    // Each parallel task scans a contiguous index range into its own buffer (no shared
    // lock: one mutex-guarded Vec for all threads ran at ~54 MB/s on 128 threads).
    let mut written = 0u64;
    let mut a = 0;
    while a < store.table_len() {
        let b = (a + SCAN).min(store.table_len());
        let parts: Vec<Vec<u8>> = (a..b)
            .into_par_iter()
            .step_by(1 << 16)
            .map(|lo| {
                let mut buf = Vec::new();
                for i in lo..(lo + (1 << 16)).min(b) {
                    if let Some((k, s)) = store.checkpoint_entry(i) {
                        buf.extend_from_slice(&k.to_le_bytes());
                        buf.extend_from_slice(&s.offset.to_le_bytes());
                        buf.push(s.n_actions);
                        buf.push(s.with_avg as u8);
                    }
                }
                buf
            })
            .collect();
        for p in parts {
            written += (p.len() / REC) as u64;
            w.write_all(&p)?;
        }
        a = b;
    }
    assert_eq!(written, store.infosets() as u64, "store changed during save");
    Ok(())
}

fn write_arena(store: &Store, w: &mut (impl Write + ?Sized)) -> io::Result<()> {
    let used = store.used_slots() as usize;
    if let crate::store::Cells::Packed(arena, _, _) = store.raw(0, used) {
        let mut bytes = vec![0; used.min(SLOTS) * 4];
        for lo in (0..used).step_by(SLOTS) {
            let size = (used - lo).min(SLOTS) * 4;
            bytes[..size].par_chunks_mut(64 * 1024).enumerate().for_each(|(i, chunk)| {
                encode_packed_checkpoint_chunk(arena, lo + i * (64 * 1024 / 4), chunk);
            });
            w.write_all(&bytes[..size])?;
        }
        return Ok(());
    }
    write_arena_scalar(store, w)
}

fn write_arena_scalar(store: &Store, w: &mut (impl Write + ?Sized)) -> io::Result<()> {
    let used = store.used_slots() as usize;
    let mut lo = 0usize;
    while lo < used {
        let hi = (lo + SLOTS).min(used);
        let bytes: Vec<u8> = store.raw(lo as u64, hi - lo).par_iter().flat_map_iter(|x| x.load(Relaxed).to_le_bytes()).collect();
        w.write_all(&bytes)?;
        lo = hi;
    }
    Ok(())
}

fn encode_packed_checkpoint_chunk(arena: &crate::packed_arena::PackedArena, start: usize, bytes: &mut [u8]) {
    // Decode adjacent counters together. read_row handles page boundaries and implicit zeroes.
    let mut cells = [0i32; 512];
    for (i, part) in bytes.chunks_mut(cells.len() * 4).enumerate() {
        let n = part.len() / 4;
        arena.read_row(start + i * cells.len(), &mut cells[..n]);
        for (dest, value) in part.chunks_exact_mut(4).zip(&cells[..n]) {
            dest.copy_from_slice(&value.to_le_bytes());
        }
    }
}

#[cfg(test)]
#[path = "checkpoint_save_probe.rs"]
mod checkpoint_save_probe;

/// The in-memory hash table is restored in parallel, so its physical row order can
/// change without a policy change. For zero-step verification, reproduce only the
/// published key order; infer every slot and value from the freshly exported store.
pub fn save_in_reference_order(store: &Store, reference: &Path, output: &Path) -> io::Result<()> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "reference index differs from exported store");
    let rows = store.infosets();
    let mut header = [0u8; 24];
    header[..8].copy_from_slice(magic(store));
    header[8..16].copy_from_slice(&(rows as u64).to_le_bytes());
    header[16..].copy_from_slice(&store.used_slots().to_le_bytes());
    let mut template = BufReader::new(File::open(reference)?);
    let mut expected = [0; 24];
    template.read_exact(&mut expected)?;
    if header != expected { return Err(invalid()); }
    let mut entries = std::collections::HashMap::new();
    let mut seen = Vec::new();
    if store.is_packed() {
        // Raw-key lookup already exists. One bit per arena offset suffices to prove uniqueness.
        seen.resize((store.used_slots() as usize).div_ceil(64), 0u64);
    } else {
        entries.reserve(rows);
        for i in 0..store.table_len() {
            if let Some((key, slot)) = store.entry_at(i) { entries.insert(key, slot); }
        }
    }
    let mut writer = BufWriter::with_capacity(1 << 20, File::create_new(output)?);
    writer.write_all(&header)?;
    for _ in 0..rows {
        let mut record = [0u8; REC];
        template.read_exact(&mut record)?;
        let key = u64::from_le_bytes(record[..8].try_into().unwrap());
        let slot = if store.is_packed() {
            let encoded = u64::from_le_bytes(record[8..16].try_into().unwrap());
            let slot = store.checkpoint_row(key, encoded >> 46).ok_or_else(invalid)?;
            let offset = slot.offset & crate::store::ADDRESS_MASK;
            let word = &mut seen[offset as usize / 64];
            let bit = 1 << (offset % 64);
            if *word & bit != 0 { return Err(invalid()); }
            *word |= bit;
            slot
        } else { entries.remove(&key).ok_or_else(invalid)? };
        let flags = [slot.n_actions, u8::from(slot.with_avg)];
        if record[8..16] != slot.offset.to_le_bytes() || record[16..] != flags { return Err(invalid()); }
        writer.write_all(&key.to_le_bytes())?;
        writer.write_all(&slot.offset.to_le_bytes())?;
        writer.write_all(&flags)?;
    }
    if !entries.is_empty() {return Err(invalid());}
    write_arena(store, &mut writer)?;
    writer.flush()
}

/// Load a checkpoint into a store with room for `capacity` slots and `max_infosets` index
/// entries (each grown to at least the saved size).
pub fn load(path: &Path, capacity: usize, max_infosets: usize) -> io::Result<Store> {
    let geometry = RestoreGeometry { capacity, max_infosets, ..Default::default() };
    load_geometry(path, None, geometry, &mut || Ok(()))
}

/// Load without growing a caller's explicit arena or index allocation.
pub fn load_with_fixed_geometry(path: &Path, capacity: usize, max_infosets: usize) -> io::Result<Store> {
    let geometry = RestoreGeometry { capacity, max_infosets, fixed: true, ..Default::default() };
    load_geometry(path, None, geometry, &mut || Ok(()))
}

/// Restore either V7 index version to the mutable compact representation.
pub fn load_packed(path: &Path, capacity: usize, max_infosets: usize, fixed: bool) -> io::Result<Store> {
    let geometry = RestoreGeometry { capacity, max_infosets, fixed, packed: true, ..Default::default() };
    load_geometry(path, None, geometry, &mut || Ok(()))
}

/// Restore and verify a V7 payload in one pass against the caller's pinned marker.
pub fn load_packed_verified(path: &Path, marker: &serde_json::Value, capacity: usize,
    max_infosets: usize, fixed: bool) -> io::Result<Store> {
    let geometry = RestoreGeometry { capacity, max_infosets, fixed, packed: true, ..Default::default() };
    load_geometry(path, Some(marker), geometry, &mut || Ok(()))
}

/// Restore into the online layout in one pass using the existing verified
/// decoder. Only physical index placement differs from a fixed resident load.
pub fn load_online_packed(path: &Path, marker: Option<&serde_json::Value>, capacity: usize,
    max_infosets: usize, fixed: bool, mut guard: impl FnMut() -> io::Result<()>) -> io::Result<Store> {
    let geometry = RestoreGeometry { capacity, max_infosets, fixed, packed: true, online: true, disk_dir: None };
    load_geometry(path, marker, geometry, &mut guard)
}

/// Restore an immutable V7 input to an empty, file-backed working directory.
/// Stored offsets are preserved for both existing sidecars and future updates.
pub fn load_v7_disk(path: &Path, workdir: &Path) -> io::Result<Store> {
    load_v7_disk_checked(path, workdir, || Ok(()))
}

pub fn load_v7_disk_checked(path: &Path, workdir: &Path, mut guard: impl FnMut() -> io::Result<()>) -> io::Result<Store> {
    let geometry = RestoreGeometry { packed: true, disk_dir: Some(workdir), ..Default::default() };
    load_geometry(path, None, geometry, &mut guard)
}

pub fn load_v7_disk_verified(path: &Path, marker: &serde_json::Value,
    workdir: &Path, mut guard: impl FnMut() -> io::Result<()>) -> io::Result<Store> {
    let geometry = RestoreGeometry { packed: true, disk_dir: Some(workdir), ..Default::default() };
    load_geometry(path, Some(marker), geometry, &mut guard)
}

pub fn load_policy(path: &Path, format: &str) -> io::Result<Store> {
    if format == crate::mixed::FORMAT_V7 {
        load_packed(path, 0, 0, false)
    } else {
        load(path, 0, 0)
    }
}

/// Peak slot-coverage scratch, excluding the fixed-size streaming buffers.
pub fn range_guard_bytes(slots: u64) -> io::Result<u64> {
    if slots > 1u64 << 46 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "V7 slot count exceeds addressable range"));
    }
    Ok(slots.div_ceil(64) * 8)
}

// Index rows arrive in arbitrary order. Snapshot writers rely on the stronger
// invariant that each used cell belongs to exactly one row, including averages.
struct SlotCoverage(Vec<AtomicU64>);

impl SlotCoverage {
    fn new(used: usize, guard: &mut dyn FnMut() -> io::Result<()>) -> io::Result<Self> {
        let words = usize::try_from(range_guard_bytes(used as u64)? / 8)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "slot bitmap too large"))?;
        let mut bits = Vec::new();
        bits.try_reserve_exact(words)
            .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e))?;
        while bits.len() < words {
            guard()?;
            bits.resize_with((bits.len() + (1 << 23)).min(words), || AtomicU64::new(0));
        }
        if used % 64 != 0 {
            *bits.last_mut().unwrap().get_mut() = u64::MAX << (used % 64);
        }
        Ok(Self(bits))
    }

    // Row sizes are in 1..=16 and the caller has checked both endpoints.
    fn claim(&self, offset: usize, len: usize) -> io::Result<()> {
        let word = offset / 64;
        let shift = offset % 64;
        let mask = (1u64 << len) - 1;
        let overlaps = |i: usize, bits| self.0[i].fetch_or(bits, Relaxed) & bits != 0;
        if overlaps(word, mask << shift)
            || (shift + len > 64 && overlaps(word + 1, mask >> (64 - shift))) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "overlapping V7 checkpoint rows"));
        }
        Ok(())
    }

    fn finish(self) -> io::Result<()> {
        if !self.0.into_par_iter().all(|bits| bits.into_inner() == u64::MAX) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "gap in V7 checkpoint rows"));
        }
        Ok(())
    }
}

#[derive(Default)]
struct RestoreGeometry<'a> {
    capacity: usize,
    max_infosets: usize,
    fixed: bool,
    packed: bool,
    online: bool,
    disk_dir: Option<&'a Path>,
}

fn load_geometry(path: &Path, marker: Option<&serde_json::Value>, geometry: RestoreGeometry<'_>,
    guard: &mut dyn FnMut() -> io::Result<()>) -> io::Result<Store> {
    guard()?;
    crate::checkpoint_encoding::with_input(path, marker, |input, logical_len, manifest| {
        load_stream(input, logical_len, manifest, geometry, guard)
    })
}

fn load_stream(input: &mut dyn Read, logical_len: u64, manifest: Option<&serde_json::Value>,
    geometry: RestoreGeometry<'_>, guard: &mut dyn FnMut() -> io::Result<()>) -> io::Result<Store> {
    let RestoreGeometry { capacity, max_infosets, fixed, packed, online, disk_dir } = geometry;
    let mut r = BufReader::with_capacity(1 << 24, input);
    let mut header = [0u8; 24];
    r.read_exact(&mut header)?;
    let tagged = &header[..8] == TAGGED_MAGIC;
    if !tagged && &header[..8] != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "unknown blueprint checkpoint format"));
    }
    // Read-only clients also need the identity-aware index for PLBP5.
    let packed = packed || tagged;
    let rows = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let slots = u64::from_le_bytes(header[16..24].try_into().unwrap());
    if manifest.is_some_and(|m| m["infosets"].as_u64() != Some(rows) || m["slots"].as_u64() != Some(slots)) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "checkpoint dimensions differ from manifest"));
    }
    let addressable = |v| usize::try_from(v).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "checkpoint exceeds address space"));
    let n = addressable(rows)?;
    let used = addressable(slots)?;
    let check_ranges = packed || manifest.is_some();
    if check_ranges {
        if crate::checkpoint_encoding::logical_length(rows, slots)? != logical_len
            || rows > slots || slots > 1u64 << 46 || slots > rows.saturating_mul(16) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid V7 checkpoint dimensions"));
        }
        if capacity as u64 > 1u64 << 46 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "V7 arena capacity exceeds addressable range"));
        }
    }
    // The index table is `max_infosets × 10/7` entries and training stops allocating at 85% load,
    // so a full checkpoint can hold up to ~1.21 × max_infosets infosets. Only grow the table if the
    // checkpoint would load above 80% (n × 7/8); the old `n × 5/4` sized a 16B-infoset paper
    // checkpoint at 457 GB of index (vs 320 GB in training) and the resume was OOM-killed.
    let create = if online { Store::with_online_packed_index }
        else if packed { Store::with_packed_index } else { Store::with_index };
    let mut st = if let Some(dir) = disk_dir {
        let disk = Store::with_disk(dir, n)?;
        if used > disk.capacity() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "checkpoint exceeds disk store capacity"));
        }
        disk
    } else {
        let overflow = || io::Error::new(io::ErrorKind::InvalidInput, "index capacity overflow");
        let index_rows = if fixed { max_infosets } else {
            max_infosets.max(n.checked_mul(7).ok_or_else(overflow)? / 8 + 1)
        };
        let table = (index_rows.checked_mul(10).ok_or_else(overflow)? / 7).max(16);
        if table > isize::MAX as usize / 16 {
            return Err(overflow());
        }
        // A complete serial batch can allocate its final entry at the guard threshold.
        if fixed && (used > capacity || n > (table * 4 / 5 + 1).min(table * 17 / 20)) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "checkpoint exceeds explicit Store geometry"));
        }
        create(capacity.max(used), index_rows)
    };
    st.set_format(tagged);
    let coverage = check_ranges.then(|| SlotCoverage::new(used, guard)).transpose()?;
    let mut left = n;
    let mut buf = vec![0u8; n.min(SCAN) * REC];
    while left > 0 {
        guard()?;
        let k = left.min(SCAN);
        r.read_exact(&mut buf[..k * REC])?;
        st.restore_checkpoint_rows(buf[..k * REC].par_chunks_exact(REC).map(|c| {
            let key = u64::from_le_bytes(c[..8].try_into().unwrap());
            let encoded = u64::from_le_bytes(c[8..16].try_into().unwrap());
            let offset = encoded & crate::store::ADDRESS_MASK;
            if let Some(bits) = &coverage {
                let len = u64::from(c[16]) * (1 + u64::from(c[17]));
                if key & 1 == 0 || !(1..=8).contains(&c[16]) || c[17] > 1
                    || encoded >> 46 > if tagged { crate::store::MAX_IDENTITY } else { 0 }
                    || offset + len > slots {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid V7 row in checkpoint"));
                }
                bits.claim(offset as usize, len as usize)?;
            }
            Ok((key, Slot { offset: encoded, n_actions: c[16], with_avg: c[17] != 0 }))
        }))?;
        left -= k;
    }
    drop(buf);
    if let Some(bits) = coverage { bits.finish()?; }
    let mut lo = 0usize;
    let mut bytes = vec![0u8; used.min(SLOTS) * 4];
    while lo < used {
        guard()?;
        let hi = (lo + SLOTS).min(used);
        r.read_exact(&mut bytes[..(hi - lo) * 4])?;
        let block = &bytes[..(hi - lo) * 4];
        if packed && disk_dir.is_none() {
            st.restore_packed_bytes(lo, block);
        } else {
            let vals: Vec<i32> = block.par_chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
            st.set_arena_prefix(lo, &vals);
        }
        lo = hi;
    }
    if check_ranges && r.read(&mut [0])? != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData,"trailing decoded checkpoint data"));
    }
    guard()?;
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn online_growth_preserves_parallel_rows_tickets_street_flags_and_restored_policy() {
        use crate::{game::Street, street_stats::StreetStats};
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("v7-online-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(20)
            .build()
            .unwrap();
        let mut st = Store::with_online_packed_index(1000, 5_000);
        let mut stats = StreetStats::for_store(&st, 0, 0).unwrap();
        st.enable_parallel_claims();
        let mut saved = Vec::new();
        for phase in 0..3 {
            let capacity = 33_000 * (phase + 1);
            st.grow_arena(capacity).unwrap();
            stats.grow_arena(capacity).unwrap();
            let keys = 1_500 * (phase + 1);
            pool.install(|| {
                (0..20).into_par_iter().for_each(|thread| {
                    for i in 0..keys {
                        let k = ((i + 17 * thread) % keys) as u64;
                        let (slot, new) = st.try_packed_infoset_status(k, 2, 4, true).unwrap();
                        stats.observe(Street::Flop, slot, new);
                        stats.mark_updated(Street::Flop, slot);
                        st.packed_regret_row(slot, &[1, 0, 3, 2], 0b1111);
                        st.bump_avg(slot, thread % 4);
                    }
                })
            });
            for (k, &offset) in saved.iter().enumerate() {
                assert_eq!(st.lookup(k as u64, 2).unwrap().offset, offset);
            }
            saved = (0..keys)
                .map(|k| st.lookup(k as u64, 2).unwrap().offset)
                .collect();
            assert_eq!(st.infosets(), keys);
            assert_eq!(st.used_slots(), 8 * keys as u64);
            let key = crate::store::infoset_key(phase as u64, 2);
            let plan = st.online_index_plan_for_key(key).unwrap();
            assert_eq!(plan.splits + plan.generations, 1);
            st.grow_online_index(&plan).unwrap();
        }
        let checkpoint = dir.join("blueprint.bin");
        let sidecar = dir.join("v7-street-stats.bin");
        save(&st, &checkpoint).unwrap();
        stats.save(&sidecar, &st, 3).unwrap();
        for view in [
            load_online_packed(&checkpoint, None, 100000, 10000, true, || Ok(())).unwrap(),
            load_packed(&checkpoint, 100000, 10000, true).unwrap(),
        ] {
            assert_eq!(view.infosets(), st.infosets());
            assert_eq!(view.used_slots(), st.used_slots());
            assert_eq!(
                StreetStats::load(&sidecar, &view, 3).unwrap().report(),
                stats.report()
            );
            for (k, &offset) in saved.iter().enumerate() {
                let slot = view.lookup(k as u64, 2).unwrap();
                assert_eq!(slot.offset, offset);
                let rounds = 3 - k as i32 / 1500;
                for (i, expected) in [20, 0, 60, 40].into_iter().enumerate() {
                    assert_eq!(view.regrets(slot).at(i).load(Relaxed), rounds * expected);
                    assert_eq!(view.avg(slot).at(i).load(Relaxed), rounds * 5);
                }
                let mut policy = [0.; 4];
                view.strategy(slot, &mut policy);
                assert_eq!(policy, [1. / 6., 0., 0.5, 1. / 3.]);
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn range_guard_sizes_large_tables_without_allocating_them() {
        for (slots, bytes) in [(0, 0), (1, 8), (64, 8), (65, 16),
                               ((1u64 << 32) + 1, (1u64 << 29) + 8), (1u64 << 46, 1u64 << 43)] {
            assert_eq!(range_guard_bytes(slots).unwrap(), bytes);
        }
        assert!(range_guard_bytes((1u64 << 46) + 1).is_err());
        assert!(range_guard_bytes(u64::MAX).is_err());
    }

    #[test]
    fn verified_v7_restore_binds_raw_bytes_header_and_manifest() {
        use crate::checkpoint_encoding::RAW;
        let root = std::env::temp_dir().join(format!("v7-verified-raw-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join(RAW);
        let source = Store::with_packed_index(40, 16);
        let slot = source.infoset(13, 1, 3, 1, true);
        source.add_regret(slot, 1, 123.0);
        save(&source, &path).unwrap();
        let mut m = serde_json::json!({
            "rules":crate::mixed::FORMAT_V7, "infosets":1, "slots":6,
            "checkpoint_sha256":crate::checkpoint_encoding::sha_file(&path).unwrap()
        });
        let load = |m: &serde_json::Value| load_packed_verified(&path, m, 40, 16, true);
        assert_eq!(load(&m).unwrap().regrets(slot).at(1).load(Relaxed), 123);
        let disk = load_v7_disk_verified(&path, &m, &root.join("disk"), || Ok(())).unwrap();
        assert_eq!(disk.regrets(slot).at(1).load(Relaxed), 123);
        drop(disk);
        assert!(load_packed_verified(&path, &m, 40, usize::MAX, false).is_err());
        m["infosets"] = 2.into();
        assert!(load(&m).is_err());
        m["infosets"] = 1.into();
        m["slots"] = 5.into();
        assert!(load(&m).is_err());
        m["slots"] = 6.into();
        let mut bytes = std::fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(&path, &bytes).unwrap();
        assert!(load(&m).is_err());
        assert!(load_v7_disk_verified(&path, &m, &root.join("corrupt"), || Ok(())).is_err());
        bytes.push(0);
        std::fs::write(&path, &bytes).unwrap();
        m["checkpoint_sha256"] = crate::checkpoint_encoding::sha_file(&path).unwrap().into();
        assert!(load(&m).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg_attr(not(target_os = "linux"), ignore = "requires the Linux zstd decoder")]
    #[test]
    fn verified_zstd_restore_checks_both_hashes_counts_and_exact_eof() {
        use crate::checkpoint_encoding::{self as encoding, COMPRESSED};
        encoding::require_encoder().unwrap();
        let root = std::env::temp_dir().join(format!("v7-verified-zstd-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let path = root.join(COMPRESSED);
        let source = Store::with_packed_index(80, 16);
        for i in 0..3 {
            let slot = source.infoset(13 + i * 2, 1, 4, 1, true);
            source.add_regret(slot, 1, 123.0);
        }
        let encoded = save_zstd(&source, &root, 1).unwrap();
        let m = serde_json::json!({
            "rules":crate::mixed::FORMAT_V7, "infosets":3, "slots":24,
            "checkpoint_encoding":encoding::FORMAT,
            "checkpoint_uncompressed_bytes":encoded.logical_bytes,
            "checkpoint_storage_bytes":encoded.storage_bytes,
            "checkpoint_storage_sha256":encoded.storage_sha,
            "checkpoint_sha256":encoded.logical_sha,
        });
        let load = |m: &serde_json::Value| load_packed_verified(&path, m, 80, 16, true);
        let restored = load(&m).unwrap();
        assert_eq!(restored.infosets(), 3);
        assert_eq!(restored.regrets(restored.lookup(13, 1).unwrap()).at(1).load(Relaxed), 123);
        for key in ["checkpoint_sha256", "checkpoint_storage_sha256"] {
            let mut bad = m.clone();
            bad[key] = "0".repeat(64).into();
            assert!(load(&bad).is_err());
        }
        let mut bad = m.clone();
        bad["checkpoint_storage_bytes"] = (encoded.storage_bytes + 1).into();
        assert!(load(&bad).is_err());
        // Keep the same logical byte length to test header binding independently.
        bad = m.clone();
        bad["infosets"] = 5.into();
        bad["slots"] = 15.into();
        assert!(load(&bad).is_err());
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.pop();
        std::fs::write(&path, bytes).unwrap();
        bad = m.clone();
        bad["checkpoint_storage_bytes"] = (encoded.storage_bytes - 1).into();
        bad["checkpoint_storage_sha256"] = encoding::sha_file(&path).unwrap().into();
        assert!(load(&bad).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn v7_restore_requires_exact_coverage_including_average_cells() {
        let path = std::env::temp_dir().join(format!("v7-slot-coverage-{}.bin", std::process::id()));
        // File order is independent of allocation order. The average portion of
        // the first row straddles the 64-cell word boundary.
        let mut rows = vec![(59u64, 4u8, 1u8), (67, 2, 0), (56, 3, 0)];
        rows.extend((0..7).map(|i| (i * 8, 8, 0)));
        let fixture = |rows: &[(u64, u8, u8)], used: u64| {
            let mut buf = MAGIC.to_vec();
            buf.extend_from_slice(&(rows.len() as u64).to_le_bytes());
            buf.extend_from_slice(&used.to_le_bytes());
            for (i, &(offset, n, avg)) in rows.iter().enumerate() {
                buf.extend_from_slice(&(2 * i as u64 + 1).to_le_bytes());
                buf.extend_from_slice(&offset.to_le_bytes());
                buf.extend_from_slice(&[n, avg]);
            }
            buf.resize(buf.len() + used as usize * 4, 0);
            std::fs::write(&path, buf).unwrap();
            load_packed(&path, 100, 20, true)
        };
        assert_eq!(fixture(&rows, 69).unwrap().used_slots(), 69);
        for (offset, used) in [(66, 69), (63, 69), (59, 69), (67, 70), (68, 70)] {
            rows[1].0 = offset;
            let result = fixture(&rows, used);
            assert!(matches!(result, Err(ref e) if e.kind() == io::ErrorKind::InvalidData),
                "accepted invalid slot coverage with offset={offset} used={used}");
        }
        assert!(fixture(&[], 1).is_err());
        assert_eq!(fixture(&[], 0).unwrap().infosets(), 0);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn v7_restore_checks_offsets_across_index_chunks() {
        let path = std::env::temp_dir().join(format!("v7-multichunk-{}.bin", std::process::id()));
        let count = SCAN + 1;
        let mut bytes = Vec::with_capacity(24 + count * (REC + 4));
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(count as u64).to_le_bytes());
        bytes.extend_from_slice(&(count as u64).to_le_bytes());
        for i in 0..count as u64 {
            let key = i.wrapping_mul(0x9e3779b97f4a7c15) | 1;
            bytes.extend_from_slice(&key.to_le_bytes());
            bytes.extend_from_slice(&i.to_le_bytes());
            bytes.extend_from_slice(&[1, 0]);
        }
        bytes.resize(bytes.len() + count * 4, 0);
        std::fs::write(&path, &bytes).unwrap();
        assert_eq!(load_packed(&path, 0, 0, false).unwrap().infosets(), count);
        // First record of chunk two now reuses the first cell of chunk one.
        let offset = 24 + SCAN * REC + 8;
        bytes[offset..offset + 8].fill(0);
        std::fs::write(&path, bytes).unwrap();
        let error = load_packed(&path, 0, 0, false).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(error.to_string().contains("overlapping"));
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn resident_packed_restore_counts_unique_rows_and_preserves_page_boundaries() {
        let file = std::env::temp_dir().join(format!("packed-page-restore-{}.bin", std::process::id()));
        let n = 4097usize;
        let used = n * 8;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&(n as u64).to_le_bytes());
        bytes.extend_from_slice(&(used as u64).to_le_bytes());
        let key = |i: usize| (i as u64).wrapping_mul(0x9e3779b97f4a7c15) | 1;
        for i in 0..n {
            bytes.extend_from_slice(&key(i).to_le_bytes());
            bytes.extend_from_slice(&((i * 8) as u64).to_le_bytes());
            bytes.extend_from_slice(&[8, 0]);
        }
        let mut values = vec![0i32; used];
        for (i, value) in [(0, -1), (63, -128), (64, 128), (511, -32769), (512, i32::MIN),
                           (32767, i32::MAX), (32768, 32767), (used - 1, -129)] {
            values[i] = value;
        }
        for value in &values { bytes.extend_from_slice(&value.to_le_bytes()); }
        std::fs::write(&file, &bytes).unwrap();
        let store = load_packed(&file, used + 8, n + 32, true).unwrap();
        assert_eq!(store.infosets(), n);
        assert_eq!(store.used_slots(), used as u64);
        for i in 0..n {
            assert_eq!(store.lookup_raw_key(key(i)).unwrap().offset, (i * 8) as u64);
        }
        for (cell, &v) in store.raw(0, used).iter().zip(&values) {
            assert_eq!(cell.load(Relaxed), v);
        }
        let next = store.infoset(75, 7, 2, 1, false);
        assert_eq!(next.offset, used as u64);
        assert_eq!(store.infosets(), n + 1);
        bytes.copy_within(24..32, 24 + (n - 1) * REC);
        std::fs::write(&file, bytes).unwrap();
        let error = load_packed(&file, used + 8, n + 32, true).err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(error.to_string(), "duplicate V7 checkpoint key");
        std::fs::remove_file(file).unwrap();
    }

    #[test]
    fn packed_checkpoint_chunk_preserves_every_signed_cell_and_short_tail() {
        let arena = crate::packed_arena::PackedArena::new(35021);
        for (i, value) in [(0, 1), (511, -128), (512, 32767), (513, -32768),
                           (1023, i32::MAX), (32769, i32::MIN), (35020, 96)] {
            arena.store(i, value);
        }
        for (start, len) in [(0, 35021), (509, 1237), (32768, 0)] {
            let mut bytes = vec![0x5a; len * 4];
            encode_packed_checkpoint_chunk(&arena, start, &mut bytes);
            let expected: Vec<_> = (start..start + len)
                .flat_map(|i| arena.load(i).to_le_bytes()).collect();
            assert_eq!(bytes, expected);
        }
    }

    #[test]
    fn disk_resume_updates_native_counters_and_preserves_offset_for_next_checkpoint() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("v7-disk-resume-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let original = Store::with_packed_index(200, 100);
        let a = original.infoset(135, 4, 3, 169, true);
        let b = original.infoset(383, 1, 2, 200, false);
        original.bump_avg(a, 2);
        original.add_regret(b, 1, -99.);
        let base = dir.join("base.bin");
        let original_digest = save_verified(&original, &base).unwrap();
        let mut phases = 0;
        let stopped = load_v7_disk_checked(&base, &dir.join("interrupted"), || {
            phases += 1;
            if phases == 3 { Err(io::Error::new(io::ErrorKind::Interrupted, "resource guard")) }
            else { Ok(()) }
        });
        assert!(matches!(stopped, Err(ref e) if e.kind() == io::ErrorKind::Interrupted));
        assert_eq!(phases, 3);
        let digest_after_stop = ring::digest::digest(&ring::digest::SHA256, &std::fs::read(&base).unwrap());
        assert_eq!(original_digest, digest_after_stop.as_ref().iter().map(|v| format!("{v:02x}")).collect::<String>());
        let disk = load_v7_disk(&base, &dir.join("working-1")).unwrap();
        assert!(disk.is_disk());
        let same_b = disk.lookup(383, 1).unwrap();
        assert_eq!(same_b.offset, b.offset);
        assert_eq!(disk.avg(a).at(2).load(Relaxed), 1);
        disk.add_regret(same_b, 1, 17.);
        let c = disk.infoset(785, 2, 3, 200, false);
        assert_eq!(c.offset, original.used_slots());
        let continued = dir.join("continued.bin");
        save_verified(&disk, &continued).unwrap();
        drop(disk);
        let restored = load_v7_disk(&continued, &dir.join("working-2")).unwrap();
        assert_eq!(restored.regrets(b).at(1).load(Relaxed), -82);
        assert_eq!(restored.lookup(785, 2).unwrap().offset, c.offset);
        assert_eq!(original.regrets(b).at(1).load(Relaxed), -99);
        drop(restored);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn packed_reader_rejects_corrupt_rows_and_trailing_data() {
        let scratch = std::env::temp_dir().join(format!("v7-packed-reader-{}.bin", std::process::id()));
        let st = Store::with_index(1000, 100);
        for h in [7, 17] { st.infoset(h, 0, 3, 169, true); }
        let mut good = Vec::new();
        write_store(&st, &mut good).unwrap();
        for kind in ["duplicate", "wrong-shape", "overrun", "trailing"] {
            let mut bytes = good.clone();
            match kind {
                "duplicate" => bytes.copy_within(24..32, 24+REC),
                "wrong-shape" => bytes[24+16] = 9,
                "overrun" => bytes[24+8..24+16].fill(255),
                "trailing" => bytes.push(0),
                _ => unreachable!(),
            }
            std::fs::write(&scratch, bytes).unwrap();
            assert_eq!(load_packed(&scratch, 1000, 100, true).err().unwrap().kind(),
                       io::ErrorKind::InvalidData, "{kind}");
        }
        std::fs::remove_file(scratch).unwrap();
    }

    #[test]
    fn resident_checkpoint_matches_native_raw_and_sums_and_rejects_extra_bytes() {
        use crate::wide_snapshot::ResidentSnapshots;
        let st = Store::new(1000);
        let slot = st.infoset(7, 0, 2, 1, false);
        st.add_regret(slot, 0, 30.);
        let mut sums = ResidentSnapshots::load(&st, None).unwrap();
        sums.fold(&st).unwrap();
        let root = std::env::temp_dir().join(format!("zoom8-resident-{}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let raw = root.join("raw.bin");
        let sum = root.join("snapshots.sum");
        let raw_digest = save_verified(&st, &raw).unwrap();
        let sum_digest = sums.save_verified(&sum).unwrap();
        let prev_raw = root.join("reference.bin");
        let prev_sum = root.join("reference.sum");
        save(&st, &prev_raw).unwrap();
        sums.save(&prev_sum).unwrap();
        for (p, reference, digest) in [(&raw, &prev_raw, raw_digest), (&sum, &prev_sum, sum_digest)] {
            let bytes = std::fs::read(reference).unwrap();
            assert_eq!(std::fs::read(p).unwrap(), bytes);
            let expected = ring::digest::digest(&ring::digest::SHA256, &bytes);
            assert_eq!(digest, expected.as_ref().iter().map(|x| format!("{x:02x}")).collect::<String>());
        }
        let restored = load_with_fixed_geometry(&raw, 1000, 500).unwrap();
        assert_eq!(restored.regrets(restored.lookup(7, 0).unwrap()).at(0).load(Relaxed), 30);
        assert_eq!(ResidentSnapshots::load(&restored, Some(&sum)).unwrap().count(), 1);
        let raw_hash = ring::digest::digest(&ring::digest::SHA256, &std::fs::read(&raw).unwrap());
        let mut damaged = File::options().append(true).open(&raw).unwrap();
        damaged.write_all(&[0]).unwrap();
        drop(damaged);
        assert_eq!(verify_bytes(&raw, raw_hash.as_ref()).unwrap_err().kind(), io::ErrorKind::InvalidData);
        for f in [raw, sum, prev_raw, prev_sum] { std::fs::remove_file(f).unwrap(); }
        std::fs::remove_dir(root).unwrap();
    }

    #[test]
    fn roundtrip() {
        let st = Store::new(1000);
        let a = st.infoset(1, 2, 3, 4, true);
        let b = st.infoset(5, 0, 2, 1, false);
        st.add_regret(a, 1, 77.0);
        st.add_regret(b, 0, -5.0);
        st.bump_avg(a, 2);
        let p = std::env::temp_dir().join("plbp_roundtrip.bin");
        save(&st, &p).unwrap();
        let ld = load(&p, 2000, 100).unwrap();
        let a2 = ld.lookup(1, 2).unwrap();
        assert_eq!(ld.regrets(a2).at(1).load(Relaxed), 77);
        assert_eq!(ld.avg(a2).at(2).load(Relaxed), 1);
        assert_eq!(ld.regrets(ld.lookup(5, 0).unwrap()).at(0).load(Relaxed), -5);
        assert_eq!(ld.used_slots(), st.used_slots());
        assert_eq!(ld.infosets(), 2);
        let c = ld.infoset(9, 0, 2, 1, false);
        assert_eq!(c.offset, st.used_slots());
    }
}
