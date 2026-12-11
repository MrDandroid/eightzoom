//! Bounded-memory I/O copy of pinned upstream6a11d9; binary formats and math retained.
//! Checkpoint format for a `Store`: little-endian, streamed in chunks so saving/loading a
//! several-hundred-GB store needs no extra RAM proportional to it.
//!
//! `PLBP4\0\0\0` magic, u64 infoset count, u64 slot count, then infoset records
//! (table key u64, offset u64, n_actions u8, with_avg u8) in index order, then every slot
//! as i32.

use crate::store::{Slot, Store};
use rayon::prelude::*;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;

const MAGIC: &[u8; 8] = b"PLBP4\0\0\0";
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
    crate::checkpoint_encoding::save(dir,threads,size,store.is_deferred(),|out|write_store(store,out))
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
    w.write_all(MAGIC)?;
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
                    if let Some((k, s)) = store.entry_at(i) {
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
    header[..8].copy_from_slice(MAGIC);
    header[8..16].copy_from_slice(&(rows as u64).to_le_bytes());
    header[16..].copy_from_slice(&store.used_slots().to_le_bytes());
    let (input, _, compressed) = crate::checkpoint_encoding::open_input(reference)?;
    let mut template = BufReader::new(input);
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
            let slot = store.lookup_raw_key(key).ok_or_else(invalid)?;
            let word = &mut seen[slot.offset as usize / 64];
            let bit = 1 << (slot.offset % 64);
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
    if compressed {
        // Drain the authenticated stream before publishing a reference-order copy.
        io::copy(&mut template, &mut io::sink())?;
    }
    write_arena(store, &mut writer)?;
    writer.flush()
}

/// Load a checkpoint into a store with room for `capacity` slots and `max_infosets` index
/// entries (each grown to at least the saved size).
pub fn load(path: &Path, capacity: usize, max_infosets: usize) -> io::Result<Store> {
    load_geometry(path, capacity, max_infosets, false, false, None, &mut || Ok(()))
}

/// Load without growing a caller's explicit arena or index allocation.
pub fn load_with_fixed_geometry(path: &Path, capacity: usize, max_infosets: usize) -> io::Result<Store> {
    load_geometry(path, capacity, max_infosets, true, false, None, &mut || Ok(()))
}

/// Restore V7 to its mutable compact representation from the same native PLBP4 file.
pub fn load_packed(path: &Path, capacity: usize, max_infosets: usize, fixed: bool) -> io::Result<Store> {
    load_geometry(path, capacity, max_infosets, fixed, true, None, &mut || Ok(()))
}

/// Restore immutable PLBP4 input to an empty, file-backed working directory.
/// Stored offsets are preserved for both existing sidecars and future updates.
pub fn load_v7_disk(path: &Path, workdir: &Path) -> io::Result<Store> {
    load_v7_disk_checked(path, workdir, || Ok(()))
}

pub fn load_v7_disk_checked(path: &Path, workdir: &Path, mut guard: impl FnMut() -> io::Result<()>) -> io::Result<Store> {
    load_geometry(path, 0, 0, false, true, Some(workdir), &mut guard)
}

pub fn load_policy(path: &Path, format: &str) -> io::Result<Store> {
    if format == crate::mixed::FORMAT_V7 {
        load_packed(path, 0, 0, false)
    } else {
        load(path, 0, 0)
    }
}

fn load_geometry(path: &Path, capacity: usize, max_infosets: usize, fixed: bool, packed: bool, disk_dir: Option<&Path>,
    guard: &mut dyn FnMut() -> io::Result<()>) -> io::Result<Store> {
    guard()?;
    let (input,logical_len,compressed)=crate::checkpoint_encoding::open_input(path)?;
    let mut r = BufReader::with_capacity(1 << 24, input);
    let mut b8 = [0u8; 8];
    r.read_exact(&mut b8)?;
    if &b8 != MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a PLBP4 blueprint checkpoint"));
    }
    let mut u64r = |r: &mut BufReader<Box<dyn Read>>| -> io::Result<u64> {
        r.read_exact(&mut b8)?;
        Ok(u64::from_le_bytes(b8))
    };
    let n = u64r(&mut r)? as usize;
    let used = u64r(&mut r)? as usize;
    if packed {
        let expected = (n as u64).checked_mul(REC as u64).and_then(|v| v.checked_add(24))
            .and_then(|v| (used as u64).checked_mul(4)?.checked_add(v));
        if expected != Some(logical_len) || n > used || used as u64 > 1u64 << 46 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid V7 checkpoint dimensions"));
        }
    }
    // The index table is `max_infosets × 10/7` entries and training stops allocating at 85% load,
    // so a full checkpoint can hold up to ~1.21 × max_infosets infosets. Only grow the table if the
    // checkpoint would load above 80% (n × 7/8); the old `n × 5/4` sized a 16B-infoset paper
    // checkpoint at 457 GB of index (vs 320 GB in training) and the resume was OOM-killed.
    let create = if packed { Store::with_packed_index } else { Store::with_index };
    let mut st = if let Some(dir) = disk_dir {
        Store::with_disk(dir, n)?
    } else if fixed {
        let table = (max_infosets * 10 / 7).max(16);
        // A complete serial batch can allocate its final entry at the guard threshold.
        if used > capacity || n > (table * 4 / 5 + 1).min(table * 17 / 20) {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "checkpoint exceeds explicit Store geometry"));
        }
        create(capacity, max_infosets)
    } else {
        create(capacity.max(used), max_infosets.max(n * 7 / 8 + 1))
    };
    let mut left = n;
    let mut buf = vec![0u8; SCAN * REC];
    while left > 0 {
        guard()?;
        let k = left.min(SCAN);
        r.read_exact(&mut buf[..k * REC])?;
        st.restore_checkpoint_rows(buf[..k * REC].par_chunks_exact(REC).map(|c| {
            let key = u64::from_le_bytes(c[..8].try_into().unwrap());
            let offset = u64::from_le_bytes(c[8..16].try_into().unwrap());
            if packed && (key & 1 == 0 || !(1..=8).contains(&c[16]) || c[17] > 1
                || offset >= 1u64 << 46 || offset + u64::from(c[16]) * (1 + u64::from(c[17])) > used as u64) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid V7 row in checkpoint"));
            }
            Ok((key, Slot { offset, n_actions: c[16], with_avg: c[17] != 0 }))
        }))?;
        left -= k;
    }
    let mut lo = 0usize;
    let mut bytes = vec![0u8; SLOTS * 4];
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
    if compressed && r.read(&mut b8)? != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData,"trailing decoded checkpoint data"));
    }
    guard()?;
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;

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
