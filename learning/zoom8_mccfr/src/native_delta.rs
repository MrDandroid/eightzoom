//! A checkpoint-only view of native PLBP4. The learner keeps its original storage.
use crate::store::{Slot, Store};
use ring::digest::{Context, SHA256};
use serde_json::{json, Value};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{atomic::Ordering::Relaxed, Mutex},
};
use zlib_rs::{compress_slice, decompress_slice, DeflateConfig, InflateConfig, ReturnCode};
const MAGIC: &[u8; 8] = b"V7DIFF01";
const NATIVE: &[u8; 8] = b"PLBP4\0\0\0";
const HEADER: usize = 8 + 4 * 8 + 4 * 32;
const PAGE: usize = 16384; // i32 counters
const ROW_BLOCK: usize = 32768;
const IN_MEMORY_ROWS: u64 = 3_000_000;
const BIN_SLOTS: u64 = 1 << 20;
const IO: usize = 1 << 20;
const END: u64 = u64::MAX;

fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
fn require(test: bool, msg: &str) -> io::Result<()> {
    if test {
        Ok(())
    } else {
        Err(invalid(msg))
    }
}
fn u64_from(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn u32_from(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn hash() -> Context {
    Context::new(&SHA256)
}
fn finish(h: Context) -> [u8; 32] {
    h.finish().as_ref().try_into().unwrap()
}
fn hex(h: &[u8]) -> String {
    h.iter().map(|x| format!("{x:02x}")).collect()
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Size {
    rows: u64,
    slots: u64,
}
impl Size {
    fn read(r: &mut impl Read) -> io::Result<Self> {
        let s = Self {
            rows: u64_from(r)?,
            slots: u64_from(r)?,
        };
        require(
            s.rows <= s.slots && s.slots <= 1u64 << 46 && s.slots <= s.rows * 16,
            "invalid PLBP4 dimensions",
        )?;
        Ok(s)
    }
    fn write(self, w: &mut impl Write) -> io::Result<()> {
        w.write_all(&self.rows.to_le_bytes())?;
        w.write_all(&self.slots.to_le_bytes())
    }
    fn prefix(self) -> Context {
        let mut c = hash();
        c.update(NATIVE);
        c.update(&self.rows.to_le_bytes());
        c.update(&self.slots.to_le_bytes());
        c
    }
    fn bytes_at(self, page: u64) -> usize {
        self.slots
            .saturating_sub(page * PAGE as u64)
            .min(PAGE as u64) as usize
            * 4
    }
}
#[derive(Debug, Clone)]
struct Meta {
    parent: Size,
    end: Size,
    parent_sha: [u8; 32],
    target_sha: [u8; 32],
    arena_sha: [u8; 32],
    added_sha: [u8; 32],
}
impl Meta {
    fn read(r: &mut impl Read) -> io::Result<Self> {
        let mut magic = [0; 8];
        r.read_exact(&mut magic)?;
        require(&magic == MAGIC, "bad delta magic")?;
        let parent = Size::read(r)?;
        let end = Size::read(r)?;
        require(
            parent.rows <= end.rows && parent.slots <= end.slots,
            "delta shrank",
        )?;
        let mut h = [[0; 32]; 4];
        for item in &mut h {
            r.read_exact(item)?;
        }
        Ok(Self {
            parent,
            end,
            parent_sha: h[0],
            target_sha: h[1],
            arena_sha: h[2],
            added_sha: h[3],
        })
    }
    fn write(&self, w: &mut impl Write) -> io::Result<()> {
        w.write_all(MAGIC)?;
        self.parent.write(w)?;
        self.end.write(w)?;
        for h in [
            &self.parent_sha,
            &self.target_sha,
            &self.arena_sha,
            &self.added_sha,
        ] {
            w.write_all(h)?;
        }
        Ok(())
    }
}
struct Layer {
    input: BufReader<File>,
    meta: Meta,
    next: u64,
}
struct Chain {
    base: BufReader<File>,
    size: Size,
    layers: Vec<Layer>,
}
fn encode(src: &[u8], scratch: &mut Vec<u8>) -> io::Result<usize> {
    scratch.resize(zlib_rs::compress_bound(src.len()), 0);
    let (c, status) = compress_slice(scratch, src, DeflateConfig::new(1));
    require(status == ReturnCode::Ok, "compression failed")?;
    Ok(c.len())
}
fn expand<'a>(
    r: &mut impl Read,
    src: &mut Vec<u8>,
    dst: &'a mut [u8],
    stored: usize,
) -> io::Result<&'a [u8]> {
    require(stored > 0 && stored <= dst.len(), "invalid encoded length")?;
    if stored == dst.len() {
        r.read_exact(dst)?;
    } else {
        src.resize(stored, 0);
        r.read_exact(src)?;
        let n = dst.len();
        let (v, s) = decompress_slice(dst, src, InflateConfig::default());
        require(
            s == ReturnCode::Ok && v.len() == n,
            "invalid compressed page",
        )?;
    }
    Ok(dst)
}
#[derive(Clone, Copy)]
struct Row {
    key: u64,
    offset: u64,
    actions: u8,
    avg: bool,
}
impl Row {
    fn bytes(self) -> [u8; 18] {
        let mut b = [0; 18];
        b[..8].copy_from_slice(&self.key.to_le_bytes());
        b[8..16].copy_from_slice(&self.offset.to_le_bytes());
        b[16] = self.actions;
        b[17] = self.avg as u8;
        b
    }
    fn from_bytes(b: &[u8]) -> Self {
        Self {
            key: u64::from_le_bytes(b[..8].try_into().unwrap()),
            offset: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            actions: b[16],
            avg: b[17] != 0,
        }
    }
    fn width(self) -> u64 {
        self.actions as u64 * (1 + u64::from(self.avg))
    }
    fn valid(self) -> bool {
        self.key & 1 == 1 && (1..=8).contains(&self.actions)
    }
}
impl Chain {
    fn open(path: &Path, deltas: &[PathBuf]) -> io::Result<Self> {
        let mut base = BufReader::with_capacity(IO, File::open(path)?);
        let mut magic = [0; 8];
        base.read_exact(&mut magic)?;
        require(&magic == NATIVE, "bad PLBP4 signature")?;
        let size = Size::read(&mut base)?;
        require(
            base.get_ref().metadata()?.len() == 24 + 18 * size.rows + 4 * size.slots,
            "bad PLBP4 file length",
        )?;
        let mut layers = vec![];
        let mut head = size;
        let mut prev = None;
        for path in deltas {
            let mut input = BufReader::with_capacity(IO, File::open(path)?);
            let meta = Meta::read(&mut input)?;
            require(
                meta.parent == head && prev.is_none_or(|p| p == meta.parent_sha),
                "inconsistent ancestry",
            )?;
            head = meta.end;
            prev = Some(meta.target_sha);
            layers.push(Layer {
                input,
                meta,
                next: END,
            });
        }
        Ok(Self { base, size, layers })
    }
    fn end(&self) -> Size {
        self.layers.last().map_or(self.size, |x| x.meta.end)
    }
    fn contexts(&self) -> Vec<Context> {
        std::iter::once(self.size)
            .chain(self.layers.iter().map(|x| x.meta.end))
            .map(Size::prefix)
            .collect()
    }
    fn index(&mut self, contexts: &mut [Context], writer: &mut impl Write) -> io::Result<()> {
        // Each native row is 18 bytes, including key, slot and action shape.
        let mut buffer = vec![0u8; IO / 18 * 18];
        let mut left = self.size.rows * 18;
        while left > 0 {
            let n = left.min(buffer.len() as u64) as usize;
            self.base.read_exact(&mut buffer[..n])?;
            for ctx in contexts.iter_mut() {
                ctx.update(&buffer[..n]);
            }
            writer.write_all(&buffer[..n])?;
            left -= n as u64;
        }
        let mut enc = Vec::new();
        let mut decoded = vec![0; 9 * ROW_BLOCK];
        let mut native = Vec::with_capacity(18 * ROW_BLOCK);
        for (i, l) in self.layers.iter_mut().enumerate() {
            let mut nrows = l.meta.end.rows - l.meta.parent.rows;
            let mut offset = l.meta.parent.slots;
            let mut digest = hash();
            while nrows > 0 {
                let n = u32_from(&mut l.input)? as usize;
                require(
                    n > 0 && n <= ROW_BLOCK && n as u64 <= nrows,
                    "invalid new row block count",
                )?;
                let size = u32_from(&mut l.input)? as usize;
                let records = expand(&mut l.input, &mut enc, &mut decoded[..n * 9], size)?;
                native.clear();
                for k in 0..n {
                    let shape = records[n * 8 + k];
                    let row = Row {
                        key: u64::from_le_bytes(records[8 * k..8 * k + 8].try_into().unwrap()),
                        offset,
                        actions: 1 + (shape >> 1),
                        avg: shape & 1 != 0,
                    };
                    require(row.valid(), "invalid new row")?;
                    offset += row.width();
                    native.extend(row.bytes());
                }
                nrows -= n as u64;
                digest.update(&native);
                writer.write_all(&native)?;
                for c in &mut contexts[i + 1..] {
                    c.update(&native);
                }
            }
            require(
                offset == l.meta.end.slots && finish(digest) == l.meta.added_sha,
                "new index rows do not reconcile",
            )?;
            l.next = u64_from(&mut l.input)?;
        }
        Ok(())
    }
    fn arena(
        &mut self,
        contexts: &mut [Context],
        end_slots: u64,
        mut page: impl FnMut(u64, &[u8], &mut [Context]) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut data = vec![0u8; 4 * PAGE];
        let mut scratch = vec![0u8; 4 * PAGE];
        let mut enc = Vec::new();
        let mut digest: Vec<Context> = self.layers.iter().map(|_| hash()).collect();
        for i in 0..end_slots.div_ceil(PAGE as u64) {
            data.fill(0);
            let n = self.size.bytes_at(i);
            self.base.read_exact(&mut data[..n])?;
            contexts[0].update(&data[..n]);
            for (k, l) in self.layers.iter_mut().enumerate() {
                let len = l.meta.end.bytes_at(i);
                if l.next == i {
                    require(len > 0, "patch beyond used arena")?;
                    let mut mode = [0];
                    l.input.read_exact(&mut mode)?;
                    let stored = u32_from(&mut l.input)? as usize;
                    if mode[0] == 1 {
                        require(
                            stored > 0 && stored % 6 == 0 && stored <= len,
                            "invalid sparse patch length",
                        )?;
                        l.input.read_exact(&mut scratch[..stored])?;
                        let mut prev = None;
                        for cell in scratch[..stored].chunks_exact(6) {
                            let pos =
                                u16::from_le_bytes(cell[..2].try_into().unwrap()) as usize * 4;
                            require(
                                pos + 4 <= len && prev.is_none_or(|p| pos > p),
                                "invalid sparse slot",
                            )?;
                            prev = Some(pos);
                            for (a, b) in data[pos..pos + 4].iter_mut().zip(&cell[2..]) {
                                *a ^= b;
                            }
                        }
                    } else if mode[0] == 2 {
                        expand(&mut l.input, &mut enc, &mut scratch[..len], stored)?;
                        for (a, b) in data[..len].iter_mut().zip(&scratch[..len]) {
                            *a ^= b;
                        }
                    } else {
                        return Err(invalid("bad delta page type"));
                    }
                    l.next = u64_from(&mut l.input)?;
                    require(l.next > i, "duplicate or unordered delta page")?;
                }
                digest[k].update(&data[..len]);
                contexts[k + 1].update(&data[..len]);
            }
            let len = ((end_slots - i * PAGE as u64).min(PAGE as u64) * 4) as usize;
            page(i, &data[..len], contexts)?;
        }
        for (l, d) in self.layers.iter_mut().zip(digest) {
            require(
                l.next == END && l.input.read(&mut [0])? == 0 && finish(d) == l.meta.arena_sha,
                "bad chain arena data",
            )?;
        }
        Ok(())
    }
    fn verify_digests(&self, done: &[[u8; 32]]) -> io::Result<()> {
        for (i, l) in self.layers.iter().enumerate() {
            require(
                done[i] == l.meta.parent_sha && done[i + 1] == l.meta.target_sha,
                "checkpoint content digest mismatch",
            )?;
        }
        Ok(())
    }
}

struct Bins {
    dir: PathBuf,
    files: std::collections::BTreeMap<u64, PathBuf>,
}
impl Drop for Bins {
    fn drop(&mut self) {
        for p in self.files.values() {
            let _ = fs::remove_file(p);
        }
        let _ = fs::remove_dir(&self.dir);
    }
}
fn ordered_new_rows(
    store: &Store,
    parent: Size,
    target: Size,
    out: &Path,
    mut consume: impl FnMut(&[Row]) -> io::Result<()>,
) -> io::Result<()> {
    let count = target.rows - parent.rows;
    if count == 0 {
        return Ok(());
    }
    let mut small = Vec::with_capacity(count.min(IN_MEMORY_ROWS) as usize);
    let mut bins = if count > IN_MEMORY_ROWS {
        let p = out.with_added_extension("new-rows-work");
        fs::create_dir(&p)?;
        Some(Bins {
            dir: p,
            files: Default::default(),
        })
    } else {
        None
    };
    for start in (0..store.table_len()).step_by(1 << 22) {
        let rows = Mutex::new(Vec::new());
        store.par_scan(
            start,
            (start + (1 << 22)).min(store.table_len()),
            |key, slot: Slot| {
                if slot.offset >= parent.slots {
                    rows.lock().unwrap().push(Row {
                        key,
                        offset: slot.offset,
                        actions: slot.n_actions,
                        avg: slot.with_avg,
                    });
                }
            },
        );
        let mut rows = rows.into_inner().unwrap();
        if let Some(b) = bins.as_mut() {
            rows.sort_unstable_by_key(|r| r.offset);
            for col in rows.chunk_by(|a, c| {
                (a.offset - parent.slots) / BIN_SLOTS == (c.offset - parent.slots) / BIN_SLOTS
            }) {
                let id = (col[0].offset - parent.slots) / BIN_SLOTS;
                let path = b
                    .files
                    .entry(id)
                    .or_insert_with(|| b.dir.join(format!("{id}.bin")));
                let mut f =
                    BufWriter::new(OpenOptions::new().append(true).create(true).open(path)?);
                for r in col {
                    f.write_all(&r.bytes())?;
                }
                f.flush()?;
            }
        } else {
            small.extend(rows);
        }
    }
    let mut emit = |rows: &mut Vec<Row>| -> io::Result<()> {
        rows.sort_unstable_by_key(|r| r.offset);
        for part in rows.chunks(ROW_BLOCK) {
            consume(part)?;
        }
        Ok(())
    };
    if let Some(b) = bins.as_ref() {
        for p in b.files.values() {
            let data = fs::read(p)?;
            require(
                data.len() % 18 == 0 && data.len() / 18 <= BIN_SLOTS as usize,
                "bad new-row staging bin",
            )?;
            let mut rows = data.chunks_exact(18).map(Row::from_bytes).collect();
            emit(&mut rows)?;
        }
    } else {
        emit(&mut small)?;
    }
    Ok(())
}

struct Stage {
    path: PathBuf,
}
impl Stage {
    fn create(target: &Path) -> io::Result<(Self, BufWriter<File>)> {
        require(!target.try_exists()?, "target already exists")?;
        let path = target.with_added_extension("partial");
        let f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        Ok((Self { path }, BufWriter::with_capacity(IO, f)))
    }
    fn publish(&self, target: &Path, mut out: BufWriter<File>) -> io::Result<()> {
        out.flush()?;
        out.get_ref().sync_all()?;
        drop(out);
        // Do not overwrite another writer's checkpoint or a pre-existing reference.
        fs::hard_link(&self.path, target)?;
        Ok(())
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub fn save(
    store: &Store,
    base_plbp: &Path,
    prior_deltas: &[PathBuf],
    target_delta: &Path,
) -> io::Result<Value> {
    save_impl(store, base_plbp, prior_deltas, target_delta, false)
}

pub(crate) fn save_checked(
    store: &Store,
    base: &Path,
    prior: &[PathBuf],
    target: &Path,
) -> io::Result<Value> {
    save_impl(store, base, prior, target, true)
}

pub(crate) struct VerifyRows<'a>(pub &'a Store);
impl Write for VerifyRows<'_> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        use rayon::prelude::*;
        require(data.len() % 18 == 0, "invalid native row alignment")?;
        data.par_chunks(18 * 512).try_for_each(|part| {
            for row in part.chunks_exact(18).map(Row::from_bytes) {
                require(
                    self.0.lookup_raw_key(row.key).is_some_and(|s| {
                        s.offset == row.offset
                            && s.n_actions == row.actions
                            && s.with_avg == row.avg
                    }),
                    "native and live index disagree on key, shape or offset",
                )?;
            }
            Ok::<(), io::Error>(())
        })?;
        Ok(data.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn save_impl(
    store: &Store,
    base_plbp: &Path,
    prior_deltas: &[PathBuf],
    target_delta: &Path,
    check_inherited: bool,
) -> io::Result<Value> {
    let mut chain = Chain::open(base_plbp, prior_deltas)?;
    let parent = chain.end();
    let target = Size {
        rows: store.infosets() as u64,
        slots: store.used_slots(),
    };
    require(
        target.rows >= parent.rows && target.slots >= parent.slots,
        "native store predates parent",
    )?;
    let (stage, mut out) = Stage::create(target_delta)?;
    out.write_all(&[0; HEADER])?;
    let mut contexts = chain.contexts();
    contexts.push(target.prefix());
    if check_inherited {
        chain.index(&mut contexts, &mut VerifyRows(store))?;
    } else {
        chain.index(&mut contexts, &mut io::sink())?;
    }
    let mut added_ctx = hash();
    let mut encoded = Vec::new();
    let mut records = Vec::new();
    let mut sequence = Vec::new();
    let mut next_slot = parent.slots;
    let mut rows = 0u64;
    ordered_new_rows(store, parent, target, target_delta, |part| {
        records.clear();
        sequence.clear();
        for &row in part {
            require(
                row.offset == next_slot && row.valid(),
                "new native rows overlap or leave a gap",
            )?;
            next_slot += row.width();
            rows += 1;
            records.extend(row.key.to_le_bytes());
            sequence.extend(row.bytes());
        }
        for row in part {
            records.push((row.actions - 1) * 2 + u8::from(row.avg));
        }
        added_ctx.update(&sequence);
        contexts.last_mut().unwrap().update(&sequence);
        let n = encode(&records, &mut encoded)?;
        let payload = if n < records.len() {
            &encoded[..n]
        } else {
            &records
        };
        out.write_all(&(part.len() as u32).to_le_bytes())?;
        out.write_all(&(payload.len() as u32).to_le_bytes())?;
        out.write_all(payload)
    })?;
    require(
        next_slot == target.slots && rows == target.rows - parent.rows,
        "new index coverage incomplete",
    )?;
    out.flush()?;
    let row_section = out.stream_position()? - HEADER as u64;
    let mut arena = hash();
    let mut actual = vec![0u8; PAGE * 4];
    let mut xor = vec![0u8; PAGE * 4];
    let mut sparse = Vec::new();
    let mut changed_pages = 0;
    let mut changed_existing = 0u64;
    let mut appended_nonzero = 0u64;
    chain.arena(&mut contexts, target.slots, |page, parent_bytes, ctx| {
        let n = parent_bytes.len();
        let start = page * PAGE as u64;
        let a = store.raw(start, n / 4);
        for (i, bytes) in actual[..n].chunks_exact_mut(4).enumerate() {
            bytes.copy_from_slice(&a.at(i).load(Relaxed).to_le_bytes());
        }
        arena.update(&actual[..n]);
        ctx.last_mut().unwrap().update(&actual[..n]);
        if actual[..n] == *parent_bytes {
            return Ok(());
        }
        changed_pages += 1;
        sparse.clear();
        for i in 0..n {
            xor[i] = actual[i] ^ parent_bytes[i];
        }
        for (j, d) in xor[..n].chunks_exact(4).enumerate() {
            if d != [0, 0, 0, 0] {
                if start + (j as u64) < parent.slots {
                    changed_existing += 1;
                } else {
                    appended_nonzero += 1;
                }
                if sparse.len() <= n {
                    sparse.extend((j as u16).to_le_bytes());
                    sparse.extend(d);
                }
            }
        }
        // For very few modifications the literal offset/value pairs beat a padded frame.
        let (mode, payload) = if sparse.len() <= 12 && sparse.len() <= n {
            (1, sparse.as_slice())
        } else {
            let bytes = encode(&xor[..n], &mut encoded)?;
            if sparse.len() <= bytes.min(n) {
                (1, sparse.as_slice())
            } else if bytes < n {
                (2, &encoded[..bytes])
            } else {
                (2, &xor[..n])
            }
        };
        out.write_all(&page.to_le_bytes())?;
        out.write_all(&[mode])?;
        out.write_all(&(payload.len() as u32).to_le_bytes())?;
        out.write_all(payload)
    })?;
    out.write_all(&END.to_le_bytes())?;
    let done: Vec<_> = contexts.into_iter().map(finish).collect();
    chain.verify_digests(&done)?;
    let meta = Meta {
        parent,
        end: target,
        parent_sha: done[done.len() - 2],
        target_sha: *done.last().unwrap(),
        arena_sha: finish(arena),
        added_sha: finish(added_ctx),
    };
    out.flush()?;
    let length = out.stream_position()?;
    out.seek(SeekFrom::Start(0))?;
    meta.write(&mut out)?;
    stage.publish(target_delta, out)?;
    Ok(
        json!({"blueprint_sha256":hex(&meta.target_sha),"parent_blueprint_sha256":hex(&meta.parent_sha),"arena_sha256":hex(&meta.arena_sha),
 "new_index_sha256":hex(&meta.added_sha),"new_rows":rows,"parent_rows":parent.rows,"rows":target.rows,"slots":target.slots,"new_slots":target.slots-parent.slots,
 "changed_existing_counters":changed_existing,"new_nonzero_counters":appended_nonzero,"changed_pages":changed_pages,
 "new_index_bytes":row_section,"arena_patch_bytes":length-row_section-HEADER as u64,"delta_bytes":length}),
    )
}

pub fn materialize(base_plbp: &Path, deltas: &[PathBuf], out_plbp: &Path) -> io::Result<Value> {
    let mut chain = Chain::open(base_plbp, deltas)?;
    let size = chain.end();
    let mut contexts = chain.contexts();
    let (stage, mut writer) = Stage::create(out_plbp)?;
    writer.write_all(NATIVE)?;
    size.write(&mut writer)?;
    chain.index(&mut contexts, &mut writer)?;
    let mut arena = hash();
    chain.arena(&mut contexts, size.slots, |_, data, _| {
        arena.update(data);
        writer.write_all(data)
    })?;
    let done: Vec<_> = contexts.into_iter().map(finish).collect();
    chain.verify_digests(&done)?;
    let sha = hex(done.last().unwrap());
    stage.publish(out_plbp, writer)?;
    Ok(
        json!({"blueprint_sha256":sha,"arena_sha256":hex(&finish(arena)),"rows":size.rows,"slots":size.slots,"delta_count":deltas.len(),
 "new_index_sha256":chain.layers.last().map(|l|hex(&l.meta.added_sha))}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint_io;
    #[test]
    fn one_and_two_cell_terminal_pages_rematerialize() {
        let d =
            std::env::temp_dir().join(format!("v7-native-delta-small-tail-{}", std::process::id()));
        fs::create_dir(&d).unwrap();
        let base = d.join("base");
        let a = d.join("a");
        let b = d.join("b");
        let store = Store::with_packed_index(32, 32);
        let first = store.infoset(1, 0, 1, 169, false);
        checkpoint_io::save(&store, &base).unwrap();
        store.raw(first.offset, 1).at(0).store(817, Relaxed);
        save(&store, &base, &[], &a).unwrap();
        materialize(&base, std::slice::from_ref(&a), &d.join("first")).unwrap();
        let second = store.infoset(2, 0, 1, 169, false);
        store.raw(first.offset, 1).at(0).store(-111, Relaxed);
        store.raw(second.offset, 1).at(0).store(222, Relaxed);
        let expected = save(&store, &base, std::slice::from_ref(&a), &b).unwrap();
        let rebuilt = materialize(&base, &[a, b], &d.join("second")).unwrap();
        assert_eq!(expected["arena_sha256"], rebuilt["arena_sha256"]);
        for f in fs::read_dir(&d).unwrap() {
            fs::remove_file(f.unwrap().path()).unwrap();
        }
        fs::remove_dir(d).unwrap();
    }
    #[test]
    fn incompressible_full_row_and_arena_blocks_roundtrip() {
        let mut rng = 0x6a7a060611u64;
        for size in [ROW_BLOCK * 9, PAGE * 4] {
            let mut input = vec![0; size];
            for chunk in input.chunks_mut(8) {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                chunk.copy_from_slice(&rng.to_le_bytes()[..chunk.len()]);
            }
            let mut encoded = Vec::new();
            let n = encode(&input, &mut encoded).unwrap();
            let mut target = vec![0; size];
            let mut payload = if n < size { &encoded[..n] } else { &input };
            let stored = payload.len();
            let mut scratch = Vec::new();
            assert_eq!(
                expand(&mut payload, &mut scratch, &mut target, stored).unwrap(),
                input
            );
        }
    }
    #[test]
    fn two_seals_only_encode_new_rows_and_actual_changes() {
        let d = std::env::temp_dir().join(format!(
            "v7-native-delta-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&d).unwrap();
        let f = |p: &str| d.join(p);
        let store = Store::with_packed_index(30000, 65536);
        let a = store.infoset(123, 42, 3, 169, true);
        let b = store.infoset(345, 23, 7, 169, false);
        store.raw(a.offset, 1).at(0).store(-17, Relaxed);
        checkpoint_io::save(&store, &f("base")).unwrap();
        let da = f("da");
        let db = f("db");
        let rebuilt = f("actual");
        store.raw(a.offset, 1).at(0).store(91, Relaxed);
        let c = store.infoset(812, 5, 4, 200, false);
        store.raw(c.offset + 2, 1).at(0).store(-423, Relaxed);
        let m1 = save(&store, &f("base"), &[], &da).unwrap();
        assert_eq!(m1["changed_existing_counters"], 1);
        assert_eq!(m1["new_rows"], 1);
        store.raw(b.offset + 1, 1).at(0).store(-1001, Relaxed);
        store.raw(a.offset, 1).at(0).store(0, Relaxed);
        let drow = store.infoset(743, 9, 2, 169, true);
        store.raw(drow.offset + 3, 1).at(0).store(44, Relaxed);
        let m2 = save(&store, &f("base"), std::slice::from_ref(&da), &db).unwrap();
        assert_eq!(m2["new_rows"], 1);
        assert_eq!(m2["changed_existing_counters"], 2);
        assert_eq!(m1["blueprint_sha256"], m2["parent_blueprint_sha256"]);
        let report = materialize(&f("base"), &[da.clone(), db.clone()], &rebuilt).unwrap();
        assert_eq!(m2["blueprint_sha256"], report["blueprint_sha256"]);
        let actual = fs::read(&rebuilt).unwrap();
        assert_eq!(
            hex(ring::digest::digest(&SHA256, &actual).as_ref()),
            report["blueprint_sha256"]
        );
        let loaded = checkpoint_io::load_packed(&rebuilt, 50000, 65000, false).unwrap();
        for (k, slot) in store.entries() {
            assert_eq!(loaded.lookup_raw_key(k).unwrap(), slot);
            let n = slot.n_actions as usize * (1 + usize::from(slot.with_avg));
            for i in 0..n {
                assert_eq!(
                    store.raw(slot.offset, n).at(i).load(Relaxed),
                    loaded.raw(slot.offset, n).at(i).load(Relaxed)
                );
            }
        }
        let mut broken = fs::read(&db).unwrap();
        let n = broken.len();
        broken[n - 1] ^= 1;
        fs::write(f("broken"), broken).unwrap();
        assert!(materialize(&f("base"), &[da, f("broken")], &f("bad")).is_err());
        assert!(!f("bad").exists());
        for p in fs::read_dir(&d).unwrap() {
            fs::remove_file(p.unwrap().path()).unwrap();
        }
        fs::remove_dir(d).unwrap();
    }
}
