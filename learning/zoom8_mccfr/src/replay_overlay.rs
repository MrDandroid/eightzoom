//! Bounded replay delta over a frozen searchable V7 state. Each changed key is
//! written once as a variable-width row and updated in place until publication.
//! A sealed delta is immutable. Its base is addressed by the hash of state.json.
//! A process-local directory retains a position per touched key up to an
//! explicit limit; this pilot measures a finite replay, not unlimited growth.
use crate::compact_disk_index::{CompactIndex, Row};
use ring::digest::{Context, SHA256};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::Mutex;

const SHARDS: usize = 256;
const PAGE: usize = 4096;
const HOT: usize = 8;
const HEADER: usize = 16;
const MAX_CELLS: usize = 16;
fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}
fn read_u64(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}
fn digest_file(path: &Path) -> io::Result<String> {
    let mut c = Context::new(&SHA256);
    let mut f = File::open(path)?;
    let mut buf = vec![0; 128 << 10];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        c.update(&buf[..n]);
    }
    Ok(c.finish()
        .as_ref()
        .iter()
        .map(|v| format!("{v:02x}"))
        .collect())
}
fn shard(key: u64) -> usize {
    let mut k = key ^ (key >> 30);
    k = k.wrapping_mul(0xbf58476d1ce4e5b9);
    k ^= k >> 27;
    ((k.wrapping_mul(0x94d049bb133111eb) >> 56) as usize) % SHARDS
}
fn path(dir: &Path, i: usize) -> PathBuf {
    dir.join(format!("shard-{i:03}.rows"))
}
fn width(row: Row) -> usize {
    row.actions as usize * (1 + usize::from(row.average))
}
fn encode(row: Row) -> [u8; HEADER] {
    let mut b = [0; HEADER];
    b[..8].copy_from_slice(&row.key.to_le_bytes());
    let desc = (row.offset << 4) | ((u64::from(row.actions) - 1) << 1) | u64::from(row.average);
    b[8..].copy_from_slice(&desc.to_le_bytes());
    b
}
fn decode(b: &[u8]) -> Row {
    let desc = read_u64(&b[8..]);
    Row {
        key: read_u64(b),
        offset: desc >> 4,
        actions: (((desc >> 1) & 7) + 1) as u8,
        average: desc & 1 != 0,
    }
}
struct Page {
    id: u64,
    stamp: u64,
    dirty: bool,
    data: Box<[u8; PAGE]>,
}
struct Shard {
    base_arena: File,
    file: File,
    len: u64,
    clock: u64,
    pages: Vec<Page>,
    positions: HashMap<u64, u64>,
}
impl Shard {
    fn new(file: File, base_arena: File) -> io::Result<Self> {
        Ok(Self {
            base_arena,
            len: file.metadata()?.len(),
            file,
            clock: 0,
            pages: Vec::new(),
            positions: HashMap::new(),
        })
    }
    fn write_back(&mut self, i: usize) -> io::Result<()> {
        let p = &mut self.pages[i];
        if p.dirty {
            let start = p.id * PAGE as u64;
            let n = (self.len - start).min(PAGE as u64) as usize;
            self.file.seek(SeekFrom::Start(start))?;
            self.file.write_all(&p.data[..n])?;
            p.dirty = false;
        }
        Ok(())
    }
    fn page(&mut self, id: u64) -> io::Result<usize> {
        self.clock += 1;
        if let Some(i) = self.pages.iter().position(|p| p.id == id) {
            self.pages[i].stamp = self.clock;
            return Ok(i);
        }
        let i = if self.pages.len() < HOT {
            self.pages.push(Page {
                id,
                stamp: 0,
                dirty: false,
                data: Box::new([0; PAGE]),
            });
            self.pages.len() - 1
        } else {
            let i = self
                .pages
                .iter()
                .enumerate()
                .min_by_key(|(_, p)| p.stamp)
                .unwrap()
                .0;
            self.write_back(i)?;
            i
        };
        let page = &mut self.pages[i];
        page.id = id;
        page.stamp = self.clock;
        page.data.fill(0);
        // An append may share its first page with the previous record.
        let start = id * PAGE as u64;
        let wanted = self.len.saturating_sub(start).min(PAGE as u64) as usize;
        if wanted > 0 {
            self.file.seek(SeekFrom::Start(start))?;
            self.file.read_exact(&mut page.data[..wanted])?;
        }
        Ok(i)
    }
    fn read(&mut self, mut at: u64, mut dst: &mut [u8]) -> io::Result<()> {
        if at
            .checked_add(dst.len() as u64)
            .is_none_or(|end| end > self.len)
        {
            return Err(bad("delta offset outside shard"));
        }
        while !dst.is_empty() {
            let i = self.page(at / PAGE as u64)?;
            let off = at as usize % PAGE;
            let n = dst.len().min(PAGE - off);
            dst[..n].copy_from_slice(&self.pages[i].data[off..off + n]);
            dst = &mut dst[n..];
            at += n as u64;
        }
        Ok(())
    }
    fn write(&mut self, mut at: u64, mut src: &[u8]) -> io::Result<()> {
        if at > self.len {
            return Err(bad("gap in shard data"));
        }
        while !src.is_empty() {
            let i = self.page(at / PAGE as u64)?;
            let off = at as usize % PAGE;
            let n = src.len().min(PAGE - off);
            self.pages[i].data[off..off + n].copy_from_slice(&src[..n]);
            self.pages[i].dirty = true;
            at += n as u64;
            self.len = self.len.max(at);
            src = &src[n..];
        }
        Ok(())
    }
    fn meta(&mut self, p: u64) -> io::Result<Row> {
        let mut b = [0; HEADER];
        self.read(p, &mut b)?;
        Ok(decode(&b))
    }
    fn append(&mut self, row: Row, values: &[u8]) -> io::Result<u64> {
        let pos = self.len;
        self.write(pos, &encode(row))?;
        self.write(self.len, values)?;
        self.positions.insert(row.key, pos);
        Ok(pos)
    }
    fn flush(&mut self) -> io::Result<()> {
        for i in 0..self.pages.len() {
            self.write_back(i)?;
        }
        self.file.sync_data()
    }
}

struct HashingFile<'a> {
    file: File,
    digest: &'a mut Context,
}
impl Read for HashingFile<'_> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read(dst)?;
        self.digest.update(&dst[..n]);
        Ok(n)
    }
}
fn read_stream(
    path: &Path,
    visit: impl FnMut(u64, Row, &[i32]) -> io::Result<()>,
) -> io::Result<()> {
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    consume_rows(BufReader::with_capacity(128 << 10, file), len, visit)
}
fn consume_rows(
    mut r: impl Read,
    len: u64,
    mut visit: impl FnMut(u64, Row, &[i32]) -> io::Result<()>,
) -> io::Result<()> {
    let mut pos = 0;
    let mut hdr = [0; HEADER];
    let mut buf = [0; MAX_CELLS * 4];
    let mut vals = [0i32; MAX_CELLS];
    while pos < len {
        r.read_exact(&mut hdr)?;
        let row = decode(&hdr);
        let n = width(row);
        r.read_exact(&mut buf[..4 * n])?;
        for (v, c) in vals[..n].iter_mut().zip(buf[..4 * n].chunks_exact(4)) {
            *v = i32::from_le_bytes(c.try_into().unwrap());
        }
        visit(pos, row, &vals[..n])?;
        pos += (HEADER + 4 * n) as u64;
    }
    Ok(())
}

pub struct Overlay {
    index: CompactIndex,
    failed_io: AtomicBool,
    dir: PathBuf,
    base_id: String,
    shards: Vec<Mutex<Shard>>,
    sealed: AtomicBool,
    max_touched: u64,
    touched: AtomicU64,
    new_rows: AtomicU64,
    next: AtomicU64,
}
impl Overlay {
    fn init(state: &Path, dir: &Path, cap: u64, existing: bool) -> io::Result<Self> {
        let index = CompactIndex::open_with_readers(&state.join("index"), 20)?;
        let base = index.slots();
        let arena = File::open(state.join("arena.i32"))?;
        if arena.metadata()?.len() != base * 4 {
            return Err(bad("base counter file size mismatch"));
        }
        let base_id = digest_file(&state.join("state.json"))?;
        if !existing {
            let parent = dir
                .parent()
                .ok_or_else(|| bad("missing output parent"))?
                .canonicalize()?;
            if parent.starts_with(state.canonicalize()?) {
                return Err(bad("delta under frozen base"));
            }
            fs::create_dir(dir)?;
        }
        let mut shards = Vec::with_capacity(SHARDS);
        for i in 0..SHARDS {
            let p = path(dir, i);
            let f = if existing {
                File::open(&p)?
            } else {
                OpenOptions::new()
                    .create_new(true)
                    .read(true)
                    .write(true)
                    .open(&p)?
            };
            shards.push(Mutex::new(Shard::new(
                f,
                File::open(state.join("arena.i32"))?,
            )?));
        }
        Ok(Self {
            index,
            failed_io: false.into(),
            dir: dir.to_path_buf(),
            base_id,
            shards,
            sealed: existing.into(),
            max_touched: cap,
            touched: 0.into(),
            new_rows: 0.into(),
            next: base.into(),
        })
    }
    pub fn create(state: &Path, dir: &Path, max_touched: u64) -> io::Result<Self> {
        Self::init(state, dir, max_touched, false)
    }
    #[cfg(test)]
    pub fn shard_for_key(k: u64) -> usize {
        shard(k)
    }

    fn scan_sealed(
        dir: &Path,
        base: &str,
        base_slots: u64,
        marker: &Value,
        mut visit: impl FnMut(usize, u64, Row, &[i32]) -> io::Result<()>,
    ) -> io::Result<(u64, u64, u64)> {
        if marker["schema"] != "v7-replay-delta-v1"
            || marker["base_id"] != base
            || marker["base_slots"] != base_slots
            || marker["shard_sha256"]
                .as_array()
                .is_none_or(|a| a.len() != SHARDS)
        {
            return Err(bad("incompatible delta checkpoint or frozen base"));
        }
        let cap = marker["max_touched"]
            .as_u64()
            .ok_or_else(|| bad("missing row cap"))?;
        let end = marker["end_slots"]
            .as_u64()
            .filter(|v| base_slots <= *v && *v <= 1 << 46)
            .ok_or_else(|| bad("invalid saved offset bound"))?;
        let (mut count, mut news, mut added) = (0u64, 0u64, 0u64);
        for i in 0..SHARDS {
            let mut hash = Context::new(&SHA256);
            let file = File::open(path(dir, i))?;
            let len = file.metadata()?.len();
            let reader = BufReader::with_capacity(
                128 << 10,
                HashingFile {
                    file,
                    digest: &mut hash,
                },
            );
            consume_rows(reader, len, |pos, row, values| {
                let extent = row
                    .offset
                    .checked_add(values.len() as u64)
                    .ok_or_else(|| bad("invalid row extent"))?;
                if shard(row.key) != i
                    || row.key & 1 == 0
                    || extent > end
                    || (row.offset < base_slots && extent > base_slots)
                    || count >= cap
                {
                    return Err(bad("invalid saved row"));
                }
                count += 1;
                if row.offset >= base_slots {
                    news += 1;
                    added += values.len() as u64;
                }
                visit(i, pos, row, values)
            })?;
            let hashed = hash
                .finish()
                .as_ref()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>();
            if marker["shard_sha256"][i] != hashed {
                return Err(bad("delta shard digest mismatch"));
            }
        }
        if marker["touched"] != count || marker["new_rows"] != news || added != end - base_slots {
            return Err(bad("saved delta totals differ"));
        }
        Ok((count, news, added))
    }

    /// Verify a sealed base+delta without retaining per-key lookup positions.
    /// Rows arrive in shard order. Accept callback results only after this scan
    /// returns successfully, when every digest and the totals have been checked.
    pub fn visit_saved(
        state: &Path,
        dir: &Path,
        mut visit: impl FnMut(Row, &[i32]) -> io::Result<()>,
    ) -> io::Result<(u64, u64, u64)> {
        let marker: Value = serde_json::from_reader(File::open(dir.join("complete.json"))?)?;
        let base_slots = CompactIndex::open(&state.join("index"))?.slots();
        let base_id = digest_file(&state.join("state.json"))?;
        Self::scan_sealed(dir, &base_id, base_slots, &marker, |_, _, row, values| {
            visit(row, values)
        })
    }

    pub fn open(state: &Path, dir: &Path) -> io::Result<Self> {
        let m: Value = serde_json::from_reader(File::open(dir.join("complete.json"))?)?;
        let cap = m["max_touched"]
            .as_u64()
            .ok_or_else(|| bad("missing row cap"))?;
        let mut s = Self::init(state, dir, cap, true)?;
        let base = s.base_slots();
        let (count, news, added) =
            Self::scan_sealed(dir, &s.base_id, base, &m, |i, pos, row, _| {
                if s.shards[i]
                    .get_mut()
                    .unwrap()
                    .positions
                    .insert(row.key, pos)
                    .is_some()
                {
                    return Err(bad("duplicate delta key"));
                }
                Ok(())
            })?;
        s.touched.store(count, Relaxed);
        s.new_rows.store(news, Relaxed);
        s.next.store(base + added, Relaxed);
        Ok(s)
    }
    pub fn base_slots(&self) -> u64 {
        self.index.slots()
    }
    pub fn new_rows(&self) -> u64 {
        self.new_rows.load(Relaxed)
    }
    pub fn new_slots(&self) -> u64 {
        self.next.load(Relaxed) - self.base_slots()
    }
    pub fn touched(&self) -> u64 {
        self.touched.load(Relaxed)
    }
    fn claim(&self) -> io::Result<()> {
        self.touched
            .try_update(Relaxed, Relaxed, |n| {
                (n < self.max_touched).then_some(n + 1)
            })
            .map(|_| ())
            .map_err(|_| bad("finite replay delta key limit reached"))
    }
    fn base_bytes(f: &mut File, row: Row, dst: &mut [u8]) -> io::Result<()> {
        f.seek(SeekFrom::Start(row.offset * 4))?;
        f.read_exact(dst)
    }
    fn change<T>(&self, result: io::Result<T>) -> io::Result<T> {
        result.inspect_err(|_| self.failed_io.store(true, SeqCst))
    }
    fn writable(&self) -> io::Result<()> {
        if self.sealed.load(SeqCst) || self.failed_io.load(SeqCst) {
            Err(bad("generation sealed or failed a disk operation"))
        } else {
            Ok(())
        }
    }
    pub fn insert(&self, key: u64, actions: u8, average: bool) -> io::Result<(Row, bool)> {
        if key & 1 == 0 || !(1..=8).contains(&actions) {
            return Err(bad("invalid key or actions"));
        }
        let mut sh = self.shards[shard(key)].lock().unwrap();
        self.writable()?;
        let existing = if let Some(&p) = sh.positions.get(&key) {
            Some(sh.meta(p)?)
        } else {
            self.index.lookup(key)?
        };
        if let Some(row) = existing {
            if row.actions != actions || row.average != average {
                return Err(bad("same key has conflicting action shape"));
            }
            return Ok((row, false));
        }
        self.claim()?;
        let cells = u64::from(actions) * (1 + u64::from(average));
        let offset = self
            .next
            .try_update(Relaxed, Relaxed, |v| {
                v.checked_add(cells).filter(|e| *e <= 1 << 46)
            })
            .map_err(|_| {
                self.touched.fetch_sub(1, Relaxed);
                bad("V7 counter offset limit")
            })?;
        let row = Row {
            key,
            offset,
            actions,
            average,
        };
        self.change(sh.append(row, &[0; MAX_CELLS * 4][..4 * width(row)]))?;
        self.new_rows.fetch_add(1, Relaxed);
        Ok((row, true))
    }
    pub fn update(&self, key: u64, cell: usize, delta: i32) -> io::Result<i32> {
        let mut sh = self.shards[shard(key)].lock().unwrap();
        self.writable()?;
        let (pos, row) = if let Some(&pos) = sh.positions.get(&key) {
            (pos, sh.meta(pos)?)
        } else {
            let row = self
                .index
                .lookup(key)?
                .ok_or_else(|| bad("update of missing row"))?;
            if cell >= width(row) {
                return Err(bad("invalid counter"));
            }
            let mut b = [0; MAX_CELLS * 4];
            Self::base_bytes(&mut sh.base_arena, row, &mut b[..4 * width(row)])?;
            self.claim()?;
            (self.change(sh.append(row, &b[..4 * width(row)]))?, row)
        };
        if cell >= width(row) {
            return Err(bad("invalid counter"));
        }
        let at = pos + (HEADER + cell * 4) as u64;
        let mut b = [0; 4];
        sh.read(at, &mut b)?;
        let value = i32::from_le_bytes(b).saturating_add(delta);
        self.change(sh.write(at, &value.to_le_bytes()))?;
        Ok(value)
    }
    pub fn values(&self, key: u64) -> io::Result<Option<(Row, Vec<i32>)>> {
        let mut sh = self.shards[shard(key)].lock().unwrap();
        let mut b = [0; MAX_CELLS * 4];
        let row = if let Some(&p) = sh.positions.get(&key) {
            let r = sh.meta(p)?;
            sh.read(p + HEADER as u64, &mut b[..4 * width(r)])?;
            r
        } else if let Some(r) = self.index.lookup(key)? {
            Self::base_bytes(&mut sh.base_arena, r, &mut b[..4 * width(r)])?;
            r
        } else {
            return Ok(None);
        };
        Ok(Some((
            row,
            b[..width(row) * 4]
                .chunks_exact(4)
                .map(|v| i32::from_le_bytes(v.try_into().unwrap()))
                .collect(),
        )))
    }
    pub fn flush_working(&self) -> io::Result<()> {
        self.writable()?;
        for lock in &self.shards {
            self.change(lock.lock().unwrap().flush())?;
        }
        Ok(())
    }
    pub fn visit_delta(&self, mut f: impl FnMut(Row, &[i32]) -> io::Result<()>) -> io::Result<()> {
        for (i, lock) in self.shards.iter().enumerate() {
            let mut sh = lock.lock().unwrap();
            if !self.sealed.load(SeqCst) {
                sh.flush()?;
            }
            read_stream(&path(&self.dir, i), |_, r, v| f(r, v))?;
        }
        Ok(())
    }
    pub fn save(&self) -> io::Result<()> {
        if self.sealed.swap(true, SeqCst) {
            return Err(bad("already sealed"));
        }
        let mut hashes = Vec::with_capacity(SHARDS);
        for (i, lock) in self.shards.iter().enumerate() {
            lock.lock().unwrap().flush()?;
            hashes.push(digest_file(&path(&self.dir, i))?);
        }
        if self.failed_io.load(SeqCst) {
            return Err(bad("failed mutation forbids checkpoint publication"));
        }
        let marker = json!({"schema":"v7-replay-delta-v1","base_id":self.base_id,"base_slots":self.base_slots(),
            "end_slots":self.next.load(Relaxed),"touched":self.touched(),"new_rows":self.new_rows(),"max_touched":self.max_touched,"shard_sha256":hashes});
        let tmp = self.dir.join("complete.tmp");
        let mut f = File::create_new(&tmp)?;
        serde_json::to_writer(&mut f, &marker)?;
        f.sync_all()?;
        drop(f);
        fs::rename(tmp, self.dir.join("complete.json"))
    }
}
#[cfg(test)]
mod overlay_tests {
    use super::*;
    use std::sync::{Arc, Barrier};
    fn fixture() -> (PathBuf, PathBuf, PathBuf) {
        let root = std::env::temp_dir().join(format!(
            "ez-overlay-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let state = root.join("base");
        fs::create_dir_all(&state).unwrap();
        let bp = root.join("native");
        let mut f = File::create(&bp).unwrap();
        f.write_all(b"PLBP4\0\0\0").unwrap();
        f.write_all(&1u64.to_le_bytes()).unwrap();
        f.write_all(&2u64.to_le_bytes()).unwrap();
        f.write_all(
            &Row {
                key: 1,
                offset: 0,
                actions: 2,
                average: false,
            }
            .plbp4(),
        )
        .unwrap();
        let arena = [(-91i32).to_le_bytes(), 15i32.to_le_bytes()].concat();
        f.write_all(&arena).unwrap();
        drop(f);
        fs::write(state.join("arena.i32"), arena).unwrap();
        fs::write(state.join("state.json"), b"fixture1").unwrap();
        CompactIndex::build(&bp, &state.join("index")).unwrap();
        let out = root.join("delta");
        (root, state, out)
    }
    #[test]
    fn dedup_twenty_writers_base_values_and_reopen() {
        let (root, state, out) = fixture();
        let s = Arc::new(Overlay::create(&state, &out, 1024).unwrap());
        let barrier = Arc::new(Barrier::new(20));
        std::thread::scope(|scope| {
            for _ in 0..20 {
                let s = s.clone();
                let b = barrier.clone();
                scope.spawn(move || {
                    b.wait();
                    s.insert(5, 3, true).unwrap();
                    s.update(1, 0, 1).unwrap();
                    s.update(5, 5, -2).unwrap();
                });
            }
        });
        assert_eq!(s.new_rows(), 1);
        assert_eq!(s.new_slots(), 6);
        assert_eq!(s.touched(), 2);
        assert_eq!(s.values(1).unwrap().unwrap().1, [-71, 15]);
        assert_eq!(s.values(5).unwrap().unwrap().1, [0, 0, 0, 0, 0, -40]);
        s.save().unwrap();
        assert!(s.update(1, 0, 1).is_err());
        drop(s);
        let t = Overlay::open(&state, &out).unwrap();
        let mut rows = Vec::new();
        t.visit_delta(|r, v| {
            rows.push((r, v.to_vec()));
            Ok(())
        })
        .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(t.values(5).unwrap().unwrap().0.offset, 2);
        assert_eq!(t.values(1).unwrap().unwrap().1, [-71, 15]);
        drop(t);
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn verify_saved_without_rebuilding_hash_directory() {
        let (root, state, out) = fixture();
        let writers = Overlay::create(&state, &out, 8192).unwrap();
        for i in 1u64..=5000 {
            let k = i * 2 + 1;
            writers.insert(k, 3, false).unwrap();
            writers.update(k, 1, -(i as i32)).unwrap();
        }
        writers.update(1, 1, 183).unwrap();
        writers.save().unwrap();
        drop(writers);
        let mut count = 0;
        let mut last_shard = 0;
        let got = Overlay::visit_saved(&state, &out, |row, values| {
            let shard = Overlay::shard_for_key(row.key);
            assert!(last_shard <= shard);
            last_shard = shard;
            if row.key == 1 {
                assert_eq!(values, [-91, 198]);
            } else {
                assert_eq!(values, [0, -(row.key as i32 / 2), 0]);
            }
            count += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(got, (5001, 5000, 15000));
        assert_eq!(count, 5001);
        let p = path(&out, Overlay::shard_for_key(1));
        let mut f = OpenOptions::new().write(true).open(&p).unwrap();
        f.seek(SeekFrom::End(-1)).unwrap();
        f.write_all(&[253]).unwrap();
        drop(f);
        assert!(Overlay::visit_saved(&state, &out, |_, _| Ok(())).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn variable_rows_cross_pages_and_survive_eviction() {
        let (root, state, out) = fixture();
        let store = Overlay::create(&state, &out, 5000).unwrap();
        let keys: Vec<_> = (3u64..)
            .step_by(2)
            .filter(|&k| shard(k) == 13)
            .take(4096)
            .collect();
        for (i, &key) in keys.iter().enumerate() {
            let (r, added) = store.insert(key, (i % 8 + 1) as u8, i % 3 == 0).unwrap();
            assert!(added);
            store.update(key, width(r) - 1, i as i32 + 5).unwrap();
        }
        for i in (0..keys.len()).step_by(3).rev() {
            store.update(keys[i], 0, -19).unwrap();
        }
        store.flush_working().unwrap();
        store.save().unwrap();
        drop(store);
        let reopened = Overlay::open(&state, &out).unwrap();
        for (i, &key) in keys.iter().enumerate() {
            let (r, v) = reopened.values(key).unwrap().unwrap();
            let mut expected = vec![0i32; width(r)];
            *expected.last_mut().unwrap() += i as i32 + 5;
            if i % 3 == 0 {
                expected[0] -= 19;
            }
            assert_eq!(v, expected);
        }
        drop(reopened);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn no_partial_commit_and_corruption_rejected() {
        let (root, state, out) = fixture();
        let t = Overlay::create(&state, &out, 1).unwrap();
        assert!(Overlay::open(&state, &out).is_err());
        t.insert(7, 1, false).unwrap();
        assert!(t.insert(9, 1, false).is_err());
        assert_eq!(t.new_rows(), 1);
        t.save().unwrap();
        drop(t);
        let p = fs::read_dir(&out)
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| {
                p.extension().and_then(|x| x.to_str()) == Some("rows")
                    && p.metadata().unwrap().len() > 0
            })
            .unwrap();
        let mut f = OpenOptions::new().write(true).open(p).unwrap();
        f.seek(SeekFrom::End(-1)).unwrap();
        f.write_all(&[1]).unwrap();
        drop(f);
        assert!(Overlay::open(&state, &out).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
