//! Native V7 row-storage experiment. All shards share one copy-on-write disk transaction.
//! Read-only committed pages can be searched in parallel. Writes return the new row
//! immediately to other threads; only checkpoint() publishes them to the next process.
use redb::{
    Database, ReadOnlyTable, ReadableDatabase, ReadableTable, ReadableTableMetadata,
    TableDefinition, WriteTransaction,
};
use std::{
    collections::HashMap,
    io,
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, MutexGuard,
    },
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const RECORDS: TableDefinition<u64, &[u8]> = TableDefinition::new("rows");
const FILTERS: TableDefinition<u64, &[u8]> = TableDefinition::new("filters");
const META: TableDefinition<u64, u64> = TableDefinition::new("v7-native-rows");
const FILTER_BYTES: usize = 65536;
const MASK: usize = FILTER_BYTES * 8 - 1;
fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

#[derive(Clone, Copy)]
pub struct Options {
    pub shards: usize,
    pub hot_rows: usize,
    pub batch_rows: usize,
    pub page_cache_bytes: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            shards: 20,
            hot_rows: 16384,
            batch_rows: 256,
            page_cache_bytes: 5 << 20,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    pub n: u8,
    pub avg: bool,
    counters: [i32; 16],
}
impl Row {
    fn zero(n: u8, avg: bool) -> Result<Self> {
        if !(1..=8).contains(&n) {
            return Err(invalid("illegal action width").into());
        }
        Ok(Self {
            n,
            avg,
            counters: [0; 16],
        })
    }
    pub fn new(n: u8, avg: bool, values: &[i32]) -> Result<Self> {
        let mut row = Self::zero(n, avg)?;
        if row.values().len() != values.len() {
            return Err(invalid("incorrect counter length").into());
        }
        row.counters[..values.len()].copy_from_slice(values);
        Ok(row)
    }
    pub fn values(&self) -> &[i32] {
        &self.counters[..usize::from(self.n) * (1 + self.avg as usize)]
    }
    fn encode<'a>(&self, buf: &'a mut [u8; 65]) -> &'a [u8] {
        let counters = self.values();
        let code = if counters.iter().all(|&v| v == 0) {
            3
        } else if counters.iter().all(|&v| i8::try_from(v).is_ok()) {
            0
        } else if counters.iter().all(|&v| i16::try_from(v).is_ok()) {
            1
        } else {
            2
        };
        buf[0] = self.n | ((self.avg as u8) << 4) | (code << 5);
        if code == 3 {
            return &buf[..1];
        }
        let width = 1 << code;
        let end = 1 + counters.len() * width;
        for (out, n) in buf[1..end].chunks_exact_mut(width).zip(counters) {
            out.copy_from_slice(&n.to_le_bytes()[..width]);
        }
        &buf[..end]
    }
    fn decode(bytes: &[u8]) -> Result<Self> {
        let (&head, data) = bytes.split_first().ok_or_else(|| invalid("empty row"))?;
        let mut row = Self::zero(head & 15, head & 16 != 0)?;
        let code = head >> 5;
        if code == 3 && data.is_empty() {
            return Ok(row);
        }
        if code > 2 || data.len() != row.values().len() * (1 << code) {
            return Err(invalid("invalid binary row").into());
        }
        for (dst, src) in row.counters.iter_mut().zip(data.chunks_exact(1 << code)) {
            *dst = match code {
                0 => i32::from(src[0] as i8),
                1 => i32::from(i16::from_le_bytes(src.try_into()?)),
                _ => i32::from_le_bytes(src.try_into()?),
            };
        }
        Ok(row)
    }
}

fn mix(key: u64) -> u64 {
    let a = (key ^ (key >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let b = (a ^ (a >> 27)).wrapping_mul(0x94d049bb133111eb);
    b ^ (b >> 31)
}
fn locations(hash: u64) -> [usize; 3] {
    [
        (hash as usize) & MASK,
        ((hash >> 19) as usize) & MASK,
        ((hash >> 38) as usize) & MASK,
    ]
}
fn maybe(bits: &[u8], pos: [usize; 3]) -> bool {
    pos.iter().all(|p| bits[p / 8] & (1 << (p % 8)) != 0)
}
fn mark(bits: &mut [u8], pos: [usize; 3]) {
    for p in pos {
        bits[p / 8] |= 1 << (p % 8);
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub visits: u64,
    pub created: u64,
    pub hot_hits: u64,
    pub pending_hits: u64,
    pub filter_negatives: u64,
    pub committed_searches: u64,
    pub uncommitted_searches: u64,
    pub false_positives: u64,
    pub flushes: u64,
    pub rows_written: u64,
}
type Committed = Arc<ReadOnlyTable<u64, &'static [u8]>>;
struct Shard {
    committed: Committed,
    known: Vec<u8>,
    spilled: Vec<u8>,
    pending: HashMap<u64, Row>,
    // Bounded, four-way hot cache. First-seen rows stay in the pending buffer.
    hot: Vec<Option<(u64, Row, u64)>>,
    age: u64,
    stats: Stats,
    filter_dirty: bool,
}
impl Shard {
    fn hot_range(&self, hash: u64) -> std::ops::Range<usize> {
        if self.hot.is_empty() {
            return 0..0;
        }
        let base = (hash as usize % self.hot.len().div_ceil(4)) * 4;
        base..(base + 4).min(self.hot.len())
    }
    fn admit(&mut self, key: u64, hash: u64, row: Row) {
        self.age += 1;
        let mut oldest = None;
        for i in self.hot_range(hash) {
            match self.hot[i] {
                Some((k, _, _)) if k == key => {
                    self.hot[i] = Some((key, row, self.age));
                    return;
                }
                None => {
                    self.hot[i] = Some((key, row, self.age));
                    return;
                }
                Some((_, _, previous)) => {
                    if oldest.is_none_or(|(_, t)| previous < t) {
                        oldest = Some((i, previous));
                    }
                }
            }
        }
        if let Some((i, _)) = oldest {
            self.hot[i] = Some((key, row, self.age));
        }
    }
}

pub struct Store {
    // redb starts a final writer when Database drops. Abort the working writer
    // and release read snapshots before that final transaction can begin.
    writer: Mutex<Option<WriteTransaction>>,
    shards: Vec<Mutex<Shard>>,
    db: Database,
    batch: usize,
    failed: AtomicBool,
}
impl Store {
    pub fn open(dir: &Path, opts: Options) -> Result<Self> {
        if opts.shards == 0 || opts.batch_rows == 0 || opts.page_cache_bytes == 0 {
            return Err(invalid("invalid storage limits").into());
        }
        std::fs::create_dir_all(dir)?;
        let path = dir.join("rows.redb");
        let existed = path.exists();
        let mut builder = Database::builder();
        builder.set_cache_size(opts.page_cache_bytes);
        let db = builder.create(path)?;
        Self::attach(db, existed, opts)
    }

    fn attach(db: Database, existed: bool, opts: Options) -> Result<Self> {
        if !existed
            || db
                .begin_read()?
                .open_table(META)
                .is_err_and(|e| matches!(e, redb::TableError::TableDoesNotExist(_)))
        {
            // A freshly created file can survive a process exit before its first commit.
            let tx = db.begin_write()?;
            if tx.list_tables()?.next().is_some() {
                return Err(invalid("unrecognized database").into());
            }
            tx.open_table(META)?.insert(0, 1)?;
            tx.open_table(META)?.insert(1, opts.shards as u64)?;
            tx.open_table(RECORDS)?;
            let zero_bits = vec![0; FILTER_BYTES];
            {
                let mut filters = tx.open_table(FILTERS)?;
                for i in 0..opts.shards {
                    filters.insert(i as u64, zero_bits.as_slice())?;
                }
            }
            tx.commit()?;
        }
        let rd = db.begin_read()?;
        let meta = rd.open_table(META)?;
        if meta.get(0)?.map(|v| v.value()) != Some(1)
            || meta.get(1)?.map(|v| v.value()) != Some(opts.shards as u64)
        {
            return Err(invalid("unsupported format or shard count").into());
        }
        let table = Arc::new(rd.open_table(RECORDS)?);
        let filters = rd.open_table(FILTERS)?;
        let mut shards = Vec::with_capacity(opts.shards);
        for i in 0..opts.shards {
            let known = filters
                .get(i as u64)?
                .ok_or_else(|| invalid("missing existence filter"))?
                .value()
                .to_vec();
            if known.len() != FILTER_BYTES {
                return Err(invalid("corrupt existence filter").into());
            }
            let hot = opts.hot_rows / opts.shards + usize::from(i < opts.hot_rows % opts.shards);
            shards.push(Mutex::new(Shard {
                committed: table.clone(),
                known,
                spilled: vec![0; FILTER_BYTES],
                pending: HashMap::with_capacity(opts.batch_rows),
                hot: vec![None; hot],
                age: 0,
                stats: Stats::default(),
                filter_dirty: false,
            }));
        }
        Ok(Self {
            db,
            shards,
            writer: Mutex::new(None),
            batch: opts.batch_rows,
            failed: AtomicBool::new(false),
        })
    }
    fn healthy(&self) -> Result<()> {
        if self.failed.load(Ordering::Acquire) {
            Err(invalid("failed transaction: reopen last checkpoint").into())
        } else {
            Ok(())
        }
    }
    fn poison_on<T>(&self, result: Result<T>) -> Result<T> {
        if result.is_err() {
            self.failed.store(true, Ordering::Release)
        }
        result
    }
    fn part(&self, key: u64) -> usize {
        ((key ^ (key >> 32)) % self.shards.len() as u64) as usize
    }
    fn all(&self) -> Vec<MutexGuard<'_, Shard>> {
        self.shards.iter().map(|s| s.lock().unwrap()).collect()
    }
    fn lookup(&self, s: &mut Shard, key: u64, hash: u64) -> Result<Option<Row>> {
        for i in s.hot_range(hash) {
            if let Some((k, row, _)) = s.hot[i] {
                if k == key {
                    s.stats.hot_hits += 1;
                    return Ok(Some(row));
                }
            }
        }
        if let Some(row) = s.pending.get(&key) {
            s.stats.pending_hits += 1;
            return Ok(Some(*row));
        }
        let bits = locations(hash);
        if !maybe(&s.known, bits) {
            s.stats.filter_negatives += 1;
            return Ok(None);
        }
        let row = if maybe(&s.spilled, bits) {
            s.stats.uncommitted_searches += 1;
            let lock = self.writer.lock().unwrap();
            let table = lock
                .as_ref()
                .ok_or_else(|| invalid("missing working transaction"))?
                .open_table(RECORDS)?;
            let v = table.get(key)?;
            v.map(|v| Row::decode(v.value())).transpose()?
        } else {
            s.stats.committed_searches += 1;
            s.committed
                .get(key)?
                .map(|v| Row::decode(v.value()))
                .transpose()?
        };
        if row.is_none() {
            s.stats.false_positives += 1;
        }
        Ok(row)
    }
    fn flush(&self, s: &mut Shard) -> Result<()> {
        if s.pending.is_empty() {
            return Ok(());
        }
        let mut lock = self.writer.lock().unwrap();
        let tx = match lock.as_ref() {
            Some(tx) => tx,
            None => lock.insert(self.db.begin_write()?),
        };
        let mut table = tx.open_table(RECORDS)?;
        let mut batch: Vec<_> = s.pending.iter().collect();
        batch.sort_unstable_by_key(|(key, _)| **key);
        let mut buf = [0; 65];
        for (&key, row) in batch {
            table.insert(key, row.encode(&mut buf))?;
            mark(&mut s.spilled, locations(mix(key)));
        }
        s.stats.flushes += 1;
        s.stats.rows_written += s.pending.len() as u64;
        s.pending.clear();
        Ok(())
    }
    pub fn visit(
        &self,
        key: u64,
        n: u8,
        avg: bool,
        cell: Option<usize>,
        delta: i32,
    ) -> Result<(bool, Row)> {
        let zero = Row::zero(n, avg)?;
        if cell.is_some_and(|i| i >= zero.values().len()) || (cell.is_none() && delta != 0) {
            return Err(invalid("invalid counter update").into());
        }
        let mut s = self.shards[self.part(key)].lock().unwrap();
        self.healthy()?;
        let hash = mix(key);
        let previous = self.poison_on(self.lookup(&mut s, key, hash))?;
        let mut row = previous.unwrap_or(zero);
        if row.n != n || row.avg != avg {
            return Err(invalid("different shape for existing key").into());
        }
        let mut changed = false;
        if let Some(i) = cell {
            let v = row.counters[i].saturating_add(delta);
            changed = v != row.counters[i];
            row.counters[i] = v;
        }
        if previous.is_none() || changed {
            s.pending.insert(key, row);
        }
        if previous.is_none() {
            mark(&mut s.known, locations(hash));
            s.filter_dirty = true;
            s.stats.created += 1;
        } else {
            s.admit(key, hash, row);
        }
        if s.pending.len() >= self.batch {
            self.poison_on(self.flush(&mut s))?;
        }
        s.stats.visits += 1;
        Ok((previous.is_none(), row))
    }
    pub fn read(&self, key: u64) -> Result<Option<Row>> {
        let mut s = self.shards[self.part(key)].lock().unwrap();
        self.healthy()?;
        let hash = mix(key);
        let row = self.poison_on(self.lookup(&mut s, key, hash))?;
        if let Some(row) = row {
            s.admit(key, hash, row);
        }
        Ok(row)
    }
    fn refresh(&self, shards: &mut [MutexGuard<'_, Shard>]) -> Result<()> {
        let rd = self.db.begin_read()?;
        let table = Arc::new(rd.open_table(RECORDS)?);
        for s in shards {
            s.committed = table.clone();
            s.spilled.fill(0);
            s.filter_dirty = false;
        }
        Ok(())
    }
    pub fn checkpoint(&self) -> Result<()> {
        let mut shards = self.all();
        self.healthy()?;
        self.poison_on((|| {
            for s in &mut shards {
                self.flush(s)?;
            }
            let Some(tx) = self.writer.lock().unwrap().take() else {
                return Ok(());
            };
            {
                let mut filters = tx.open_table(FILTERS)?;
                for (i, s) in shards.iter().enumerate() {
                    if s.filter_dirty {
                        filters.insert(i as u64, s.known.as_slice())?;
                    }
                }
            }
            // redb's Immediate durability issues the synchronization before returning.
            tx.commit()?;
            self.refresh(&mut shards)
        })())
    }
    pub fn scan(&self, mut visit: impl FnMut(u64, Row) -> Result<()>) -> Result<()> {
        let mut shards = self.all();
        self.healthy()?;
        for s in &mut shards {
            self.poison_on(self.flush(s))?;
        }
        let writer = self.writer.lock().unwrap();
        if let Some(tx) = writer.as_ref() {
            for item in tx.open_table(RECORDS)?.iter()? {
                let (k, v) = item?;
                visit(k.value(), Row::decode(v.value())?)?;
            }
        } else {
            for item in shards[0].committed.iter()? {
                let (k, v) = item?;
                visit(k.value(), Row::decode(v.value())?)?;
            }
        }
        Ok(())
    }
    pub fn bulk_load(&self, rows: impl IntoIterator<Item = (u64, Row)>) -> Result<()> {
        let mut shards = self.all();
        self.healthy()?;
        if self.writer.lock().unwrap().is_some()
            || shards.iter().any(|s| !s.pending.is_empty())
            || !shards[0].committed.is_empty()?
        {
            return Err(invalid("bulk import requires empty store").into());
        }
        let mut bits = vec![vec![0u8; FILTER_BYTES]; shards.len()];
        let tx = self.db.begin_write()?;
        let mut buf = [0; 65];
        {
            let mut table = tx.open_table(RECORDS)?;
            for (key, row) in rows {
                if !(1..=8).contains(&row.n) {
                    return Err(invalid("illegal import shape").into());
                }
                if table.insert(key, row.encode(&mut buf))?.is_some() {
                    return Err(invalid("duplicate import key").into());
                }
                mark(&mut bits[self.part(key)], locations(mix(key)));
            }
            let mut filters = tx.open_table(FILTERS)?;
            for (i, b) in bits.iter().enumerate() {
                filters.insert(i as u64, b.as_slice())?;
            }
        }
        self.poison_on(tx.commit().map_err(Into::into))?;
        for (s, b) in shards.iter_mut().zip(bits) {
            s.known = b;
        }
        self.poison_on(self.refresh(&mut shards))
    }
    pub fn stats(&self) -> Stats {
        let mut total = Stats::default();
        for s in self.all() {
            macro_rules! sum {($($name:ident),+)=>{$(total.$name+=s.stats.$name;)+}}
            sum!(
                visits,
                created,
                hot_hits,
                pending_hits,
                filter_negatives,
                committed_searches,
                uncommitted_searches,
                false_positives,
                flushes,
                rows_written
            );
        }
        total
    }
}

#[cfg(test)]
mod io_tests {
    use super::*;
    use redb::{backends::FileBackend, StorageBackend};

    #[derive(Debug)]
    struct FaultyDisk {
        file: FileBackend,
        fail: Arc<AtomicBool>,
    }
    impl StorageBackend for FaultyDisk {
        fn len(&self) -> io::Result<u64> {
            self.file.len()
        }
        fn set_len(&self, n: u64) -> io::Result<()> {
            self.file.set_len(n)
        }
        fn read(&self, off: u64, bytes: &mut [u8]) -> io::Result<()> {
            self.file.read(off, bytes)
        }
        fn write(&self, off: u64, bytes: &[u8]) -> io::Result<()> {
            if self.fail.load(Ordering::Acquire) {
                return Err(io::Error::other("injected disk write failure"));
            }
            self.file.write(off, bytes)
        }
        fn sync_data(&self) -> io::Result<()> {
            self.file.sync_data()
        }
        fn close(&self) -> io::Result<()> {
            self.file.close()
        }
    }

    #[test]
    fn failed_disk_write_blocks_future_updates_and_preserves_last_checkpoint() -> Result<()> {
        let dir = std::env::var_os("EZ_BINARY_TEST_ROOT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir)
            .join(format!("v7-native-fail-{}", std::process::id()));
        let opts = Options::default();
        let s = Store::open(&dir, opts)?;
        s.visit(1, 2, false, Some(0), 3)?;
        s.checkpoint()?;
        drop(s);

        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(dir.join("rows.redb"))?;
        let fail = Arc::new(AtomicBool::new(false));
        let db = Database::builder().create_with_backend(FaultyDisk {
            file: FileBackend::new(file)?,
            fail: fail.clone(),
        })?;
        let s = Store::attach(db, true, opts)?;
        s.visit(1, 2, false, Some(0), 9)?;
        fail.store(true, Ordering::Release);
        assert!(s.checkpoint().is_err());
        fail.store(false, Ordering::Release);
        assert!(s.visit(2, 2, false, Some(1), 1).is_err());
        assert!(s.checkpoint().is_err());
        drop(s);

        let s = Store::open(&dir, opts)?;
        assert_eq!(s.read(1)?.unwrap().values(), &[3, 0]);
        assert!(s.read(2)?.is_none());
        drop(s);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }
}
