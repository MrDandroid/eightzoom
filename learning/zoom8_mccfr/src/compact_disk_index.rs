//! Immutable searchable base index for an offline V7 checkpoint. The directory
//! supplies high key bits, and the V7 format requires odd keys. Each record
//! packs the remaining key bits, stable counter offset and action shape.
//! Build partitions are discarded once packed. A skewed partition is split
//! again before sorting so a single large partition cannot exhaust memory.
use std::{
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Mutex,
};

const HEADER: &[u8; 8] = b"V7CIDX01";
const BLOCK: usize = 1 << 20;
const LEAF_ROWS: usize = 1 << 22;
const LOOKUP_ROWS: usize = 1024;
const MAX_PREFIX: u32 = 20;

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
fn number(input: &mut impl Read) -> io::Result<u64> {
    let mut buf = [0; 8];
    input.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Row {
    pub key: u64,
    pub offset: u64,
    pub actions: u8,
    pub average: bool,
}
impl Row {
    /// Native PLBP4 row encoding. Caller owns the file header and the i32 arena.
    pub fn plbp4(self) -> [u8; 18] {
        let mut bytes = [0; 18];
        bytes[..8].copy_from_slice(&self.key.to_le_bytes());
        bytes[8..16].copy_from_slice(&self.offset.to_le_bytes());
        bytes[16] = self.actions;
        bytes[17] = self.average as u8;
        bytes
    }
    fn descriptor(self) -> u64 {
        self.offset << 4 | (u64::from(self.actions) - 1) << 1 | u64::from(self.average)
    }
    fn validated(self, slots: u64) -> io::Result<Self> {
        if self.key & 1 != 1
            || self.actions == 0
            || self.actions > 8
            || self
                .offset
                .checked_add(u64::from(self.actions) * (1 + u64::from(self.average)))
                .is_none_or(|end| end > slots)
        {
            return Err(invalid("invalid V7 key, action count or counter offset"));
        }
        Ok(self)
    }
}

#[derive(Clone, Copy)]
struct Layout {
    rows: u64,
    slots: u64,
    prefix: u32,
    suffix: u32,
    width: usize,
}
impl Layout {
    fn new(rows: u64, slots: u64) -> io::Result<Self> {
        if rows > slots || slots > 1 << 46 {
            return Err(invalid("V7 dimensions exceed the native format"));
        }
        let prefix = rows
            .checked_ilog2()
            .unwrap_or(0)
            .saturating_sub(8)
            .clamp(8, MAX_PREFIX);
        let suffix = 63 - prefix; // bottom bit is known from the native format
        let offset_bits = 64 - slots.saturating_sub(1).leading_zeros();
        let width = (suffix + offset_bits + 4).div_ceil(8) as usize;
        Ok(Self {
            rows,
            slots,
            prefix,
            suffix,
            width,
        })
    }
    fn bin(self, key: u64) -> usize {
        (key >> (64 - self.prefix)) as usize
    }
    fn bins(self) -> usize {
        1 << self.prefix
    }
    fn pack(self, key: u64, desc: u64) -> [u8; 16] {
        let suffix = (key >> 1) & ((1u64 << self.suffix) - 1);
        (u128::from(desc) << self.suffix | u128::from(suffix)).to_le_bytes()
    }
    fn unpack(self, bin: usize, bytes: &[u8]) -> io::Result<Row> {
        let mut storage = [0; 16];
        storage[..bytes.len()].copy_from_slice(bytes);
        let value = u128::from_le_bytes(storage);
        let desc = (value >> self.suffix) as u64;
        let key = (bin as u64) << (64 - self.prefix)
            | ((value as u64) & ((1u64 << self.suffix) - 1)) << 1
            | 1;
        Row {
            key,
            offset: desc >> 4,
            actions: ((desc >> 1) & 7) as u8 + 1,
            average: desc & 1 != 0,
        }
        .validated(self.slots)
    }
}

// Bytewise radix partitioning bounds sort memory even for keys sharing a long prefix.
struct Partitions<'a> {
    dir: &'a Path,
    depth: u32,
    prefix: u64,
    files: Vec<Option<BufWriter<File>>>,
}
fn partition_path(dir: &Path, depth: u32, prefix: u64) -> PathBuf {
    dir.join(format!("part-{depth}-{prefix:016x}.tmp"))
}
impl<'a> Partitions<'a> {
    fn new(dir: &'a Path, depth: u32, prefix: u64) -> Self {
        Self {
            dir,
            depth,
            prefix,
            files: (0..256).map(|_| None).collect(),
        }
    }
    fn push(&mut self, key: u64, desc: u64) -> io::Result<()> {
        let b = ((key >> (64 - 8 * self.depth)) & 255) as usize;
        let file = &mut self.files[b];
        if file.is_none() {
            let name = partition_path(self.dir, self.depth, self.prefix << 8 | b as u64);
            *file = Some(BufWriter::with_capacity(64 << 10, File::create_new(name)?));
        }
        let out = file.as_mut().unwrap();
        out.write_all(&key.to_le_bytes())?;
        out.write_all(&desc.to_le_bytes())
    }
    fn finish(self) -> io::Result<Vec<u64>> {
        let mut have = Vec::new();
        for (i, handle) in self.files.into_iter().enumerate() {
            if let Some(mut f) = handle {
                f.flush()?;
                have.push(self.prefix << 8 | i as u64);
            }
        }
        Ok(have)
    }
}

struct Pack<'a> {
    dir: &'a Path,
    layout: Layout,
    per_bin: Vec<u64>,
    writer: BufWriter<File>,
    previous: Option<u64>,
    leaf_limit: usize,
}
impl Pack<'_> {
    fn partition(&mut self, depth: u32, prefix: u64) -> io::Result<()> {
        let name = partition_path(self.dir, depth, prefix);
        let file = File::open(&name)?;
        let len = file.metadata()?.len();
        if !len.is_multiple_of(16) {
            return Err(invalid("partial sort partition"));
        }
        let rows = len / 16;
        let mut input = BufReader::with_capacity(BLOCK, file);
        if rows <= self.leaf_limit as u64 {
            let mut leaf = Vec::with_capacity(rows as usize);
            for _ in 0..rows {
                leaf.push((number(&mut input)?, number(&mut input)?));
            }
            drop(input);
            leaf.sort_unstable_by_key(|r| r.0);
            for (key, desc) in leaf {
                if self.previous.is_some_and(|prior| key <= prior) {
                    return Err(invalid("duplicate or unsorted V7 key"));
                }
                self.per_bin[self.layout.bin(key)] += 1;
                self.writer
                    .write_all(&self.layout.pack(key, desc)[..self.layout.width])?;
                self.previous = Some(key);
            }
            fs::remove_file(name)?;
        } else {
            if depth >= 8 {
                return Err(invalid("duplicate keys in oversized radix partition"));
            }
            let mut parts = Partitions::new(self.dir, depth + 1, prefix);
            for _ in 0..rows {
                parts.push(number(&mut input)?, number(&mut input)?)?;
            }
            drop(input);
            let children = parts.finish()?;
            fs::remove_file(name)?;
            for child in children {
                self.partition(depth + 1, child)?;
            }
        }
        Ok(())
    }
}

pub struct CompactIndex {
    dir: PathBuf,
    layout: Layout,
    starts: Vec<u64>,
    readers: Vec<Mutex<File>>,
}
impl CompactIndex {
    pub fn build(blueprint: &Path, output_new_dir: &Path) -> io::Result<Self> {
        Self::build_bounded(blueprint, output_new_dir, LEAF_ROWS)
    }
    fn build_bounded(blueprint: &Path, out: &Path, leaf_limit: usize) -> io::Result<Self> {
        let file = File::open(blueprint)?;
        let len = file.metadata()?.len();
        let mut source = BufReader::with_capacity(BLOCK, file);
        let mut magic = [0; 8];
        source.read_exact(&mut magic)?;
        if &magic != b"PLBP4\0\0\0" {
            return Err(invalid("expected native PLBP4 source"));
        }
        let layout = Layout::new(number(&mut source)?, number(&mut source)?)?;
        if len != 24 + 18 * layout.rows + 4 * layout.slots {
            return Err(invalid("source length disagrees with header"));
        }
        fs::create_dir(out)?;
        let mut parts = Partitions::new(out, 1, 0);
        let mut raw = [0; 18];
        for _ in 0..layout.rows {
            source.read_exact(&mut raw)?;
            if raw[17] > 1 {
                return Err(invalid("invalid V7 average marker"));
            }
            let row = Row {
                key: u64::from_le_bytes(raw[..8].try_into().unwrap()),
                offset: u64::from_le_bytes(raw[8..16].try_into().unwrap()),
                actions: raw[16],
                average: raw[17] != 0,
            }
            .validated(layout.slots)?;
            parts.push(row.key, row.descriptor())?;
        }
        drop(source);
        let prefixes = parts.finish()?;
        let mut pack = Pack {
            dir: out,
            layout,
            per_bin: vec![0; layout.bins()],
            writer: BufWriter::with_capacity(BLOCK, File::create_new(out.join("records.bin"))?),
            previous: None,
            leaf_limit,
        };
        for prefix in prefixes {
            pack.partition(1, prefix)?;
        }
        pack.writer.flush()?;
        pack.writer.get_ref().sync_all()?;
        let mut directory =
            BufWriter::with_capacity(BLOCK, File::create_new(out.join("directory.bin"))?);
        let mut start = 0_u64;
        for n in pack.per_bin {
            directory.write_all(&start.to_le_bytes())?;
            start += n;
        }
        if start != layout.rows {
            return Err(invalid("packed row count mismatch"));
        }
        directory.write_all(&start.to_le_bytes())?;
        directory.flush()?;
        directory.get_ref().sync_all()?;
        let pending = out.join("complete.tmp");
        let mut marker = File::create_new(&pending)?;
        marker.write_all(HEADER)?;
        marker.write_all(&layout.rows.to_le_bytes())?;
        marker.write_all(&layout.slots.to_le_bytes())?;
        marker.sync_all()?;
        drop(marker);
        fs::rename(pending, out.join("complete.bin"))?;
        Self::open(out)
    }
    pub fn open(dir: &Path) -> io::Result<Self> {
        Self::open_with_readers(dir, 1)
    }
    pub fn open_with_readers(dir: &Path, count: usize) -> io::Result<Self> {
        if count == 0 {
            return Err(invalid("at least one file cursor is required"));
        }
        let mut marker = File::open(dir.join("complete.bin"))?;
        let mut magic = [0; 8];
        marker.read_exact(&mut magic)?;
        if &magic != HEADER || marker.metadata()?.len() != 24 {
            return Err(invalid("invalid compact index marker"));
        }
        let layout = Layout::new(number(&mut marker)?, number(&mut marker)?)?;
        let random = File::open(dir.join("records.bin"))?;
        let dir_file = File::open(dir.join("directory.bin"))?;
        if random.metadata()?.len() != layout.rows * layout.width as u64
            || dir_file.metadata()?.len() != ((layout.bins() + 1) as u64) * 8
        {
            return Err(invalid("compact records or directory has incorrect length"));
        }
        let mut reader = BufReader::with_capacity(BLOCK, dir_file);
        let mut starts = Vec::with_capacity(layout.bins() + 1);
        for _ in 0..=layout.bins() {
            starts.push(number(&mut reader)?);
        }
        if starts[0] != 0
            || *starts.last().unwrap() != layout.rows
            || starts.windows(2).any(|a| a[0] > a[1])
        {
            return Err(invalid("invalid compact index directory offsets"));
        }
        let mut readers = vec![Mutex::new(random)];
        for _ in 1..count {
            // Open independently. Duplicated Windows handles share a seek position.
            readers.push(Mutex::new(File::open(dir.join("records.bin"))?));
        }
        Ok(Self {
            dir: dir.into(),
            layout,
            starts,
            readers,
        })
    }
    pub fn rows(&self) -> u64 {
        self.layout.rows
    }
    pub fn slots(&self) -> u64 {
        self.layout.slots
    }
    pub fn lookup(&self, key: u64) -> io::Result<Option<Row>> {
        if key & 1 == 0 {
            return Ok(None);
        }
        let bin = self.layout.bin(key);
        let (mut lo, mut hi) = (self.starts[bin], self.starts[bin + 1]);
        if lo == hi {
            return Ok(None);
        }
        let width = self.layout.width;
        // The common case reads a single prefix range in one I/O. The fallback
        // binary-searches unusually large ranges with bounded scratch space.
        let mut storage = [0u8; LOOKUP_ROWS * 16];
        let cursor = ((key >> 1) ^ (key >> 32)) % self.readers.len() as u64;
        let mut file = self.readers[cursor as usize]
            .lock()
            .map_err(|_| io::Error::other("index reader lock poisoned"))?;
        while hi - lo > LOOKUP_ROWS as u64 {
            let mid = lo + (hi - lo) / 2;
            file.seek(SeekFrom::Start(mid * width as u64))?;
            file.read_exact(&mut storage[..width])?;
            let row = self.layout.unpack(bin, &storage[..width])?;
            match row.key.cmp(&key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return Ok(Some(row)),
            }
        }
        file.seek(SeekFrom::Start(lo * width as u64))?;
        let slice = &mut storage[..(hi - lo) as usize * width];
        file.read_exact(slice)?;
        drop(file);
        let mut first = 0;
        let mut last = slice.len() / width;
        while first < last {
            let mid = first + (last - first) / 2;
            let row = self
                .layout
                .unpack(bin, &slice[mid * width..(mid + 1) * width])?;
            match row.key.cmp(&key) {
                std::cmp::Ordering::Less => first = mid + 1,
                std::cmp::Ordering::Greater => last = mid,
                std::cmp::Ordering::Equal => return Ok(Some(row)),
            }
        }
        Ok(None)
    }
    pub fn visit(&self, mut each: impl FnMut(Row) -> io::Result<()>) -> io::Result<()> {
        let mut records =
            BufReader::with_capacity(BLOCK, File::open(self.dir.join("records.bin"))?);
        let mut bytes = [0u8; 16];
        let mut prev = None;
        for (bin, r) in self.starts.windows(2).enumerate() {
            for _ in r[0]..r[1] {
                let bytes = &mut bytes[..self.layout.width];
                records.read_exact(bytes)?;
                let row = self.layout.unpack(bin, bytes)?;
                if prev.is_some_and(|key| key >= row.key) {
                    return Err(invalid("corrupt compact key ordering"));
                }
                prev = Some(row.key);
                each(row)?;
            }
        }
        Ok(())
    }
    pub fn write_plbp4_rows(&self, out: &mut impl Write) -> io::Result<()> {
        self.visit(|row| out.write_all(&row.plbp4()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicUsize, Ordering},
    };
    struct Temp(PathBuf);
    impl Temp {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let p =
                std::env::temp_dir().join(format!("eightzoom-compact-{}-{id}", std::process::id()));
            fs::create_dir(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn plbp4(row: Row) -> Vec<u8> {
        let mut b = row.key.to_le_bytes().to_vec();
        b.extend(row.offset.to_le_bytes());
        b.push(row.actions);
        b.push(row.average as u8);
        b
    }
    fn fixture(tmp: &Path, rows: &[Row], slots: u64) -> PathBuf {
        let p = tmp.join("source.bin");
        let mut f = File::create(&p).unwrap();
        f.write_all(b"PLBP4\0\0\0").unwrap();
        f.write_all(&(rows.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&slots.to_le_bytes()).unwrap();
        for &row in rows {
            f.write_all(&plbp4(row)).unwrap();
        }
        for i in 0..slots {
            f.write_all(&(i as i32).to_le_bytes()).unwrap();
        }
        p
    }
    #[test]
    fn independent_reader_cursors_return_the_same_records_under_contention() {
        let tmp = Temp::new();
        let rows: Vec<_> = (0..64u64)
            .map(|i| Row {
                key: i * 2 + 1,
                offset: i,
                actions: 1,
                average: false,
            })
            .collect();
        let src = fixture(&tmp.0, &rows, 64);
        let dir = tmp.0.join("index");
        drop(CompactIndex::build(&src, &dir).unwrap());
        assert!(CompactIndex::open_with_readers(&dir, 0).is_err());
        let index = CompactIndex::open_with_readers(&dir, 20).unwrap();
        std::thread::scope(|scope| {
            for worker in 0..20 {
                let (index, rows) = (&index, &rows);
                scope.spawn(move || {
                    for turn in 0..128 {
                        let row = rows[(worker + 17 * turn) % rows.len()];
                        assert_eq!(index.lookup(row.key).unwrap(), Some(row));
                    }
                });
            }
        });
    }
    #[test]
    fn preserves_keys_offsets_and_shape_on_reopen_and_export() {
        let tmp = Temp::new();
        let rows = [
            Row {
                key: u64::MAX,
                offset: 5,
                actions: 8,
                average: true,
            },
            Row {
                key: 1,
                offset: 21,
                actions: 1,
                average: false,
            },
            Row {
                key: 0x9000_0000_0000_0007,
                offset: 0,
                actions: 5,
                average: false,
            },
            Row {
                key: 0x9000_0000_0000_0001,
                offset: 22,
                actions: 3,
                average: true,
            },
        ];
        let src = fixture(&tmp.0, &rows, 28);
        let dst = tmp.0.join("index");
        drop(CompactIndex::build(&src, &dst).unwrap());
        let idx = CompactIndex::open(&dst).unwrap();
        let mut bytes = Vec::new();
        idx.write_plbp4_rows(&mut bytes).unwrap();
        let mut sorted = rows.to_vec();
        sorted.sort_by_key(|r| r.key);
        assert_eq!(
            bytes,
            sorted.into_iter().flat_map(plbp4).collect::<Vec<_>>()
        );
        for r in rows {
            assert_eq!(idx.lookup(r.key).unwrap(), Some(r));
        }
        assert_eq!(idx.lookup(2).unwrap(), None);
        assert_eq!(idx.lookup(0x9000_0000_0000_0005).unwrap(), None);
    }
    #[test]
    fn rejects_duplicate_keys_and_wrong_slot_bounds() {
        for (key, offset) in [(1, 0), (3, 30)] {
            let tmp = Temp::new();
            let rows = [
                Row {
                    key: 1,
                    offset: 0,
                    actions: 2,
                    average: false,
                },
                Row {
                    key,
                    offset,
                    actions: 2,
                    average: true,
                },
            ];
            let src = fixture(&tmp.0, &rows, 8);
            let out = tmp.0.join("index");
            assert!(CompactIndex::build(&src, &out).is_err());
            assert!(CompactIndex::open(&out).is_err());
        }
    }

    #[test]
    fn skewed_keys_round_trip_with_a_tiny_sort_budget_and_large_query_bin() {
        let tmp = Temp::new();
        let mut rows: Vec<_> = (0..3000)
            .map(|i| Row {
                key: (0x8ab3_7900_4500_0000u64 | i * 2 | 1),
                offset: i,
                actions: 1,
                average: false,
            })
            .collect();
        rows.reverse();
        let src = fixture(&tmp.0, &rows, 3000);
        let out = tmp.0.join("packed");
        let idx = CompactIndex::build_bounded(&src, &out, 200).unwrap();
        for i in [0, 1, 722, 1499, 1500, 2777, 2999] {
            let expected = rows[i];
            assert_eq!(idx.lookup(expected.key).unwrap(), Some(expected));
        }
        assert_eq!(idx.lookup(rows[0].key + 2).unwrap(), None);
        assert_eq!(idx.lookup(rows.last().unwrap().key - 2).unwrap(), None);
        let contents: Vec<_> = fs::read_dir(&out)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(contents.len(), 3);
    }

    #[test]
    fn packs_largest_native_offset_and_all_action_shapes_without_rounding() {
        let layout = Layout::new(500_000_000, 1 << 46).unwrap();
        for actions in 1..=8 {
            for average in [true, false] {
                for key in [1, u64::MAX, 0xfabc_d111_99aa_5555] {
                    let row = Row {
                        key,
                        offset: (1 << 46) - 16,
                        actions,
                        average,
                    };
                    let packed = layout.pack(key, row.descriptor());
                    assert_eq!(
                        layout
                            .unpack(layout.bin(key), &packed[..layout.width])
                            .unwrap(),
                        row
                    );
                }
            }
        }
        assert_eq!(Layout::new(492_402_419, 1_988_824_579).unwrap().width, 10);
    }

    #[test]
    fn refuses_truncated_payload_or_nonmonotone_directory() {
        let tmp = Temp::new();
        let r = Row {
            key: 1,
            offset: 0,
            actions: 1,
            average: false,
        };
        let src = fixture(&tmp.0, &[r], 1);
        let out = tmp.0.join("packed");
        drop(CompactIndex::build(&src, &out).unwrap());
        let path = out.join("directory.bin");
        let mut bytes = fs::read(&path).unwrap();
        bytes[8..16].copy_from_slice(&2u64.to_le_bytes());
        fs::write(&path, bytes).unwrap();
        assert!(CompactIndex::open(&out).is_err());
        fs::write(out.join("records.bin"), []).unwrap();
        assert!(CompactIndex::open(&out).is_err());
    }
}

/** Read-only mmap of the frozen index. Uses the exact same layout and validation
 * as the seek-based reader; both require immutable inputs for their lifetime. */
pub struct PilotIndexMap {
    layout: Layout,
    starts: Vec<u64>,
    records: memmap2::Mmap,
}
impl PilotIndexMap {
    pub fn open(dir: &Path, rows: u64, slots: u64) -> io::Result<Self> {
        let checked = CompactIndex::open(dir)?;
        if checked.rows() != rows || checked.slots() != slots {
            return Err(invalid("pilot base dimensions differ from manifest"));
        }
        let f = File::open(dir.join("records.bin"))?;
        // The benchmark never mutates or removes any frozen base files.
        let records = unsafe { memmap2::Mmap::map(&f)? };
        Ok(Self {
            layout: checked.layout,
            starts: checked.starts,
            records,
        })
    }
    pub fn lookup(&self, key: u64) -> io::Result<Option<Row>> {
        if key & 1 == 0 {
            return Ok(None);
        }
        let bin = self.layout.bin(key);
        let width = self.layout.width;
        let (mut lo, mut hi) = (self.starts[bin] as usize, self.starts[bin + 1] as usize);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let row = self
                .layout
                .unpack(bin, &self.records[mid * width..(mid + 1) * width])?;
            match row.key.cmp(&key) {
                std::cmp::Ordering::Equal => return Ok(Some(row)),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        Ok(None)
    }
}
