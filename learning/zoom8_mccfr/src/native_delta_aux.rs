//! Lossless, block-sparse sidecar deltas. Parents are streamed in lockstep from
//! the original sidecar and earlier deltas; no intermediate full parent file.
use ring::digest::{Context, SHA256};
use serde::Serialize;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use zlib_rs::{compress_slice, decompress_slice, DeflateConfig, InflateConfig, ReturnCode};

const BLOCK: usize = 65_536;
const MAGIC: &[u8; 8] = b"Z8AUXD01";
const HEADER: usize = 104;
const MAX_LENGTH: u64 = 1 << 48;

fn bad(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}
fn num(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn digest(ctx: Context) -> [u8; 32] {
    ctx.finish().as_ref().try_into().unwrap()
}
fn hex(h: &[u8; 32]) -> String {
    h.iter().map(|b| format!("{b:02x}")).collect()
}
fn bytes_at(len: u64, at: u64) -> usize {
    len.saturating_sub(at * BLOCK as u64).min(BLOCK as u64) as usize
}

#[derive(Serialize, Debug)]
pub struct AuxReport {
    pub bytes: u64,
    pub sha256: String,
    pub changed_blocks: u64,
    /// Nonzero XOR bytes relative to a zero-extended parent.
    pub changed_bytes: u64,
}

struct Header {
    parent_len: u64,
    len: u64,
    records: u64,
    changed: u64,
    parent: [u8; 32],
    target: [u8; 32],
}
impl Header {
    fn read(r: &mut impl Read) -> io::Result<Self> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if magic != *MAGIC {
            return Err(bad("invalid auxiliary delta magic"));
        }
        let parent_len = num(r)?;
        let len = num(r)?;
        let records = num(r)?;
        let changed = num(r)?;
        if len > MAX_LENGTH
            || parent_len > MAX_LENGTH
            || records > len.div_ceil(BLOCK as u64)
            || changed > len
        {
            return Err(bad("invalid auxiliary delta extent"));
        }
        let mut parent = [0; 32];
        let mut target = [0; 32];
        r.read_exact(&mut parent)?;
        r.read_exact(&mut target)?;
        Ok(Self {
            parent_len,
            len,
            records,
            changed,
            parent,
            target,
        })
    }
    fn write(&self, w: &mut impl Write) -> io::Result<()> {
        w.write_all(MAGIC)?;
        for n in [self.parent_len, self.len, self.records, self.changed] {
            w.write_all(&n.to_le_bytes())?;
        }
        w.write_all(&self.parent)?;
        w.write_all(&self.target)
    }
}

struct Layer {
    input: BufReader<File>,
    header: Header,
    next: Option<u64>,
    remaining: u64,
    hash: Context,
    changed: u64,
}
impl Layer {
    fn open(path: &Path) -> io::Result<Self> {
        let mut input = BufReader::new(File::open(path)?);
        let header = Header::read(&mut input)?;
        let mut layer = Self {
            input,
            remaining: header.records,
            header,
            next: None,
            hash: Context::new(&SHA256),
            changed: 0,
        };
        layer.advance(None)?;
        Ok(layer)
    }
    fn advance(&mut self, last: Option<u64>) -> io::Result<()> {
        if self.remaining == 0 {
            let mut extra = [0; 1];
            if self.input.read(&mut extra)? != 0 {
                return Err(bad("trailing auxiliary records"));
            }
            self.next = None;
        } else {
            let addr = num(&mut self.input)?;
            if last.is_some_and(|old| addr <= old) || addr >= self.header.len.div_ceil(BLOCK as u64)
            {
                return Err(bad("invalid auxiliary block order"));
            }
            self.next = Some(addr);
            self.remaining -= 1;
        }
        Ok(())
    }
    fn apply(
        &mut self,
        no: u64,
        b: &mut [u8],
        encoded: &mut [u8],
        diff: &mut [u8],
    ) -> io::Result<()> {
        if self.next != Some(no) {
            return Ok(());
        }
        let mut n = [0u8; 4];
        self.input.read_exact(&mut n)?;
        let n = u32::from_le_bytes(n) as usize;
        if n == 0 || n > b.len() {
            return Err(bad("invalid auxiliary block length"));
        }
        self.input.read_exact(&mut encoded[..n])?;
        let data = if n == b.len() {
            &encoded[..n]
        } else {
            let (vals, result) = decompress_slice(
                &mut diff[..b.len()],
                &encoded[..n],
                InflateConfig::default(),
            );
            if result != ReturnCode::Ok || vals.len() != b.len() {
                return Err(bad("auxiliary decompression failed"));
            }
            &*vals
        };
        let changes = data.iter().filter(|v| **v != 0).count() as u64;
        if changes == 0 {
            return Err(bad("redundant auxiliary record"));
        }
        self.changed += changes;
        for (v, d) in b.iter_mut().zip(data) {
            *v ^= d;
        }
        self.advance(Some(no))
    }
}

struct Chain {
    base: Option<BufReader<File>>,
    base_len: u64,
    base_hash: Context,
    layers: Vec<Layer>,
    at: u64,
    max_blocks: u64,
    encoded: Vec<u8>,
    diff: Vec<u8>,
}
impl Chain {
    fn open(base_path: Option<&Path>, base_offset: u64, paths: &[PathBuf]) -> io::Result<Self> {
        let mut base = base_path.map(File::open).transpose()?;
        let base_len = base
            .as_ref()
            .map(File::metadata)
            .transpose()?
            .map_or(0, |m| m.len())
            .checked_sub(base_offset)
            .ok_or_else(|| bad("invalid auxiliary payload offset"))?;
        if let Some(f) = &mut base {
            f.seek(SeekFrom::Start(base_offset))?;
        }
        if base_len > MAX_LENGTH {
            return Err(bad("auxiliary base too large"));
        }
        let mut layers = Vec::new();
        let mut parent_len = base_len;
        let mut max_len = base_len;
        for path in paths {
            let layer = Layer::open(path)?;
            if layer.header.parent_len != parent_len {
                return Err(bad("auxiliary parent length mismatch"));
            }
            parent_len = layer.header.len;
            max_len = max_len.max(parent_len);
            layers.push(layer);
        }
        Ok(Self {
            base: base.map(BufReader::new),
            base_len,
            base_hash: Context::new(&SHA256),
            layers,
            at: 0,
            max_blocks: max_len.div_ceil(BLOCK as u64),
            encoded: vec![0; BLOCK],
            diff: vec![0; BLOCK],
        })
    }
    fn len(&self) -> u64 {
        self.layers.last().map_or(self.base_len, |p| p.header.len)
    }
    fn next(&mut self, buf: &mut [u8]) -> io::Result<()> {
        let at = self.at;
        self.at += 1;
        let mut n = bytes_at(self.base_len, at);
        if n != 0 {
            self.base.as_mut().unwrap().read_exact(&mut buf[..n])?;
            self.base_hash.update(&buf[..n]);
        }
        for layer in &mut self.layers {
            let m = bytes_at(layer.header.len, at);
            if m > n {
                buf[n..m].fill(0);
            }
            layer.apply(at, &mut buf[..m], &mut self.encoded, &mut self.diff)?;
            layer.hash.update(&buf[..m]);
            n = m;
        }
        buf[n..].fill(0);
        Ok(())
    }
    fn finish(mut self) -> io::Result<[u8; 32]> {
        let mut scratch = vec![0; BLOCK];
        while self.at < self.max_blocks {
            self.next(&mut scratch)?;
        }
        let mut current = digest(self.base_hash);
        for layer in self.layers {
            if layer.next.is_some()
                || layer.changed != layer.header.changed
                || layer.header.parent != current
            {
                return Err(bad("incorrect auxiliary parent or changes"));
            }
            current = digest(layer.hash);
            if current != layer.header.target {
                return Err(bad("incorrect restored auxiliary bytes"));
            }
        }
        Ok(current)
    }
}

struct Encoder<'a> {
    parent: Chain,
    out: &'a mut BufWriter<File>,
    parent_block: Vec<u8>,
    target: Vec<u8>,
    scratch: Vec<u8>,
    records: u64,
    changed: u64,
    length: u64,
    hash: Context,
}
impl Encoder<'_> {
    fn emit_block(&mut self) -> io::Result<()> {
        let n = self.target.len();
        if n == 0 {
            return Ok(());
        }
        let at = self.length / BLOCK as u64;
        self.length = self
            .length
            .checked_add(n as u64)
            .filter(|l| *l <= MAX_LENGTH)
            .ok_or_else(|| bad("target too large"))?;
        self.hash.update(&self.target);
        self.parent.next(&mut self.parent_block)?;
        if self.target != self.parent_block[..n] {
            for (v, old) in self.target.iter_mut().zip(&self.parent_block) {
                *v ^= old;
            }
            self.changed += self.target.iter().filter(|v| **v != 0).count() as u64;
            let (encoded, status) = compress_slice(
                &mut self.scratch,
                &self.target,
                DeflateConfig {
                    level: 1,
                    ..Default::default()
                },
            );
            if status != ReturnCode::Ok {
                return Err(bad("auxiliary compression failed"));
            }
            let payload = if encoded.len() < n {
                &*encoded
            } else {
                &self.target
            };
            self.out.write_all(&at.to_le_bytes())?;
            self.out.write_all(&(payload.len() as u32).to_le_bytes())?;
            self.out.write_all(payload)?;
            self.records += 1;
        }
        self.target.clear();
        Ok(())
    }
}
impl Write for Encoder<'_> {
    fn write(&mut self, mut b: &[u8]) -> io::Result<usize> {
        let received = b.len();
        while !b.is_empty() {
            let n = b.len().min(BLOCK - self.target.len());
            self.target.extend_from_slice(&b[..n]);
            b = &b[n..];
            if self.target.len() == BLOCK {
                self.emit_block()?;
            }
        }
        Ok(received)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}

fn publish<T>(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> io::Result<T>,
) -> io::Result<T> {
    let mut name = path.as_os_str().to_owned();
    name.push(".aux.partial");
    let tmp = PathBuf::from(name);
    if path.try_exists()? {
        return Err(io::ErrorKind::AlreadyExists.into());
    }
    let mut writer = BufWriter::with_capacity(1 << 20, File::create_new(&tmp)?);
    let result = write(&mut writer).and_then(|value| {
        writer.flush()?;
        writer.get_ref().sync_all()?;
        Ok(value)
    });
    drop(writer);
    let result = result.and_then(|value| {
        fs::hard_link(&tmp, path)?;
        Ok(value)
    });
    fs::remove_file(tmp)?;
    result
}

pub fn save<F>(base: Option<&Path>, prior: &[PathBuf], out: &Path, emit: F) -> io::Result<AuxReport>
where
    F: FnOnce(&mut dyn Write) -> io::Result<()>,
{
    save_payload(base, 0, prior, out, emit)
}

pub(crate) fn save_payload<F>(
    base: Option<&Path>,
    offset: u64,
    prior: &[PathBuf],
    out: &Path,
    emit: F,
) -> io::Result<AuxReport>
where
    F: FnOnce(&mut dyn Write) -> io::Result<()>,
{
    let parent = Chain::open(base, offset, prior)?;
    publish(out, |file| {
        file.write_all(&[0u8; HEADER])?;
        let mut enc = Encoder {
            parent,
            out: file,
            parent_block: vec![0; BLOCK],
            target: Vec::with_capacity(BLOCK),
            scratch: vec![0; zlib_rs::compress_bound(BLOCK)],
            records: 0,
            changed: 0,
            length: 0,
            hash: Context::new(&SHA256),
        };
        emit(&mut enc)?;
        enc.emit_block()?;
        let h = Header {
            parent_len: enc.parent.len(),
            parent: enc.parent.finish()?,
            target: digest(enc.hash),
            len: enc.length,
            records: enc.records,
            changed: enc.changed,
        };
        file.seek(SeekFrom::Start(0))?;
        h.write(file)?;
        Ok(AuxReport {
            bytes: h.len,
            sha256: hex(&h.target),
            changed_blocks: h.records,
            changed_bytes: h.changed,
        })
    })
}

pub fn restore(base: Option<&Path>, chain: &[PathBuf], out: &Path) -> io::Result<AuxReport> {
    restore_payload(base, 0, chain, out, &[])
}

pub(crate) fn restore_payload(
    base: Option<&Path>,
    offset: u64,
    chain: &[PathBuf],
    out: &Path,
    prefix: &[u8],
) -> io::Result<AuxReport> {
    let mut source = Chain::open(base, offset, chain)?;
    let bytes = source.len();
    let (changed_blocks, changed_bytes) = source
        .layers
        .last()
        .map_or((0, 0), |p| (p.header.records, p.header.changed));
    publish(out, |w| {
        w.write_all(prefix)?;
        let mut scratch = vec![0; BLOCK];
        for at in 0..bytes.div_ceil(BLOCK as u64) {
            source.next(&mut scratch)?;
            w.write_all(&scratch[..bytes_at(bytes, at)])?;
        }
        let hash = source.finish()?;
        Ok(AuxReport {
            bytes,
            sha256: hex(&hash),
            changed_blocks,
            changed_bytes,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    #[test]
    fn incompressible_xor_block_is_preserved_verbatim() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "v7-aux-incompressible-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir)?;
        let patch = dir.join("first");
        let recovered = dir.join("recovered");
        let mut random = 0x218b_9801_7df4_29cdu64;
        let mut bytes = vec![0u8; BLOCK];
        for chunk in bytes.chunks_exact_mut(8) {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            chunk.copy_from_slice(&random.to_le_bytes());
        }
        let result = (|| -> io::Result<()> {
            let report = save(None, &[], &patch, |w| w.write_all(&bytes))?;
            assert_eq!(report.changed_blocks, 1);
            assert_eq!(fs::metadata(&patch)?.len(), (HEADER + 8 + 4 + BLOCK) as u64);
            restore(None, &[patch.clone()], &recovered)?;
            assert_eq!(fs::read(&recovered)?, bytes);
            Ok(())
        })();
        for p in fs::read_dir(&dir)? {
            fs::remove_file(p?.path())?;
        }
        fs::remove_dir(dir)?;
        result
    }
    #[test]
    fn exact_sparse_growth_shrink_regrowth_and_wrong_parent() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "v7-aux-delta-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir)?;
        let b = dir.join("base");
        let mut a = vec![0x51; BLOCK * 3 + 89];
        fs::write(&b, &a)?;
        let mut ds = Vec::new();
        for i in 0..5 {
            match i {
                0 => (),
                1 => {
                    a[BLOCK + 8] = 1;
                    a.extend_from_slice(&[0; 512]);
                }
                2 => a.truncate(7),
                3 => {
                    a.resize(BLOCK * 4 + 3, 0);
                    a[BLOCK + 17] = 2;
                }
                _ => a.clear(),
            }
            let patch = dir.join(format!("patch{i}"));
            let report = save(Some(&b), &ds, &patch, |w| {
                for part in a.chunks(1541) {
                    w.write_all(part)?;
                }
                Ok(())
            })?;
            if i == 0 {
                assert_eq!(report.changed_blocks, 0);
            }
            ds.push(patch);
            let out = dir.join(format!("out{i}"));
            let recovered = restore(Some(&b), &ds, &out)?;
            assert_eq!(recovered.sha256, report.sha256);
            assert_eq!(fs::read(out)?, a);
        }
        let invalid_base = dir.join("wrong");
        fs::write(&invalid_base, vec![9; BLOCK * 3 + 89])?;
        assert!(restore(Some(&invalid_base), &ds, &dir.join("must-not-exist")).is_err());
        assert!(!dir.join("must-not-exist").exists());
        let last = ds.last().unwrap();
        let mut bad = fs::read(last)?;
        bad.push(0x70);
        fs::write(last, bad)?;
        assert!(restore(Some(&b), &ds, &dir.join("corrupt")).is_err());
        assert!(!dir.join("corrupt").exists());
        assert!(restore(Some(&b), &[], &dir.join("out0")).is_err());
        for p in fs::read_dir(&dir)? {
            fs::remove_file(p?.path())?;
        }
        fs::remove_dir(dir)?;
        Ok(())
    }
    #[test]
    fn new_sidecar_from_absent_base() -> io::Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "v7-sum-delta-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir)?;
        let patch = dir.join("first");
        let a = vec![0; BLOCK + 13];
        let x = save(None, &[], &patch, |w| w.write_all(&a))?;
        assert_eq!(x.changed_blocks, 0);
        let out = dir.join("sum");
        let y = restore(None, &[patch.clone()], &out)?;
        assert_eq!(x.sha256, y.sha256);
        assert_eq!(fs::read(&out)?, a);
        for p in [out, patch] {
            fs::remove_file(p)?;
        }
        fs::remove_dir(dir)?;
        Ok(())
    }
}
