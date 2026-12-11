//! Versioned, optional transport for the unchanged PLBP4 byte stream.
use ring::digest::{Context, SHA256};
use serde_json::Value;
use std::{
    fs::{self, File},
    io::{self, BufWriter, Read, Write},
    path::Path,
    process::{Child, Command, Stdio},
};

pub const RAW: &str = "blueprint.bin";
pub const COMPRESSED: &str = "blueprint.bin.zst";
pub const FORMAT: &str = "zstd-1";
pub const DEFERRED_FORMAT: &str = "zstd-deferred-1";
fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}
fn hex(digest: ring::digest::Digest) -> String {
    digest.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}
fn plain(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|m| {
        #[cfg(windows)]
        {
            use std::os::windows::fs::MetadataExt;
            if m.file_attributes() & 0x400 != 0 {
                return false;
            }
        }
        m.file_type().is_file()
    })
}
pub fn logical_length(rows: u64, slots: u64) -> io::Result<u64> {
    rows.checked_mul(18)
        .and_then(|v| v.checked_add(24))
        .and_then(|v| v.checked_add(slots.checked_mul(4)?))
        .ok_or_else(|| invalid("PLBP4 size overflow"))
}
pub fn payload_name(m: &Value) -> io::Result<&'static str> {
    if m.get("checkpoint_encoding").is_none() {
        if [
            "checkpoint_storage_sha256",
            "checkpoint_storage_bytes",
            "checkpoint_uncompressed_bytes",
        ]
        .iter()
        .any(|k| m.get(k).is_some())
        {
            return Err(invalid("unclaimed checkpoint encoding metadata"));
        }
        return Ok(RAW);
    }
    let num = |key: &str| {
        m[key]
            .as_u64()
            .ok_or_else(|| invalid("missing checkpoint dimension"))
    };
    let valid_digest = |key: &str| {
        m[key]
            .as_str()
            .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
    };
    if (m["checkpoint_encoding"] != FORMAT && m["checkpoint_encoding"] != DEFERRED_FORMAT)
        || m["rules"] != crate::mixed::FORMAT_V7
        || num("checkpoint_uncompressed_bytes")? != logical_length(num("infosets")?, num("slots")?)?
        || num("checkpoint_storage_bytes")? == 0
        || !valid_digest("checkpoint_storage_sha256")
        || !valid_digest("checkpoint_sha256")
    {
        return Err(invalid("invalid or unsupported checkpoint encoding"));
    }
    Ok(COMPRESSED)
}
pub fn check_path(dir: &Path, m: &Value) -> io::Result<std::path::PathBuf> {
    let name = payload_name(m)?;
    let other = dir.join(if name == RAW { COMPRESSED } else { RAW });
    match fs::symlink_metadata(other) {
        Ok(_) => return Err(invalid("two conflicting checkpoint payloads")),
        Err(e) if e.kind() == io::ErrorKind::NotFound => (),
        Err(e) => return Err(e),
    }
    let path = dir.join(name);
    if !plain(&path) {
        return Err(invalid("checkpoint payload missing or not a regular file"));
    }
    Ok(path)
}
pub fn sha_file(path: &Path) -> io::Result<String> {
    let mut hash = Context::new(&SHA256);
    let mut file = File::open(path)?;
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            return Ok(hex(hash.finish()));
        }
        hash.update(&buf[..n]);
    }
}
// Native Linux keeps its original fixed zstd path. Windows tests use only an
// explicitly selected interpreter with isolated Python 3.14 stdlib, no shell.
fn codec(threads: Option<usize>, check: bool) -> io::Result<Command> {
    if cfg!(target_os = "linux") {
        let mut cmd = Command::new("/usr/bin/zstd");
        if check {
            cmd.arg("--version");
        } else if let Some(t) = threads {
            cmd.args(["-q", "-1", "--check", "-c"])
                .arg(format!("-T{}", t.clamp(1, 4)));
        } else {
            cmd.args(["-qd", "-c"]);
        }
        return Ok(cmd);
    }
    let python = std::env::var_os("ZOOM8_ZSTD_PYTHON").map(std::path::PathBuf::from);
    if !cfg!(windows)
        || !python
            .as_ref()
            .is_some_and(|p| p.is_absolute() && p.is_file())
    {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "use Linux zstd or set ZOOM8_ZSTD_PYTHON to an absolute Windows Python 3.14 path",
        ));
    }
    let mut cmd = Command::new(python.unwrap());
    cmd.args(["-I", "-c"]);
    if check {
        cmd.arg("from compression import zstd");
    } else if let Some(t) = threads {
        cmd.arg(
            r#"import sys, shutil
from compression import zstd as z
p = z.CompressionParameter
opts = {p.compression_level: 1, p.checksum_flag: 1, p.nb_workers: int(sys.argv[1])}
with z.open(sys.stdout.buffer, 'wb', options=opts) as dst:
    shutil.copyfileobj(sys.stdin.buffer, dst, 1048576)"#,
        )
        .arg(t.clamp(1, 4).to_string());
    } else {
        cmd.arg(
            r#"import sys, shutil
from compression import zstd as z
try:
    with z.open(sys.stdin.buffer, 'rb') as src:
        shutil.copyfileobj(src, sys.stdout.buffer, 1048576)
except (z.ZstdError, EOFError, BrokenPipeError):
    sys.exit(1)"#,
        );
    }
    Ok(cmd)
}
pub fn require_encoder() -> io::Result<()> {
    if !codec(None, true)?.stdout(Stdio::null()).status()?.success() {
        return Err(invalid("zstd unavailable"));
    }
    Ok(())
}

// This filter is inside the zstd transport. Both hashes around it still refer
// to the native PLBP4 bytes and the physical compressed bytes, respectively.
// The index is in near-key order. Modular differences and byte planes group
// high zero bytes and repeated flags; offsets, keys and widths stay lossless.
// We never sort or renumber rows and never need a second full table.
const MARKER_MAGIC: &[u8; 8] = b"V7COL1\0\0";
const NATIVE_MAGIC: &[u8; 8] = b"PLBP4\0\0\0";
const BLOCK_ROWS: u64 = 65536;
const ROW_BYTES: usize = 18;

#[derive(Default)]
struct Layout {
    rows: Option<u64>,
    scratch: Vec<u8>,
}
impl Layout {
    fn block_bytes(&self) -> usize {
        self.rows
            .map_or(24, |n| n.min(BLOCK_ROWS) as usize * ROW_BYTES)
    }
    fn convert(&mut self, data: &mut [u8], encode: bool) -> io::Result<()> {
        let Some(rows) = self.rows else {
            let (from, to) = if encode {
                (NATIVE_MAGIC, MARKER_MAGIC)
            } else {
                (MARKER_MAGIC, NATIVE_MAGIC)
            };
            if &data[..8] != from {
                return Err(invalid("invalid deferred checkpoint magic"));
            }
            data[..8].copy_from_slice(to);
            self.rows = Some(u64::from_le_bytes(data[8..16].try_into().unwrap()));
            return Ok(());
        };
        let n = rows.min(BLOCK_ROWS) as usize;
        self.scratch.resize(data.len(), 0);
        let mut prev = 0u64;
        if encode {
            for (i, row) in data.chunks_exact_mut(ROW_BYTES).enumerate() {
                let key = u64::from_le_bytes(row[..8].try_into().unwrap());
                row[..8].copy_from_slice(&key.wrapping_sub(prev).to_le_bytes());
                prev = key;
                for (j, &v) in row.iter().enumerate() {
                    self.scratch[j * n + i] = v;
                }
            }
            data.copy_from_slice(&self.scratch);
        } else {
            self.scratch.copy_from_slice(data);
            for (i, row) in data.chunks_exact_mut(ROW_BYTES).enumerate() {
                for (j, v) in row.iter_mut().enumerate() {
                    *v = self.scratch[j * n + i];
                }
                prev = prev.wrapping_add(u64::from_le_bytes(row[..8].try_into().unwrap()));
                row[..8].copy_from_slice(&prev.to_le_bytes());
            }
        }
        self.rows = Some(rows - n as u64);
        Ok(())
    }
}

struct MarkerWriter<W> {
    sink: W,
    layout: Layout,
    pending: Vec<u8>,
}
impl<W: Write> MarkerWriter<W> {
    fn new(sink: W) -> Self {
        Self {
            sink,
            layout: Layout::default(),
            pending: Vec::new(),
        }
    }
}
impl<W: Write> Write for MarkerWriter<W> {
    fn write(&mut self, src: &[u8]) -> io::Result<usize> {
        let size = self.layout.block_bytes();
        if size == 0 {
            return self.sink.write(src);
        }
        let n = src.len().min(size - self.pending.len());
        self.pending.extend_from_slice(&src[..n]);
        if self.pending.len() == size {
            self.layout.convert(&mut self.pending, true)?;
            self.sink.write_all(&self.pending)?;
            self.pending.clear();
        }
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        if self.layout.block_bytes() != 0 {
            return Err(invalid("incomplete deferred checkpoint index"));
        }
        self.sink.flush()
    }
}

struct MarkerReader<R> {
    source: R,
    layout: Layout,
    pending: io::Cursor<Vec<u8>>,
}
impl<R: Read> MarkerReader<R> {
    fn new(source: R) -> Self {
        Self {
            source,
            layout: Layout::default(),
            pending: io::Cursor::default(),
        }
    }
}
impl<R: Read> Read for MarkerReader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        if self.pending.position() == self.pending.get_ref().len() as u64 {
            let size = self.layout.block_bytes();
            if size == 0 {
                return self.source.read(out);
            }
            self.pending.get_mut().resize(size, 0);
            self.source.read_exact(self.pending.get_mut())?;
            self.layout.convert(self.pending.get_mut(), false)?;
            self.pending.set_position(0);
        }
        self.pending.read(out)
    }
}

struct Decoder {
    child: Child,
    output: Option<Box<dyn Read>>,
    limit: u64,
    expect: String,
    count: u64,
    hash: Option<Context>,
}
impl Decoder {
    fn new(input: Stdio, limit: u64, expect: &str, deferred: bool) -> io::Result<Self> {
        let mut child = codec(None, false)?
            .stdin(input)
            .stdout(Stdio::piped())
            .spawn()?;
        let pipe = child.stdout.take().unwrap();
        let output: Box<dyn Read> = if deferred {
            Box::new(MarkerReader::new(pipe))
        } else {
            Box::new(pipe)
        };
        Ok(Self {
            child,
            output: Some(output),
            limit,
            expect: expect.into(),
            count: 0,
            hash: Some(Context::new(&SHA256)),
        })
    }
}
impl Read for Decoder {
    fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
        if b.is_empty() || self.hash.is_none() {
            return Ok(0);
        }
        let n = self.output.as_mut().unwrap().read(b)?;
        if n == 0 {
            if !self.child.wait()?.success()
                || self.count != self.limit
                || hex(self.hash.take().unwrap().finish()) != self.expect
            {
                return Err(invalid(
                    "decoded checkpoint hash, length or zstd status mismatch",
                ));
            }
        } else {
            self.count = self
                .count
                .checked_add(n as u64)
                .ok_or_else(|| invalid("decoded checkpoint too large"))?;
            if self.count > self.limit {
                return Err(invalid("decoded checkpoint exceeds declared size"));
            }
            self.hash.as_mut().unwrap().update(&b[..n]);
        }
        Ok(n)
    }
}
impl Drop for Decoder {
    fn drop(&mut self) {
        if self.hash.is_some() {
            drop(self.output.take());
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}
pub(crate) fn open_input(path: &Path) -> io::Result<(Box<dyn Read>, u64, bool)> {
    if path.file_name().and_then(|s| s.to_str()) != Some(COMPRESSED) {
        let f = File::open(path)?;
        let len = f.metadata()?.len();
        return Ok((Box::new(f), len, false));
    }
    let dir = path
        .parent()
        .ok_or_else(|| invalid("missing checkpoint directory"))?;
    let m: Value = serde_json::from_reader(File::open(dir.join("complete.json"))?)?;
    if check_path(dir, &m)? != path || payload_name(&m)? != COMPRESSED {
        return Err(invalid("checkpoint declaration mismatch"));
    }
    let len = m["checkpoint_uncompressed_bytes"].as_u64().unwrap();
    Ok((
        Box::new(Decoder::new(
            File::open(path)?.into(),
            len,
            m["checkpoint_sha256"].as_str().unwrap(),
            m["checkpoint_encoding"] == DEFERRED_FORMAT,
        )?),
        len,
        true,
    ))
}
pub fn verify(dir: &Path, m: &Value) -> io::Result<()> {
    let path = check_path(dir, m)?;
    if path.file_name().and_then(|s| s.to_str()) == Some(COMPRESSED) {
        if Some(path.metadata()?.len()) != m["checkpoint_storage_bytes"].as_u64() {
            return Err(invalid("compressed checkpoint file differs from manifest"));
        }
        let physical_sha = readback(
            &path,
            m["checkpoint_uncompressed_bytes"].as_u64().unwrap(),
            m["checkpoint_sha256"].as_str().unwrap(),
            m["checkpoint_encoding"] == DEFERRED_FORMAT,
            |decoder| {
                let mut header = [0u8; 24];
                decoder.read_exact(&mut header)?;
                if &header[..8] != b"PLBP4\0\0\0"
                    || Some(u64::from_le_bytes(header[8..16].try_into().unwrap()))
                        != m["infosets"].as_u64()
                    || Some(u64::from_le_bytes(header[16..24].try_into().unwrap()))
                        != m["slots"].as_u64()
                {
                    return Err(invalid(
                        "checkpoint dimensions differ from the decompressed header",
                    ));
                }
                Ok(())
            },
        )?;
        if Some(physical_sha.as_str()) != m["checkpoint_storage_sha256"].as_str() {
            return Err(invalid("compressed checkpoint checksum mismatch"));
        }
    } else if Some(sha_file(&path)?.as_str()) != m["checkpoint_sha256"].as_str() {
        return Err(invalid("checkpoint checksum mismatch"));
    }
    Ok(())
}
// Read the durable file once. One bounded producer hashes compressed bytes on
// their way to zstd; the caller consumes and authenticates its decoded output.
fn readback(
    path: &Path,
    size: u64,
    logical_sha: &str,
    deferred: bool,
    inspect: impl FnOnce(&mut Decoder) -> io::Result<()>,
) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut decoder = Decoder::new(Stdio::piped(), size, logical_sha, deferred)?;
    let input = decoder.child.stdin.take().unwrap();
    std::thread::scope(|scope| {
        let feeder = scope.spawn(move || -> io::Result<String> {
            let mut sink = CountingHash {
                out: input,
                count: 0,
                hash: Context::new(&SHA256),
            };
            let mut buf = vec![0; 1 << 20];
            loop {
                let n = file.read(&mut buf)?;
                if n == 0 {
                    return Ok(hex(sink.hash.finish()));
                }
                sink.write_all(&buf[..n])?;
            }
        });
        let result = inspect(&mut decoder).and_then(|()| {
            let mut buf = vec![0; 1 << 20];
            while decoder.read(&mut buf)? != 0 {}
            Ok(())
        });
        // If a header, decode or length check failed, unblock any producer
        // blocked on a full stdin pipe before waiting for that producer.
        drop(decoder);
        let supplied = feeder
            .join()
            .map_err(|_| io::Error::other("checkpoint I/O thread panicked"))?;
        result?;
        supplied
    })
}

pub struct Encoded {
    pub format: &'static str,
    pub logical_sha: String,
    pub logical_bytes: u64,
    pub storage_sha: String,
    pub storage_bytes: u64,
}
struct CountingHash<W> {
    out: W,
    count: u64,
    hash: Context,
}
impl<W: Write> Write for CountingHash<W> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        let n = self.out.write(b)?;
        self.hash.update(&b[..n]);
        self.count += n as u64;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}
pub(crate) fn save(
    dir: &Path,
    threads: usize,
    size: u64,
    deferred: bool,
    emit: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> io::Result<Encoded> {
    let target = dir.join(COMPRESSED);
    let tmp = dir.join("blueprint.zst.tmp");
    if target.try_exists()? {
        return Err(io::ErrorKind::AlreadyExists.into());
    }
    let file = File::create_new(&tmp)?;
    // The caller owns a freshly created uncommitted checkpoint directory. On error
    // the old complete generations stay intact and the partial file is never selected.
    let mut child = codec(Some(threads), false)?
        .stdin(Stdio::piped())
        .stdout(file.try_clone()?)
        .spawn()?;
    let stdin = child.stdin.take().unwrap();
    let pipe = BufWriter::with_capacity(1 << 20, stdin);
    let out: Box<dyn Write> = if deferred {
        Box::new(MarkerWriter::new(pipe))
    } else {
        Box::new(pipe)
    };
    let mut data = CountingHash {
        out,
        hash: Context::new(&SHA256),
        count: 0,
    };
    let written = emit(&mut data).and_then(|_| data.flush());
    drop(data.out);
    let status = child.wait()?;
    written?;
    if !status.success() || data.count != size {
        return Err(invalid("incomplete zstd checkpoint write"));
    }
    let logical_sha = hex(data.hash.finish());
    file.sync_all()?;
    let storage_bytes = file.metadata()?.len();
    drop(file);
    let storage_sha = readback(&tmp, size, &logical_sha, deferred, |_| Ok(()))?;
    fs::rename(tmp, target)?;
    Ok(Encoded {
        format: if deferred { DEFERRED_FORMAT } else { FORMAT },
        logical_sha,
        logical_bytes: size,
        storage_sha,
        storage_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn marker_filter_preserves_fragmented_logical_stream_and_rejects_truncation() {
        for n in [0usize, 1, 65_535, 65_536, 65_537] {
            let mut raw = b"PLBP4\0\0\0".to_vec();
            raw.extend((n as u64).to_le_bytes());
            raw.extend((n as u64 * 8).to_le_bytes());
            for i in 0..n as u64 {
                raw.extend((i.wrapping_mul(0xFAFA_0000_0000_0000) | 1).to_le_bytes());
                raw.extend(((i << 31) ^ i).to_le_bytes());
                raw.extend([1 + (i % 8) as u8, (i % 2) as u8]);
            }
            raw.extend([0x80, 0, 0, 1].repeat(n * 8));
            let mut encoded = Vec::new();
            let mut writer = MarkerWriter::new(&mut encoded);
            for c in raw.chunks(179) {
                writer.write_all(c).unwrap();
            }
            writer.flush().unwrap();
            drop(writer);
            assert_eq!(encoded.len(), raw.len());
            assert_ne!(encoded, raw);
            let mut decoded = Vec::new();
            MarkerReader::new(&encoded[..])
                .read_to_end(&mut decoded)
                .unwrap();
            assert_eq!(decoded, raw);
            let short = &encoded[..23 + n * 18];
            assert!(MarkerReader::new(short)
                .read_to_end(&mut Vec::new())
                .is_err());
            encoded[0] ^= 1;
            assert!(MarkerReader::new(&encoded[..])
                .read_to_end(&mut Vec::new())
                .is_err());
        }
    }
    #[test]
    fn both_zstd_layouts_verify_and_restore_native_bytes() {
        // The streaming transform above is tested even on machines without zstd.
        if std::env::var_os("ZOOM8_ZSTD_PYTHON").is_none() && require_encoder().is_err() {
            return;
        }
        require_encoder().unwrap();
        let id = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("v7-codec-{}-{id}", std::process::id()));
        let table = crate::store::Store::with_packed_index(800_000, 80_000);
        for i in 0..66_000u64 {
            let slot = table.infoset(
                i.wrapping_mul(0x9e37_79b9_7f4a_7c15),
                (i % 169) as u32,
                3,
                169,
                i % 3 == 0,
            );
            if i % 9 == 0 {
                table.add_regret(slot, 2, -50.);
            }
        }
        std::fs::create_dir_all(&root).unwrap();
        let native = root.join("reference.bin");
        crate::checkpoint_io::save(&table, &native).unwrap();
        let bytes = fs::read(&native).unwrap();
        for deferred in [false, true] {
            let dir = root.join(deferred.to_string());
            fs::create_dir(&dir).unwrap();
            let encoded = save(&dir, 2, bytes.len() as u64, deferred, |out| {
                out.write_all(&bytes)
            })
            .unwrap();
            assert_eq!(encoded.logical_sha, sha_file(&native).unwrap());
            let mut m = serde_json::json!({"rules":crate::mixed::FORMAT_V7, "infosets":table.infosets(),"slots":table.used_slots(),
                "checkpoint_encoding":encoded.format,"checkpoint_uncompressed_bytes":encoded.logical_bytes,
                "checkpoint_storage_bytes":encoded.storage_bytes,"checkpoint_storage_sha256":encoded.storage_sha,
                "checkpoint_sha256":encoded.logical_sha});
            fs::write(dir.join("complete.json"), serde_json::to_vec(&m).unwrap()).unwrap();
            verify(&dir, &m).unwrap();
            let restored =
                crate::checkpoint_io::load_packed(&dir.join(COMPRESSED), 0, 0, false).unwrap();
            let out = dir.join("ordered.bin");
            crate::checkpoint_io::save_in_reference_order(&restored, &dir.join(COMPRESSED), &out)
                .unwrap();
            assert_eq!(sha_file(&out).unwrap(), encoded.logical_sha);
            let payload = dir.join(COMPRESSED);
            for limit in [encoded.logical_bytes - 1, encoded.logical_bytes + 1] {
                assert!(
                    readback(&payload, limit, &encoded.logical_sha, deferred, |_| Ok(())).is_err()
                );
            }
            for key in ["checkpoint_sha256", "checkpoint_storage_sha256"] {
                let mut bad = m.clone();
                bad[key] = serde_json::json!("0".repeat(64));
                assert!(verify(&dir, &bad).is_err());
            }
            let mut bad = m.clone();
            bad["slots"] = serde_json::json!(table.used_slots() - 1);
            bad["checkpoint_uncompressed_bytes"] = serde_json::json!(encoded.logical_bytes - 4);
            assert!(verify(&dir, &bad).is_err());
            m["checkpoint_encoding"] =
                serde_json::json!(if deferred { FORMAT } else { DEFERRED_FORMAT });
            assert!(verify(&dir, &m).is_err());
            m["checkpoint_encoding"] = serde_json::json!(encoded.format);
            let mut corrupt = fs::read(&payload).unwrap();
            // Mutate a checksum byte without changing the physical file length.
            *corrupt.last_mut().unwrap() ^= 1;
            fs::write(&payload, corrupt).unwrap();
            assert!(verify(&dir, &m).is_err());
            assert!(crate::checkpoint_io::load_packed(&payload, 0, 0, false).is_err());
        }
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn compressed_marker_requires_matching_plbp4_dimensions_and_storage_identity() {
        let marked = serde_json::json!({"rules":crate::mixed::FORMAT_V7, "infosets":1, "slots":2,
            "checkpoint_encoding":"zstd-1","checkpoint_uncompressed_bytes":50,"checkpoint_storage_bytes":45,
            "checkpoint_sha256":"a".repeat(64),"checkpoint_storage_sha256":"b".repeat(64)});
        assert_eq!(payload_name(&marked).unwrap(), "blueprint.bin.zst");
        let mut broken = marked.clone();
        broken["slots"] = serde_json::json!(3);
        assert!(payload_name(&broken).is_err());
        broken
            .as_object_mut()
            .unwrap()
            .remove("checkpoint_encoding");
        assert!(payload_name(&broken).is_err());
        assert_eq!(
            payload_name(&serde_json::json!({})).unwrap(),
            "blueprint.bin"
        );
    }
}
