//! Optional transport for PLBP4 and identity-aware PLBP5 byte streams.
use ring::digest::{Context, SHA256};
use serde_json::Value;
use std::{
    fs::{self, File},
    io::{self, BufWriter, Read, Write},
    path::Path,
    process::{Child, ChildStdout, Command, Stdio},
};
#[cfg(any(target_os = "linux", test))]
#[path = "parallel_checkpoint.rs"]
mod parallel_checkpoint;

pub const RAW: &str = "blueprint.bin";
pub const COMPRESSED: &str = "blueprint.bin.zst";
pub const FORMAT: &str = "zstd-1";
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
    if m["checkpoint_encoding"] != FORMAT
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
fn codec() -> Command {
    // Fixed system path on supported Linux servers; no shell interpretation.
    Command::new("/usr/bin/zstd")
}
fn parallel_enabled() -> io::Result<bool> {
    match std::env::var("ZOOM8_PARALLEL_CHECKPOINT_WRITE").as_deref() {
        Ok("1") if cfg!(target_os = "linux") => Ok(true),
        Err(std::env::VarError::NotPresent) | Ok("0") => Ok(false),
        _ => Err(invalid("ZOOM8_PARALLEL_CHECKPOINT_WRITE requires Linux and a value of 0 or 1")),
    }
}
pub fn require_encoder() -> io::Result<()> {
    if !cfg!(target_os = "linux") {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "compressed V7 writes require Linux",
        ));
    }
    parallel_enabled()?; // Validate before the single-generation rotation begins.
    if !codec()
        .arg("--version")
        .stdout(Stdio::null())
        .status()?
        .success()
    {
        return Err(invalid("zstd unavailable"));
    }
    Ok(())
}

struct Decoder {
    child: Child,
    output: Option<ChildStdout>,
    limit: u64,
    expect: String,
    count: u64,
    hash: Option<Context>,
}
impl Decoder {
    fn new(input: Stdio, limit: u64, expect: &str) -> io::Result<Self> {
        if !cfg!(target_os = "linux") {
            return Err(io::Error::new(io::ErrorKind::Unsupported,
                "this checkpoint requires the Linux zstd decoder; the raw checkpoint format works on both platforms"));
        }
        let mut child = codec()
            .args(["-qd", "-c"])
            .stdin(input)
            .stdout(Stdio::piped())
            .spawn()?;
        let output = child.stdout.take().unwrap();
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
struct HashReader {
    file: File,
    hash: Context,
}
impl Read for HashReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.file.read(buf)?;
        self.hash.update(&buf[..n]);
        Ok(n)
    }
}

/// Keep the result private until the same stream that populated it has been
/// authenticated. Plain, unmarked policy files retain their existing reader.
pub(crate) fn with_input<T>(
    path: &Path,
    marker: Option<&Value>,
    read: impl FnOnce(&mut dyn Read, u64, Option<&Value>) -> io::Result<T>,
) -> io::Result<T> {
    let compressed = path.file_name().and_then(|s| s.to_str()) == Some(COMPRESSED);
    if !compressed && marker.is_none() {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        return read(&mut file, len, None);
    }
    let dir = path.parent().ok_or_else(|| invalid("missing checkpoint directory"))?;
    let from_disk;
    let m = match marker {
        Some(m) => m,
        None => {
            from_disk = serde_json::from_reader(File::open(dir.join("complete.json"))?)?;
            &from_disk
        }
    };
    if check_path(dir, m)? != path || m["rules"] != crate::mixed::FORMAT_V7 {
        return Err(invalid("checkpoint declaration mismatch"));
    }
    if compressed {
        return read_compressed(path, m, |r, len| read(r, len, Some(m)));
    }
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let mut input = HashReader { file, hash: Context::new(&SHA256) };
    let value = read(&mut input, len, Some(m))?;
    if input.read(&mut [0])? != 0 || Some(hex(input.hash.finish()).as_str()) != m["checkpoint_sha256"].as_str() {
        return Err(invalid("checkpoint checksum mismatch"));
    }
    Ok(value)
}

// check_path has already validated the encoding, lengths and digest fields.
fn read_compressed<T>(
    path: &Path,
    m: &Value,
    inspect: impl FnOnce(&mut Decoder, u64) -> io::Result<T>,
) -> io::Result<T> {
    let size = m["checkpoint_uncompressed_bytes"].as_u64().unwrap();
    let expected = m["checkpoint_storage_bytes"].as_u64().unwrap();
    let (physical_sha, value) = readback(
        path, expected, size, m["checkpoint_sha256"].as_str().unwrap(),
        |decoder| inspect(decoder, size),
    )?;
    if Some(physical_sha.as_str()) != m["checkpoint_storage_sha256"].as_str() {
        return Err(invalid("compressed checkpoint checksum mismatch"));
    }
    Ok(value)
}

pub fn verify(dir: &Path, m: &Value) -> io::Result<()> {
    let path = check_path(dir, m)?;
    if path.file_name().and_then(|s| s.to_str()) == Some(COMPRESSED) {
        read_compressed(&path, m, |decoder, _| {
            let mut header = [0u8; 24];
            decoder.read_exact(&mut header)?;
            if (&header[..8] != b"PLBP4\0\0\0" && &header[..8] != crate::checkpoint_io::TAGGED_MAGIC)
                || Some(u64::from_le_bytes(header[8..16].try_into().unwrap())) != m["infosets"].as_u64()
                || Some(u64::from_le_bytes(header[16..24].try_into().unwrap())) != m["slots"].as_u64()
            {
                return Err(invalid("checkpoint dimensions differ from the decompressed header"));
            }
            Ok(())
        })?;
    } else if Some(sha_file(&path)?.as_str()) != m["checkpoint_sha256"].as_str() {
        return Err(invalid("checkpoint checksum mismatch"));
    }
    Ok(())
}
// Read the durable file once. One bounded producer hashes compressed bytes on
// their way to zstd; the caller consumes and authenticates its decoded output.
fn readback<T>(
    path: &Path,
    storage_bytes: u64,
    size: u64,
    logical_sha: &str,
    inspect: impl FnOnce(&mut Decoder) -> io::Result<T>,
) -> io::Result<(String, T)> {
    let mut file = File::open(path)?;
    if file.metadata()?.len() != storage_bytes {
        return Err(invalid("compressed checkpoint file differs from manifest"));
    }
    let mut decoder = Decoder::new(Stdio::piped(), size, logical_sha)?;
    let input = decoder.child.stdin.take().unwrap();
    std::thread::scope(move |scope| {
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
                    if sink.count != storage_bytes {
                        return Err(invalid("compressed checkpoint length changed during read"));
                    }
                    return Ok(hex(sink.hash.finish()));
                }
                sink.write_all(&buf[..n])?;
            }
        });
        let result = inspect(&mut decoder).and_then(|value| {
            if decoder.hash.is_some() {
                let mut buf = vec![0; 1 << 20];
                while decoder.read(&mut buf)? != 0 {}
            }
            Ok(value)
        });
        // If a header, decode or length check failed, unblock any producer
        // blocked on a full stdin pipe before waiting for that producer.
        drop(decoder);
        let supplied = feeder
            .join()
            .map_err(|_| io::Error::other("checkpoint I/O thread panicked"))?;
        let value = result?;
        Ok((supplied?, value))
    })
}

pub struct Encoded {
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
    emit: impl FnOnce(&mut dyn Write) -> io::Result<()>,
) -> io::Result<Encoded> {
    let parallel = parallel_enabled()?;
    let target = dir.join(COMPRESSED);
    let tmp = dir.join("blueprint.zst.tmp");
    if target.try_exists()? {
        return Err(io::ErrorKind::AlreadyExists.into());
    }
    let file = File::create_new(&tmp)?;
    struct Partial<'a>(&'a Path, bool);
    impl Drop for Partial<'_> {
        fn drop(&mut self) {
            if self.1 { let _ = fs::remove_file(self.0); }
        }
    }
    let mut partial = Partial(&tmp, parallel);
    // The caller owns a freshly created uncommitted checkpoint directory. V7
    // may already have retired its predecessor. Only successful verification
    // permits publication of the payload and then the caller's complete marker.
    // The encoder must be reaped even if emission, spawning a worker, or a
    // library caller unwinding through emit interrupts an otherwise valid save.
    struct Encoder(Child);
    impl Drop for Encoder {
        fn drop(&mut self) {
            if !matches!(self.0.try_wait(), Ok(Some(_))) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
    }
    let destination = if parallel { Stdio::piped() } else { file.try_clone()?.into() };
    let mut child = Encoder(codec()
        .args(["-q", "-1", "--check", "-c"])
        .arg(format!("-T{}", threads.clamp(1, 4)))
        .stdin(Stdio::piped())
        .stdout(destination)
        .spawn()?);
    let stdin = child.0.stdin.take().unwrap();
    let supply = move || {
        let mut data = CountingHash {
            out: BufWriter::with_capacity(1 << 20, stdin),
            hash: Context::new(&SHA256), count: 0,
        };
        emit(&mut data).and_then(|_| data.flush())?;
        Ok::<_, io::Error>((data.count, hex(data.hash.finish())))
    };
    let output = child.0.stdout.take();
    let (emitted, expected_storage) = if let Some(stdout) = output {
        #[cfg(target_os = "linux")]
        {
            std::thread::scope(|scope| -> io::Result<_> {
                let encoder = &mut child.0;
                let output_file = &file;
                let worker = std::thread::Builder::new().name("v7-zstd-output".into())
                    .spawn_scoped(scope, move || {
                        let result = parallel_checkpoint::drain(stdout, output_file);
                        if result.is_err() { let _ = encoder.kill(); }
                        result
                    })?;
                let emitted = supply();
                // Return the concrete write error (e.g. ENOSPC) before EPIPE
                // observed by the source after the output worker stops zstd.
                let drained = worker.join().map_err(|_| invalid("zstd output worker panicked"))??;
                Ok((emitted, Some(drained)))
            })?
        }
        #[cfg(not(target_os = "linux"))]
        { drop(stdout); unreachable!("parallel compressed saves require Linux"); }
    } else {
        (supply(), None::<u64>)
    };
    let (count, logical_sha) = emitted?;
    let status = child.0.wait()?;
    if !status.success() || count != size {
        return Err(invalid("incomplete zstd checkpoint write"));
    }
    file.sync_all()?;
    let storage_bytes = file.metadata()?.len();
    if expected_storage.is_some_and(|expected| storage_bytes != expected) {
        return Err(invalid("parallel checkpoint storage length mismatch"));
    }
    #[cfg(target_os = "linux")]
    if parallel {
        use std::os::fd::IntoRawFd;
        // On Linux the fd is consumed even when close reports EINTR. Never
        // retry its number; another worker could already have reused it.
        if unsafe { libc::close(file.into_raw_fd()) } != 0 {
            return Err(io::Error::last_os_error());
        }
    } else { drop(file); }
    #[cfg(not(target_os = "linux"))]
    drop(file);
    let (storage_sha, ()) = readback(&tmp, storage_bytes, size, &logical_sha, |_| Ok(()))?;
    fs::rename(&tmp, target)?;
    partial.1 = false;
    Ok(Encoded {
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
