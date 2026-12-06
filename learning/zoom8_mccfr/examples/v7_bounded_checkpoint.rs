//! Offline, zero-iteration round trip from a native frozen V7 checkpoint.
//! Each command runs in its own process. The save command only opens the disk state.
#[path = "../src/compact_disk_index.rs"]
mod compact_disk_index;

use compact_disk_index::CompactIndex;
use ring::digest::{Context, SHA256};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"PLBP4\0\0\0";
const CHUNK: usize = 4 << 20;
const SIDECARS: [(&str, &str); 3] = [
    ("v7-street-stats.bin", "street_stats_sha256"),
    ("preflop-fill.bin", "preflop_fill_sha256"),
    ("snapshots.sum", "snapshot_sha256"),
];
const INDEX_FILES: [&str; 3] = ["records.bin", "directory.bin", "complete.bin"];
const STATE_MANIFEST: &str = "state.json";

#[derive(Serialize, Deserialize)]
struct State {
    format: String,
    source_marker: Value,
    arena_sha256: String,
    index_sha256: BTreeMap<String, String>,
}

fn check(ok: bool, msg: &str) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::new(io::ErrorKind::InvalidData, msg))
    }
}

fn header(marker: &Value, field: &str) -> io::Result<u64> {
    marker[field]
        .as_u64()
        .ok_or_else(|| io::Error::other(format!("missing {field}")))
}

fn fresh_dir(source: &Path, dest: &Path) -> io::Result<()> {
    let parent = dest
        .parent()
        .ok_or_else(|| io::Error::other("missing output parent"))?;
    let full_parent = parent.canonicalize()?;
    check(
        !full_parent.starts_with(source.canonicalize()?),
        "output nested inside input",
    )?;
    fs::create_dir(dest)
}

fn open_read(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_SEQUENTIAL_SCAN lets the cache release consumed file pages promptly.
        options.custom_flags(0x0800_0000);
    }
    options.open(path)
}

fn open_write(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_WRITE_THROUGH bounds the OS backlog of dirty output pages.
        options.custom_flags(0x8000_0000);
    }
    options.open(path)
}

fn hex(c: Context) -> String {
    c.finish()
        .as_ref()
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

struct Hashed<W> {
    inner: W,
    digest: Context,
}

impl<W: Write> Hashed<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            digest: Context::new(&SHA256),
        }
    }
}
impl<W: Write> Write for Hashed<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(bytes)?;
        self.digest.update(&bytes[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn transfer(input: &mut impl Read, output: &mut impl Write) -> io::Result<(u64, String)> {
    let mut chunk = vec![0; CHUNK];
    let mut bytes = 0;
    let mut digest = Context::new(&SHA256);
    loop {
        let n = input.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        output.write_all(&chunk[..n])?;
        digest.update(&chunk[..n]);
        bytes += n as u64;
    }
    Ok((bytes, hex(digest)))
}

fn hash_file(path: &Path) -> io::Result<String> {
    Ok(transfer(&mut open_read(path)?, &mut io::sink())?.1)
}

fn copy_sides(from: &Path, to: &Path, marker: &Value) -> io::Result<()> {
    for (file, field) in SIDECARS {
        let expected = marker[field].as_str();
        if file != "snapshots.sum" || header(marker, "snapshot_count")? != 0 {
            check(expected.is_some(), &format!("missing hash for {file}"))?;
        }
        let Some(wanted) = expected else {
            check(!from.join(file).try_exists()?, "unexpected sidecar")?;
            continue;
        };
        let mut output = open_write(&to.join(file))?;
        let (_, actual) = transfer(&mut open_read(&from.join(file))?, &mut output)?;
        output.sync_all()?;
        check(
            actual == wanted,
            &format!("input sidecar hash mismatch: {file}"),
        )?;
        drop(output);
        check(
            hash_file(&to.join(file))? == wanted,
            &format!("written sidecar hash mismatch: {file}"),
        )?;
    }
    Ok(())
}

fn write_marker<T: Serialize>(dest: &Path, value: &T) -> io::Result<()> {
    let temporary = dest.with_extension("pending");
    let mut file = File::create_new(&temporary)?;
    serde_json::to_writer_pretty(&mut file, value)?;
    file.sync_all()?;
    drop(file);
    fs::rename(temporary, dest)
}

fn index_hashes(path: &Path) -> io::Result<BTreeMap<String, String>> {
    INDEX_FILES
        .iter()
        .map(|name| Ok((name.to_string(), hash_file(&path.join(name))?)))
        .collect()
}

fn stage(event: &str) {
    println!("{}", json!({"phase":event}));
}

fn check_lookups(bp: &Path, index: &CompactIndex) -> io::Result<u64> {
    let mut file = File::open(bp)?;
    let samples = index.rows().min(1024);
    for i in 0..samples {
        let idx = (i as u128 * index.rows().saturating_sub(1) as u128
            / samples.saturating_sub(1).max(1) as u128) as u64;
        file.seek(SeekFrom::Start(24 + idx * 18))?;
        let mut rec = [0u8; 18];
        file.read_exact(&mut rec)?;
        let key = u64::from_le_bytes(rec[..8].try_into().unwrap());
        let offset = u64::from_le_bytes(rec[8..16].try_into().unwrap());
        let at = index
            .lookup(key)?
            .ok_or_else(|| io::Error::other("lookup missed source key"))?;
        check(
            at.key == key
                && at.offset == offset
                && at.actions == rec[16]
                && u8::from(at.average) == rec[17],
            "lookup returned different row",
        )?;
    }
    Ok(samples)
}

fn import(source: &Path, state: &Path) -> io::Result<()> {
    let marker: Value = serde_json::from_reader(File::open(source.join("complete.json"))?)?;
    check(
        marker["rules"] == "zoom8-mixed-depth-v7",
        "V7 checkpoint required",
    )?;
    let blueprint = source.join("blueprint.bin");
    let rows = header(&marker, "infosets")?;
    let slots = header(&marker, "slots")?;
    stage("authenticate_source");
    check(
        marker["checkpoint_sha256"] == hash_file(&blueprint)?,
        "source blueprint digest mismatch",
    )?;
    fresh_dir(source, state)?;
    let index_dir = state.join("index");
    stage("build_compact_index");
    let index = CompactIndex::build(&blueprint, &index_dir)?;
    check(
        rows == index.rows() && slots == index.slots(),
        "checkpoint shape mismatch",
    )?;
    let lookup_count = check_lookups(&blueprint, &index)?;
    drop(index);
    stage("copy_native_i32_arena");
    let mut source_blueprint = open_read(&blueprint)?;
    let data_offset = rows
        .checked_mul(18)
        .and_then(|bytes| bytes.checked_add(24))
        .ok_or_else(|| io::Error::other("row area exceeds address space"))?;
    source_blueprint.seek(SeekFrom::Start(data_offset))?;
    let mut arena = open_write(&state.join("arena.i32"))?;
    let (bytes, arena_sha256) = transfer(&mut source_blueprint, &mut arena)?;
    check(
        Some(bytes) == slots.checked_mul(4),
        "incorrect arena length",
    )?;
    arena.sync_all()?;
    drop(arena);
    stage("authenticate_working_state");
    let index_sha256 = index_hashes(&index_dir)?;
    copy_sides(source, state, &marker)?;
    let manifest = State {
        format: "v7-bounded-frozen-state-v1".into(),
        source_marker: marker,
        arena_sha256,
        index_sha256,
    };
    write_marker(&state.join(STATE_MANIFEST), &manifest)?;
    println!(
        "{}",
        json!({"phase":"import_completed","rows":rows,"slots":slots,
        "native_lookup_probes":lookup_count,"training_iterations":0})
    );
    Ok(())
}

fn save(state: &Path, dest: &Path) -> io::Result<()> {
    let manifest: State = serde_json::from_reader(File::open(state.join(STATE_MANIFEST))?)?;
    check(
        manifest.format == "v7-bounded-frozen-state-v1",
        "unknown state format",
    )?;
    let mut marker = manifest.source_marker;
    let rows = header(&marker, "infosets")?;
    let slots = header(&marker, "slots")?;
    let index_dir = state.join("index");
    stage("authenticate_reopened_index");
    check(
        index_hashes(&index_dir)? == manifest.index_sha256,
        "compact index digest mismatch",
    )?;
    let index = CompactIndex::open(&index_dir)?;
    check(
        index.rows() == rows && index.slots() == slots,
        "working state shape mismatch",
    )?;
    fresh_dir(state, dest)?;
    stage("export_sorted_native_rows");
    let output = dest.join("blueprint.bin");
    let mut native = BufWriter::with_capacity(CHUNK, Hashed::new(open_write(&output)?));
    native.write_all(MAGIC)?;
    native.write_all(&rows.to_le_bytes())?;
    native.write_all(&slots.to_le_bytes())?;
    index.write_plbp4_rows(&mut native)?;
    stage("export_native_i32_arena");
    let (bytes, actual_arena) = transfer(&mut open_read(&state.join("arena.i32"))?, &mut native)?;
    check(
        Some(bytes) == slots.checked_mul(4) && actual_arena == manifest.arena_sha256,
        "working arena integrity mismatch",
    )?;
    native.flush()?;
    let file = native.into_inner().map_err(|e| e.into_error())?;
    file.inner.sync_all()?;
    drop(file.inner);
    let expected = hex(file.digest);
    stage("verify_written_blueprint");
    check(
        expected == hash_file(&output)?,
        "written native blueprint digest mismatch",
    )?;
    copy_sides(state, dest, &marker)?;
    let original_hash = marker["checkpoint_sha256"].clone();
    marker["checkpoint_sha256"] = json!(expected);
    write_marker(&dest.join("complete.json"), &marker)?;
    println!(
        "{}",
        json!({"phase":"save_completed","infosets":rows,"slots":slots,
        "iteration":marker["iteration"],"source_native_sha256":original_hash,
        "native_sha256":expected,"arena_sha256":actual_arena,"training_iterations":0})
    );
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.as_slice() {
        [cmd, source, dest] if cmd == "import" => import(Path::new(source), Path::new(dest)),
        [cmd, state, dest] if cmd == "save" => save(Path::new(state), Path::new(dest)),
        _ => Err(io::Error::other(
            "use import CHECKPOINT NEW_STATE or save STATE NEW_CHECKPOINT",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ring::digest::{digest, SHA256};
    use serde_json::{json, Value};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn hash(bytes: &[u8]) -> String {
        digest(&SHA256, bytes)
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    }

    #[test]
    fn closed_state_saves_without_its_source_and_rejects_corruption() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("v7-bounded-{nonce}-{}", std::process::id()));
        fs::create_dir(&base).unwrap();
        let source = base.join("source");
        fs::create_dir(&source).unwrap();
        let mut bp = b"PLBP4\0\0\0".to_vec();
        bp.extend(2u64.to_le_bytes());
        bp.extend(6u64.to_le_bytes());
        let rows = [(0xff33u64, 0u64, 2u8, 1u8), (0x3331, 4, 2, 0)];
        for (key, off, n, avg) in rows {
            bp.extend(key.to_le_bytes());
            bp.extend(off.to_le_bytes());
            bp.extend([n, avg]);
        }
        let arena: Vec<_> = [i32::MIN, 19, 0, 71, -41, i32::MAX]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        bp.extend(&arena);
        fs::write(source.join("blueprint.bin"), &bp).unwrap();
        fs::write(source.join("preflop-fill.bin"), b"fill-audit").unwrap();
        fs::write(source.join("v7-street-stats.bin"), b"four-streets").unwrap();
        let marker = json!({"seed":11,"iteration":15,"rules":"zoom8-mixed-depth-v7",
            "infosets":2,"slots":6,"snapshot_count":0,"snapshot_sha256":null,
            "checkpoint_sha256":hash(&bp),"preflop_fill_sha256":hash(b"fill-audit"),
            "street_stats_sha256":hash(b"four-streets")});
        fs::write(source.join("complete.json"), marker.to_string()).unwrap();
        let state = base.join("state");
        import(&source, &state).unwrap();
        fs::rename(&source, base.join("unavailable-original")).unwrap();
        let restored = base.join("saved");
        save(&state, &restored).unwrap();
        let output = fs::read(restored.join("blueprint.bin")).unwrap();
        assert_eq!(&output[..24], &bp[..24]);
        assert_eq!(&output[24..42], &bp[42..60]);
        assert_eq!(&output[42..60], &bp[24..42]);
        assert_eq!(&output[60..], arena);
        let saved: Value =
            serde_json::from_slice(&fs::read(restored.join("complete.json")).unwrap()).unwrap();
        assert_eq!(saved["checkpoint_sha256"], hash(&output));
        assert_eq!(saved["preflop_fill_sha256"], marker["preflop_fill_sha256"]);
        assert_eq!(
            fs::read(restored.join("v7-street-stats.bin")).unwrap(),
            b"four-streets"
        );
        assert!(save(&state, &restored).is_err());
        fs::write(state.join("arena.i32"), [0u8; 24]).unwrap();
        let bad = base.join("corrupt-save");
        assert!(save(&state, &bad).is_err());
        assert!(!bad.join("complete.json").exists());
        fs::remove_dir_all(base).unwrap();
    }
}
