//! Reuse validation from this save only. All checkpoint payloads remain immutable.
//! A held handle prevents inode reuse. Changes or optional-file transitions
//! invalidate the proof; pruning then uses its original full checksum check.
use super::{hash_reader, plain_entry, verify_payload_with, FILL_FILE, STREET_FILE};
use serde_json::Value;
use std::fs::{self, File, OpenOptions};
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::thread::{self, JoinHandle};

const NAMES: &[&str] = &[
    "complete.json",
    "blueprint.bin",
    "snapshots.sum",
    FILL_FILE,
    STREET_FILE,
];

#[cfg(unix)]
#[derive(PartialEq)]
struct Stamp(u64, u64, u64, i64, i64, i64, i64, u32);
#[cfg(unix)]
fn stamp(f: &File) -> io::Result<Stamp> {
    use std::os::unix::fs::MetadataExt;
    let m = f.metadata()?;
    Ok(Stamp(
        m.dev(),
        m.ino(),
        m.size(),
        m.ctime(),
        m.ctime_nsec(),
        m.mtime(),
        m.mtime_nsec(),
        m.mode(),
    ))
}

#[cfg(windows)]
#[derive(PartialEq)]
struct Stamp(u64, [u8; 16], u64, i64, i64, u32);
#[cfg(windows)]
fn stamp(f: &File) -> io::Result<Stamp> {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    #[derive(Default)]
    struct Id {
        volume: u64,
        id: [u8; 16],
    }
    #[repr(C)]
    #[derive(Default)]
    struct Basic {
        creation: i64,
        access: i64,
        write: i64,
        change: i64,
        attributes: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandleEx(
            h: *mut c_void,
            class: u32,
            out: *mut c_void,
            size: u32,
        ) -> i32;
    }
    fn query<T: Default>(f: &File, class: u32) -> io::Result<T> {
        let mut result = T::default();
        // The two callers pass the documented FILE_ID_INFO and FILE_BASIC_INFO layouts.
        let ok = unsafe {
            GetFileInformationByHandleEx(
                f.as_raw_handle(),
                class,
                (&mut result as *mut T).cast(),
                std::mem::size_of::<T>() as u32,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(result)
    }
    let id: Id = query(f, 18)?;
    let basic: Basic = query(f, 0)?;
    Ok(Stamp(
        id.volume,
        id.id,
        f.metadata()?.len(),
        basic.change,
        basic.write,
        basic.attributes,
    ))
}

fn opened(path: &Path, directory: bool) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | if directory { libc::O_DIRECTORY } else { 0 });
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.custom_flags(0x00200000 | if directory { 0x02000000 } else { 0 });
    }
    let file = options.open(path)?;
    if !plain_entry(path, directory) {
        return Err(io::Error::other("unexpected checkpoint entry type"));
    }
    Ok(file)
}

struct Pin {
    file: File,
    original: Stamp,
}
impl Pin {
    fn new(path: &Path, dir: bool) -> io::Result<Self> {
        let file = opened(path, dir)?;
        let original = stamp(&file)?;
        Ok(Self { file, original })
    }
    fn matches(&self, path: &Path, dir: bool) -> bool {
        stamp(&self.file).is_ok_and(|s| s == self.original)
            && opened(path, dir)
                .and_then(|f| stamp(&f))
                .is_ok_and(|s| s == self.original)
    }
}

pub(super) struct Proof {
    directory: Pin,
    files: Vec<Option<Pin>>,
    marker: Value,
}

impl Proof {
    fn create(path: &Path) -> io::Result<Self> {
        let directory = Pin::new(path, true)?;
        let mut files = Vec::new();
        for name in NAMES {
            match Pin::new(&path.join(name), false) {
                Ok(pin) => files.push(Some(pin)),
                Err(e) if e.kind() == ErrorKind::NotFound => files.push(None),
                Err(e) => return Err(e),
            }
        }
        let manifest = files[0]
            .as_ref()
            .ok_or_else(|| io::Error::other("no marker"))?;
        let marker = serde_json::from_reader(&manifest.file)?;
        let proof = Self {
            directory,
            files,
            marker,
        };
        verify_payload_with(path, &proof.marker, |p| {
            let i = NAMES
                .iter()
                .position(|name| Some(std::ffi::OsStr::new(name)) == p.file_name())
                .ok_or_else(|| io::Error::other("unknown checkpoint component"))?;
            let pin = proof.files[i]
                .as_ref()
                .ok_or_else(|| io::Error::other("missing checkpoint component"))?;
            hash_reader(&pin.file)
        })?;
        if !proof.matches(path, &proof.marker) {
            return Err(io::Error::other("checkpoint changed during verification"));
        }
        Ok(proof)
    }

    pub(super) fn matches(&self, path: &Path, marker: &Value) -> bool {
        self.marker == *marker
            && self.directory.matches(path, true)
            && NAMES.iter().zip(&self.files).all(|(name, pin)| {
                let p = path.join(name);
                match pin {
                    Some(pin) => pin.matches(&p, false),
                    None => {
                        fs::symlink_metadata(&p).is_err_and(|e| e.kind() == ErrorKind::NotFound)
                    }
                }
            })
    }
}

pub(super) struct Pending(Option<JoinHandle<io::Result<Proof>>>);
impl Pending {
    pub(super) fn finish(mut self) -> Option<Proof> {
        self.0.take()?.join().ok()?.ok()
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        // A failed foreground save must never leave its verifier running on a detached directory.
        if let Some(thread) = self.0.take() {
            let _ = thread.join();
        }
    }
}

fn eligible(run: &Path, previous: &Path) -> io::Result<bool> {
    let marker = |dir: &Path| -> io::Result<Value> {
        Ok(serde_json::from_reader(opened(
            &dir.join("complete.json"),
            false,
        )?)?)
    };
    let m = marker(previous)?;
    let Some(limit) = m["iteration"].as_u64() else {
        return Ok(false);
    };
    if previous.file_name() != Some(std::ffi::OsStr::new(&format!("checkpoint-{limit}"))) {
        return Ok(false);
    }
    for entry in fs::read_dir(run)? {
        let p = entry?.path();
        let Some(n) = p
            .file_name()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_prefix("checkpoint-"))
            .and_then(|s| s.parse::<u64>().ok())
        else {
            continue;
        };
        if n >= limit
            || p.file_name() != Some(std::ffi::OsStr::new(&format!("checkpoint-{n}")))
            || !plain_entry(&p, true)
        {
            continue;
        }
        let Ok(other) = marker(&p) else { continue };
        if other["iteration"].as_u64() == Some(n)
            && ["rules", "config_sha256", "seed"]
                .iter()
                .all(|k| other[*k] == m[*k])
            && super::rotation_owns_bundle(&p, &other)?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

pub(super) fn start(run: &Path, previous: &Path) -> Option<Pending> {
    if !eligible(run, previous).unwrap_or(false) {
        return None;
    }
    let path = PathBuf::from(previous);
    thread::Builder::new()
        .name("rotation-verify".into())
        .spawn(move || Proof::create(&path))
        .ok()
        .map(|t| Pending(Some(t)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    struct Scratch(PathBuf);
    impl Scratch {
        fn new() -> Self {
            let root = std::env::var_os("V7_ROTATION_TEST_DIR")
                .map(PathBuf::from)
                .unwrap_or_else(std::env::temp_dir);
            let path = root.join(format!(
                "v7-rotation-pilot-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
        fn dir(&self, n: u64) -> PathBuf {
            self.0.join(format!("checkpoint-{n}"))
        }
        fn create(&self, n: u64, mib: usize) -> Value {
            let p = self.dir(n);
            fs::create_dir(&p).unwrap();
            let mut bytes = vec![0u8; 1 << 20];
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(71).wrapping_add(n as u8);
            }
            let fpath = p.join("blueprint.bin");
            let mut f = File::create_new(&fpath).unwrap();
            for _ in 0..mib {
                f.write_all(&bytes).unwrap();
            }
            f.sync_all().unwrap();
            drop(f);
            let m = json!({"rules":crate::mixed::FORMAT_V4,"seed":11,"config_sha256":"frozen","iteration":n,
                "checkpoint_sha256":crate::hash(&fpath),"snapshot_sha256":null});
            crate::publish_marker(&p.join("complete.json"), &m);
            m
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn only_starts_when_a_matched_older_checkpoint_will_expire() {
        let f = Scratch::new();
        f.create(1, 1);
        assert!(start(&f.0, &f.dir(1)).is_none());
        let mut m = f.create(2, 1);
        assert!(start(&f.0, &f.dir(2)).unwrap().finish().is_some());
        fs::write(f.dir(1).join("user-file"), b"x").unwrap();
        assert!(start(&f.0, &f.dir(2)).is_none());
        fs::remove_file(f.dir(1).join("user-file")).unwrap();
        m["seed"] = json!(22);
        fs::write(
            f.dir(2).join("complete.json"),
            serde_json::to_vec(&m).unwrap(),
        )
        .unwrap();
        assert!(start(&f.0, &f.dir(2)).is_none());
    }

    #[test]
    fn corrupt_during_or_after_preverification_retains_oldest() {
        for before in [true, false] {
            let f = Scratch::new();
            f.create(1, 1);
            f.create(2, 1);
            let file = f.dir(2).join("blueprint.bin");
            if before {
                fs::write(&file, vec![33; 1 << 20]).unwrap();
            }
            let proof = start(&f.0, &f.dir(2)).unwrap().finish();
            assert_eq!(proof.is_some(), !before);
            if !before {
                fs::write(&file, vec![33; 1 << 20]).unwrap();
            }
            let m = f.create(3, 1);
            assert!(crate::rotate_formal_checkpoints(&f.0, &m, proof).is_err());
            assert!(f.dir(1).join("complete.json").is_file());
        }
    }

    #[test]
    fn revalidates_replaced_payload_manifest_directory_and_new_optional_file() {
        for kind in ["payload", "manifest", "directory", "optional", "mtime"] {
            let f = Scratch::new();
            f.create(1, 1);
            let m = f.create(2, 1);
            let p = f.dir(2);
            let proof = start(&f.0, &p).unwrap().finish().unwrap();
            if kind == "directory" {
                let moved = f.0.join("old-dir");
                let renamed = fs::rename(&p, &moved);
                #[cfg(windows)]
                if renamed
                    .as_ref()
                    .is_err_and(|e| e.kind() == ErrorKind::PermissionDenied)
                {
                    // On NTFS, open child handles can prohibit renaming the directory itself.
                    assert!(proof.matches(&p, &m));
                    drop(proof);
                    fs::rename(&p, &moved).unwrap();
                    continue;
                }
                renamed.unwrap();
                fs::create_dir(&p).unwrap();
                for name in ["blueprint.bin", "complete.json"] {
                    fs::hard_link(moved.join(name), p.join(name)).unwrap();
                }
            } else if kind == "optional" {
                fs::write(p.join("snapshots.sum"), b"undeclared").unwrap();
            } else if kind == "mtime" {
                let fp = p.join("blueprint.bin");
                let time = fs::metadata(&fp).unwrap().modified().unwrap();
                let mut file = OpenOptions::new().write(true).open(fp).unwrap();
                file.write_all(b"X").unwrap();
                file.set_modified(time).unwrap();
                drop(file);
            } else {
                let src = p.join(if kind == "manifest" {
                    "complete.json"
                } else {
                    "blueprint.bin"
                });
                let moved = p.join("swap");
                fs::rename(&src, &moved).unwrap();
                fs::copy(&moved, &src).unwrap();
                fs::remove_file(moved).unwrap();
            }
            assert!(!proof.matches(&p, &m), "missed {kind} change");
            let m = f.create(3, 1);
            let r = crate::rotate_formal_checkpoints(&f.0, &m, Some(proof));
            let valid = kind != "optional" && kind != "mtime";
            assert_eq!(r.is_ok(), valid);
            assert_eq!(f.dir(1).exists(), !valid);
        }
    }

    #[test]
    fn active_export_still_prevents_deletion() {
        let f = Scratch::new();
        f.create(1, 1);
        f.create(2, 1);
        let lock = File::create(f.0.join(crate::ROTATION_LOCK)).unwrap();
        lock.lock_shared().unwrap();
        let proof = start(&f.0, &f.dir(2)).unwrap().finish();
        let m = f.create(3, 1);
        crate::rotate_formal_checkpoints(&f.0, &m, proof).unwrap();
        assert!(f.dir(1).is_dir());
    }

    #[test]
    #[ignore = "offline controlled I/O timing"]
    fn paired_overlap_benchmark() {
        let mb = std::env::var("V7_ROTATION_MB").unwrap().parse().unwrap();
        for (i, mode) in [
            "serial", "overlap", "overlap", "serial", "overlap", "serial", "serial", "overlap",
        ]
        .iter()
        .enumerate()
        {
            let f = Scratch::new();
            f.create(1, 1);
            f.create(2, mb);
            let now = Instant::now();
            let bg = if *mode == "overlap" {
                Some(start(&f.0, &f.dir(2)).unwrap())
            } else {
                None
            };
            let m = f.create(3, mb);
            let save = now.elapsed();
            let proof = bg.and_then(Pending::finish);
            assert_eq!(proof.is_some(), *mode == "overlap");
            crate::rotate_formal_checkpoints(&f.0, &m, proof).unwrap();
            assert!(f.dir(3).is_dir() && f.dir(2).is_dir() && !f.dir(1).exists());
            println!(
                "ROTATION_BENCH {}",
                json!({"i":i,"mode":mode,"mib":mb,"save_s":save.as_secs_f64(),
                "total_s":now.elapsed().as_secs_f64(),"emitted_sha":m["checkpoint_sha256"]})
            );
        }
    }
    #[test]
    fn interrupted_previous_rotation_keeps_its_last_copy_on_failure() {
        let f = Scratch::new();
        f.create(1, 1);
        f.create(2, 1);
        let newest = f.create(3, 1);
        let pending = f.0.join(".expired-checkpoint-1");
        fs::rename(f.dir(1), &pending).unwrap();
        fs::write(f.dir(2).join("blueprint.bin"), b"corrupt").unwrap();
        assert!(crate::rotate_formal_checkpoints(&f.0, &newest, None).is_err());
        assert!(pending.join("blueprint.bin").is_file());
    }

    #[test]
    #[ignore = "offline true-checkpoint I/O comparison"]
    fn paired_frozen_v7_checkpoint_io() {
        let source = PathBuf::from(std::env::var_os("V7_ROTATION_FROZEN").unwrap());
        let previous = source.join("checkpoint-10032");
        let next = source.join("checkpoint-20032");
        let marker = |p: &Path| -> Value {
            serde_json::from_reader(File::open(p.join("complete.json")).unwrap()).unwrap()
        };
        let old = marker(&previous);
        let new = marker(&next);
        let files = [
            ("blueprint.bin", "checkpoint_sha256"),
            ("snapshots.sum", "snapshot_sha256"),
            ("preflop-fill.bin", "preflop_fill_sha256"),
            (STREET_FILE, "street_stats_sha256"),
        ];
        for (i, mode) in [
            "serial", "overlap", "overlap", "serial", "overlap", "serial", "serial", "overlap",
        ]
        .iter()
        .enumerate()
        {
            let f = Scratch::new();
            let keep = f.dir(10032);
            let publish = f.dir(20032);
            fs::create_dir(&keep).unwrap();
            for name in NAMES {
                fs::copy(previous.join(name), keep.join(name)).unwrap();
            }
            // Small sentinel models the generation to unlink; no measured data comes from it.
            fs::create_dir(f.dir(1)).unwrap();
            let mut sentinel = old.clone();
            sentinel["iteration"] = json!(1);
            crate::publish_marker(&f.dir(1).join("complete.json"), &sentinel);
            fs::create_dir(&publish).unwrap();
            let begin = Instant::now();
            let task = if *mode == "overlap" {
                Some(start(&f.0, &keep).unwrap())
            } else {
                None
            };
            for (name, field) in files {
                let path = publish.join(name);
                fs::copy(next.join(name), &path).unwrap();
                OpenOptions::new()
                    .write(true)
                    .open(&path)
                    .unwrap()
                    .sync_all()
                    .unwrap();
                assert_eq!(crate::hash(&path), new[field].as_str().unwrap());
            }
            crate::publish_marker(&publish.join("complete.json"), &new);
            let write = begin.elapsed();
            let proof = task.and_then(Pending::finish);
            assert_eq!(proof.is_some(), *mode == "overlap");
            crate::rotate_formal_checkpoints(&f.0, &new, proof).unwrap();
            let total = begin.elapsed();
            assert!(keep.is_dir() && publish.is_dir() && !f.dir(1).exists());
            assert_eq!(
                fs::read(publish.join("complete.json")).unwrap(),
                fs::read(next.join("complete.json")).unwrap()
            );
            println!(
                "FROZEN_BENCH {}",
                json!({"i":i,"mode":mode,"write_s":write.as_secs_f64(),
                "total_s":total.as_secs_f64(),"sha":new["checkpoint_sha256"]})
            );
        }
    }
}
