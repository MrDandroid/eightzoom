//! Run ownership and resource protection for a resumable file-backed V7 job.
use super::{hash, mixed, plain_entry, Config};
use serde::Deserialize;
use serde_json::Value;
use std::{fs, io, path::{Path, PathBuf}};
use zoom8_mccfr::AVAILABLE_RAM_FLOOR_BYTES as RAM_FLOOR;

const GIB: u64 = 1 << 30;
pub(super) const DISK_FLOOR: u64 = 50 * GIB;
const OWNER: &[u8] = b"eightzoom-v7-disposable-mapped-files-v1\n";

#[derive(Deserialize)]
struct Origin {
    schema: String,
    seed: u64,
    start: u64,
    target: u64,
    config_sha256: String,
    source_marker_sha256: String,
}

pub(super) fn check_origin(run: &Path, config: &Config, head: &(u64, PathBuf), target: u64) -> String {
    let file = run.join("disk-origin.json");
    let origin: Origin = serde_json::from_reader(fs::File::open(&file).unwrap()).unwrap();
    let identity = hash(&file);
    assert_eq!(origin.schema, "v7-disk-resume-1");
    assert_eq!(config.format, mixed::FORMAT_V7);
    assert_eq!(config.seed, origin.seed);
    assert_eq!(origin.config_sha256, hash(&run.join("config.json")));
    assert!((origin.start..target).contains(&head.0) && target <= origin.target);
    let folds = origin.target.checked_sub(config.schedule.avg_after)
        .map_or(0, |n| 1 + n / config.snapshot_every);
    assert!(folds <= u64::from(u16::MAX)/255, "target exceeds the frozen strategy sum format");
    let marker = head.1.join("complete.json");
    if head.0 == origin.start {
        assert_eq!(hash(&marker), origin.source_marker_sha256, "different source checkpoint");
    } else {
        let saved: Value = serde_json::from_reader(fs::File::open(marker).unwrap()).unwrap();
        assert_eq!(saved["disk_origin_sha256"].as_str(), Some(identity.as_str()), "wrong checkpoint lineage");
    }
    identity
}

// Old checkpoints remain immutable while the new bundle is being built. A
// working mmap may consume additional pages before the next joined batch.
pub(super) fn save_space(rows: u64, slots: u64, fill: u64, snapshots: bool) -> u64 {
    let blueprint = 24 + 18 * rows + 4 * slots;
    let flags = 256 + 8 * slots.div_ceil(32) + slots.div_ceil(32768);
    let sums = if snapshots { 4096 + 2 * slots } else { 0 };
    blueprint + flags + sums + 16 * fill + (16 << 20)
}

fn limit(ram: u64, free: u64, save: u64, growth: u64) -> Option<&'static str> {
    if ram <= RAM_FLOOR { Some("ram_floor") }
    else if free <= DISK_FLOOR.saturating_add(save).saturating_add(growth) { Some("disk_save_reserve") }
    else { None }
}

pub(super) fn stop_reason(run: &Path, save: u64, growth: u64) -> Option<&'static str> {
    match resources(run) {
        Ok((ram, free)) => limit(ram, free, save, growth),
        Err(_) => Some("resource_meter_error"),
    }
}

pub(super) fn can_validate_ranges(run: &Path, bytes: u64) -> io::Result<bool> {
    let (ram, _) = resources(run)?;
    Ok(ram > RAM_FLOOR.saturating_add(bytes))
}

pub(super) fn restore_limit(run: &Path, marker: &Value) -> io::Result<Option<&'static str>> {
    let rows = marker["infosets"].as_u64().ok_or_else(|| io::Error::other("missing row count"))?;
    let slots = marker["slots"].as_u64().ok_or_else(|| io::Error::other("missing slot count"))?;
    // Before restore, reserve enough for the mutable index, the arena and
    // flags; before training the actual remaining space is checked again.
    let working = rows.saturating_mul(48).saturating_add(slots.saturating_mul(5)).saturating_add(GIB);
    let (ram, free) = resources(run)?;
    Ok(limit(ram, free, working, 0))
}

#[cfg(windows)]
fn resources(run: &Path) -> io::Result<(u64, u64)> {
    use std::os::windows::ffi::OsStrExt;
    #[repr(C)]
    #[derive(Default)]
    struct Mem {
        size: u32, load: u32, total: u64, avail: u64, other: [u64; 5],
    }
    #[link(name="kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Mem) -> i32;
        fn GetDiskFreeSpaceExW(dir: *const u16, available: *mut u64, total: *mut u64, free: *mut u64) -> i32;
    }
    let mut status = Mem { size: std::mem::size_of::<Mem>() as u32, ..Default::default() };
    let directory: Vec<u16> = run.as_os_str().encode_wide().chain(Some(0)).collect();
    let mut bytes = 0;
    // Win32 writes only to the sized C structure and caller-owned output.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) != 0 &&
        GetDiskFreeSpaceExW(directory.as_ptr(), &mut bytes, std::ptr::null_mut(), std::ptr::null_mut()) != 0 };
    if ok { Ok((status.avail, bytes)) } else { Err(io::Error::last_os_error()) }
}

#[cfg(target_os = "linux")]
#[path = "linux_resources.rs"]
mod linux;

#[cfg(target_os = "linux")]
pub(super) fn resources(run: &Path) -> io::Result<(u64, u64)> {
    linux::resources(run)
}

#[cfg(not(any(windows, target_os = "linux")))]
fn resources(_: &Path) -> io::Result<(u64,u64)> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "disk training resource monitor requires Windows or Linux"))
}

/// Created after acquiring the exclusive native training lock. No checkpoint
/// or original training file is ever written inside this private workspace.
pub(super) struct Scratch { parent: PathBuf, pub dir: PathBuf }

impl Scratch {
    pub fn new(run: &Path) -> io::Result<Self> {
        let parent = fs::canonicalize(run)?.join("disk-work");
        let dir = parent.join("files");
        let value = Self { parent, dir };
        if value.parent.try_exists()? { value.clean()?; }
        fs::create_dir(&value.parent)?;
        fs::write(value.parent.join(".owner"), OWNER)?;
        fs::create_dir(&value.dir)?;
        Ok(value)
    }

    fn clean(&self) -> io::Result<()> {
        let owner = self.parent.join(".owner");
        if !plain_entry(&self.parent, true) || !plain_entry(&owner, false) || fs::read(&owner)? != OWNER
            || !plain_entry(&self.dir, true) {
            return Err(io::Error::other("unrecognized V7 scratch directory"));
        }
        for entry in fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let known = name.to_str().and_then(|s| s.strip_suffix(".bin")).is_some_and(|s| {
                ["cells-", "street-presence-", "street-words-"].iter().any(|prefix|
                    s.strip_prefix(prefix).is_some_and(|n| n.parse::<usize>().is_ok()))
                || s.strip_prefix("disk-index-").and_then(|v| v.split_once('-'))
                    .is_some_and(|(p,t)| p.parse::<usize>().is_ok() && t.parse::<usize>().is_ok())
            });
            if !known || !plain_entry(&entry.path(), false) {
                return Err(io::Error::other("unexpected file in V7 scratch; retained"));
            }
        }
        for entry in fs::read_dir(&self.dir)? { fs::remove_file(entry?.path())?; }
        fs::remove_dir(&self.dir)?;
        fs::remove_file(owner)?;
        fs::remove_dir(&self.parent)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Err(e) = self.clean() { eprintln!("Disk workspace cleanup: {e}"); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    #[test]
    fn linux_resources_measure_memory_and_the_requested_filesystem() {
        let (memory, disk) = resources(&std::env::temp_dir()).unwrap();
        assert!(memory > 0);
        assert!(disk > 0);
        assert!(resources(&std::env::temp_dir().join("absent-resource-probe-directory")).is_err());
    }

    #[test]
    fn v7_ram_reserve_trips_at_configured_boundary() {
        let gib = if cfg!(all(target_os = "linux", feature = "server-ram64")) { 64 } else { 4 };
        let floor = gib * GIB;
        assert_eq!(limit(floor - 1, 500 * GIB, 0, 0), Some("ram_floor"));
        assert_eq!(limit(floor, 500 * GIB, 0, 0), Some("ram_floor"));
        assert_eq!(limit(floor + 1, 500 * GIB, 0, 0), None);
        assert_eq!(limit(floor + 1, 50 * GIB, 0, 0), Some("disk_save_reserve"));
    }

    #[test]
    fn reserves_full_bundle_and_honors_both_floors() {
        let bytes = save_space(143426056, 615752014, 0, false);
        assert!(bytes >= 5044677088 + 153956976 + 16);
        assert_eq!(limit(RAM_FLOOR, 500*GIB, bytes, GIB), Some("ram_floor"));
        assert_eq!(limit(RAM_FLOOR + GIB, DISK_FLOOR + bytes + GIB, bytes, GIB), Some("disk_save_reserve"));
        assert_eq!(limit(RAM_FLOOR + GIB, DISK_FLOOR + bytes + GIB + 1, bytes, GIB), None);
        assert!(save_space(10, 20, 4, true) >= save_space(10, 20, 0, false) + 2*20 + 4*16);
    }
}
