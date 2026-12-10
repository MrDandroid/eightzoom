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

// Size of the new bundle itself. A working mmap may grow separately.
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

/// Only the old main payload is eligible for a budget credit. Snapshot files
/// may also belong to the running accumulator. The caller supplies a validated
/// committed checkpoint and must recheck actual free space after unlinking.
pub(super) fn reclaimable_payload(run: &Path, checkpoint: &Path) -> u64 {
    fn inspect(run: &Path, checkpoint: &Path) -> Option<u64> {
        if checkpoint.parent() != Some(run) || !plain_entry(checkpoint, true) { return None; }
        let name = checkpoint.file_name()?.to_str()?.strip_prefix("checkpoint-")?;
        let iteration = name.parse::<u64>().ok()?;
        let marker_path = checkpoint.join("complete.json");
        if name != iteration.to_string() || !plain_entry(&marker_path, false) { return None; }
        let marker: Value = serde_json::from_reader(fs::File::open(marker_path).ok()?).ok()?;
        if marker["rules"] != mixed::FORMAT_V7 || marker["iteration"].as_u64() != Some(iteration) {
            return None;
        }
        let path = zoom8_mccfr::checkpoint_encoding::check_path(checkpoint, &marker).ok()?;
        exclusive_allocation(run, &fs::File::open(path).ok()?)
    }
    inspect(run, checkpoint).unwrap_or(0)
}

#[cfg(target_os = "linux")]
fn exclusive_allocation(run: &Path, file: &fs::File) -> Option<u64> {
    use std::os::{fd::AsRawFd, unix::fs::MetadataExt};
    let meta = file.metadata().ok()?;
    if meta.nlink() != 1 || meta.dev() != fs::metadata(run).ok()?.dev() { return None; }
    let mut volume = std::mem::MaybeUninit::<libc::statfs>::uninit();
    if unsafe { libc::fstatfs(file.as_raw_fd(), volume.as_mut_ptr()) } != 0 { return None; }
    let kind = unsafe { volume.assume_init() }.f_type;
    if kind == libc::EXT4_SUPER_MAGIC { return Some(meta.blocks().saturating_mul(512).min(meta.len())); }
    if kind != libc::XFS_SUPER_MAGIC { return None; }
    // XFS can share extents between separate inodes via reflink. FIEMAP
    // describes disk allocation without fetching or flushing file contents.
    #[repr(C)]
    struct Header { start: u64, len: u64, flags: u32, mapped: u32, capacity: u32, reserved: u32 }
    #[derive(Copy, Clone, Default)]
    #[repr(C)]
    struct Extent { logical: u64, physical: u64, length: u64, reserved64: [u64; 2], flags: u32, reserved: [u32; 3] }
    #[repr(C)]
    struct Map { head: Header, extents: [Extent; 64] }
    let mut map = Map {
        head: Header { start: 0, len: u64::MAX, flags: 0, mapped: 0, capacity: 64, reserved: 0 },
        extents: [Extent::default(); 64],
    };
    let command = libc::_IOWR::<Header>(u32::from(b'f'), 11);
    let mut bytes = 0u64;
    while map.head.start < meta.len() {
        map.head.len = meta.len() - map.head.start;
        map.head.mapped = 0;
        if unsafe { libc::ioctl(file.as_raw_fd(), command, &mut map) } != 0 { return None; }
        let batch = map.extents.get(..map.head.mapped as usize)?;
        let Some(last) = batch.last() else { break };
        for extent in batch {
            // Count only ordinary known physical extents (with optional LAST).
            // SHARED, unwritten, delalloc, and future flags all receive no credit.
            if extent.flags & !1 == 0 {
                bytes = bytes.checked_add(extent.length.min(meta.len().saturating_sub(extent.logical)))?;
            }
        }
        let next = last.logical.checked_add(last.length)?;
        if next <= map.head.start { return None; }
        if last.flags & 1 != 0 { break; }
        map.head.start = next;
    }
    Some(bytes.min(meta.blocks().saturating_mul(512)))
}

#[cfg(windows)]
fn exclusive_allocation(_: &Path, file: &fs::File) -> Option<u64> {
    use std::os::windows::{fs::MetadataExt, io::AsRawHandle};
    use std::ffi::c_void;
    #[repr(C)]
    struct StandardInfo { allocation: i64, eof: i64, links: u32, delete_pending: u8, directory: u8 }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandleEx(handle: *mut c_void, class: i32, info: *mut c_void, size: u32) -> i32;
        fn GetVolumeInformationByHandleW(handle: *mut c_void, label: *mut u16, label_len: u32,
            serial: *mut u32, max_component: *mut u32, flags: *mut u32, fs_name: *mut u16, fs_len: u32) -> i32;
    }
    let meta = file.metadata().ok()?;
    // The checkpoint directory and file are direct, non-reparse children of
    // the run. Ignore sparse/compressed data and block-cloning volumes.
    if meta.file_attributes() & (0x200 | 0x400 | 0x800) != 0 { return None; }
    let handle = file.as_raw_handle();
    let mut name = [0u16; 32];
    let mut flags = 0;
    let mut info = std::mem::MaybeUninit::<StandardInfo>::uninit();
    let null = std::ptr::null_mut();
    if unsafe { GetVolumeInformationByHandleW(handle, null, 0, std::ptr::null_mut(), std::ptr::null_mut(),
        &mut flags, name.as_mut_ptr(), name.len() as u32) } == 0 { return None; }
    if flags & 0x08000000 != 0 || !name[..5].iter().copied().eq("NTFS\0".encode_utf16()) { return None; }
    if unsafe { GetFileInformationByHandleEx(handle, 1, info.as_mut_ptr().cast(),
        std::mem::size_of::<StandardInfo>() as u32) } == 0 { return None; }
    let info = unsafe { info.assume_init() };
    if info.links != 1 || info.directory != 0 || info.delete_pending != 0 { return None; }
    Some(u64::try_from(info.allocation).ok()?.min(meta.len()))
}

#[cfg(not(any(windows, target_os = "linux")))]
fn exclusive_allocation(_: &Path, _: &fs::File) -> Option<u64> { None }

fn has_publish_space(free: u64, save: u64, reclaimable: u64) -> bool {
    free.checked_sub(DISK_FLOOR).is_some_and(|usable| usable >= save.saturating_sub(reclaimable))
}

pub(super) fn can_publish(run: &Path, save: u64, reclaimable: u64) -> io::Result<bool> {
    let (_, free) = resources(run)?;
    Ok(has_publish_space(free, save, reclaimable))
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
pub(super) fn resources(run: &Path) -> io::Result<(u64, u64)> {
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
pub(super) fn resources(_: &Path) -> io::Result<(u64,u64)> {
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

    #[test]
    fn replacement_credit_does_not_consume_disk_floor() {
        assert!(has_publish_space(DISK_FLOOR + 10, 25, 15));
        assert!(!has_publish_space(DISK_FLOOR + 9, 25, 15));
        assert!(!has_publish_space(DISK_FLOOR - 1, 25, 100));
        assert!(has_publish_space(DISK_FLOOR, 25, 100));
        assert!(!has_publish_space(u64::MAX, u64::MAX, 0));
    }

    #[test]
    fn replacement_credit_excludes_linked_payload_and_sidecars() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let run = std::env::temp_dir().join(format!("v7-space-{}-{nonce}", std::process::id()));
        let cp = run.join("checkpoint-6");
        fs::create_dir_all(&cp).unwrap();
        fs::write(cp.join("complete.json"), serde_json::to_vec(&serde_json::json!({
            "rules": mixed::FORMAT_V7, "iteration": 6
        })).unwrap()).unwrap();
        let raw = cp.join("blueprint.bin");
        let bytes = vec![43; 512 * 1024];
        fs::write(&raw, &bytes).unwrap();
        fs::OpenOptions::new().write(true).open(&raw).unwrap().sync_all().unwrap();
        fs::write(cp.join("snapshots.sum"), &bytes).unwrap();
        let allocation = exclusive_allocation(&run, &fs::File::open(&raw).unwrap()).unwrap_or(0);
        assert!(allocation <= bytes.len() as u64);
        assert_eq!(reclaimable_payload(&run, &cp), allocation);
        let linked = run.join("other-copy.bin");
        fs::hard_link(&raw, &linked).unwrap();
        assert_eq!(reclaimable_payload(&run, &cp), 0);
        fs::remove_file(linked).unwrap();
        assert_eq!(reclaimable_payload(&run, &cp), allocation);
        assert_eq!(reclaimable_payload(&cp, &cp), 0);
        for file in ["snapshots.sum", "blueprint.bin", "complete.json"] { fs::remove_file(cp.join(file)).unwrap(); }
        fs::remove_dir(cp).unwrap();
        fs::remove_dir(run).unwrap();
    }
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
