//! Linux resource readings for the same free-memory and save-space guards.
use std::{ffi::CString, fs, io, os::unix::ffi::OsStrExt, path::{Component, Path}};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn available_memory(meminfo: &str) -> io::Result<u64> {
    let line = meminfo.lines().find_map(|line| line.strip_prefix("MemAvailable:"))
        .ok_or_else(|| invalid("MemAvailable missing from /proc/meminfo"))?;
    let mut values = line.split_whitespace();
    let kb = values.next().and_then(|v| v.parse::<u64>().ok())
        .ok_or_else(|| invalid("invalid MemAvailable"))?;
    if values.next() != Some("kB") { return Err(invalid("unexpected MemAvailable unit")); }
    kb.checked_mul(1024).ok_or_else(|| invalid("MemAvailable overflow"))
}

fn memory_limit(directory: &Path, limit_name: &str, used_name: &str) -> io::Result<Option<u64>> {
    let value = match fs::read_to_string(directory.join(limit_name)) {
        Ok(value) => value,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    if value.trim() == "max" { return Ok(None); }
    let limit = value.trim().parse::<u64>().map_err(|_| invalid("invalid cgroup memory limit"))?;
    let used = fs::read_to_string(directory.join(used_name))?.trim().parse::<u64>()
        .map_err(|_| invalid("invalid cgroup memory usage"))?;
    Ok(Some(limit.saturating_sub(used)))
}

fn cgroup_available(mut available: u64) -> io::Result<u64> {
    let membership = fs::read_to_string("/proc/self/cgroup")?;
    let root = Path::new("/sys/fs/cgroup");
    let v2 = root.join("cgroup.controllers").exists();
    for line in membership.lines() {
        let parts: Vec<_> = line.splitn(3, ':').collect();
        if parts.len() != 3 { return Err(invalid("invalid cgroup membership")); }
        if (v2 && !parts[1].is_empty()) || (!v2 && !parts[1].split(',').any(|c| c == "memory")) {
            continue;
        }
        let base = if v2 { root.to_path_buf() } else { root.join("memory") };
        let relative = Path::new(parts[2].trim_start_matches('/'));
        // Namespaced cgroups can describe a host-relative path outside this
        // mount. The mounted root still exposes the enclosing memory limit.
        let mut directory = if relative.components().any(|c| matches!(c, Component::ParentDir)) {
            base.clone()
        } else { base.join(relative) };
        if !directory.is_dir() { directory = base.clone(); }
        let (limit, used) = if v2 { ("memory.max", "memory.current") }
            else { ("memory.limit_in_bytes", "memory.usage_in_bytes") };
        while directory.starts_with(&base) {
            if let Some(bytes) = memory_limit(&directory, limit, used)? { available = available.min(bytes); }
            if directory == base { break; }
            directory.pop();
        }
    }
    Ok(available)
}

pub(super) fn resources(run: &Path) -> io::Result<(u64, u64)> {
    let memory = cgroup_available(available_memory(&fs::read_to_string("/proc/meminfo")?)?)?;
    let path = CString::new(run.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in resource directory"))?;
    let mut status = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // statvfs initializes the caller-owned structure on success. f_bavail
    // excludes blocks reserved for the filesystem administrator.
    if unsafe { libc::statvfs(path.as_ptr(), status.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let status = unsafe { status.assume_init() };
    let free = status.f_bavail.checked_mul(status.f_frsize)
        .ok_or_else(|| invalid("filesystem available-byte overflow"))?;
    Ok((memory, free))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memavailable_uses_bytes_and_rejects_missing_or_invalid_values() {
        assert_eq!(available_memory("MemFree: 1 kB\nMemAvailable: 4096 kB\n").unwrap(), 4194304);
        for value in ["MemFree: 42 kB", "MemAvailable: -1 kB", "MemAvailable: 3 MB", "MemAvailable: 18446744073709551615 kB"] {
            assert!(available_memory(value).is_err());
        }
    }

    #[test]
    fn cgroup_limit_respects_usage_unlimited_and_invalid_data() {
        let dir = std::env::temp_dir().join(format!("zoom8-cgroup-resource-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        assert_eq!(memory_limit(&dir, "memory.max", "memory.current").unwrap(), None);
        fs::write(dir.join("memory.max"), "max\n").unwrap();
        assert_eq!(memory_limit(&dir, "memory.max", "memory.current").unwrap(), None);
        fs::write(dir.join("memory.max"), "100\n").unwrap();
        assert!(memory_limit(&dir, "memory.max", "memory.current").is_err());
        fs::write(dir.join("memory.current"), "30\n").unwrap();
        assert_eq!(memory_limit(&dir, "memory.max", "memory.current").unwrap(), Some(70));
        fs::write(dir.join("memory.current"), "101\n").unwrap();
        assert_eq!(memory_limit(&dir, "memory.max", "memory.current").unwrap(), Some(0));
        fs::write(dir.join("memory.max"), "broken\n").unwrap();
        assert!(memory_limit(&dir, "memory.max", "memory.current").is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
