//! Linux-only warmup of a fresh, exclusively owned resident index.
use std::io;

const GIB: u64 = 1 << 30;

pub(super) fn tuning(value: Option<&str>) -> io::Result<bool> {
    match value {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "ZOOM8_FAST_CLAIMS must be 0 or 1",
        )),
    }
}

fn threads(value: Option<&str>) -> io::Result<usize> {
    value
        .unwrap_or("0")
        .parse::<usize>()
        .ok()
        .filter(|n| *n <= 32)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "ZOOM8_PRETOUCH_THREADS must be 0..=32",
            )
        })
}

fn admit(available: u64, free: u64, remaining: u64) -> bool {
    // Keep the full server reserve. In addition to every pending data page,
    // allow 1/256 for page tables and 256 MiB for workers and alignment.
    let reserve = zoom8_mccfr::AVAILABLE_RAM_FLOOR_BYTES
        .max(64 * GIB)
        .saturating_add(remaining)
        .saturating_add(remaining.div_ceil(256))
        .saturating_add(GIB / 4);
    available > reserve && free > super::disk_live::DISK_FLOOR
}

#[cfg(target_os = "linux")]
pub(super) fn prefault_fresh_index(
    store: &mut zoom8_mccfr::store::Store,
    run: &std::path::Path,
    stop: Option<&std::path::Path>,
) -> io::Result<bool> {
    let value = std::env::var_os("ZOOM8_PRETOUCH_THREADS");
    let n = threads(value.as_deref().map(|v| v.to_str().unwrap_or("")))?;
    if n == 0 {
        return Ok(true);
    }
    let check = |remaining: u64| -> io::Result<bool> {
        if stop
            .map(std::path::Path::try_exists)
            .transpose()?
            .unwrap_or(false)
        {
            eprintln!("V7 index pre-touch halted by stop request");
            return Ok(false);
        }
        let (available, free) = super::disk_live::resources(run)?;
        if !admit(available, free, remaining) {
            eprintln!("V7 index pre-touch stopped by resource guard: available={available} free={free} remaining={remaining}");
            return Ok(false);
        }
        Ok(true)
    };
    let bytes = store.allocated_index_bytes() as u64;
    if !check(bytes)? {
        return Ok(false);
    }
    let start = std::time::Instant::now();
    eprintln!("V7 index pre-touch starting: workers={n} index_bytes={bytes}");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .map_err(io::Error::other)?;
    let done = store.prefault_empty_index(&pool, check)?;
    eprintln!(
        "V7 index pre-touch completed={done} elapsed_seconds={:.3}",
        start.elapsed().as_secs_f64()
    );
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_tuning_requires_explicit_switch() {
        assert_eq!(tuning(None).unwrap(), false);
        assert_eq!(tuning(Some("0")).unwrap(), false);
        assert_eq!(tuning(Some("1")).unwrap(), true);
        assert!(tuning(Some("yes")).is_err());
    }


    #[test]
    fn prefault_disabled_unless_explicit_and_bounded() {
        assert_eq!(threads(None).unwrap(), 0);
        for n in [0, 1, 16, 32] {
            assert_eq!(threads(Some(&n.to_string())).unwrap(), n);
        }
        for invalid in ["", "-1", "33", "1.5"] {
            assert!(threads(Some(invalid)).is_err());
        }
    }

    #[test]
    fn prefault_checks_remaining_memory_page_overhead_and_disk() {
        let requested = 4 * GIB;
        assert!(!admit(68 * GIB, 100 * GIB, requested));
        assert!(!admit(128 * GIB, 50 * GIB, requested));
        assert!(admit(70 * GIB, 50 * GIB + 1, requested));
        assert!(!admit(u64::MAX, u64::MAX, u64::MAX));
    }
}
