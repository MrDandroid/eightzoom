use std::io;
use std::sync::OnceLock;

const TICKS_PER_SECOND: u64 = 10_000_000;

/// Charge one native process, including its workers and ordinary checkpointing.
/// Latch the first completed-batch boundary so final publication cannot add to it.
pub(super) struct CpuBudget {
    limit: u64,
    boundary: OnceLock<u64>,
}

impl CpuBudget {
    fn seconds(seconds: u64) -> Result<Self, &'static str> {
        let limit = seconds.checked_mul(TICKS_PER_SECOND)
            .filter(|&value| value != 0).ok_or("invalid process CPU limit in seconds")?;
        Ok(Self { limit, boundary: OnceLock::new() })
    }

    pub(super) fn from_env() -> Option<Self> {
        let value = std::env::var_os("ZOOM8_CPU_BUDGET_SECONDS")?;
        process_ticks().expect("an authenticated process CPU clock is required");
        Some(Self::seconds(value.to_str().unwrap().parse().expect("positive integer CPU seconds")).unwrap())
    }

    fn observe(&self, ticks: u64) -> bool {
        if ticks < self.limit { return false; }
        self.boundary.get_or_init(|| ticks);
        true
    }

    pub(super) fn reached(&self) -> bool {
        self.boundary.get().is_some() || self.observe(process_ticks().expect("GetProcessTimes failed"))
    }

    pub(super) fn limit_seconds(&self) -> u64 { self.limit / TICKS_PER_SECOND }

    pub(super) fn boundary_seconds(&self) -> Option<f64> {
        self.boundary.get().map(|&ticks| ticks as f64 / TICKS_PER_SECOND as f64)
    }
}

#[cfg(windows)]
fn process_ticks() -> io::Result<u64> {
    use std::ffi::c_void;
    #[repr(C)]
    #[derive(Default, Copy, Clone)]
    struct FileTime { low: u32, high: u32 }
    impl FileTime {
        fn ticks(self) -> u64 { (u64::from(self.high) << 32) | u64::from(self.low) }
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessTimes(handle: *mut c_void, created: *mut FileTime, exited: *mut FileTime,
                           kernel: *mut FileTime, user: *mut FileTime) -> i32;
    }
    let [mut created, mut exited, mut kernel, mut user] = [FileTime::default(); 4];
    // The current process pseudo-handle lives for the duration of the call. All
    // four FILETIME outputs point at separate, valid eight-byte structures.
    let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) };
    if ok == 0 { return Err(io::Error::last_os_error()); }
    Ok(kernel.ticks() + user.ticks())
}

#[cfg(not(windows))]
fn process_ticks() -> io::Result<u64> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "this calibrated budget requires Windows"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn charge_until_first_completed_boundary_and_exclude_final_save() {
        let budget = CpuBudget::seconds(20).unwrap();
        assert!(!budget.observe(199_999_999));
        assert_eq!(budget.boundary_seconds(), None);
        assert!(budget.observe(200_310_000));
        assert!(budget.observe(299_999_999));
        assert_eq!(budget.boundary_seconds(), Some(20.031));
    }

    #[test]
    fn reject_invalid_budget() {
        assert!(CpuBudget::seconds(0).is_err());
        assert!(CpuBudget::seconds(u64::MAX).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn windows_user_plus_kernel_clock_advances_on_cpu_work() {
        let start = process_ticks().unwrap();
        let timeout = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while process_ticks().unwrap() == start {
            assert!(std::time::Instant::now() < timeout);
            std::hint::black_box((0..20_000_u64).fold(1, u64::wrapping_add));
        }
        assert!(process_ticks().unwrap() > start);
    }
}
