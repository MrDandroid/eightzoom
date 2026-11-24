use serde_json::{json, Value};

#[cfg(windows)]
mod win {
    use super::*;
    use std::{ffi::c_void, mem::{size_of, zeroed}};
    #[repr(C)]
    struct ProcessCounters {
        cb: u32, page_fault_count: u32, peak_working_set_size: usize,
        working_set_size: usize, quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize, quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize, pagefile_usage: usize,
        peak_pagefile_usage: usize, private_usage: usize,
    }
    #[repr(C)]
    struct MemoryStatus {
        length: u32, memory_load: u32, total_phys: u64, avail_phys: u64,
        total_page_file: u64, avail_page_file: u64, total_virtual: u64,
        avail_virtual: u64, avail_extended_virtual: u64,
    }
    #[repr(C)]
    struct PerformanceInfo {
        cb: u32, commit_total: usize, commit_limit: usize, commit_peak: usize,
        physical_total: usize, physical_available: usize, system_cache: usize,
        kernel_total: usize, kernel_paged: usize, kernel_nonpaged: usize,
        page_size: usize, handle_count: u32, process_count: u32, thread_count: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GlobalMemoryStatusEx(status: *mut MemoryStatus) -> i32;
    }
    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(process: *mut c_void, counters: *mut ProcessCounters, size: u32) -> i32;
        fn GetPerformanceInfo(info: *mut PerformanceInfo, size: u32) -> i32;
    }
    pub fn snapshot(label: &str) -> Value {
        // The Windows APIs initialize these repr(C) POD structures; cb/length specify versions.
        unsafe {
            let mut p: ProcessCounters = zeroed();
            p.cb = size_of::<ProcessCounters>() as u32;
            let process_ok = GetProcessMemoryInfo(GetCurrentProcess(), &mut p, p.cb) != 0;
            let mut m: MemoryStatus = zeroed();
            m.length = size_of::<MemoryStatus>() as u32;
            let global_ok = GlobalMemoryStatusEx(&mut m) != 0;
            let mut perf: PerformanceInfo = zeroed();
            perf.cb = size_of::<PerformanceInfo>() as u32;
            let perf_ok = GetPerformanceInfo(&mut perf, perf.cb) != 0;
            json!({
                "label":label,"platform":"windows",
                "rss_bytes":process_ok.then_some(p.working_set_size),
                "private_commit_bytes":process_ok.then_some(p.private_usage),
                "process_pagefile_usage_bytes":process_ok.then_some(p.pagefile_usage),
                "page_fault_count_total":process_ok.then_some(p.page_fault_count),
                "major_faults":null,"minor_faults":null,
                "process_virtual_address_used_bytes":global_ok.then_some(m.total_virtual.saturating_sub(m.avail_virtual)),
                "physical_available_bytes":global_ok.then_some(m.avail_phys),
                "physical_total_bytes":global_ok.then_some(m.total_phys),
                "system_commit_total_bytes":perf_ok.then_some((perf.commit_total as u64).saturating_mul(perf.page_size as u64)),
                "system_cache_bytes":perf_ok.then_some((perf.system_cache as u64).saturating_mul(perf.page_size as u64)),
                "system_page_size":perf_ok.then_some(perf.page_size),
                "process_api_ok":process_ok,"global_api_ok":global_ok,"performance_api_ok":perf_ok
            })
        }
    }
}

pub fn snapshot(label: &str) -> Value {
    #[cfg(windows)]
    { win::snapshot(label) }
    #[cfg(not(windows))]
    { json!({"label":label,"platform":std::env::consts::OS,"major_faults":null,"minor_faults":null,"memory_metrics_available":false}) }
}
