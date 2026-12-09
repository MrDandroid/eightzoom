//! Opt-in placement for the resident V7 process. Set before creating workers.
//! No global kernel setting, CPU affinity or checkpoint field is changed.
use std::io;

const MPOL_INTERLEAVE: libc::c_int = 3;
const MPOL_F_MEMS_ALLOWED: libc::c_ulong = 1 << 2;
const MAX_NODES: usize = 4096;
type Mask = [libc::c_ulong; MAX_NODES / libc::c_ulong::BITS as usize];

fn policy(flags: libc::c_ulong) -> io::Result<(libc::c_int, Mask)> {
    let mut mode = 0;
    let mut mask = [0; MAX_NODES / libc::c_ulong::BITS as usize];
    // SAFETY: both outputs live for the call. The mask covers MAX_NODES bits,
    // is naturally aligned, and the address argument is unused for these flags.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_get_mempolicy,
            &mut mode as *mut libc::c_int,
            mask.as_mut_ptr(),
            MAX_NODES as libc::c_ulong,
            std::ptr::null::<libc::c_void>(),
            flags,
        )
    };
    if rc != 0 { return Err(io::Error::last_os_error()); }
    Ok((mode, mask))
}

pub(super) fn configure(resident: bool) -> io::Result<()> {
    match std::env::var("ZOOM8_NUMA_INTERLEAVE").as_deref() {
        Ok("0") | Err(std::env::VarError::NotPresent) => return Ok(()),
        Ok("1") if resident => {}
        Ok("1") => return Err(io::Error::other("NUMA interleave requires resident V7")),
        _ => return Err(io::Error::other("ZOOM8_NUMA_INTERLEAVE must be 0 or 1")),
    }
    let (_, allowed) = policy(MPOL_F_MEMS_ALLOWED)?;
    let nodes = allowed.iter().map(|v| v.count_ones()).sum::<u32>();
    if nodes < 2 {
        return Err(io::Error::other("NUMA interleave requires at least two allowed memory nodes"));
    }
    // SAFETY: the kernel reads only the supplied mask for this thread.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_set_mempolicy,
            MPOL_INTERLEAVE,
            allowed.as_ptr(),
            MAX_NODES as libc::c_ulong,
        )
    };
    if rc != 0 { return Err(io::Error::last_os_error()); }
    if policy(0)? != (MPOL_INTERLEAVE, allowed) {
        return Err(io::Error::other("NUMA policy readback mismatch"));
    }
    eprintln!("V7 process memory interleaving enabled on {nodes} nodes");
    Ok(())
}

// Bind the long-lived training pool only. The caller and short-lived restore,
// save and preparation pools keep the complete inherited CPU set.
fn pin_enabled(setting: Option<&str>) -> io::Result<bool> {
    match setting {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        _ => Err(io::Error::other("ZOOM8_PIN_WORKERS must be 0 or 1")),
    }
}

fn allowed_cpus() -> io::Result<Vec<usize>> {
    // SAFETY: cpu_set_t is plain storage and the syscall receives its exact size.
    unsafe {
        let mut mask: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of_val(&mask), &mut mask) != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok((0..libc::CPU_SETSIZE as usize)
            .filter(|&id| libc::CPU_ISSET(id, &mask))
            .collect())
    }
}

fn worker_plan(ids: Vec<usize>, count: usize) -> io::Result<Vec<usize>> {
    if ids.len() != count {
        return Err(io::Error::other("one allowed logical CPU per worker required for pinning"));
    }
    Ok(ids)
}

fn bind_current(id: usize) -> io::Result<()> {
    assert!(id < libc::CPU_SETSIZE as usize);
    // SAFETY: id is bounded and pid 0 refers to the calling worker only.
    unsafe {
        let mut mask: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(id, &mut mask);
        if libc::sched_setaffinity(0, std::mem::size_of_val(&mask), &mask) != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// The server launcher checks the topology first. Recheck here so the
/// opt-in flag cannot silently bind a different machine to the wrong CPUs.
pub(super) fn local_pool() -> io::Result<rayon::ThreadPool> {
    let allowed = allowed_cpus()?;
    let mut ids = Vec::new();
    let mut sockets = std::collections::BTreeMap::new();
    for id in &allowed {
        let name = format!("/sys/devices/system/cpu/cpu{id}/topology/physical_package_id");
        let package = std::fs::read_to_string(name)?.trim().parse::<usize>().map_err(io::Error::other)?;
        sockets.entry(package).or_insert_with(Vec::new).push(*id);
    }
    if sockets.len() != 2 || sockets.values().any(|v| v.len() * 2 != allowed.len()) {
        return Err(io::Error::other("worker comparison needs two equally populated sockets"));
    }
    ids.extend_from_slice(sockets.first_key_value().unwrap().1);
    let plan = ids.clone();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(ids.len()).start_handler(move |i| {
        if let Err(e) = bind_current(plan[i]) { eprintln!("Socket worker {i} failed: {e}"); }
    }).build().map_err(io::Error::other)?;
    for (i, mask) in pool.broadcast(|ctx| (ctx.index(), allowed_cpus())) {
        if mask? != [ids[i]] { return Err(io::Error::other("local worker placement mismatch")); }
    }
    eprintln!("Verified local pool of {} V7 workers", ids.len());
    Ok(pool)
}

pub(super) fn initialize_workers(workers: usize, resident: bool) -> io::Result<()> {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(workers);
    let setting = std::env::var_os("ZOOM8_PIN_WORKERS");
    if !resident || !pin_enabled(setting.as_ref().map(|s| s.to_str().unwrap_or("")))? {
        return pool.build_global().map_err(io::Error::other);
    }
    let ids = worker_plan(allowed_cpus()?, workers)?;
    let plan = ids.clone();
    pool.start_handler(move |i| {
        if let Err(e) = bind_current(plan[i]) {
            eprintln!("Worker {i} affinity setup failed: {e}");
        }
    }).build_global().map_err(io::Error::other)?;
    // The broadcast forces initialization and checks each worker, before
    // the first training step. A failed bind must never pass silently.
    for (i, mask) in rayon::broadcast(|ctx| (ctx.index(), allowed_cpus())) {
        if mask? != [ids[i]] {
            return Err(io::Error::other("worker CPU affinity readback mismatch"));
        }
    }
    eprintln!("Verified CPU placement for {workers} V7 workers");
    Ok(())
}

#[cfg(test)]
mod binding_tests {
    use super::*;

    #[test]
    fn rejects_ambiguous_and_incomplete_bindings() {
        assert!(!pin_enabled(None).unwrap());
        assert!(!pin_enabled(Some("0")).unwrap());
        assert!(pin_enabled(Some("1")).unwrap());
        assert!(pin_enabled(Some("2")).is_err());
        assert!(worker_plan(vec![0, 1], 3).is_err());
        assert!(worker_plan(vec![0, 1], 1).is_err());
        assert_eq!(worker_plan(vec![2, 5], 2).unwrap(), vec![2, 5]);
    }

    #[test]
    fn binds_only_child_worker_and_keeps_parent_mask() {
        let before = allowed_cpus().unwrap();
        let id = *before.last().unwrap();
        std::thread::spawn(move || {
            bind_current(id).unwrap();
            assert_eq!(allowed_cpus().unwrap(), vec![id]);
        }).join().unwrap();
        assert_eq!(allowed_cpus().unwrap(), before);
    }
}
