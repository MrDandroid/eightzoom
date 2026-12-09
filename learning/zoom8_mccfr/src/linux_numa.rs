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
