use rayon::ThreadPool;
use std::{collections::BTreeMap, fs, sync::OnceLock};

const LIMIT: usize = 32;
const STACK_BYTES: usize = 1 << 20;
static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();

fn requested(width: usize) -> bool {
    if width < 65_536 || rayon::current_num_threads() < 64 {
        return false;
    }
    #[cfg(all(test, feature = "online-qa"))]
    if std::env::var("ZOOM8_POOL_SPLIT_PROFILE").as_deref() == Ok("1") {
        return false;
    }
    std::env::var("ZOOM8_PIN_WORKERS").as_deref() == Ok("1")
}

pub(super) fn startup_reserve(width: usize) -> u64 {
    if POOL.get().is_none() && requested(width) {
        (LIMIT * (STACK_BYTES + 65_536)) as u64
    } else {
        0
    }
}

pub(super) fn for_growth(width: usize) -> Option<&'static ThreadPool> {
    if !requested(width) {
        return None;
    }
    POOL.get_or_init(create).as_ref()
}

fn allowed(tid: libc::pid_t) -> Option<libc::cpu_set_t> {
    // SAFETY: the kernel writes only the sized cpu_set_t output.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        (libc::sched_getaffinity(tid, size_of_val(&set), &mut set) == 0).then_some(set)
    }
}

fn create() -> Option<ThreadPool> {
    // The leader still has the process CPU set even if growth was invoked
    // from an individually pinned worker. Never widen the process CPU set.
    let mask = allowed(std::process::id() as libc::pid_t)?;
    let mut sockets = BTreeMap::<usize, BTreeMap<usize, usize>>::new();
    for cpu in 0..libc::CPU_SETSIZE as usize {
        if !unsafe { libc::CPU_ISSET(cpu, &mask) } {
            continue;
        }
        let topo = |item: &str| {
            fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/{item}"))
                .ok()?
                .trim()
                .parse::<usize>()
                .ok()
        };
        sockets
            .entry(topo("physical_package_id")?)
            .or_default()
            .entry(topo("core_id")?)
            .or_insert(cpu);
    }
    let first = sockets.values().find(|cores| cores.len() >= LIMIT)?;
    let cpus: Vec<_> = first.values().take(LIMIT).copied().collect();
    let expected = cpus.clone();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(LIMIT)
        .stack_size(STACK_BYTES)
        .thread_name(|i| format!("v7-split-{i}"))
        .start_handler(move |i| unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_SET(cpus[i], &mut set);
            libc::sched_setaffinity(0, size_of_val(&set), &set);
        })
        .build()
        .ok()?;
    // Use the original dispatch pool if placement wasn't granted or changed.
    let placed = pool.broadcast(|ctx| {
        allowed(0).is_some_and(|set| unsafe {
            libc::CPU_COUNT(&set) == 1 && libc::CPU_ISSET(expected[ctx.index()], &set)
        })
    });
    placed.iter().all(|&ok| ok).then_some(pool)
}
