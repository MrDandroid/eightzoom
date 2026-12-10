//! Isolated hot-kernel benchmark. The underlying training file is opened
//! read-only. Each call can modify only the sampled cells of a private Store.
use crate::{
    checkpoint_encoding, checkpoint_io,
    hot_bench_abi::{Api, Hit, Op, RunFn},
    store::{Slot, Store, ADDRESS_MASK, MAX_IDENTITY, REGRET_FLOOR},
};
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use ring::digest::{Context as Hash, SHA256};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    ffi::c_void,
    fs, io,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering::Relaxed},
        Barrier, Mutex,
    },
    time::Instant,
};

#[cfg(target_os = "linux")]
#[path = "linux_resources.rs"]
mod linux;

fn invalid(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
fn miss() -> Hit {
    Hit {
        offset: u64::MAX,
        actions: 0,
        with_avg: 0,
    }
}
fn hit(s: Slot) -> Hit {
    Hit {
        offset: s.offset & ADDRESS_MASK,
        actions: s.n_actions as u32,
        with_avg: u32::from(s.with_avg),
    }
}
fn digest(h: Hash) -> String {
    h.finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn adjusted(v: i32, d: i32) -> i32 {
    (i64::from(v) + i64::from(d)).clamp(REGRET_FLOOR.into(), i32::MAX.into()) as i32
}
const MAX_OPS: usize = 4 * 1024 * 1024;
fn valid_size(n: usize) -> io::Result<()> {
    if (16..=MAX_OPS).contains(&n) {
        Ok(())
    } else {
        Err(invalid("samples must be in 16..=4194304"))
    }
}

#[cfg(target_os = "linux")]
fn available(path: &Path) -> io::Result<u64> {
    Ok(linux::resources(path)?.0)
}
#[cfg(windows)]
fn available(_path: &Path) -> io::Result<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct Memory {
        len: u32,
        load: u32,
        total: u64,
        avail: u64,
        total_commit: u64,
        avail_commit: u64,
        total_va: u64,
        avail_va: u64,
        extended: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(m: *mut Memory) -> i32;
    }
    let mut m = Memory {
        len: std::mem::size_of::<Memory>() as u32,
        ..Default::default()
    };
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(m.avail.min(m.avail_commit).min(m.avail_va))
}
#[cfg(not(any(target_os = "linux", windows)))]
fn available(_path: &Path) -> io::Result<u64> {
    Err(io::Error::other("no host memory meter"))
}

enum Reserve {
    System(PathBuf),
    #[cfg(test)]
    TinyTest,
}
impl Reserve {
    fn admit(&self, bytes: u64) -> io::Result<()> {
        let (headroom, floor) = match self {
            Self::System(path) => (available(path)?, crate::AVAILABLE_RAM_FLOOR_BYTES),
            #[cfg(test)]
            Self::TinyTest => return Ok(()),
        };
        if headroom < floor.saturating_add(bytes) {
            return Err(io::Error::other(format!(
                "RAM guard: available={headroom}, additional={bytes}, reserve={floor}"
            )));
        }
        Ok(())
    }
    fn tick(&self, i: usize) -> io::Result<()> {
        if i % 8192 == 0 {
            self.admit(0)?;
        }
        Ok(())
    }
}

// Floyd's uniform sample without replacement uses O(sample) space and random
// draws even for tens of billions of rows. Sorting makes capture a single pass.
fn sample_ordinals(
    rows: usize,
    goal: usize,
    seed: u64,
    budget: &Reserve,
) -> io::Result<Vec<usize>> {
    budget.admit(goal as u64 * 40)?;
    let mut rng = SmallRng::seed_from_u64(seed ^ 0x14bc052b0c726139);
    let mut chosen = HashSet::with_capacity(goal);
    for upper in rows - goal..rows {
        budget.tick(upper)?;
        let draw = rng.random_range(0..=upper);
        if !chosen.insert(draw) {
            chosen.insert(upper);
        }
    }
    let mut indices: Vec<_> = chosen.into_iter().collect();
    indices.sort_unstable();
    Ok(indices)
}

struct CellBaseline {
    original: i32,
    expected: i32,
    writable: bool,
}
struct Ledger {
    cells: HashMap<u64, CellBaseline>,
    ordered: Vec<u64>,
    update_peak: u64,
}
impl Ledger {
    fn new(store: &Store, ops: &[Op], answers: &[Hit], budget: &Reserve) -> io::Result<Self> {
        budget.admit(ops.len() as u64 * 80)?;
        let mut cells = HashMap::with_capacity(ops.len());
        for (i, (op, answer)) in ops.iter().zip(answers).enumerate() {
            budget.tick(i)?;
            if answer.offset == u64::MAX {
                continue;
            }
            let addr = answer.offset + u64::from(op.action);
            let spec = cells.entry(addr).or_insert_with(|| {
                let original = store.raw(addr, 1).at(0).load(Relaxed);
                CellBaseline {
                    original,
                    expected: original,
                    writable: false,
                }
            });
            if op.delta != 0 {
                spec.expected = adjusted(spec.expected, op.delta);
                spec.writable = true;
            }
        }
        let mut ordered: Vec<_> = cells.keys().copied().collect();
        ordered.sort_unstable();
        // Warming has already allocated chunks for every cell we change.
        // Each writable page can grow by at most its full four-byte payload.
        let mut last = None;
        let mut update_peak = 0;
        for &addr in &ordered {
            if !cells[&addr].writable {
                continue;
            }
            let page = addr / crate::packed_arena::PAGE_CELLS as u64;
            if last != Some(page) {
                update_peak += (crate::packed_arena::PAGE_CELLS * 4 + 64) as u64;
                last = Some(page);
            }
        }
        Ok(Self {
            cells,
            ordered,
            update_peak,
        })
    }
    fn pristine(&self, store: &Store) -> bool {
        self.cells
            .iter()
            .all(|(&a, s)| store.raw(a, 1).at(0).load(Relaxed) == s.original)
    }
}
struct Undo<'a> {
    store: &'a Store,
    ledger: &'a Ledger,
}
impl Drop for Undo<'_> {
    fn drop(&mut self) {
        for (&a, s) in &self.ledger.cells {
            let cell = self.store.raw(a, 1).at(0);
            if cell.load(Relaxed) != s.original {
                cell.store(s.original, Relaxed);
            }
        }
    }
}

struct Live<'a> {
    store: &'a Store,
    ledger: &'a Ledger,
    fault: AtomicBool,
}
impl Live<'_> {
    fn reject(&self) -> i32 {
        self.fault.store(true, Relaxed);
        -1
    }
    fn api(&self) -> Api {
        Api {
            ctx: self as *const _ as *const c_void,
            capacity: self.store.index_capacity() as u64,
            lookup,
            entry,
            add,
            read_cell,
            cas,
        }
    }
}
// The trusted plugin ABI requires live, aligned caller-owned output pointers;
// a shared library runs in-process. Invalid table/cell indices are rejected.
fn bad<T>(p: *mut T) -> bool {
    p.is_null() || !p.is_aligned()
}
unsafe extern "C" fn lookup(ctx: *const c_void, key: u64, tag: u64, out: *mut Hit) -> i32 {
    let Some(c) = (unsafe { ctx.cast::<Live>().as_ref() }) else {
        return -1;
    };
    if bad(out) || tag > MAX_IDENTITY {
        return c.reject();
    }
    match c.store.checkpoint_row(key, tag) {
        Some(s) => {
            unsafe {
                out.write(hit(s));
            }
            1
        }
        None => {
            unsafe {
                out.write(miss());
            }
            0
        }
    }
}
unsafe extern "C" fn entry(
    ctx: *const c_void,
    pos: u64,
    key: *mut u64,
    tag: *mut u64,
    out: *mut Hit,
) -> i32 {
    let Some(c) = (unsafe { ctx.cast::<Live>().as_ref() }) else {
        return -1;
    };
    if bad(out) || bad(key) || bad(tag) || pos >= c.store.index_capacity() as u64 {
        return c.reject();
    }
    match c.store.checkpoint_entry(pos as usize) {
        Some((k, s)) => {
            unsafe {
                key.write(k);
                tag.write(s.offset >> 46);
                out.write(hit(s));
            }
            1
        }
        None => {
            unsafe {
                key.write(0);
                tag.write(0);
                out.write(miss());
            }
            0
        }
    }
}
unsafe extern "C" fn add(ctx: *const c_void, addr: u64, d: i32) -> i32 {
    let Some(c) = (unsafe { ctx.cast::<Live>().as_ref() }) else {
        return -1;
    };
    if !c.ledger.cells.get(&addr).is_some_and(|s| s.writable) {
        return c.reject();
    }
    // Identical atomic cell primitive and integer clamp as trainer::add_regret_atomic.
    let _ = c
        .store
        .raw(addr, 1)
        .at(0)
        .try_update(Relaxed, Relaxed, |v| {
            Some(v.saturating_add(d).max(REGRET_FLOOR))
        });
    0
}
unsafe extern "C" fn read_cell(ctx: *const c_void, addr: u64, out: *mut i32) -> i32 {
    let Some(c) = (unsafe { ctx.cast::<Live>().as_ref() }) else {
        return -1;
    };
    if bad(out) || !c.ledger.cells.contains_key(&addr) {
        return c.reject();
    }
    unsafe {
        out.write(c.store.raw(addr, 1).at(0).load(Relaxed));
    }
    0
}
unsafe extern "C" fn cas(ctx: *const c_void, addr: u64, expected: *mut i32, desired: i32) -> i32 {
    let Some(c) = (unsafe { ctx.cast::<Live>().as_ref() }) else {
        return -1;
    };
    if bad(expected)
        || !c.ledger.cells.get(&addr).is_some_and(|s| s.writable)
        || desired < REGRET_FLOOR
    {
        return c.reject();
    }
    match c.store.raw(addr, 1).at(0).compare_exchange_weak(
        unsafe { *expected },
        desired,
        Relaxed,
        Relaxed,
    ) {
        Ok(_) => 1,
        Err(actual) => {
            unsafe {
                expected.write(actual);
            }
            0
        }
    }
}

pub struct Harness {
    store: Store,
    ops: Vec<Op>,
    answers: Vec<Hit>,
    ledger: Ledger,
    small: Ledger,
    small_n: usize,
    details: Value,
    budget: Reserve,
    exclusive: Mutex<()>,
}
impl Harness {
    pub fn open(checkpoint: &Path, samples: usize, seed: u64) -> io::Result<Self> {
        valid_size(samples)?;
        let file = fs::File::open(checkpoint.join("complete.json"))?;
        if file.metadata()?.len() > 16 << 20 {
            return Err(invalid("oversize checkpoint marker"));
        }
        let m: Value = serde_json::from_reader(file)?;
        if m["rules"] != crate::mixed::FORMAT_V7
            || m["runtime_storage_layout"] != "v7-lossless-packed"
            || m["v7_checkpoint_schema"] != 1
        {
            return Err(invalid("expected a committed resident V7 checkpoint"));
        }
        let read_gb = |name: &str| -> io::Result<f64> {
            let value = m[name]
                .as_f64()
                .ok_or_else(|| invalid("missing geometry/occupancy evidence"))?
                * 1e9;
            if !(value.is_finite() && value > 0. && value < isize::MAX as f64) {
                return Err(invalid("invalid byte geometry"));
            }
            Ok(value)
        };
        // These are the exact two conversions used by Runtime::resolve for
        // the checkpoint's actual table. No nominal store-budget RAM limit.
        let index = read_gb("runtime_index_gb")?;
        let arena = read_gb("runtime_arena_gb")?;
        let max_infosets = (index / 16. * 0.7) as usize;
        let capacity = (arena / 4.) as usize;
        let table = max_infosets
            .checked_mul(10)
            .ok_or_else(|| invalid("index geometry overflow"))?
            / 7;
        let rows = m["infosets"]
            .as_u64()
            .ok_or_else(|| invalid("missing rows"))?;
        let slots = m["slots"]
            .as_u64()
            .ok_or_else(|| invalid("missing slots"))?;
        if rows == 0
            || rows > slots
            || rows > table as u64
            || slots > capacity as u64
            || capacity > 1usize << 46
            || table > isize::MAX as usize / 16
        {
            return Err(invalid("unaddressable V7 checkpoint geometry"));
        }
        let index_mem = read_gb("runtime_allocated_index_gb")?.ceil() as u64;
        let arena_mem = read_gb("runtime_allocated_arena_gb")?.ceil() as u64;
        let bitmap = checkpoint_io::range_guard_bytes(slots)?;
        let estimated = index_mem
            .max(12 * table as u64)
            .saturating_add(arena_mem)
            .saturating_add(bitmap)
            .saturating_add(samples as u64 * 512)
            .saturating_add(128 << 20);
        let floor = crate::AVAILABLE_RAM_FLOOR_BYTES;
        let budget = Reserve::System(checkpoint.to_path_buf());
        budget.admit(estimated)?;
        let payload = checkpoint_encoding::check_path(checkpoint, &m)?;
        let mut guard = || budget.admit(0);
        let ordinals = sample_ordinals(
            rows as usize,
            (samples / 2).min(rows as usize),
            seed,
            &budget,
        )?;
        let (store, selected) = checkpoint_io::load_bench_verified(
            &payload,
            &m,
            capacity,
            max_infosets,
            &mut guard,
            &ordinals,
        )?;
        drop(ordinals);
        if store.infosets() as u64 != rows || store.used_slots() != slots {
            return Err(invalid("restored dimensions differ"));
        }
        guard()?;
        let mut h = Self::from_sample(store, selected, samples, seed, budget)?;
        h.details["checkpoint_iteration"] = m["iteration"].clone();
        h.details["checkpoint_sha256"] = m["checkpoint_sha256"].clone();
        h.details["estimated_restore_peak_bytes"] = json!(estimated);
        h.details["reserve_bytes"] = json!(floor);
        h.details["checkpoint_file_unchanged_by_design"] = json!(true);
        Ok(h)
    }

    fn from_sample(
        store: Store,
        selected: Vec<(u64, Slot)>,
        samples: usize,
        seed: u64,
        budget: Reserve,
    ) -> io::Result<Self> {
        valid_size(samples)?;
        let mut rng = SmallRng::seed_from_u64(seed);
        let capacity = store.index_capacity();
        let count = store.infosets();
        if !store.is_packed() || selected.is_empty() {
            return Err(invalid("empty or unsupported sample"));
        }
        budget.admit(selected.len() as u64 * 40)?;
        let mut rows = Vec::with_capacity(selected.len());
        for (i, (key, slot)) in selected.into_iter().enumerate() {
            budget.tick(i)?;
            let tag = slot.offset >> 46;
            if store.checkpoint_row(key, tag).map(hit) != Some(hit(slot)) {
                return Err(invalid(
                    "checkpoint descriptor and production lookup disagree",
                ));
            }
            let home = ((u128::from(key) * capacity as u128) >> 64) as usize;
            let at_home = store
                .checkpoint_entry(home)
                .is_some_and(|(k, s)| k == key && s.offset >> 46 == tag);
            rows.push((key, slot, !at_home));
        }
        rows.shuffle(&mut rng);
        budget.admit((samples * (size_of::<Op>() + size_of::<Hit>())) as u64)?;
        let mut ops = Vec::with_capacity(samples);
        let mut answers = Vec::with_capacity(samples);
        let mut distinct = 0usize;
        let mut displaced_hits = 0;
        let mut trace_hash = Hash::new(&SHA256);
        let mut known_misses = 0;
        let mut identity_misses = 0;
        let mut updates = 0;
        for i in 0..samples {
            budget.tick(i)?;
            let slot = if i % 8 < 4 {
                let j = distinct % rows.len();
                distinct += 1;
                j
            } else {
                rng.random_range(0..rows.len().min(32))
            };
            let (key, s, displaced) = rows[slot];
            let mut op = Op {
                key,
                tag: s.offset >> 46,
                action: rng.random_range(0..u32::from(s.n_actions)),
                delta: 0,
            };
            let mut answer = hit(s);
            if i % 8 == 5 {
                loop {
                    op.key = rng.random::<u64>() | 1;
                    if store.checkpoint_row(op.key, op.tag).is_none() {
                        break;
                    }
                }
                answer = miss();
                known_misses += 1;
            } else if i % 8 == 6 {
                let mut found = false;
                for _ in 0..=MAX_IDENTITY {
                    op.tag = (op.tag + 1) % (MAX_IDENTITY + 1);
                    if store.checkpoint_row(key, op.tag).is_none() {
                        found = true;
                        break;
                    }
                }
                if !found {
                    return Err(invalid("sampled key fills every available identity"));
                }
                answer = miss();
                identity_misses += 1;
            } else {
                if displaced {
                    displaced_hits += 1;
                }
                if matches!(i % 8, 1 | 2 | 4 | 7) {
                    // Same integer step for every visit to the same cell.
                    // Thus the reference is invariant to interleaving, even at saturation.
                    op.delta = if (answer.offset + u64::from(op.action)) % 2 == 0 {
                        1
                    } else {
                        -1
                    };
                    updates += 1;
                }
            }
            for bytes in [
                &op.key.to_le_bytes()[..],
                &op.tag.to_le_bytes(),
                &op.action.to_le_bytes(),
                &op.delta.to_le_bytes(),
            ] {
                trace_hash.update(bytes);
            }
            ops.push(op);
            answers.push(answer);
        }
        let small_n = samples.min(512);
        let small = Ledger::new(&store, &ops[..small_n], &answers[..small_n], &budget)?;
        let ledger = Ledger::new(&store, &ops, &answers, &budget)?;
        // Equalize sampled page high-water allocations before the first timed
        // kernel. This only warms RAM pages belonging to the frozen trace.
        {
            let _undo = Undo {
                store: &store,
                ledger: &ledger,
            };
            for group in ledger.ordered.chunks(256) {
                let writes = group
                    .iter()
                    .filter(|a| ledger.cells[a].expected != ledger.cells[a].original)
                    .count();
                budget.admit((writes * crate::packed_arena::BENCH_FIRST_WRITE_BYTES) as u64)?;
                for &a in group {
                    let s = &ledger.cells[&a];
                    if s.expected != s.original {
                        store.raw(a, 1).at(0).store(s.expected, Relaxed);
                    }
                }
            }
        }
        budget.admit(0)?;
        if !ledger.pristine(&store) {
            return Err(invalid("sample warmup restoration failed"));
        }
        let details = json!({"seed":seed,"ops":samples,"rows":count,"slots":store.used_slots(),"table_capacity":capacity,
            "sampled_distinct_rows":rows.len(),"sampled_displaced_rows":rows.iter().filter(|s|s.2).count(),
            "displaced_hit_operations":displaced_hits,"absent_key_misses":known_misses,"identity_misses":identity_misses,
            "update_operations":updates,"sampled_cells":ledger.cells.len(),"trace_sha256":digest(trace_hash),
            "preflight_ops":small_n,"sample_warmed":true});
        Ok(Self {
            store,
            ops,
            answers,
            ledger,
            small,
            small_n,
            details,
            budget,
            exclusive: Mutex::new(()),
        })
    }

    pub fn info(&self) -> Value {
        self.details.clone()
    }
    /// # Safety
    /// The kernel must obey the C ABI, only use the provided buffers during
    /// the call, and neither unwind nor retain pointers after it returns.
    pub unsafe fn preflight(&self, kernel: RunFn) -> io::Result<()> {
        self.execute(kernel, 1, self.small_n, &self.small)
            .map(|_| ())
    }
    /// # Safety
    /// The trusted kernel must respect the preflight contract and support
    /// concurrent calls on disjoint batches sharing one table.
    pub unsafe fn run(&self, kernel: RunFn, threads: usize) -> io::Result<Value> {
        self.execute(kernel, threads, self.ops.len(), &self.ledger)
    }
    fn execute(
        &self,
        kernel: RunFn,
        threads: usize,
        n: usize,
        ledger: &Ledger,
    ) -> io::Result<Value> {
        if !(1..=1024.min(n)).contains(&threads) {
            return Err(invalid("invalid worker count"));
        }
        let _lock = self
            .exclusive
            .lock()
            .map_err(|_| invalid("another kernel panicked"))?;
        if !ledger.pristine(&self.store) {
            return Err(invalid("model sample changed before kernel"));
        }
        const STACK: usize = 2 << 20;
        let start_bytes = (n * size_of::<Hit>() + threads * (STACK + 65536)) as u64;
        self.budget
            .admit(start_bytes.saturating_add(ledger.update_peak))?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .stack_size(STACK)
            .build()
            .map_err(io::Error::other)?;
        let invalid_hit = Hit {
            offset: u64::MAX,
            actions: u32::MAX,
            with_avg: u32::MAX,
        };
        let mut out = vec![invalid_hit; n];
        let mut rest = out.as_mut_slice();
        let mut pieces = Vec::with_capacity(threads);
        for t in 0..threads {
            let count = (t + 1) * n / threads - t * n / threads;
            let (head, tail) = rest.split_at_mut(count);
            pieces.push(Mutex::new(head));
            rest = tail;
        }
        let ctx = Live {
            store: &self.store,
            ledger,
            fault: AtomicBool::new(false),
        };
        let undo = Undo {
            store: &self.store,
            ledger,
        };
        let barrier = Barrier::new(threads);
        pool.broadcast(|_| {
            barrier.wait();
        });
        self.budget.admit(ledger.update_peak)?;
        let start = Instant::now();
        // One disjoint batch on each real pool worker; no work-stealing
        // shortcut can quietly turn a 224-worker experiment into e.g. 16.
        let codes = pool.broadcast(|w| {
            let i = w.index();
            let mut part = pieces[i].lock().unwrap();
            let api = ctx.api();
            unsafe {
                kernel(
                    &api,
                    self.ops[i * n / threads..].as_ptr(),
                    part.as_mut_ptr(),
                    part.len(),
                )
            }
        });
        let seconds = start.elapsed().as_secs_f64();
        drop(pieces);
        let validation = (|| {
            if ctx.fault.load(Relaxed) || codes.iter().any(|&s| s != 0) {
                return Err(invalid("kernel/ABI callback failed"));
            }
            if let Some(i) = out.iter().zip(&self.answers[..n]).position(|(a, b)| a != b) {
                return Err(io::Error::other(format!(
                    "kernel lookup differs at operation {i}"
                )));
            }
            let mut result = Hash::new(&SHA256);
            for h in &out {
                result.update(&h.offset.to_le_bytes());
                result.update(&h.actions.to_le_bytes());
                result.update(&h.with_avg.to_le_bytes());
            }
            for &addr in &ledger.ordered {
                let value = self.store.raw(addr, 1).at(0).load(Relaxed);
                if value != ledger.cells[&addr].expected {
                    return Err(io::Error::other(format!(
                        "kernel update differs at cell {addr}"
                    )));
                }
                result.update(&addr.to_le_bytes());
                result.update(&value.to_le_bytes());
            }
            Ok(digest(result))
        })();
        drop(undo);
        if !ledger.pristine(&self.store) {
            return Err(invalid("restored values differ after kernel"));
        }
        let checksum = validation?;
        Ok(
            json!({"verified":true,"restored":true,"ops":n,"threads":threads,"seconds":seconds,
            "ops_per_second":n as f64/seconds,"result_digest":checksum}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    unsafe extern "C" fn direct(
        api: *const Api,
        ops: *const Op,
        answers: *mut Hit,
        len: usize,
    ) -> i32 {
        let api = unsafe { &*api };
        for i in 0..len {
            let op = unsafe { &*ops.add(i) };
            let mut hit = miss();
            let status = unsafe { (api.lookup)(api.ctx, op.key, op.tag, &mut hit) };
            if status < 0 {
                return -1;
            }
            if status == 1 && op.delta != 0 {
                if unsafe { (api.add)(api.ctx, hit.offset + u64::from(op.action), op.delta) } != 0 {
                    return -1;
                }
            }
            unsafe {
                answers.add(i).write(hit);
            }
        }
        0
    }
    unsafe extern "C" fn fails_after_writes(
        api: *const Api,
        ops: *const Op,
        answers: *mut Hit,
        len: usize,
    ) -> i32 {
        unsafe { direct(api, ops, answers, len) };
        -7
    }
    unsafe extern "C" fn illegal_update(
        api: *const Api,
        ops: *const Op,
        answers: *mut Hit,
        len: usize,
    ) -> i32 {
        unsafe {
            ((*api).add)((*api).ctx, u64::MAX, 42);
            direct(api, ops, answers, len)
        }
    }
    #[test]
    fn same_on_disk_rows_and_results_across_parallel_restores() {
        let dir = std::env::temp_dir().join(format!("v7-bench-frozen-rows-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join(checkpoint_encoding::RAW);
        let seed = 33;
        let store = Store::with_packed_index(20000, 1000);
        for key in 0..800 {
            let row = store.try_infoset(key, 11, 3, 169, true).unwrap();
            store.regrets(row).at(0).store(key as i32, Relaxed);
            store.regrets(row).at(1).store(REGRET_FLOOR, Relaxed);
            store.regrets(row).at(2).store(i32::MAX, Relaxed);
        }
        checkpoint_io::save(&store, &path).unwrap();
        let marker = json!({"rules":crate::mixed::FORMAT_V7,"infosets":store.infosets(),"slots":store.used_slots(),
            "checkpoint_sha256":checkpoint_encoding::sha_file(&path).unwrap()});
        let sample = sample_ordinals(store.infosets(), 300, seed, &Reserve::TinyTest).unwrap();
        let mut signature = None;
        for threads in [1, 5, 20] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let (copy, rows) = pool
                .install(|| {
                    checkpoint_io::load_bench_verified(
                        &path,
                        &marker,
                        20000,
                        1000,
                        &mut || Ok(()),
                        &sample,
                    )
                })
                .unwrap();
            let harness = Harness::from_sample(copy, rows, 600, seed, Reserve::TinyTest).unwrap();
            let observed = (
                harness.info()["trace_sha256"].clone(),
                unsafe { harness.run(direct, threads) }.unwrap()["result_digest"].clone(),
            );
            assert_eq!(signature.get_or_insert(observed.clone()), &observed);
        }
        std::fs::remove_file(path).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn equal_per_op_and_cells_after_multiple_worker_counts_and_faults() {
        let store = Store::with_packed_index(20000, 1000);
        for i in 0..420 {
            let s = store.try_infoset(i, 7, 3, 200, false).unwrap();
            store.regrets(s).at(0).store(i as i32, Relaxed);
        }
        let rows = (0..store.index_capacity())
            .filter_map(|i| store.checkpoint_entry(i))
            .collect();
        let h = Harness::from_sample(store, rows, 8192, 11, Reserve::TinyTest).unwrap();
        assert!(unsafe { h.run(fails_after_writes, 5) }.is_err());
        assert!(unsafe { h.run(illegal_update, 5) }.is_err());
        unsafe { h.preflight(direct) }.unwrap();
        let a = unsafe { h.run(direct, 1) }.unwrap();
        for n in [5, 20] {
            let b = unsafe { h.run(direct, n) }.unwrap();
            assert_eq!(a["result_digest"], b["result_digest"]);
            assert_eq!(b["threads"], n);
            assert_eq!(b["verified"], true);
        }
        assert!(h.info()["identity_misses"].as_u64().unwrap() > 0);
    }
}
