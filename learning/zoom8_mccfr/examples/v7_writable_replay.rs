//! Replay the aggregate workload of one completed seed-11 stage without game traversal.
#[allow(dead_code)]
#[path = "../src/compact_disk_index.rs"]
mod compact_disk_index;
#[path = "../src/replay_overlay.rs"]
mod replay_overlay;
#[path = "replay_support/stream_verify.rs"]
mod stream_verify;
use compact_disk_index::Row;
use replay_overlay::Overlay;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Instant,
};
const THREADS: usize = 20;
const STREETS: [&str; 4] = ["preflop", "flop", "turn", "river"];
const MASK: u64 = u64::MAX >> 1;
fn error(s: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s.into())
}
fn check(b: bool, s: &str) -> io::Result<()> {
    if b {
        Ok(())
    } else {
        Err(error(s))
    }
}
fn read(p: &Path) -> io::Result<Value> {
    Ok(serde_json::from_reader(File::open(p)?)?)
}
fn num(v: &Value) -> io::Result<u64> {
    v.as_u64().ok_or_else(|| error("missing counter"))
}
fn word(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}
fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
fn new_key(st: usize, id: u64) -> u64 {
    // A permutation of the odd-key domain, so generated IDs cannot collide with each other.
    let mut x = ((id * 4 + st as u64) ^ 0x7325_9176_3157_3465) & MASK;
    x = ((x ^ (x >> 31)).wrapping_mul(0x2545f4914f6cdd1d)) & MASK;
    x = ((x ^ (x >> 27)).wrapping_mul(0x369dea0f31a53f85)) & MASK;
    ((x ^ (x >> 32)) << 1) | 1
}
fn scaled(x: u64, n: u64, total: u64) -> u64 {
    ((x as u128 * n as u128 + u128::from(total / 2)) / u128::from(total)) as u64
}
fn slice(n: usize, i: usize, k: usize) -> std::ops::Range<usize> {
    n * i / k..n * (i + 1) / k
}
#[derive(Default)]
struct Mix {
    ins: [u64; 4],
    repeats: [u64; 4],
    ops: [u64; 4],
    fresh_repeat: [u64; 4],
    fresh_changed: [u64; 4],
    iterations: u64,
    delta_slots: u64,
}
fn truth(a: &Value, b: &Value) -> io::Result<Mix> {
    // The historical old/new-row cohort ratios in play() belong to this exact interval.
    check(
        a["checkpoint_sha256"]
            == "42e8a7eee1f86abb36167c769099e30d32a1ddaa8ef054cebbce03b237a54b2b"
            && b["checkpoint_sha256"]
                == "c11e475b3f0f99e0d3cd9437c2028460fff128b857cd80afd8d99609e1666695",
        "this replay requires the calibrated seed-11 checkpoint pair",
    )?;
    let mut m = Mix::default();
    m.iterations = num(&b["iteration"])? - num(&a["iteration"])?;
    m.delta_slots = num(&b["slots"])? - num(&a["slots"])?;
    check(
        b["stage_iterations"] == m.iterations
            && a["seed"] == b["seed"]
            && b["seed"] == 11
            && b["rules"] == a["rules"],
        "incompatible two checkpoints or stage",
    )?;
    for (s, name) in STREETS.iter().enumerate() {
        let difference = |field: &str| -> io::Result<u64> {
            num(&b["street_stats"][name][field])?
                .checked_sub(num(&a["street_stats"][name][field])?)
                .ok_or_else(|| error("street counters went backwards"))
        };
        m.ins[s] = difference("new_rows")?;
        m.repeats[s] = difference("repeat_visits")?;
        m.fresh_repeat[s] = difference("repeat_rows")?;
        m.fresh_changed[s] = difference("updated_rows")?;
        m.ops[s] = num(&b["regret_update_calls_by_street"][s])?;
        check(
            b["visits_by_street"][s] == m.ins[s] + m.repeats[s],
            "visit totals do not reconcile",
        )?;
    }
    Ok(m)
}
struct Samples {
    base: [Vec<Row>; 4],
    added_shapes: [Vec<u8>; 2],
}
fn sample(source: &Path, original: &Value, old_slots: u64) -> io::Result<Samples> {
    let mut data = File::open(source.join("blueprint.bin"))?;
    let mut h = [0; 24];
    data.read_exact(&mut h)?;
    let rows = word(&h[8..]);
    check(
        &h[..8] == b"PLBP4\0\0\0"
            && original["infosets"] == rows
            && original["slots"] == word(&h[16..]),
        "native header mismatch",
    )?;
    let mut result = Samples {
        base: Default::default(),
        added_shapes: Default::default(),
    };
    let mut block = vec![0; 128 * 18];
    check(
        rows >= 262144,
        "source too small for stratified real-row bank",
    )?;
    for group in 0..2048u64 {
        let lo = group * rows / 2048;
        let hi = (group + 1) * rows / 2048;
        let start = lo + mix(group) % (hi - lo - 127);
        data.seek(SeekFrom::Start(24 + 18 * start))?;
        data.read_exact(&mut block)?;
        for v in block.chunks_exact(18) {
            let r = Row {
                key: word(v),
                offset: word(&v[8..]),
                actions: v[16],
                average: v[17] != 0,
            };
            let s = if r.average {
                0
            } else {
                1 + (mix(r.key) % 3) as usize
            };
            if r.offset >= old_slots {
                result.added_shapes[usize::from(!r.average)].push(r.actions);
            }
            result.base[s].push(r);
        }
    }
    check(
        result.base.iter().all(|v| !v.is_empty())
            && result.added_shapes.iter().all(|v| !v.is_empty()),
        "empty sample category",
    )?;
    Ok(result)
}
fn slots(shapes: &[Vec<u8>; 4]) -> u64 {
    shapes
        .iter()
        .enumerate()
        .map(|(s, v)| {
            v.iter()
                .map(|&n| u64::from(n) * (1 + u64::from(s == 0)))
                .sum::<u64>()
        })
        .sum()
}
fn correct(shapes: &mut [Vec<u8>; 4], target: u64) -> io::Result<()> {
    let mut diff = target as i64 - slots(shapes) as i64;
    while diff != 0 {
        let old = diff;
        for (s, list) in shapes.iter_mut().enumerate().rev() {
            let step = if s == 0 { 2 } else { 1 };
            for n in list.iter_mut() {
                if diff >= step && *n < 8 {
                    *n += 1;
                    diff -= step
                } else if diff <= -step && *n > 1 {
                    *n -= 1;
                    diff += step
                }
                if diff == 0 {
                    break;
                }
            }
        }
        if diff == old {
            return Err(error("infeasible scaled action-slot target"));
        }
    }
    Ok(())
}
struct W {
    shapes: [Vec<u8>; 4],
    start: [u64; 4],
    rep: [usize; 4],
    ops: [usize; 4],
    drep: [usize; 4],
    dmod: [usize; 4],
    nth: usize,
}
fn window(m: &Mix, bank: &Samples, k: usize, step: u64) -> io::Result<W> {
    let lo = step * k as u64;
    let hi = lo + step;
    let span = |n: u64| scaled(n, hi, m.iterations) - scaled(n, lo, m.iterations);
    let start = m.ins.map(|n| scaled(n, lo, m.iterations));
    let mut shapes = std::array::from_fn(|s| {
        let values = &bank.added_shapes[usize::from(s != 0)];
        (0..span(m.ins[s]))
            .map(|i| values[(mix(new_key(s, start[s] + i)) % values.len() as u64) as usize])
            .collect()
    });
    correct(&mut shapes, span(m.delta_slots))?;
    Ok(W {
        shapes,
        start,
        rep: m.repeats.map(|n| span(n) as usize),
        ops: m.ops.map(|n| span(n) as usize),
        drep: m.fresh_repeat.map(|n| span(n) as usize),
        dmod: m.fresh_changed.map(|n| span(n) as usize),
        nth: k,
    })
}
trait Sink {
    fn insert(&mut self, k: u64, n: u8, a: bool) -> io::Result<()>;
    fn visit(&mut self, k: u64) -> io::Result<()>;
    fn change(&mut self, k: u64, j: usize, base: Option<Row>) -> io::Result<()>;
}
struct Real<'a>(&'a Overlay);
impl Sink for Real<'_> {
    fn insert(&mut self, k: u64, n: u8, a: bool) -> io::Result<()> {
        let (r, first) = self.0.insert(k, n, a)?;
        check(
            first && r.actions == n && r.average == a,
            "new replay key not absent or shape mismatch",
        )
    }
    fn visit(&mut self, k: u64) -> io::Result<()> {
        let (r, values) = self
            .0
            .values(k)?
            .ok_or_else(|| error("missing on repeated visit"))?;
        std::hint::black_box(&values[..r.actions as usize]);
        Ok(())
    }
    fn change(&mut self, k: u64, j: usize, _: Option<Row>) -> io::Result<()> {
        self.0.update(k, j, 1)?;
        Ok(())
    }
}
// Measured transitions of per-offset flags in these two seed-11 native sidecars.
fn on_original(id: usize, old: u64, all: u64) -> bool {
    let id = id as u64;
    scaled(old, id + 1, all) > scaled(old, id, all)
}
fn play(w: &W, bank: &Samples, lane: usize, sink: &mut impl Sink) -> io::Result<()> {
    for s in 0..4 {
        let new = slice(w.shapes[s].len(), lane, THREADS);
        let rs = slice(w.rep[s], lane, THREADS);
        let us = slice(w.ops[s], lane, THREADS);
        let dr = slice(w.drep[s], lane, THREADS).len().max(1);
        let du = slice(w.dmod[s], lane, THREADS).len().max(1);
        let pool = &bank.base[s];
        let base = |id: usize| {
            pool[(id.wrapping_mul(67121).wrapping_add(lane * 29 + w.nth * 137)) % pool.len()]
        };
        let local = |j: usize| {
            let i = new.start + j;
            (new_key(s, w.start[s] + i as u64), w.shapes[s][i])
        };
        check(!new.is_empty(), "increase iteration-equivalents per window")?;
        let chunks = new.len().div_ceil(256);
        for c in 0..chunks {
            let born = slice(new.len(), c, chunks);
            for j in born.clone() {
                let (k, n) = local(j);
                sink.insert(k, n, s == 0)?;
            }
            let valid = born.end;
            for i in slice(rs.len(), c, chunks) {
                // Cohort sizes from a full scan of the two checkpoints' visit flags.
                let u = i % dr;
                let key = if on_original(u, 16_907_268, 40_984_247) {
                    base(u).key
                } else {
                    local((u.wrapping_mul(157)) % valid).0
                };
                sink.visit(key)?;
            }
            for i in slice(us.len(), c, chunks) {
                // 4% of first-ever-changed rows were already in the older checkpoint.
                let u = i % du;
                let (k, n, r) = if on_original(u, 3_583_776, 89_137_935) {
                    let r = base(u);
                    (r.key, r.actions, Some(r))
                } else {
                    let (k, n) = local(u % valid);
                    (k, n, None)
                };
                sink.change(k, (mix(i as u64 + lane as u64) % u64::from(n)) as usize, r)?;
            }
        }
    }
    Ok(())
}
#[derive(Default)]
struct Ref {
    rows: HashMap<u64, Expected>,
}
struct Expected {
    shape: u8,
    avg: bool,
    original: Option<Row>,
    adds: [u32; 8],
}
impl Sink for Ref {
    fn insert(&mut self, k: u64, n: u8, a: bool) -> io::Result<()> {
        check(
            self.rows
                .insert(
                    k,
                    Expected {
                        shape: n,
                        avg: a,
                        original: None,
                        adds: [0; 8],
                    },
                )
                .is_none(),
            "duplicate generated key in oracle",
        )
    }
    fn visit(&mut self, _: u64) -> io::Result<()> {
        Ok(())
    }
    fn change(&mut self, k: u64, j: usize, b: Option<Row>) -> io::Result<()> {
        if let Some(r) = b {
            self.rows.entry(k).or_insert(Expected {
                shape: r.actions,
                avg: r.average,
                original: Some(r),
                adds: [0; 8],
            });
        }
        let row = self
            .rows
            .get_mut(&k)
            .ok_or_else(|| error("oracle saw a change before insert"))?;
        row.adds[j] += 1;
        Ok(())
    }
}
fn verify(store: &Overlay, source: &Path, base_rows: u64, oracle: &mut Ref) -> io::Result<Value> {
    let mut bp = File::open(source.join("blueprint.bin"))?;
    let total = oracle.rows.len();
    let mut added = 0;
    let mut modified = 0;
    let mut counters = 0;
    let mut known_new = Vec::new();
    store.visit_delta(|r, observed| {
        let e = oracle
            .rows
            .remove(&r.key)
            .ok_or_else(|| error("unexpected or repeated persisted row"))?;
        let width = e.shape as usize * (1 + usize::from(e.avg));
        check(
            r.actions == e.shape && r.average == e.avg && observed.len() == width,
            "persisted row shape mismatch",
        )?;
        let mut bytes = [0u8; 64];
        if let Some(old) = e.original {
            check(r.offset == old.offset, "base stable offset changed")?;
            bp.seek(SeekFrom::Start(24 + base_rows * 18 + old.offset * 4))?;
            bp.read_exact(&mut bytes[..width * 4])?;
            modified += 1;
        } else {
            check(
                r.offset >= store.base_slots(),
                "new offset overlaps original arena",
            )?;
            known_new.push((r.offset, width as u8));
            added += 1;
        }
        for (i, b) in bytes[..4 * width].chunks_exact(4).enumerate() {
            let initial = i32::from_le_bytes(b.try_into().unwrap());
            let inc = e.adds.get(i).copied().unwrap_or(0);
            check(
                observed[i] == initial.saturating_add(inc as i32),
                "persisted counter value mismatch",
            )?;
        }
        counters += width;
        Ok(())
    })?;
    known_new.sort_unstable_by_key(|v| v.0);
    let mut next = store.base_slots();
    for (offset, width) in known_new {
        check(offset == next, "appended ranges overlap or leave a gap")?;
        next += u64::from(width);
    }
    check(
        oracle.rows.is_empty()
            && added == store.new_rows()
            && next - store.base_slots() == store.new_slots(),
        "missing row or slot",
    )?;
    Ok(
        json!({"passed":true,"verified_touched_rows":total,"new_rows":added,"modified_base_rows":modified,"verified_row_counters":counters,"mismatches":0,"contiguous_new_offsets":true,"training_iterations":0}),
    )
}

#[cfg(windows)]
fn allocated_file(p: &Path) -> io::Result<u64> {
    use std::{ffi::c_void, os::windows::io::AsRawHandle};
    #[repr(C)]
    struct Standard {
        allocation: i64,
        end: i64,
        links: u32,
        deleting: u8,
        dir: u8,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandleEx(h: *mut c_void, c: u32, v: *mut c_void, s: u32) -> i32;
    }
    let f = File::open(p)?;
    let mut d = std::mem::MaybeUninit::<Standard>::zeroed();
    let ok = unsafe {
        GetFileInformationByHandleEx(
            f.as_raw_handle(),
            1,
            d.as_mut_ptr().cast(),
            std::mem::size_of::<Standard>() as u32,
        )
    };
    if ok == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(unsafe { d.assume_init() }.allocation as u64)
    }
}
#[cfg(not(windows))]
fn allocated_file(p: &Path) -> io::Result<u64> {
    use std::os::unix::fs::MetadataExt;
    Ok(fs::metadata(p)?.blocks() * 512)
}
fn allocated(p: &Path) -> io::Result<u64> {
    let mut n = 0;
    for e in fs::read_dir(p)? {
        let e = e?;
        let path = e.path();
        n += if e.file_type()?.is_dir() {
            allocated(&path)?
        } else {
            allocated_file(&path)?
        };
    }
    Ok(n)
}
fn cli() -> io::Result<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.len() != 7 {
        return Err(error("run|verify OLD_CKPT CURRENT_CKPT COMPACT_STATE FRESH_CAMPAIGN EQUIV_PER_WINDOW WINDOWS"));
    }
    let [old, now, state, run] = [&a[1], &a[2], &a[3], &a[4]].map(PathBuf::from);
    let step = a[5].parse::<u64>().map_err(|_| error("invalid step"))?;
    let blocks = a[6].parse::<usize>().map_err(|_| error("invalid count"))?;
    check(
        step >= 100 && blocks > 0 && step.checked_mul(blocks as u64).is_some(),
        "invalid workload",
    )?;
    let t = Instant::now();
    let o = read(&old.join("complete.json"))?;
    let n = read(&now.join("complete.json"))?;
    let sm = read(&state.join("state.json"))?;
    check(
        sm["source_marker"] == n,
        "compact base and source marker differ",
    )?;
    let m = truth(&o, &n)?;
    let bank = sample(&now, &n, num(&o["slots"])?)?;
    let delta = run.join("delta");
    let total = step * blocks as u64;
    check(
        total <= m.iterations,
        "workload horizon exceeds recorded stage",
    )?;
    let limit = scaled(m.ins.iter().sum(), total, m.iterations)
        + bank.base.iter().map(|p| p.len() as u64).sum::<u64>()
        + 64;
    if a[0] == "run" {
        fs::create_dir(&run)?;
        let store = Overlay::create(&state, &delta, limit)?;
        let initial = allocated(&delta)?;
        let mut prev = initial;
        println!(
            "{}",
            json!({"phase":"replay_start","source_stage_iterations":m.iterations,"source_inserts":m.ins,"source_repeat_visits":m.repeats,"source_regret_calls":m.ops,"source_new_slots":m.delta_slots,"stratified_base_bank_size":bank.base.each_ref().map(Vec::len),"initial_delta_bytes":initial,"setup_seconds":t.elapsed().as_secs_f64(),"threads":THREADS,"inputs":"real key/shape samples; generated absent keys, interleaving and positive unit counter deltas; postflop street tags assigned by quota; no game traversal or discount sweeps"})
        );
        let mut seconds = 0.0;
        for k in 0..blocks {
            let w = window(&m, &bank, k, step)?;
            let begin = Instant::now();
            std::thread::scope(|scope| -> io::Result<()> {
                let mut h = Vec::new();
                for lane in 0..THREADS {
                    let (w, b, st) = (&w, &bank, &store);
                    h.push(scope.spawn(move || play(w, b, lane, &mut Real(st))));
                }
                for t in h {
                    t.join().map_err(|_| error("worker panicked"))??;
                }
                Ok(())
            })?;
            let secs = begin.elapsed().as_secs_f64();
            seconds += secs;
            let f = Instant::now();
            store.flush_working()?;
            let flush = f.elapsed().as_secs_f64();
            let bytes = allocated(&delta)?;
            let ins = w.shapes.each_ref().map(Vec::len);
            println!(
                "{}",
                json!({"phase":"replay_window","number":k+1,"iterations_equivalent":step,"inserted":ins,"repeat_visits":w.rep,"counter_add_requests":w.ops,"new_slots":slots(&w.shapes),"new_rows_cumulative":store.new_rows(),"slots_cumulative":store.new_slots(),"touched_rows_cumulative":store.touched(),"allocated_bytes":bytes,"window_delta_bytes":bytes as i64-prev as i64,"delta_bytes_since_empty":bytes-initial,"worker_seconds":secs,"flush_seconds":flush,"equiv_per_worker_second":step as f64/secs})
            );
            prev = bytes;
        }
        let begin = Instant::now();
        store.save()?;
        let save_seconds = begin.elapsed().as_secs_f64();
        let bytes = allocated(&delta)?;
        let receipt = json!({"phase":"sealed","training_iterations":0,"iterations_equivalent":total,"threads":THREADS,"sealed_allocated_bytes":bytes,"empty_delta_bytes":initial,"worker_seconds":seconds,"save_seconds":save_seconds,"new_rows":store.new_rows(),"new_slots":store.new_slots(),"source_sha256":n["checkpoint_sha256"],"source_index_sha256":sm["index_sha256"],"step":step,"windows":blocks});
        serde_json::to_writer_pretty(File::create_new(run.join("replay.json"))?, &receipt)?;
        println!("{receipt}");
    } else if a[0] == "verify" || a[0] == "verify-stream" {
        let receipt = read(&run.join("replay.json"))?;
        check(
            receipt["step"] == step
                && receipt["windows"] == blocks
                && receipt["source_sha256"] == n["checkpoint_sha256"]
                && receipt["source_index_sha256"] == sm["index_sha256"],
            "different replay plan or immutable base",
        )?;
        if a[0] == "verify-stream" {
            let mut result = stream_verify::full(&m, &bank, &now, &state, &run, &n, step, blocks)?;
            result["elapsed_seconds"] = json!(t.elapsed().as_secs_f64());
            println!("{result}");
            return Ok(());
        }
        let store = Overlay::open(&state, &delta)?;
        let mut oracle = Ref::default();
        for k in 0..blocks {
            let w = window(&m, &bank, k, step)?;
            for lane in 0..THREADS {
                play(&w, &bank, lane, &mut oracle)?;
            }
        }
        let mut result = verify(&store, &now, num(&n["infosets"])?, &mut oracle)?;
        result["elapsed_seconds"] = json!(t.elapsed().as_secs_f64());
        println!("{result}");
    } else {
        return Err(error("unknown command"));
    }
    std::io::stdout().flush()
}
fn main() -> io::Result<()> {
    cli()
}
#[cfg(test)]
mod workload_tests {
    use super::*;
    #[test]
    fn event_apportionment_is_exact_and_keys_do_not_repeat() {
        assert_eq!((0..20).map(|i| slice(113, i, 20).len()).sum::<usize>(), 113);
        let mut keys = std::collections::HashSet::new();
        for i in 0..10_000 {
            for street in 0..4 {
                let k = new_key(street, i);
                assert_eq!(k & 1, 1);
                assert!(keys.insert(k));
            }
        }
        assert_eq!(scaled(325902734, 1811433, 1811433), 325902734);
    }
    #[test]
    fn corrected_shapes_preserve_street_and_exact_slot_budget() {
        let mut rows = [vec![2; 30], vec![2; 5], vec![5; 10], vec![2; 5]];
        for target in [195, 180, 170] {
            correct(&mut rows, target).unwrap();
            assert_eq!(slots(&rows), target);
            assert!(rows.iter().flatten().all(|&n| (1..=8).contains(&n)));
        }
    }
}
