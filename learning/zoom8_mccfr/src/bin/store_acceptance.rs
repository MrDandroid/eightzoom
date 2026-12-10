//! Non-training Windows storage acceptance worker. Run via experiments/v7-storage/verify_storage.py.
use serde_json::{json, Value};
use std::{
    fs::File,
    io::Read,
    path::Path,
    sync::{atomic::Ordering::Relaxed, Barrier},
    thread,
    time::Instant,
};
use zoom8_mccfr::{checkpoint_io, store::Store, trainer::add_regret_atomic};

const WORKERS: usize = 20;
const NEW_ROWS: usize = 4096;
const STRIDE: usize = 37;
const HISTORY: u64 = 0x657a_7637_7465_7374;

const BUCKETS: usize = 200;

fn input_row(i: usize) -> (u64, u32) {
    (HISTORY + (i / BUCKETS) as u64, (i % BUCKETS) as u32)
}

#[cfg(windows)]
fn process_memory() -> Value {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        faults: u32,
        peak_ws: usize,
        ws: usize,
        peak_paged: usize,
        paged: usize,
        peak_nonpaged: usize,
        nonpaged: usize,
        pagefile: usize,
        peak_commit: usize,
        private: usize,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, size: u32) -> i32;
    }
    let size = std::mem::size_of::<Counters>() as u32;
    let mut c = Counters {
        size,
        ..Counters::default()
    };
    // The kernel writes exactly the PROCESS_MEMORY_COUNTERS_EX structure for this process.
    assert_ne!(
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, size) },
        0
    );
    json!({"working_set":c.ws, "private_commit":c.private,
           "peak_working_set":c.peak_ws, "peak_process_commit":c.peak_commit})
}
#[cfg(not(windows))]
fn process_memory() -> Value {
    Value::Null
}

fn header(path: &Path) -> (usize, usize) {
    let mut bytes = [0u8; 24];
    File::open(path).unwrap().read_exact(&mut bytes).unwrap();
    assert!(matches!(&bytes[..8], b"PLBP4\0\0\0" | b"PLBP5\0\0\0"));
    (
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize,
        u64::from_le_bytes(bytes[16..].try_into().unwrap()) as usize,
    )
}

fn check_row(s: &Store, i: usize, phase: usize) {
    let (history, bucket) = input_row(i);
    let slot = s.lookup(history, bucket).unwrap();
    let rounds = (WORKERS * phase) as i64;
    assert_eq!((slot.n_actions, slot.with_avg), (3, true));
    let expected = [
        rounds as i32,
        (-rounds * 12_000_000).max(-310_000_000) as i32,
        (rounds * 60_000_000).min(i64::from(i32::MAX)) as i32,
    ];
    for (a, wanted) in expected.into_iter().enumerate() {
        assert_eq!(s.regrets(slot).at(a).load(Relaxed), wanted);
        assert_eq!(
            s.avg(slot).at(a).load(Relaxed),
            if a == 0 { rounds as i32 } else { 0 }
        );
    }
}

fn update(s: &Store, original_cells: usize) {
    let gate = Barrier::new(WORKERS);
    thread::scope(|scope| {
        for worker in 0..WORKERS {
            let gate = &gate;
            scope.spawn(move || {
                gate.wait();
                for i in 0..NEW_ROWS {
                    let (history, bucket) = input_row(i);
                    let slot = s.try_infoset(history, bucket, 3, BUCKETS, true).unwrap();
                    add_regret_atomic(s, slot, 0, 1.0);
                    add_regret_atomic(s, slot, 1, -12_000_000.0);
                    add_regret_atomic(s, slot, 2, 60_000_000.0);
                    s.bump_avg(slot, 0);
                }
                // Each existing cell here has exactly one writer per phase.
                for i in (worker * STRIDE..original_cells).step_by(WORKERS * STRIDE) {
                    let val = s.raw(i as u64, 1).at(0).load(Relaxed);
                    s.raw(i as u64, 1)
                        .at(0)
                        .store(val.saturating_add(1), Relaxed);
                }
            });
        }
    });
}

fn repeated_updates(s: &Store, cells: usize, rounds: usize) -> Value {
    for i in 0..NEW_ROWS {
        let (history, bucket) = input_row(i);
        assert!(s.lookup(history, bucket).is_none());
        s.try_infoset(history, bucket, 3, BUCKETS, true).unwrap();
    }
    assert!(cells >= WORKERS);
    let gate = Barrier::new(WORKERS);
    let start = Instant::now();
    thread::scope(|scope| {
        for worker in 0..WORKERS {
            let gate = &gate;
            scope.spawn(move || {
                gate.wait();
                for pass in 0..rounds {
                    for i in 0..NEW_ROWS {
                        let key = (i * 73 + worker * 79 + pass * 83) % NEW_ROWS;
                        let (history, bucket) = input_row(key);
                        let slot = s.lookup(history, bucket).unwrap();
                        add_regret_atomic(s, slot, 0, 1.);
                        add_regret_atomic(s, slot, 1, -1.);
                        add_regret_atomic(s, slot, 2, 17.);
                        s.bump_avg(slot, 0);
                        // A separate, disjoint-per-thread write into the genuine counter pool.
                        let offset =
                            worker + WORKERS * ((i * 131071 + pass * 4099) % (cells / WORKERS));
                        let cell = s.raw(offset as u64, 1).at(0);
                        cell.store(cell.load(Relaxed).saturating_add(1), Relaxed);
                    }
                }
            });
        }
    });
    let seconds = start.elapsed().as_secs_f64();
    let steps = i32::try_from(rounds * WORKERS).unwrap();
    for i in 0..NEW_ROWS {
        let (history, bucket) = input_row(i);
        let slot = s.lookup(history, bucket).unwrap();
        for (a, target) in [steps, -steps, 17 * steps].into_iter().enumerate() {
            assert_eq!(s.regrets(slot).at(a).load(Relaxed), target);
            assert_eq!(
                s.avg(slot).at(a).load(Relaxed),
                if a == 0 { steps } else { 0 }
            );
        }
    }
    json!({"seconds":seconds,"rounds":rounds,"workers":WORKERS,"key_queries":rounds*WORKERS*NEW_ROWS,
        "counter_updates":5*rounds*WORKERS*NEW_ROWS,"memory":process_memory()})
}

fn main() {
    let args: Vec<_> = std::env::args_os().collect();
    if args.len() == 5 && args[2] == "timing" {
        let path = Path::new(&args[3]);
        let (rows, cells) = header(path);
        let capacity = (cells + NEW_ROWS * 6).div_ceil(4) * 5;
        let index = ((rows + NEW_ROWS) * 70).div_ceil(65) + 16;
        let backend = args[1].to_str().unwrap();
        rayon::ThreadPoolBuilder::new()
            .num_threads(WORKERS)
            .build_global()
            .unwrap();
        let store = match backend {
            "legacy" => checkpoint_io::load_with_fixed_geometry(path, capacity, index),
            "packed" => checkpoint_io::load_packed(path, capacity, index, true),
            _ => panic!("unknown backend"),
        }
        .unwrap();
        assert!(backend == "packed" || !store.is_packed(), "legacy storage cannot represent a PLBP5 checkpoint");
        let rounds: usize = args[4].to_str().unwrap().parse().unwrap();
        assert!((1..=1024).contains(&rounds));
        let mut result = repeated_updates(&store, cells, rounds);
        result["backend"] = json!(backend);
        println!("{}", result);
        return;
    }
    assert_eq!(
        args.len(),
        6,
        "store_acceptance legacy|packed 1|2 ORIGINAL INPUT OUTPUT"
    );
    let backend = args[1].to_str().unwrap();
    let phase: usize = args[2].to_str().unwrap().parse().unwrap();
    assert!([1, 2].contains(&phase));
    assert!(["legacy", "packed"].contains(&backend));
    let original = Path::new(&args[3]);
    let input = Path::new(&args[4]);
    let out = Path::new(&args[5]);
    assert!(!out.exists() && !out.with_extension("tmp").exists());
    let (rows, cells) = header(original);
    let capacity = (cells + NEW_ROWS * 6).div_ceil(4) * 5;
    // with_index allocates max_infosets * 10/7 actual slots, giving ~65% load.
    let max_infosets = ((rows + NEW_ROWS) * 70).div_ceil(65) + 16;
    rayon::ThreadPoolBuilder::new()
        .num_threads(WORKERS)
        .build_global()
        .unwrap();
    let start = Instant::now();
    let store = if backend == "packed" {
        checkpoint_io::load_packed(input, capacity, max_infosets, true)
    } else {
        checkpoint_io::load_with_fixed_geometry(input, capacity, max_infosets)
    }
    .unwrap();
    assert!(backend == "packed" || !store.is_packed(), "legacy storage cannot represent a PLBP5 checkpoint");
    let load_seconds = start.elapsed().as_secs_f64();
    assert_eq!(store.infosets(), rows + NEW_ROWS * (phase - 1));
    assert_eq!(
        store.used_slots(),
        (cells + 6 * NEW_ROWS * (phase - 1)) as u64
    );
    if phase == 1 {
        for i in 0..NEW_ROWS {
            let (history, bucket) = input_row(i);
            assert!(store.lookup(history, bucket).is_none());
        }
    } else {
        for i in 0..NEW_ROWS {
            check_row(&store, i, 1);
        }
    }
    let loaded = process_memory();
    let start = Instant::now();
    update(&store, cells);
    let update_seconds = start.elapsed().as_secs_f64();
    for i in 0..NEW_ROWS {
        check_row(&store, i, phase);
    }
    assert_eq!(store.infosets(), rows + NEW_ROWS);
    assert_eq!(store.used_slots(), (cells + 6 * NEW_ROWS) as u64);
    let updated = process_memory();
    let start = Instant::now();
    let saved = checkpoint_io::save_verified(&store, out).unwrap();
    println!(
        "{}",
        json!({"backend":backend,"phase":phase,"workers":WORKERS,"original_rows":rows,
        "original_cells":cells,"new_rows":NEW_ROWS,"new_row_cell_updates":WORKERS*NEW_ROWS*4,
        "original_cell_updates":cells.div_ceil(STRIDE),"index_capacity":store.index_capacity(),
        "arena_capacity":store.capacity(),"allocated_index_bytes":store.allocated_index_bytes(),
        "allocated_arena_bytes":store.allocated_arena_bytes(),"allocated_storage_bytes":store.logical_storage_bytes(),
        "loaded":loaded,"after_updates":updated,"after_save":process_memory(),
        "load_seconds":load_seconds,"update_seconds":update_seconds,
        "save_seconds":start.elapsed().as_secs_f64(),"output_sha256":saved})
    );
}
