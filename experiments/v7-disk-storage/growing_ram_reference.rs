//! Replay the disk experiment's exact records on V7's resident training store.
//! No game, RNG, traversal or policy is run.
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Barrier, Mutex};
use std::time::Instant;
use zoom8_mccfr::{checkpoint_io, store::{infoset_key, Store}};

const WORKERS: usize = 20;
const RECORD: usize = 16;

// The archived key has a bucket-zero preimage. This selects the same internal
// table key without reconstructing a player's private hand or public history.
fn lookup_input(mut key: u64) -> u64 {
    key ^= (key >> 31) ^ (key >> 62);
    key = key.wrapping_mul(0x319642b2d24d8ec3);
    key ^= (key >> 27) ^ (key >> 54);
    key = key.wrapping_mul(0x96de1b173f119089);
    (key ^ (key >> 30) ^ (key >> 60)) ^ 0x9e3779b97f4a7c15
}

fn replay(store: &Store, locks: &[Mutex<()>], data: &[u8]) -> usize {
    let mut checksum = 0i64;
    for event in data.chunks_exact(RECORD) {
        let key = u64::from_le_bytes(event[..8].try_into().unwrap());
        let history = lookup_input(key);
        debug_assert_eq!(infoset_key(history, 0), key);
        let n = usize::from(event[8]);
        let avg = event[9] == 1;
        let action = event[11];
        let delta = i32::from_le_bytes(event[12..].try_into().unwrap());
        let shard = ((key ^ (key >> 32)) % WORKERS as u64) as usize;
        // The disk API reads the entire row and applies any change under a
        // shared shard lock. Match those visibility semantics in the RAM arm.
        let _lock = locks[shard].lock().unwrap();
        let slot = store.infoset(history, 0, n, 1, avg);
        let row = store.raw(slot.offset, n * (1 + usize::from(avg)));
        if action != 255 {
            let value = row.at(usize::from(action));
            value.store(value.load(Relaxed).saturating_add(delta), Relaxed);
        }
        for cell in row {
            checksum = checksum.wrapping_add(i64::from(cell.load(Relaxed)));
        }
    }
    black_box(checksum);
    data.len() / RECORD
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    assert_eq!(args.len(), 5, "INPUT_DIR EXPECTED_ROWS EXPECTED_CELLS FRESH_OUTPUT_FILE");
    let rows = args[2].parse::<usize>().unwrap();
    let cells = args[3].parse::<usize>().unwrap();
    let output = Path::new(&args[4]);
    assert!(!output.exists(), "choose a fresh experimental output");
    let inputs: Vec<_> = (0..WORKERS).map(|w| {
        let data = fs::read(Path::new(&args[1]).join(format!("worker-{w:02}.bin"))).unwrap();
        assert_eq!(data.len() % RECORD, 0);
        data
    }).collect();
    let store = Store::with_packed_index(cells + 1, rows);
    let locks: Vec<_> = (0..WORKERS).map(|_| Mutex::new(())).collect();
    let gate = Barrier::new(WORKERS + 1);
    let (visits, work) = std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        for data in &inputs {
            jobs.push(scope.spawn(|| { gate.wait(); replay(&store, &locks, data) }));
        }
        let start = Instant::now();
        gate.wait();
        let visits: usize = jobs.into_iter().map(|job| job.join().unwrap()).sum();
        (visits, start.elapsed().as_secs_f64())
    });
    assert_eq!(store.infosets(), rows);
    assert_eq!(store.used_slots() as usize, cells);
    let start = Instant::now();
    let sha = checkpoint_io::save_verified(&store, output).unwrap();
    let save = start.elapsed().as_secs_f64();
    println!("{{\"workers\":{WORKERS},\"visits\":{visits},\"rows\":{rows},\"cells\":{cells},\"visit_seconds\":{work},\"durable_save_seconds\":{save},\"store_allocated_bytes\":{},\"checkpoint_sha256\":\"{sha}\"}}",store.logical_storage_bytes());
}
