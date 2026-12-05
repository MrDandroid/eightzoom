//! Read-only acceptance using the frozen seed-11 archive. No game or traversal is run.
//! Usage: v7_zero_replay mutate|restore ORIGINAL_CHECKPOINT DIAGNOSTIC_DIRECTORY
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{atomic::Ordering::Relaxed, Barrier};
use zoom8_mccfr::{
    checkpoint_io,
    game::{BetSizing, GameConfig, Street},
    sha_cards::Card,
    store::{infoset_key, Slot, Store, REGRET_FLOOR},
    street_stats::{StreetStats, FILE_NAME},
    trainer::{Bucketer, PlRecorder, Schedule, Trainer},
};

const THREADS: usize = 20;
const ITERATION: u64 = 760237;
const BLOCK: usize = 131072;
const RIVER: [(u64, u32); 4] = [
    (0xa50f12dba3c03185, 199),
    (0xf6c2216c656afdcb, 199),
    (0xda449a6ee1e56669, 15),
    (0xd847087834fab4a8, 15),
];
struct NoTraversal;
impl Bucketer for NoTraversal {
    fn bucket(&self, _: Street, _: [Card; 2], _: &[Card]) -> u32 {
        panic!("self-play disabled")
    }
    fn n_buckets(&self, _: Street) -> u32 {
        panic!("self-play disabled")
    }
}
type Replay = Trainer<'static, NoTraversal>;
fn u64le(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes[..8].try_into().unwrap())
}
fn i32le(bytes: &[u8]) -> i32 {
    i32::from_le_bytes(bytes[..4].try_into().unwrap())
}
fn lookup_input(mut key: u64) -> u64 {
    // Choose a valid bucket-0 preimage of the persisted mixed key. This tests the
    // real index and does not claim to recover a state's original history or cards.
    key ^= (key >> 31) ^ (key >> 62);
    key = key.wrapping_mul(0x319642b2d24d8ec3);
    key ^= (key >> 27) ^ (key >> 54);
    key = key.wrapping_mul(0x96de1b173f119089);
    (key ^ (key >> 30) ^ (key >> 60)) ^ 0x9e3779b97f4a7c15
}
fn row_from(rec: &[u8]) -> Slot {
    Slot {
        offset: u64le(&rec[8..]),
        n_actions: rec[16],
        with_avg: rec[17] != 0,
    }
}
fn header(original: &Path) -> (usize, usize) {
    let mut data = [0; 24];
    File::open(original).unwrap().read_exact(&mut data).unwrap();
    assert_eq!(&data[..8], b"PLBP4\0\0\0");
    (u64le(&data[8..]) as usize, u64le(&data[16..]) as usize)
}
struct Target {
    history: u64,
    bucket: u32,
    street: Street,
    slot: Slot,
    before: Vec<i32>,
}
impl Target {
    fn expected(&self, a: usize, phase: i32) -> i32 {
        let initial = self.before[a];
        let count = THREADS as i32 * phase;
        if a == 0 {
            initial.saturating_add(count * 3)
        } else if a == 1 {
            initial.saturating_sub(count * 2).max(REGRET_FLOOR)
        } else if self.slot.with_avg && a == usize::from(self.slot.n_actions) {
            initial.saturating_add(count)
        } else {
            initial
        }
    }
}
fn targets(original: &Path, store: &Store, rows: usize) -> Vec<Target> {
    let mut file = BufReader::new(File::open(original).unwrap());
    file.seek(SeekFrom::Start(24)).unwrap();
    let mut selected = Vec::new();
    while selected.len() < 128 {
        let mut b = [0; 18];
        file.read_exact(&mut b).unwrap();
        if b[17] != 0 && b[16] >= 2 {
            selected.push((lookup_input(u64le(&b)), 0, Street::Preflop, row_from(&b)));
        }
    }
    for (h, b) in RIVER {
        selected.push((
            h,
            b,
            Street::River,
            store.lookup(h, b).expect("missing audited river row"),
        ));
    }
    let mut targets = Vec::new();
    for (history, bucket, street, slot) in selected {
        assert!(slot.n_actions >= 2);
        file.seek(SeekFrom::Start(24 + 18 * rows as u64 + 4 * slot.offset))
            .unwrap();
        let len = usize::from(slot.n_actions) * (1 + usize::from(slot.with_avg));
        let mut b = vec![0; len * 4];
        file.read_exact(&mut b).unwrap();
        let before: Vec<_> = b.chunks_exact(4).map(i32le).collect();
        // Seed 11's average accumulation has not started.
        if slot.with_avg {
            assert_eq!(before[usize::from(slot.n_actions)], 0);
        } else {
            assert!(before.iter().all(|x| *x == 0));
        }
        targets.push(Target {
            history,
            bucket,
            street,
            slot,
            before,
        });
    }
    targets
}
fn expected_policy(raw: &[i32], out: &mut [f32]) {
    let sum: i64 = raw.iter().map(|&x| i64::from(x.max(0))).sum();
    // Native regret matching sums positive regrets in f32, left to right.
    if sum > 0 {
        let divisor = raw.iter().fold(0f32, |v, &x| v + x.max(0) as f32);
        for (p, &v) in out.iter_mut().zip(raw) {
            *p = v.max(0) as f32 / divisor;
        }
    } else {
        out.fill(1. / raw.len() as f32);
    }
}
fn policy(store: &Store, slot: Slot, raw: &[i32]) {
    let n = usize::from(slot.n_actions);
    let mut expected = [0.; 8];
    let mut result = [0.; 8];
    expected_policy(&raw[..n], &mut expected[..n]);
    store.strategy(slot, &mut result[..n]);
    assert_eq!(&expected[..n], &result[..n]);
    if slot.with_avg {
        let sum: i64 = raw[n..].iter().map(|&v| i64::from(v)).sum();
        if sum > 0 {
            for a in 0..n {
                expected[a] = raw[n + a] as f32 / sum as f32;
            }
        }
    }
    store.average(slot, &mut result[..n]);
    assert_eq!(&expected[..n], &result[..n]);
}
fn check_targets(store: &Store, targets: &[Target], phase: i32) {
    for t in targets {
        let slot = store.lookup(t.history, t.bucket).unwrap();
        assert_eq!(
            (slot.offset, slot.n_actions, slot.with_avg),
            (t.slot.offset, t.slot.n_actions, t.slot.with_avg)
        );
        let expected: Vec<_> = (0..t.before.len()).map(|a| t.expected(a, phase)).collect();
        for (a, &v) in expected.iter().enumerate() {
            assert_eq!(store.raw(slot.offset + a as u64, 1).at(0).load(Relaxed), v);
        }
        policy(store, slot, &expected);
    }
}
fn check_all(store: &Store, original: &Path, targets: &[Target], phase: i32) -> usize {
    let (rows, cells) = header(original);
    assert_eq!((store.infosets(), store.used_slots()), (rows, cells as u64));
    let mut file = BufReader::with_capacity(1 << 20, File::open(original).unwrap());
    file.seek(SeekFrom::Start(24)).unwrap();
    let mut buffer = vec![0; BLOCK * 18];
    let mut sampled = 0;
    for i in (0..rows).step_by(BLOCK) {
        let n = BLOCK.min(rows - i);
        file.read_exact(&mut buffer[..n * 18]).unwrap();
        sampled += buffer[..n * 18]
            .par_chunks_exact(18)
            .enumerate()
            .map(|(j, b)| {
                let key = u64le(b);
                let history = lookup_input(key);
                let slot = store.lookup(history, 0).unwrap();
                let s = row_from(b);
                assert_eq!(
                    (slot.offset, slot.n_actions, slot.with_avg),
                    (s.offset, s.n_actions, s.with_avg)
                );
                if (i + j) % 257 == 0 {
                    let len = usize::from(s.n_actions) * (1 + usize::from(s.with_avg));
                    let mut raw = [0; 16];
                    for (a, v) in store.raw(s.offset, len).iter().enumerate() {
                        raw[a] = v.load(Relaxed);
                    }
                    policy(store, s, &raw[..len]);
                    1usize
                } else {
                    0
                }
            })
            .sum::<usize>();
    }
    // The original full arena is the independent reference; patch only the known
    // deterministic updates, then compare every resident numeric cell once.
    let mut changed = BTreeMap::new();
    for t in targets {
        for a in 0..t.before.len() {
            let expected = t.expected(a, phase);
            if expected != t.before[a] {
                assert!(changed
                    .insert(t.slot.offset as usize + a, expected)
                    .is_none());
            }
        }
    }
    for i in (0..cells).step_by(BLOCK) {
        let n = BLOCK.min(cells - i);
        let region = &mut buffer[..n * 4];
        file.read_exact(region).unwrap();
        for (&idx, &expected) in changed.range(i..i + n) {
            region[(idx - i) * 4..(idx - i + 1) * 4].copy_from_slice(&expected.to_le_bytes());
        }
        region.par_chunks(8192).enumerate().for_each(|(j, b)| {
            let lo = i + j * 2048;
            for (a, (expected, actual)) in b
                .chunks_exact(4)
                .zip(store.raw(lo as u64, b.len() / 4))
                .enumerate()
            {
                assert_eq!(actual.load(Relaxed), i32le(expected), "cell {}", lo + a);
            }
        });
    }
    assert_eq!(file.read(&mut buffer[..1]).unwrap(), 0);
    sampled
}
fn updates(t: &Replay, targets: &[Target]) {
    let start = Barrier::new(THREADS);
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                start.wait();
                for target in targets {
                    let slot = t
                        .observe_strategy_row(
                            target.street,
                            target.history,
                            target.bucket,
                            usize::from(target.slot.n_actions),
                            200,
                        )
                        .unwrap();
                    t.update_regret(target.street, slot, 0, 3.);
                    t.update_regret(target.street, slot, 1, -2.);
                    assert!(!t.update_regret(target.street, slot, 1, 0.1));
                    if slot.with_avg {
                        t.store.bump_avg(slot, 0);
                    }
                }
            });
        }
    });
}
fn main() {
    let args: Vec<_> = std::env::args_os().collect();
    assert_eq!(
        args.len(),
        4,
        "v7_zero_replay mutate|restore ORIGINAL_CHECKPOINT RUN_DIR"
    );
    let mutate = args[1] == "mutate";
    assert!(mutate || args[1] == "restore");
    let source = Path::new(&args[2]);
    let run = Path::new(&args[3]);
    if mutate {
        fs::create_dir_all(run).unwrap();
        assert!(!run.join("blueprint.bin").exists());
    }
    assert_ne!(source.canonicalize().unwrap(), run.canonicalize().unwrap());
    let original = source.join("blueprint.bin");
    let marker: Value =
        serde_json::from_reader(File::open(source.join("complete.json")).unwrap()).unwrap();
    assert_eq!(marker["iteration"], ITERATION);
    assert_eq!(marker["seed"], 11);
    assert_eq!(marker["snapshot_count"], 0);
    assert_eq!(
        marker["checkpoint_sha256"],
        "42e8a7eee1f86abb36167c769099e30d32a1ddaa8ef054cebbce03b237a54b2b"
    );
    let input = if mutate { source } else { run };
    rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build_global()
        .unwrap();
    let capacity = (marker["runtime_arena_gb"].as_f64().unwrap() * 1e9 / 4.) as usize;
    let max_infosets = (marker["runtime_index_gb"].as_f64().unwrap() * 1e9 / 16. * 0.7) as usize;
    let store =
        checkpoint_io::load_packed(&input.join("blueprint.bin"), capacity, max_infosets, true)
            .unwrap();
    let mut trainer = Trainer::with_store(
        GameConfig::default(),
        BetSizing::default(),
        Schedule::paper(1),
        &NoTraversal,
        store,
        11,
    );
    trainer.atomic_regret_updates = true;
    trainer.street_stats =
        Some(StreetStats::load(&input.join(FILE_NAME), &trainer.store, ITERATION).unwrap());
    trainer.pl_recording =
        Some(PlRecorder::load_formal(&input.join("preflop-fill.bin"), &trainer.store).unwrap());
    let stats = trainer.street_stats.as_ref().unwrap();
    let phase = if mutate { 0 } else { 1 };
    if mutate {
        assert_eq!(stats.report(), marker["street_stats"]);
    } else {
        let saved: Value =
            serde_json::from_reader(File::open(run.join("mutate.json")).unwrap()).unwrap();
        assert_eq!(stats.report(), saved["after_update_street_stats"]);
    }
    let s = &trainer.store;
    let allocated =
        || json!({"arena_bytes":s.allocated_arena_bytes(),"index_bytes":s.allocated_index_bytes()});
    let load_bytes = allocated();
    println!("{}", json!({"stage":"loaded","allocation":load_bytes}));
    let (rows, cells) = header(&original);
    let targets = targets(&original, s, rows);
    let policies = check_all(s, &original, &targets, phase);
    check_targets(s, &targets, phase);
    let after_query_bytes = allocated();
    println!(
        "{}",
        json!({"stage":"queried","allocation":after_query_bytes})
    );
    updates(&trainer, &targets);
    check_targets(s, &targets, phase + 1);
    let after_update_bytes = allocated();
    println!(
        "{}",
        json!({"stage":"updated","allocation":after_update_bytes})
    );
    let mut digest = Value::Null;
    if mutate {
        digest = json!(checkpoint_io::save_verified(s, &run.join("blueprint.bin")).unwrap());
        stats.save(&run.join(FILE_NAME), s, ITERATION).unwrap();
        assert_eq!(
            trainer
                .pl_recording
                .as_ref()
                .unwrap()
                .save_formal(&run.join("preflop-fill.bin"))
                .unwrap(),
            marker["preflop_fill_sha256"]
        );
    }
    assert_eq!(trainer.iterations.load(Relaxed), 0);
    assert_eq!(trainer.nodes.load(Relaxed), 0);
    assert!(targets
        .iter()
        .all(|t| infoset_key(t.history, t.bucket) != 0));
    let report = json!({"full_key_lookups":rows,"full_counter_checks":cells,"sampled_strategy_and_average_pairs":policies,"workers":THREADS,"shared_updated_archived_rows":targets.len(),"known_zero_river_rows":RIVER.len(),"source_iterations":ITERATION,"training_iterations_executed":0,"loaded":load_bytes,"queried":after_query_bytes,"updated":after_update_bytes,"after_update_street_stats":stats.report(),"saved_sha256":digest,"process":std::process::id()});
    let name = if mutate {
        "mutate.json"
    } else {
        "restore.json"
    };
    fs::write(run.join(name), serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    println!("{}", report);
}
