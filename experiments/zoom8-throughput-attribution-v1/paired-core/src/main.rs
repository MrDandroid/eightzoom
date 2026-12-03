//! Paired early-stage traversal measurements with the two unmodified training libraries.
use std::{env, path::Path, sync::atomic::Ordering::Relaxed, time::Instant};
use bench::bp::{sizing_by_name, TableBucketer};
use nlhe::abstraction::{BetSizing, Menu};
use serde_json::{json, Value};
use zoom8_mccfr::{
    game as target_game,
    sha_abstraction::tables::BucketTables,
    sha_blueprint::trainer as original,
    store::Store,
    trainer as target,
};

struct Tables(TableBucketer);

impl target::Bucketer for Tables {
    fn bucket(&self, street: nlhe::Street, hole: [u8; 2], board: &[u8]) -> u32 {
        original::Bucketer::bucket(&self.0, street, hole, board)
    }
    fn n_buckets(&self, street: nlhe::Street) -> u32 {
        original::Bucketer::n_buckets(&self.0, street)
    }
}

// Upstream supports pot fractions only. The first-in pot after calling is 2.5BB,
// so 1.2 and 2.0 give 4BB and 6BB at the unopened root. After limps this differs
// from Zoom8's fixed-BB opens. Upstream also rounds fractions to nearest chip.
fn compact_upstream_menu() -> BetSizing {
    let later = Menu::new(&[0.5, 1.0], true);
    let pre = [Menu::new(&[1.2, 2.0], true), later];
    BetSizing::new([&pre, &[later], &[later], &[later]], [3, 2, 2, 2])
}

const ARENA_SLOTS: usize = 1 << 26;
const MAX_INFOSETS: usize = 1 << 24;
const CHUNK: u64 = 1_000;

struct Sample {
    seconds: f64,
    nodes: u64,
    rows_before: usize,
}

// Both paths call their library's normal run(), in equal chunks. Check capacity
// before and after each chunk. I/O, table loading and pool creation are outside.
fn measure(
    warm: u64, count: u64, store: &Store,
    nodes: impl Fn() -> u64, mut run: impl FnMut(u64, u64),
) -> Sample {
    let check = || assert!(!store.is_full()
        && store.used_slots() * 5 < store.capacity() as u64 * 4
        && store.infosets() * 100 < store.index_capacity() * 65
        && store.collisions() == 0, "capacity guard or infoset collision");
    let mut timed = |start: u64, end: u64| {
        let mut t = start;
        let clock = Instant::now();
        while t < end {
            let next = (t + CHUNK).min(end);
            check();
            run(t, next);
            check();
            t = next;
        }
        clock.elapsed().as_secs_f64()
    };
    timed(0, warm);
    let rows_before = store.infosets();
    let start_nodes = nodes();
    let seconds = timed(warm, warm + count);
    Sample { seconds, nodes: nodes() - start_nodes, rows_before }
}

fn result(sample: Sample, store: &Store, count: u64, players: u64) -> Value {
    json!({
        "elapsed_s": sample.seconds, "nodes": sample.nodes, "player_traversals": count*players,
        "nodes_per_s": sample.nodes as f64/sample.seconds,
        "iterations_per_s": count as f64/sample.seconds,
        "nodes_per_iteration": sample.nodes as f64/count as f64,
        "nodes_per_player_traversal": sample.nodes as f64/(count*players) as f64,
        "infosets_start": sample.rows_before, "infosets_end": store.infosets(),
        "arena_slots_used":store.used_slots(), "arena_slots_capacity":store.capacity(),
        "index_entries_capacity":store.index_capacity(), "collisions":store.collisions(),
        "full":store.is_full()
    })
}

fn main() {
    let args: Vec<_> = env::args().collect();
    assert_eq!(args.len(), 7, "paired-core PROFILE THREADS SEED WARM_ITERATIONS MEASURED_ITERATIONS BUCKET_DIR");
    let profile = args[1].as_str();
    let threads: usize = args[2].parse().unwrap();
    let seed: u64 = args[3].parse().unwrap();
    let warm: u64 = args[4].parse().unwrap();
    let count: u64 = args[5].parse().unwrap();
    assert!(threads > 0 && warm > 0 && count > 0 && warm.checked_add(count).is_some());
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    assert_eq!(rayon::current_num_threads(), threads);
    let tables = Tables(TableBucketer(BucketTables::load(Path::new(&args[6])).unwrap()));
    assert_eq!(tables.0.0.buckets, [200; 3]);
    let store = Store::with_index(ARENA_SLOTS, MAX_INFOSETS);
    let metrics = match profile {
        "up5-100-medium" | "up6-100-medium" | "up6-200-medium" | "up6-200-compact" => {
            let players = if profile.starts_with("up5") { 5 } else { 6 };
            let mut game = nlhe::GameConfig::new(players);
            if profile.contains("-200-") { game.stack = game.big_blind * 200; }
            let menu = if profile.ends_with("compact") { compact_upstream_menu() }
                else { sizing_by_name("medium").unwrap() };
            let mut schedule = original::Schedule::paper(1);
            schedule.lcfr_until = 0;
            schedule.prune_after = u64::MAX;
            schedule.avg_after = u64::MAX;
            let mut trainer = original::Trainer::new(game, menu, schedule, &tables.0, 0, seed);
            trainer.store = std::sync::Arc::new(store);
            let sample = measure(warm, count, &trainer.store, || trainer.nodes.load(Relaxed),
                |lo, hi| trainer.run(lo, hi, |_, _, _| {}));
            assert_eq!(trainer.iterations.load(Relaxed), warm + count);
            result(sample, &trainer.store, count, players as u64)
        }
        "z8-100-norake" | "z8-200-norake" | "z8-200-rake10" | "z8-200-rake10-no-cas" => {
            let mut game = target_game::GameConfig::default();
            game.cap_bb = 10;
            if profile.contains("-100-") { game.stacks = [100 * game.bb; 8]; }
            if profile.ends_with("norake") { game.rake_bps = 0; }
            let mut schedule = target::Schedule::paper(1);
            schedule.lcfr_until = 0;
            schedule.prune_after = u64::MAX;
            schedule.avg_after = u64::MAX;
            let mut trainer = target::Trainer::with_store(game, Default::default(), schedule, &tables, store, seed);
            trainer.atomic_regret_updates = !profile.ends_with("no-cas");
            trainer.batch_size = CHUNK;
            trainer.snapshot_after = u64::MAX;
            let sample = measure(warm, count, &trainer.store, || trainer.nodes.load(Relaxed),
                |lo, hi| trainer.run(lo, hi, |_, _, _| {}));
            assert_eq!(trainer.iterations.load(Relaxed), warm + count);
            assert_eq!(trainer.average_triggers.load(Relaxed), 0);
            assert!(!trainer.resource_halt.load(Relaxed));
            result(sample, &trainer.store, count, 8)
        }
        _ => panic!("unknown profile {profile}"),
    };
    println!("{}", json!({"profile":profile,"threads":threads,"seed":seed,
        "warm_iterations":warm,"measured_iterations":count,"start":"empty store at iteration zero",
        "chunk":CHUNK,"lcfr":false,"pruning":false,"averaging":false,"strategy_snapshots":false,
        "history":"native action history","bucket_dir":args[6],"metrics":metrics}));
}
