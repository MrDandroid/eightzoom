use zoom8_mccfr::{io, store::Store};
use sha_cards::preflop_class;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;
use zoom8_mccfr::game::{BetSizing, GameConfig, Street};
use zoom8_mccfr::trainer::{Bucketer, Schedule, Trainer};

struct VisibleCards;
impl Bucketer for VisibleCards {
    fn bucket(&self, street: Street, hole: [u8; 2], board: &[u8]) -> u32 {
        assert_eq!(board.len(), street.board_len());
        if street == Street::Preflop {
            preflop_class(hole[0], hole[1]) as u32
        } else {
            sha_cards::category(sha_cards::evaluate(
                sha_cards::mask_of(board) | sha_cards::mask_of(&hole),
            )) as u32
        }
    }
    fn n_buckets(&self, street: Street) -> u32 {
        if street == Street::Preflop { 169 } else { 9 }
    }
}

fn trainer(capacity: usize) -> Trainer<'static, VisibleCards> {
    let mut sizing = BetSizing::default();
    sizing.max_raises = [0; 4];
    let schedule = Schedule {
        discount_interval: 8,
        lcfr_until: 24,
        prune_after: u64::MAX,
        prune_prob: 0.95,
        prune_threshold: -300_000_000,
        strategy_interval: 4,
        avg_after: 8,
    };
    let mut result = Trainer::new(GameConfig::default(), sizing, schedule, &VisibleCards, capacity, 7351);
    result.batch_size = 5;
    result.snapshot_after = 8;
    result.snapshot_every = 8;
    result
}

fn values(store: &Store) -> Vec<(u64, u64, u8, bool, Vec<i32>)> {
    let mut result: Vec<_> = store.entries().into_iter().map(|(key, slot)| {
        let raw = store.raw(slot.offset, slot.len() as usize)
            .iter().map(|x| x.load(Relaxed)).collect();
        (key, slot.offset, slot.n_actions, slot.with_avg, raw)
    }).collect();
    result.sort_unstable_by_key(|row| row.0);
    result
}

#[test]
fn serial_resume_preserves_all_regrets_phi_offsets_and_next_iteration_stream() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let uninterrupted = trainer(1 << 20);
        uninterrupted.run(0, 24, |_, _, _| {});
        assert!(!uninterrupted.resource_halt.load(Relaxed));
        assert!(uninterrupted.visits_by_street.iter().all(|n| n.load(Relaxed) > 0));
        assert!(uninterrupted.store.entries().iter().any(|(_, slot)| {
            slot.with_avg && uninterrupted.store.avg(*slot).iter().any(|n| n.load(Relaxed) > 0)
        }), "resume comparison must include accumulated phi");

        let first = trainer(1 << 20);
        first.run(0, 11, |_, _, _| {});
        let path = std::env::temp_dir().join(format!("zoom8-review-resume-{}-{}.bin",
            std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        assert!(!path.exists());
        io::save(&first.store, &path).unwrap();
        let mut resumed = trainer(1 << 20);
        resumed.store = Arc::new(io::load(&path, 1 << 20, 1 << 19).unwrap());
        std::fs::remove_file(path).unwrap();
        assert_eq!(values(&first.store), values(&resumed.store));
        resumed.run(11, 24, |_, _, _| {});

        assert!(!resumed.resource_halt.load(Relaxed));
        assert_eq!(uninterrupted.store.used_slots(), resumed.store.used_slots());
        assert_eq!(values(&uninterrupted.store), values(&resumed.store));
    });
}

#[test]
fn shifted_resume_batches_land_on_fixed_snapshot_boundaries() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let mut scaled = trainer(1 << 20);
        scaled.sched.lcfr_until = 0;
        scaled.sched.avg_after = u64::MAX;
        scaled.batch_size = 10;
        scaled.snapshot_after = 100;
        scaled.snapshot_every = 50;
        let mut ends = Vec::new();
        scaled.run(105, 152, |_, t, _| ends.push(t));
        assert_eq!(ends, [115, 125, 135, 145, 150, 152]);

        let mut real_boundary = trainer(1 << 20);
        real_boundary.sched.lcfr_until = 0;
        real_boundary.sched.avg_after = u64::MAX;
        real_boundary.batch_size = 1000;
        real_boundary.snapshot_after = 10_000;
        real_boundary.snapshot_every = 5000;
        let mut ends = Vec::new();
        real_boundary.run(14_998, 15_002, |_, t, _| ends.push(t));
        assert_eq!(ends, [15_000, 15_002]);
    });
}

#[test]
fn resource_halt_prevents_a_partial_batch_from_reaching_checkpoint_callback() {
    rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(|| {
        let limited = trainer(512);
        let mut callbacks = Vec::new();
        limited.run(0, 4, |_, t, _| callbacks.push(t));
        assert!(limited.resource_halt.load(Relaxed));
        assert!(callbacks.is_empty(), "partial batch must not be committed");
        assert!(limited.store.used_slots() <= limited.store.capacity() as u64);
    });
}

struct RefuseOneAllocation {
    store: std::sync::OnceLock<Arc<Store>>,
    attempted: std::sync::atomic::AtomicBool,
}

impl Bucketer for RefuseOneAllocation {
    fn bucket(&self, street: Street, hole: [u8; 2], board: &[u8]) -> u32 {
        if !self.attempted.swap(true, Relaxed) {
            // Refuse a real allocation after the batch starts, before it uses headroom.
            let store = self.store.get().unwrap();
            assert!(store.try_infoset(0, 0, store.capacity(), 1, true).is_none());
        }
        VisibleCards.bucket(street, hole, board)
    }
    fn n_buckets(&self, street: Street) -> u32 {
        VisibleCards.n_buckets(street)
    }
}

#[test]
fn store_refusal_prevents_checkpoint_callback_even_before_headroom_is_consumed() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let bucketer = RefuseOneAllocation { store: Default::default(), attempted: Default::default() };
        let fixture = trainer(1 << 16);
        let limited = Trainer::new(fixture.game, fixture.sizing, fixture.sched, &bucketer, 1 << 16, fixture.seed);
        assert!(bucketer.store.set(Arc::clone(&limited.store)).is_ok());
        let mut callbacks = Vec::new();
        limited.run(0, 1, |_, t, _| callbacks.push(t));
        assert!(limited.store.is_full());
        assert!(!limited.resource_halt.load(Relaxed));
        assert!(callbacks.is_empty());
    });
}

#[test]
#[should_panic(expected = "one Rayon worker")]
fn serial_index_guard_rejects_a_multiworker_rayon_pool() {
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
        let mut limited = trainer(1 << 20);
        limited.index_guard_pct = 80;
        limited.run(0, 1, |_, _, _| {});
    });
}

#[test]
fn wide_batch_resumes_without_crossing_snapshot_or_discount_boundaries() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let mut old = trainer(1 << 20);
        let mut wide = trainer(1 << 20);
        for t in [&mut old, &mut wide] {
            t.sched.avg_after = 12;
            t.snapshot_after = 12;
            t.snapshot_every = 6;
        }
        wide.batch_size = 4096;
        let mut ends = Vec::new();
        wide.run(7, 25, |t, end, _| {
            assert_eq!(t.iterations.load(Relaxed), end - 7);
            assert_eq!(t.visits_by_street.iter().map(|x|x.load(Relaxed)).sum::<u64>(), t.nodes.load(Relaxed));
            ends.push(end);
        });
        old.run(7, 25, |_,_,_| {});
        assert_eq!(ends, [8,12,16,18,24,25]);
        assert_eq!(values(&old.store), values(&wide.store));
        assert_eq!(old.average_triggers.load(Relaxed), wide.average_triggers.load(Relaxed));
    });
}
