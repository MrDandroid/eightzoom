//! A fixed, commutative workload isolates lost updates from asynchronous play.
//! Run in separate processes with ZOOM8_COMBINE_CLAIMS=0 and =1.
use std::sync::atomic::Ordering::Relaxed;
use zoom8_mccfr::{store::Store, trainer::add_regret_atomic};

#[test]
fn simultaneous_claims_and_same_row_updates_are_exact() {
    let workers: usize = std::env::var("V7_TEST_WORKERS").unwrap_or_else(|_| "20".into()).parse().unwrap();
    assert!((1..=512).contains(&workers));
    let work = 2048;
    let common = 64;
    let rows = common + workers * work;
    let mut store = Store::with_packed_index(rows * 16, rows * 2);
    store.enable_parallel_claims();
    store.enable_chunk_preparation();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
    pool.broadcast(|ctx| {
        for i in 0..work {
            let k = common + i * workers + ctx.index();
            let n = 1 + k % 8;
            let slot = store.infoset(k as u64, 0, n, 1, k % 3 == 0);
            add_regret_atomic(&store, slot, n - 1, 17.0);
            let hot = store.infoset((i % common) as u64, 0, 8, 1, true);
            add_regret_atomic(&store, hot, 3, 3.0);
            store.bump_avg(hot, 4);
        }
    });
    assert!(!store.is_full());
    assert_eq!(store.collisions(), 0);
    assert_eq!(store.infosets(), rows);
    let mut next = 0;
    for (_, slot) in store.entries() {
        assert_eq!(slot.offset, next);
        next += u64::from(slot.n_actions) * (1 + u64::from(slot.with_avg));
    }
    assert_eq!(store.used_slots(), next);
    let repetitions = (workers * work / common) as i32;
    for k in 0..rows {
        let slot = store.lookup(k as u64, 0).unwrap();
        if k < common {
            assert_eq!(store.regrets(slot).at(3).load(Relaxed), repetitions * 3);
            assert_eq!(store.avg(slot).at(4).load(Relaxed), repetitions);
        } else {
            assert_eq!(store.regrets(slot).at(k % 8).load(Relaxed), 17);
        }
    }
    pool.install(|| store.discount(2.0 / 3.0));
    for k in 0..rows {
        let slot = store.lookup(k as u64, 0).unwrap();
        if k < common {
            assert_eq!(store.regrets(slot).at(3).load(Relaxed), repetitions * 2);
            assert_eq!(store.avg(slot).at(4).load(Relaxed), repetitions * 2 / 3);
        } else {
            assert_eq!(store.regrets(slot).at(k % 8).load(Relaxed), 11);
        }
    }
    println!("verified workers={workers} private_rows={} shared_rows={common} used_cells={next}", rows-common);
}
