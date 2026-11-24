//! Serial proof that the extra averaging stream changes phi alone.
use sha_cards::{preflop_class, Rng};
use std::sync::atomic::Ordering::Relaxed;
use zoom8_mccfr::game::{ActionList, BetSizing, GameConfig, HistKey, State, Street};
use zoom8_mccfr::snapshot;
use zoom8_mccfr::store::Store;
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
        if street == Street::Preflop {
            169
        } else {
            9
        }
    }
}
fn fixture(extra: Option<u64>) -> Trainer<'static, VisibleCards> {
    let mut sizing = BetSizing::default();
    sizing.max_raises = [0; 4];
    let schedule = Schedule {
        discount_interval: 20,
        lcfr_until: 1000,
        prune_after: 950,
        prune_prob: 0.95,
        prune_threshold: -300_000_000,
        strategy_interval: 1000,
        avg_after: 1000,
    };
    let mut result = Trainer::new(
        GameConfig::default(),
        sizing,
        schedule,
        &VisibleCards,
        1 << 20,
        7351,
    );
    result.extra_average_interval = extra;
    // Ensure all real 169 root classes are allocated identically before the proof starts.
    let mut actions = ActionList::new();
    zoom8_mccfr::game::abstract_actions(&State::new(&result.game), &result.sizing, &mut actions);
    for bucket in 0..169 {
        result
            .store
            .infoset(HistKey::new().key(), bucket, actions.len(), 169, true);
    }
    result
}
fn current_rows(store: &Store) -> Vec<(u64, u64, u8, bool, Vec<i32>)> {
    let mut rows: Vec<_> = store
        .entries()
        .into_iter()
        .map(|(key, slot)| {
            (
                key,
                slot.offset,
                slot.n_actions,
                slot.with_avg,
                store
                    .regrets(slot)
                    .iter()
                    .map(|v| v.load(Relaxed))
                    .collect(),
            )
        })
        .collect();
    rows.sort_unstable_by_key(|r| r.0);
    rows
}
fn root_average(store: &Store) -> (i64, usize) {
    let mut mass = 0;
    let mut support = 0;
    for bucket in 0..169 {
        let slot = store.lookup(HistKey::new().key(), bucket).unwrap();
        let sum: i64 = store
            .avg(slot)
            .iter()
            .map(|v| i64::from(v.load(Relaxed)))
            .sum();
        mass += sum;
        support += usize::from(sum > 0);
    }
    (mass, support)
}

#[test]
fn independent_extra_average_changes_only_phi_and_increases_root_samples_and_support() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let a = fixture(None);
        let b = fixture(Some(10));
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let base = std::env::temp_dir().join(format!("zoom8-average-proof-{}-{nonce}",std::process::id()));
        let pa = base.with_extension("a.sum");
        let pb = base.with_extension("b.sum");
        for t in 900u64..1156 {
            let seed = a.seed ^ t.wrapping_mul(0xD1B5_4A32_D192_ED03);
            let mut ra = Rng::new(seed);
            let mut rb = Rng::new(seed);
            a.iteration(t,&mut ra);
            b.iteration(t,&mut rb);
            // Compare the next stream, not merely a derived counter or sampled deal.
            assert_eq!((0..32).map(|_|ra.next_u64()).collect::<Vec<_>>(),(0..32).map(|_|rb.next_u64()).collect::<Vec<_>>(),"primary RNG changed at {t}");
            assert_eq!(a.store.used_slots(),b.store.used_slots());
            if t+1<1000 && (t+1)%20==0 {
                let k = ((t+1)/20) as f64;
                a.store.discount(k/(k+1.));
                b.store.discount(k/(k+1.));
            }
            if [1000,1100].contains(&(t+1)) {
                snapshot::accumulate(&a.store,&pa).unwrap();
                snapshot::accumulate(&b.store,&pb).unwrap();
                assert_eq!(std::fs::read(&pa).unwrap(),std::fs::read(&pb).unwrap());
            }
        }
        assert!(!a.resource_halt.load(Relaxed) && !b.resource_halt.load(Relaxed));
        assert_eq!(current_rows(&a.store),current_rows(&b.store),"keys, offsets or current regrets changed");
        assert!(a.store.entries().iter().any(|(_,s)|!s.with_avg),"proof must include postflop infosets");
        assert_eq!(a.nodes.load(Relaxed),b.nodes.load(Relaxed));
        assert_eq!(a.visits_by_street.iter().map(|v|v.load(Relaxed)).collect::<Vec<_>>(),b.visits_by_street.iter().map(|v|v.load(Relaxed)).collect::<Vec<_>>());
        assert_eq!(a.regret_updates.iter().map(|v|v.load(Relaxed)).collect::<Vec<_>>(),b.regret_updates.iter().map(|v|v.load(Relaxed)).collect::<Vec<_>>());
        let (am,asupport) = root_average(&a.store);
        let (bm,bsupport) = root_average(&b.store);
        eprintln!("root phi sample mass/support over169 classes: A={am}/{asupport}, B={bm}/{bsupport}");
        assert!(bm>am && bsupport>asupport,"root phi did not gain samples/support: A={am}/{asupport}, B={bm}/{bsupport}");
        assert_eq!(a.base_average_triggers.load(Relaxed),8);
        assert_eq!(b.base_average_triggers.load(Relaxed),8);
        assert_eq!(a.extra_average_triggers.load(Relaxed),0);
        assert_eq!(b.extra_average_triggers.load(Relaxed),15*8);
        assert_eq!(b.average_triggers.load(Relaxed),16*8);
        std::fs::remove_file(pa).unwrap();
        std::fs::remove_file(pb).unwrap();
    });
}
