//! Separate engineering workload for real empty/absent exported rows. Never reads formal deals.
mod river_search;
use serde_json::{json, Value};
use std::{
    collections::HashSet, error::Error, fs, path::Path, sync::atomic::Ordering::Relaxed,
    time::Instant,
};
use zoom8_mccfr::{
    game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State},
    io, mixed,
    sha_abstraction::tables::BucketTables,
    sha_cards::Rng,
    store::Store,
    synthetic::{mix, sample},
};

fn row(store: &Store, key: u64, b: u32, n: usize) -> (usize, usize) {
    let uniform = (0.375 * n as f64) as usize;
    let Some(s) = store.lookup(key, b) else {
        return (2, uniform);
    };
    assert_eq!(s.n_actions as usize, n);
    if store.regrets(s).iter().all(|v| v.load(Relaxed) == 0) {
        return (1, uniform);
    }
    let mut p = vec![0.; n];
    store.strategy(s, &mut p);
    (0, sample(&p, 0.375))
}
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let mut reports = vec![];
    let max_deals = 320_000u64;
    for meta_path in args {
        let start = Instant::now();
        let meta: Value = serde_json::from_slice(&fs::read(meta_path)?)?;
        let seed = meta["seed"].as_u64().unwrap();
        let store = io::load(Path::new(meta["file"].as_str().unwrap()), 0, 0)?;
        let tables = BucketTables::load(Path::new(meta["buckets"].as_str().unwrap()))?;
        let mut cfg: GameConfig = serde_json::from_value(meta["game"].clone())?;
        let sizing: BetSizing = serde_json::from_value(meta["sizing"].clone())?;
        let mut global = [0u64; 2]; // complete export scan, across all streets
        for i in 0..store.table_len() {
            if let Some((_, slot)) = store.entry_at(i) {
                let weights = store.regrets(slot);
                assert!(weights.iter().all(|w| w.load(Relaxed) >= 0));
                global[usize::from(weights.iter().all(|w| w.load(Relaxed) == 0))] += 1;
            }
        }
        let mut keys = HashSet::new();
        let mut states = 0u64;
        let mut legal_rows = [0u64; 3];
        let mut hypothetical_rows = [0u64; 3];
        let mut n_witness = [0; 3];
        let mut witness = vec![];
        let domain = 0x737570706f72742au64; // dedicated development domain; shared across seeds
        let mut card_rng = Rng::new(domain ^ 0x726563617264);
        let mut sample_by_bucket = vec![Vec::new(); usize::from(tables.buckets[2])];
        for _ in 0..250_000 {
            let d = Deal::random(&mut card_rng);
            let b = tables.bucket(d.holes[0], &d.board) as usize;
            if sample_by_bucket[b].len() < 3 {
                sample_by_bucket[b].push(d);
            }
            if sample_by_bucket.iter().all(|v| v.len() >= 3) {
                break;
            }
        }
        for id in 0..max_deals {
            let mut rng = Rng::new(mix(domain ^ mix(id)));
            let deal = Deal::random(&mut rng);
            cfg.stacks = mixed::sample_stacks(domain, id);
            let first = rng.below(8) as usize;
            let second = (first + 1 + rng.below(7) as usize) % 8;
            let mut s = State::from_deal(&cfg, &deal);
            let mut h = HistKey::new();
            let mut path = vec![];
            while let Some(actor) = s.to_act() {
                let mut list = ActionList::new();
                abstract_actions(&s, &sizing, &mut list);
                let menu = list.as_slice();
                if river_search::eligible(&s) && menu.len() > 1 {
                    states += 1;
                    let hand = s.hand();
                    let board: [u8; 5] = hand.board().try_into()?;
                    let key = mixed::price_history_key(&s, &h, &sizing);
                    let orig = tables.bucket(hand.hole(actor), &board);
                    legal_rows[row(&store, key, orig, menu.len()).0] += 1;
                    if keys.insert(key) {
                        for b in 0..u32::from(tables.buckets[2]) {
                            let (kind, direct) = row(&store, key, b, menu.len());
                            hypothetical_rows[kind] += 1;
                            if kind == 0 && n_witness[kind] >= 3 {
                                continue;
                            }
                            // Betting history and its V3 public key are independent of card identities.
                            // Use a real disjoint deck for this bucket, then independently replay the legal path.
                            for &sample in &sample_by_bucket[b as usize] {
                                if kind == 0 && n_witness[kind] >= 3 {
                                    break;
                                }
                                let mut sample = sample;
                                for k in 0..2 {
                                    sample.deck.swap(k, 2 * actor + k);
                                }
                                sample.holes.swap(0, actor);
                                let mut actual = State::from_deal(&cfg, &sample);
                                let mut hist = HistKey::new();
                                for &ix in &path {
                                    let mut m = ActionList::new();
                                    abstract_actions(&actual, &sizing, &mut m);
                                    actual.apply(m.get(ix));
                                    hist = hist.pushed(ix);
                                }
                                assert!(river_search::eligible(&actual));
                                assert_eq!(actual.to_act(), Some(actor));
                                let board = sample.board;
                                let hole = sample.holes[actor];
                                assert_eq!(actual.hand().hole(actor), hole);
                                assert_eq!(actual.hand().board(), board);
                                assert_eq!(mixed::price_history_key(&actual, &hist, &sizing), key);
                                assert_eq!(tables.bucket(hole, &board), b);
                                let mut native = ActionList::new();
                                abstract_actions(&actual, &sizing, &mut native);
                                assert_eq!(native.as_slice(), menu);
                                let start_decision = Instant::now();
                                let (checked, baseline) =
                                    row(&store, key, tables.bucket(hole, &board), menu.len());
                                assert_eq!((checked, baseline), (kind, direct));
                                let out = river_search::choose(
                                    &cfg,
                                    &sizing,
                                    &tables,
                                    &store,
                                    &store,
                                    actor,
                                    hole,
                                    board,
                                    &path,
                                    direct,
                                    0,
                                    start_decision,
                                )?;
                                assert!(out.index < menu.len() && out.elapsed_us <= 5_000_000);
                                actual.apply(menu[out.index]);
                                while !actual.is_terminal() {
                                    actual.apply(Action::CheckCall);
                                }
                                let pay = actual.payoffs(&sample);
                                assert_eq!(pay, actual.hand().utilities());
                                assert_eq!(
                                    pay.iter().sum::<i64>() + actual.hand().rake_chips() as i64,
                                    0
                                );
                                let label = ["HIT", "EMPTY", "MISSING"][kind];
                                witness.push(json!({"type":label,"id":id,"hero":actor,"stacks":cfg.stacks,"board":board,"hero_hole":hole,
                                    "path":path,"key":key,"bucket":b,"menu":menu,"direct":direct,"search":out,"settlement_ok":true}));
                                n_witness[kind] += 1;
                            }
                        }
                    }
                }
                let fold = menu.iter().position(|a| *a == Action::Fold);
                let call = menu.iter().position(|a| *a == Action::CheckCall).unwrap();
                let raises: Vec<_> = menu
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| matches!(a, Action::RaiseTo(_)))
                    .map(|(i, _)| i)
                    .collect();
                let committed_pair = actor == first || actor == second;
                let u = rng.f64();
                let action = if !committed_pair
                    && fold.is_some()
                    && (s.street().idx() >= 1 + (id as usize % 3)
                        || u < [0.05, 0.25, 0.55, 0.75][id as usize % 4])
                {
                    fold.unwrap()
                } else if !raises.is_empty() && u < [0.33, 0.31, 0.27, 0.73][s.street().idx()] {
                    // Most branches retain chips; also exercise very unequal remaining stacks.
                    let limit = if rng.f64() < 0.92 && raises.len() > 1 {
                        raises.len() - 1
                    } else {
                        raises.len()
                    };
                    raises[rng.below(limit as u32) as usize]
                } else {
                    call
                };
                path.push(action);
                h = h.pushed(action);
                s.apply(menu[action]);
            }
        }
        reports.push(json!({"seed":seed,"policy_sha256":meta["sha256"],"deals":max_deals,"eligible_states":states,
            "public_keys":keys.len(),"observed_hole_counts_hit_empty_missing":legal_rows,
            "all_bucket_counts_per_public_key_hit_empty_missing":hypothetical_rows,
            "global_all_streets_stored_positive_empty":global,"witnesses":witness,"seconds":start.elapsed().as_secs_f64()}));
    }
    println!(
        "{}",
        json!({"scope":"off-policy legal public histories, development only; no outcome or rate inference. Targeted bucket witnesses use full real disjoint alternative decks with exactly the same public betting path, checked by replay.","runs":reports})
    );
    Ok(())
}
