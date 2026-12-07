//! Read-only reconstruction of guaranteed root accesses. Never executes training or game actions.
use std::collections::{BTreeMap, BTreeSet};
use zoom8_mccfr::{game::{Deal, BetSizing, GameConfig, HistKey}, mixed, sha_cards, store};
use serde_json::{json, Value};

fn main() {
    let mut args = std::env::args().skip(1);
    let cfg: Value = serde_json::from_slice(&std::fs::read(args.next().unwrap()).unwrap()).unwrap();
    let game: GameConfig = serde_json::from_value(cfg["game"].clone()).unwrap();
    let sizing: BetSizing = serde_json::from_value(cfg["sizing"].clone()).unwrap();
    let seed = cfg["seed"].as_u64().unwrap();
    let log = std::fs::read_to_string(args.next().unwrap()).unwrap();
    let last = log.lines().filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|row| row["progress"].is_u64()).last().unwrap();
    let end = last["progress"].as_u64().unwrap();
    assert_eq!(cfg["format"], "zoom8-mixed-depth-v7");
    assert!(end != 0 && end < cfg["schedule"]["avg_after"].as_u64().unwrap());
    assert!(end < cfg["schedule"]["prune_after"].as_u64().unwrap());
    assert_eq!(game.players, 8);
    let mut public_keys = BTreeSet::new();
    let mut rows = BTreeMap::new();
    for t in 0..end {
        let root = mixed::root(&game, seed, t);
        let public = mixed::history_key_v7(&root, &HistKey::new(), &sizing);
        public_keys.insert(public);
        // At this scale the first traverser's first deal precedes all policy-dependent RNG draws.
        let mut rng = sha_cards::Rng::new(seed ^ t.wrapping_mul(0xD1B5_4A32_D192_ED03));
        let hole = Deal::random(&mut rng).holes[root.to_act().unwrap()];
        let bucket = sha_cards::preflop_class(hole[0], hole[1]) as u32;
        *rows.entry(store::infoset_key(public, bucket)).or_insert(0_u64) += 1;
    }
    let possible: BTreeSet<_> = public_keys.iter().flat_map(|&public|
        (0_u32..169).map(move |bucket| store::infoset_key(public, bucket))).collect();
    let observed: BTreeSet<_> = rows.keys().copied().collect();
    assert_eq!(observed, possible);
    let min = *rows.values().min().unwrap();
    assert!(min >= 2);
    let accesses = end * game.players as u64;
    println!("{}", serde_json::to_string_pretty(&json!({
        "scope":"Opening decision only, through the last reported completed batch; no action or trainer executed",
        "seed":seed, "through_iteration":end, "total_store_rows_at_boundary":last["infosets"],
        "root_public_keys":public_keys.len(), "root_distinct_store_keys":rows.len(),
        "root_all_8_traversers_lookups":accesses, "root_repeat_lookups_beyond_first":accesses-rows.len() as u64,
        "first_traverser_min_uses_per_root_key":min, "first_traverser_max_uses_per_root_key":rows.values().max(),
        "root_keys_visited_once":0,"root_keys_visited_at_least_twice":rows.len(),
        "unknown_global_singleton_or_repeated_counts":true
    })).unwrap());
}
