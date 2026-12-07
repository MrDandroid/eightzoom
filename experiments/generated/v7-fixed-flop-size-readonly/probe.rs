// Counts V7 keys on identical public action trees. Never constructs a mutable model.
use std::{collections::HashSet, env, fs::File, path::Path};
use serde_json::{json, Value};
use zoom8_mccfr::{game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State},
    mixed, sha_abstraction::tables::BucketTables, sha_cards::Rng, store::infoset_key};

const ARMS: usize = 4;
type Buckets = [[[u32; 4]; 8]; ARMS];
#[derive(Default)]
struct Count {
    seen: [HashSet<u64>; 4],
    slots: [u64; 4],
}
fn fix_flop(mut deck: [u8; 52], cards: [u8; 3]) -> [u8; 52] {
    for (i, c) in cards.into_iter().enumerate() {
        let at = deck.iter().position(|v| *v == c).unwrap();
        deck.swap(16 + i, at);
    }
    assert_eq!(deck[16..19], cards);
    deck
}
fn visit(state: State, hist: HistKey, seat: usize, rng: &mut Rng, sizing: &BetSizing,
         buckets: &Buckets, counts: &mut [Count; ARMS], visits: &mut [u64; 4]) {
    if state.is_terminal() || state.is_folded(seat) { return; }
    let player = state.to_act().unwrap();
    let street = state.street().idx();
    visits[street] += 1;
    let mut menu = ActionList::new();
    abstract_actions(&state, sizing, &mut menu);
    let pubkey = mixed::history_key_v7(&state, &hist, sizing);
    for (data, bs) in counts.iter_mut().zip(buckets) {
        let key = infoset_key(pubkey, bs[player][street]);
        if data.seen[street].insert(key) {
            data.slots[street] += menu.len() as u64 * if street == 0 { 2 } else { 1 };
        }
    }
    let actions = if player == seat {
        0..menu.len()
    } else {
        let index = if rng.below(100) < 60 {
            menu.as_slice().iter().position(|a| *a == Action::CheckCall).unwrap()
        } else { rng.below(menu.len() as u32) as usize };
        index..index + 1
    };
    for i in actions {
        let next_hist = mixed::advance_menu_history(mixed::FORMAT_V7, &state, hist, &menu, i);
        let mut next = state.clone();
        next.apply(menu.get(i));
        visit(next, next_hist, seat, rng, sizing, buckets, counts, visits);
    }
}
fn main() {
    let args: Vec<_> = env::args().collect();
    let cfg: Value = serde_json::from_reader(File::open(&args[1]).unwrap()).unwrap();
    assert_eq!(cfg["format"], mixed::FORMAT_V7);
    let game: GameConfig = serde_json::from_value(cfg["game"].clone()).unwrap();
    let sizing: BetSizing = serde_json::from_value(cfg["sizing"].clone()).unwrap();
    let tables = BucketTables::load(Path::new(cfg["buckets"].as_str().unwrap())).unwrap();
    let mut cards = Rng::new(76483911);
    let mut actions = Rng::new(8793211);
    let flops = [[0,21,50],[24,28,32],[36,37,6]];
    let mut counts: [Count; ARMS] = std::array::from_fn(|_| Count::default());
    let mut visits = [0; 4];
    let iterations: u64 = args[2].parse().unwrap();
    let mut depths = Vec::new();
    for it in 1..=iterations {
        let cfg = GameConfig { stacks: mixed::sample_stacks(11, it), ..game.clone() };
        for seat in 0..8 {
            let deck = cards.deck();
            let deal = Deal { deck, holes: std::array::from_fn(|p| [deck[2*p],deck[2*p+1]]),
                              board: deck[16..21].try_into().unwrap() };
            let bs: Buckets = std::array::from_fn(|arm| {
                let d = if arm == 0 { deck } else { fix_flop(deck, flops[arm-1]) };
                std::array::from_fn(|p| std::array::from_fn(|s| {
                    tables.bucket([d[2*p], d[2*p+1]], &d[16..16+[0,3,4,5][s]])
                }))
            });
            visit(State::from_deal(&cfg,&deal), HistKey::new(), seat, &mut actions,
                  &sizing,&bs,&mut counts,&mut visits);
        }
        if it == iterations || it == iterations/2 {
            let arms: Vec<_> = counts.iter().map(|c| {
                let rows: Vec<_> = c.seen.iter().map(|s| s.len() as u64).collect();
                let bytes = 24 + 18*rows.iter().sum::<u64>() + 4*c.slots.iter().sum::<u64>();
                json!({"unique":[rows[0],rows[1],rows[2],rows[3]],"slots":c.slots,"primary_bytes_by_native_layout":bytes})
            }).collect();
            depths.push(json!({"roots":it,"player_traversals":it*8,"public_visits":visits,"arms":arms}));
        }
    }
    println!("{}",json!({"arm_order":["unrestricted","fixed_rainbow","fixed_monotone","fixed_paired"],
        "fixed_flops_card_ids":flops,"layout_seed":11,"deal_seed":76483911,"action_seed":8793211,
        "strategy":"all traverser actions, other actors 60% CheckCall plus 40% uniform; no regret updates; no pruning",
        "primary_bytes_scope":"native PLBP4 format for observed keys and slots only, excludes sidecars, running state and average snapshots",
        "results":depths}));
}
