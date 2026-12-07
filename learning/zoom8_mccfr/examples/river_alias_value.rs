//! Read-only targeted river value audit. There is deliberately no training entry point.
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};
use zoom8_mccfr::{
    cards::parse_cards,
    game::{
        abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State, Street,
    },
    mixed,
    sha_abstraction::tables::BucketTables,
    sha_cards::{self, Rng},
    store::infoset_key,
};

struct Layout {
    hero: usize,
    bettor: usize,
    opener: usize,
    open_slot: usize,
    flop: usize,
    turn: usize,
}
#[derive(Clone)]
struct Endpoint {
    public: u64,
    history: u64,
    trace: Vec<(usize, usize, usize, u64)>,
    pot: u32,
    call: u32,
    gross: u64,
    rake: i64,
    call_role: u8,
    fold: i64,
    net: [i64; 3],
    depths: [u32; 2],
}
impl Endpoint {
    fn at_equity(&self, win: f64) -> f64 {
        (win * self.net[0] as f64 + (1. - win) * self.net[1] as f64 - self.fold as f64) / 200.
    }
    fn advantage(&self) -> f64 {
        self.at_equity(0.42)
    }
    fn json(&self) -> Value {
        json!({"public_key":format!("{:016x}",self.public),"prior_history":format!("{:016x}",self.history),
            "stacks_bb":self.depths.map(|d|d/200),"pot_before_call_bb":self.pot as f64/200.,
            "payable_call_bb":self.call as f64/200., "matched_gross_bb":self.gross as f64/200.,
            "rake_bb":self.rake as f64/200., "menu":["fold", if self.call_role==5 {"all-in call"}else{"call"}],
            "fold_net_ticks":self.fold,"win_lose_tie_call_net_ticks":self.net,"call_minus_fold_bb":self.advantage()})
    }
}

fn reference_deal(hero: usize, villain: usize, vh: &str) -> Deal {
    let h = parse_cards("Ah Qh").unwrap();
    let v = parse_cards(vh).unwrap();
    let board = parse_cards("2c 5d 8h Ts Qc").unwrap();
    let mut deck = [255; 52];
    deck[2 * hero..2 * hero + 2].copy_from_slice(&h);
    deck[2 * villain..2 * villain + 2].copy_from_slice(&v);
    deck[16..21].copy_from_slice(&board);
    let mut excluded = [false; 52];
    for c in parse_cards("Ah Qh Ad Jd Td Th As Qd 2c 5d 8h Ts Qc").unwrap() {
        excluded[c as usize] = true;
    }
    for i in 0..16 {
        if deck[i] == 255 {
            let c = excluded.iter().position(|b| !*b).unwrap();
            excluded[c] = true;
            deck[i] = c as u8;
        }
    }
    let rest: Vec<_> = (0..52).filter(|c| !deck.contains(c)).collect();
    deck[21..].copy_from_slice(&rest);
    Deal {
        deck,
        holes: std::array::from_fn(|p| [deck[2 * p], deck[2 * p + 1]]),
        board: board.try_into().unwrap(),
    }
}

fn endpoint(
    rules: &GameConfig,
    z: &BetSizing,
    l: &Layout,
    depths: [u32; 2],
    deals: &[Deal; 3],
) -> Option<Endpoint> {
    let mut g = rules.clone();
    g.stacks[l.hero] = depths[0];
    g.stacks[l.bettor] = depths[1];
    let mut s = State::from_deal(&g, &deals[0]);
    let mut h = HistKey::new();
    let mut trace = Vec::new();
    let mut preopened = false;
    let mut bets = [false; 4];
    let mut street_visits = [0; 4];
    loop {
        let p = s.to_act()?;
        let st = s.street().idx();
        let mut menu = ActionList::new();
        abstract_actions(&s, z, &mut menu);
        if st == 3 && bets[3] {
            break;
        }
        let cc = menu
            .as_slice()
            .iter()
            .position(|a| *a == Action::CheckCall)?;
        let i = if st == 0 {
            if p != l.hero && p != l.bettor {
                menu.as_slice().iter().position(|a| *a == Action::Fold)?
            } else if p == l.opener && !preopened && l.open_slot != 0 {
                preopened = true;
                menu.as_slice()
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| matches!(a, Action::RaiseTo(_)))
                    .nth(l.open_slot - 1)?
                    .0
            } else {
                cc
            }
        } else if st == 3 && p == l.bettor {
            bets[3] = true;
            let i = menu.len() - 1;
            let Action::RaiseTo(to) = menu.get(i) else {
                return None;
            };
            if to != s.hand().stack(p) {
                return None;
            }
            i
        } else if st < 3 && !bets[st] {
            let code = if st == 1 { l.flop } else { l.turn };
            if code != 0 && street_visits[st] == (code - 1) / 4 {
                bets[st] = true;
                menu.as_slice()
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| matches!(a, Action::RaiseTo(_)))
                    .nth((code - 1) % 4)?
                    .0
            } else {
                cc
            }
        } else {
            cc
        };
        let single = mixed::advance_menu_history(mixed::FORMAT_V7, &s, HistKey::new(), &menu, i);
        trace.push((st, p, i, single.key()));
        h = mixed::advance_menu_history(mixed::FORMAT_V7, &s, h, &menu, i);
        s.apply(menu.get(i));
        street_visits[st] += 1;
    }
    if s.to_act() != Some(l.hero) || s.hand().live_count() != 2 || s.street() != Street::River {
        return None;
    }
    let mut menu = ActionList::new();
    abstract_actions(&s, z, &mut menu);
    if menu.as_slice() != [Action::Fold, Action::CheckCall] {
        return None;
    }
    let hand = s.hand();
    let cost = hand.to_call().min(hand.stack(l.hero));
    let ceiling = hand.hand_commit(l.hero) + cost;
    let gross = (0..8)
        .map(|p| u64::from(ceiling.min(hand.hand_commit(p))))
        .sum::<u64>()
        + u64::from(cost);
    let rake = (gross * 5 / 100).min(1000) as i64;
    let mut f = s.clone();
    let mut c = s.clone();
    f.apply(Action::Fold);
    c.apply(Action::CheckCall);
    assert!(c.is_terminal() && f.is_terminal());
    let fold = f.payoffs(&deals[0])[l.hero];
    let net = deals.each_ref().map(|d| c.payoffs(d)[l.hero]);
    assert_eq!(fold, -i64::from(hand.hand_commit(l.hero)));
    assert_eq!(net[1], fold - i64::from(cost));
    assert_eq!(net[0], net[1] + gross as i64 - rake);
    assert!((2 * (net[2] - net[1]) - (gross as i64 - rake)).abs() <= 1);
    Some(Endpoint {
        public: mixed::history_key_v7(&s, &h, z),
        history: h.key(),
        trace,
        pot: hand.pot(),
        call: cost,
        gross,
        rake,
        call_role: if cost == hand.stack(l.hero) { 5 } else { 3 },
        fold,
        net,
        depths,
    })
}

fn rows_in_checkpoint(path: &Path, wanted: &HashSet<u64>) -> HashMap<u64, u64> {
    let mut file = File::open(path).unwrap();
    let mut header = [0; 24];
    file.read_exact(&mut header).unwrap();
    assert_eq!(&header[..8], b"PLBP4\0\0\0");
    let mut left = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let mut chunk = vec![0u8; 18 * 262144];
    let mut found = HashMap::new();
    while left != 0 {
        let count = left.min(262144);
        let buf = &mut chunk[..count as usize * 18];
        file.read_exact(buf).unwrap();
        for rec in buf.chunks_exact(18) {
            let key = u64::from_le_bytes(rec[..8].try_into().unwrap());
            if wanted.contains(&key) {
                assert_eq!((rec[16], rec[17]), (2, 0));
                assert!(found
                    .insert(key, u64::from_le_bytes(rec[8..16].try_into().unwrap()))
                    .is_none());
            }
        }
        left -= count;
    }
    found
}

// For a bucket for which *both* training rows exist, explicitly realize compatible
// hero cards, board and two alternative blocked opponent hands (one wins, one loses).
fn cards_for_bucket(t: &BucketTables, wanted: u32) -> Option<Value> {
    let mut r = Rng::new(0x445d9f3a);
    for _ in 0..50000 {
        let d = Deal::random(&mut r);
        let h = d.holes[0];
        let b = d.board;
        if t.bucket(h, &b) != wanted {
            continue;
        }
        let mut loss = None;
        let mut win = None;
        let bm = sha_cards::mask_of(&b);
        let rank = sha_cards::evaluate(bm | sha_cards::mask_of(&h));
        for a in 0..52u8 {
            for c in a + 1..52 {
                if h.contains(&a) || h.contains(&c) || b.contains(&a) || b.contains(&c) {
                    continue;
                }
                let v = [a, c];
                let compare = sha_cards::evaluate(bm | sha_cards::mask_of(&v)).cmp(&rank);
                if compare.is_gt() {
                    loss = Some(v)
                } else if compare.is_lt() {
                    win = Some(v)
                }
                if let (Some(w), Some(l)) = (win, loss) {
                    return Some(json!({"hero":h.map(sha_cards::card_str),
                "board":b.map(sha_cards::card_str),"hero_wins_against":w.map(sha_cards::card_str),
                "hero_loses_against":l.map(sha_cards::card_str)}));
                }
            }
        }
    }
    None
}

fn row_at(f: &mut File, arena: u64, offset: u64) -> [i32; 2] {
    let mut x = [0u8; 8];
    f.seek(SeekFrom::Start(arena + 4 * offset)).unwrap();
    f.read_exact(&mut x).unwrap();
    [
        i32::from_le_bytes(x[..4].try_into().unwrap()),
        i32::from_le_bytes(x[4..].try_into().unwrap()),
    ]
}

// Expand depth only on paths having some real hit in the fixed 90/270BB and
// equal-payoff tests. Used solely to find exact counterexamples, never frequency estimates.
fn nearby_prices(
    game: &GameConfig,
    z: &BetSizing,
    tabs: &BucketTables,
    paths: &HashSet<u64>,
    path: &Path,
    arena: u64,
) -> Value {
    let mut families: BTreeMap<u64, BTreeMap<u64, Endpoint>> = BTreeMap::new();
    for hero in 0..8 {
        for bettor in 0..8 {
            if hero == bettor {
                continue;
            }
            let deals = ["Ad Jd", "Td Th", "As Qd"].map(|vh| reference_deal(hero, bettor, vh));
            for opener in [hero, bettor] {
                for open_slot in [0, 1, 3, 5] {
                    for flop in [0, 1, 2, 4, 5, 6, 8] {
                        for turn in [0, 1, 2, 4, 5, 6, 8] {
                            let l = Layout {
                                hero,
                                bettor,
                                opener,
                                open_slot,
                                flop,
                                turn,
                            };
                            // Seed checks use the same reference layouts as the first pass.
                            if ![
                                [60000, 18000],
                                [60000, 54000],
                                [10000, 20000],
                                [10000, 54000],
                                [18000, 18000],
                            ]
                            .iter()
                            .any(|&d| {
                                endpoint(game, z, &l, d, &deals)
                                    .is_some_and(|e| paths.contains(&e.history))
                            }) {
                                continue;
                            }
                            for vb in (50..300).step_by(5) {
                                let Some(e) = endpoint(game, z, &l, [60_000, vb * 200], &deals)
                                else {
                                    continue;
                                };
                                if paths.contains(&e.history) {
                                    families
                                        .entry(e.history)
                                        .or_default()
                                        .entry(e.public)
                                        .or_insert(e);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let mut keys = HashSet::new();
    for family in families.values() {
        for p in family.keys() {
            for b in 0..200 {
                keys.insert(infoset_key(*p, b));
            }
        }
    }
    let found = rows_in_checkpoint(path, &keys);
    let mut file = File::open(path).unwrap();
    let mut both = 0;
    let mut opposite = 0;
    let mut best = None;
    let mut best_margin = 0.;
    let rates = [0.25, 0.30, 0.35, 0.40, 0.42, 0.45, 0.475, 0.49];
    for family in families.values() {
        for bucket in 0..200 {
            let hits: Vec<_> = family
                .values()
                .filter_map(|e| found.get(&infoset_key(e.public, bucket)).map(|&o| (e, o)))
                .collect();
            for (i, (a, oa)) in hits.iter().enumerate() {
                for (b, ob) in hits.iter().skip(i + 1) {
                    if a.trace != b.trace || a.call_role != b.call_role {
                        continue;
                    }
                    both += 1;
                    let mut crosses = false;
                    for q in rates {
                        let (av, bv) = (a.at_equity(q), b.at_equity(q));
                        if av * bv >= 0. {
                            continue;
                        }
                        crosses = true;
                        let margin = av.abs().min(bv.abs());
                        if margin > best_margin {
                            if let Some(cards) = cards_for_bucket(tabs, bucket) {
                                best_margin = margin;
                                best = Some(
                                    json!({"native_bucket":bucket,"a":a.json(),"b":b.json(),
                            "conditional_hero_win_weight":q,"call_minus_fold_bb_at_this_weight":[av,bv],
                            "cards":cards,"current_regrets_for_fold_call":[row_at(&mut file,arena,*oa),row_at(&mut file,arena,*ob)],
                            "real_offsets":[oa,ob],"checked_history_tokens":a.trace}),
                                );
                            }
                        }
                    }
                    if crosses {
                        opposite += 1
                    }
                }
            }
        }
    }
    json!({"families_prescreened_for_some_hit":paths.len(),"probed_keys":keys.len(),"real_keys":found.len(),
        "both_hit_same_bucket_path_and_fold_call_roles":both, "with_flip_at_any_prespecified_weight":opposite,
        "equity_grid":rates,"largest_two_sided_margin_example":best,
        "selection":"Follow-up targeted scan of depth neighbors on hit-bearing paths of first scan. Families not prevalence-weighted."})
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let config: Value = serde_json::from_reader(File::open(&args[1]).unwrap()).unwrap();
    let game: GameConfig = serde_json::from_value(config["game"].clone()).unwrap();
    let z = serde_json::from_value(config["sizing"].clone()).unwrap();
    let tabs = BucketTables::load(Path::new(config["buckets"].as_str().unwrap())).unwrap();
    let reference = reference_deal(0, 1, "Ad Jd");
    let reference_bucket = tabs.bucket(reference.holes[0], &reference.board);
    let mut pairs: [Vec<(Endpoint, Endpoint)>; 2] = [vec![], vec![]];
    let mut seen: [HashSet<(u64, u64)>; 2] = [HashSet::new(), HashSet::new()];
    for hero in 0..8 {
        for bettor in 0..8 {
            if bettor == hero {
                continue;
            }
            let deals = ["Ad Jd", "Td Th", "As Qd"].map(|vh| reference_deal(hero, bettor, vh));
            for opener in [hero, bettor] {
                for open_slot in [0, 1, 3, 5] {
                    for flop in [0, 1, 2, 4, 5, 6, 8] {
                        for turn in [0, 1, 2, 4, 5, 6, 8] {
                            let l = Layout {
                                hero,
                                bettor,
                                opener,
                                open_slot,
                                flop,
                                turn,
                            };
                            for (class, da, db) in [
                                (0, [60000, 18000], [60000, 54000]),
                                (1, [10000, 20000], [10000, 54000]),
                                (1, [60000, 18000], [18000, 18000]),
                            ] {
                                let (Some(a), Some(b)) = (
                                    endpoint(&game, &z, &l, da, &deals),
                                    endpoint(&game, &z, &l, db, &deals),
                                ) else {
                                    continue;
                                };
                                if a.trace != b.trace || a.public == b.public {
                                    continue;
                                }
                                if class == 0
                                    && !(a.call_role == b.call_role
                                        && a.advantage() > 0.
                                        && b.advantage() < 0.)
                                {
                                    continue;
                                }
                                if class == 1
                                    && !(a.fold == b.fold
                                        && a.net == b.net
                                        && a.call == b.call
                                        && a.gross == b.gross)
                                {
                                    continue;
                                }
                                if seen[class].insert((a.public, b.public)) {
                                    pairs[class].push((a, b));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let mut wanted = HashSet::new();
    for (a, b) in pairs.iter().flatten() {
        for bucket in 0..200 {
            wanted.insert(infoset_key(a.public, bucket));
            wanted.insert(infoset_key(b.public, bucket));
        }
    }
    let path = Path::new(&args[2]);
    let found = rows_in_checkpoint(path, &wanted);
    let mut f = File::open(path).unwrap();
    let mut header = [0u8; 24];
    f.read_exact(&mut header).unwrap();
    let arena = 24 + 18 * u64::from_le_bytes(header[8..16].try_into().unwrap());
    let mut reports = vec![];
    let mut hit_paths = HashSet::new();
    for (class, ps) in pairs.iter().enumerate() {
        let mut both = 0;
        let mut either = 0;
        let mut found_pairs = 0;
        let mut witness = None;
        let mut math_witness = None;
        for (a, b) in ps {
            if math_witness.is_none() {
                math_witness =
                    Some(json!({"a":a.json(),"b":b.json(),"reference_bucket":reference_bucket}));
            }
            let mut any_both = false;
            for bucket in 0..200 {
                let left = found.get(&infoset_key(a.public, bucket));
                let right = found.get(&infoset_key(b.public, bucket));
                if left.is_some() || right.is_some() {
                    either += 1;
                    hit_paths.insert(a.history);
                }
                if let (Some(&off_a), Some(&off_b)) = (left, right) {
                    both += 1;
                    any_both = true;
                    if witness.is_none() {
                        if let Some(cards) = cards_for_bucket(&tabs, bucket) {
                            witness = Some(
                                json!({"a":a.json(),"b":b.json(),"native_bucket":bucket,"cards":cards,
                                "verified_equal_history_tokens":a.trace,"real_offsets":[off_a,off_b],
                                "current_regrets_for_fold_call":[row_at(&mut f,arena,off_a),row_at(&mut f,arena,off_b)]}),
                            );
                        }
                    }
                }
            }
            if any_both {
                found_pairs += 1
            }
        }
        reports.push(json!({"class":if class==0{"needs_separate_conditional_action"}else{"same_terminal_utilities"},
            "distinct_targeted_public_key_pairs":ps.len(),"public_pairs_with_common_checkpoint_bucket":found_pairs,
            "checked_pair_buckets":ps.len()*200,"either_key_exists":either,"both_keys_exist":both,
            "constructed_reference_example":math_witness, "both_hit_example":witness}));
    }
    let primary_keys = wanted.len();
    drop(wanted);
    let nearby = nearby_prices(&game, &z, &tabs, &hit_paths, path, arena);
    println!("{}",serde_json::to_string_pretty(&json!({"scope":"Targeted legal HU river shove branches, deterministic fixed stack layouts; unweighted stress tests. Not samples of total stored rows. Primary tests use 42/58 conditional range with no ties; ties separately checked. Net EV is whole-hand net conditional on forced action.","config":args[1],"checkpoint":args[2],"candidate_keys":primary_keys,"checkpoint_matches":found.len(),"results":reports,"nearby_depths":nearby})).unwrap());
}
