//! Production observations for the independent river audit.
//!
//! The test replays the concrete engine state at each edge, enumerates actual
//! compatible private deals, and exports the solver's arrays and terminal
//! values. The independent evaluator never calls this module.

use super::*;
use crate::cards::{fresh_deck, parse_cards};
use crate::engine::{HandConfig, ZoomRules};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use serde_json::{json, Value};
use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

const CHECKPOINTS: [usize; 7] = [1, 8, 32, 96, 384, 1536, 3072];
const ROOT_SAMPLE_DRAWS: u64 = 4096;
type RangeSpec = &'static [(&'static str, f64)];

#[derive(Clone, Copy)]
enum Menu {
    FirstBets,
    EitherBets,
    Facing,
    Multi,
}

struct Case {
    case: &'static str,
    variant: &'static str,
    menu: Menu,
    open: u32,
    stacks: [u32; 2],
    ranges: [RangeSpec; 2],
    raked: bool,
}

const VALUE: RangeSpec = &[("As Ah", 1.)];
const CATCHER: RangeSpec = &[("Ks Kh", 1.)];
const VALUE_BLUFF: RangeSpec = &[("As Ah", 0.32), ("8c 6d", 0.68)];
const WEIGHTED_VILLAIN: RangeSpec = &[("Ks Kh", 0.73), ("Td Th", 0.27)];

fn fixtures() -> Vec<Case> {
    let mut cases = vec![
        Case {
            case: "pure_value",
            variant: "no_rake",
            menu: Menu::FirstBets,
            open: 401,
            stacks: [18_000; 2],
            ranges: [VALUE, CATCHER],
            raked: false,
        },
        Case {
            case: "bluff_catcher_facing",
            variant: "standard_rake",
            menu: Menu::Facing,
            open: 893,
            stacks: [18_000; 2],
            ranges: [CATCHER, VALUE_BLUFF],
            raked: true,
        },
        Case {
            case: "check_vs_bet",
            variant: "standard_rake",
            menu: Menu::EitherBets,
            open: 700,
            stacks: [18_000; 2],
            ranges: [VALUE_BLUFF, WEIGHTED_VILLAIN],
            raked: true,
        },
        Case {
            case: "multi_raise_asym",
            variant: "standard_rake",
            menu: Menu::Multi,
            open: 401,
            stacks: [15_000, 5200],
            ranges: [VALUE_BLUFF, WEIGHTED_VILLAIN],
            raked: true,
        },
        Case {
            case: "tie_odd_chip",
            variant: "standard_rake",
            menu: Menu::FirstBets,
            open: 401,
            stacks: [18_000; 2],
            ranges: [VALUE, &[("Ad Ac", 1.)]],
            raked: true,
        },
        Case {
            case: "weighted_blocker",
            variant: "standard_rake",
            menu: Menu::FirstBets,
            open: 625,
            stacks: [18_000; 2],
            ranges: [VALUE_BLUFF, &[("As Ks", 0.67), ("Qc Qs", 0.33)]],
            raked: true,
        },
    ];
    for (case, open, variant) in [
        ("bluff_catch_small", 401, "standard_rake"),
        ("bluff_catch_large", 5101, "effectively_constant_rake"),
    ] {
        for (variant, raked) in [("no_rake", false), (variant, true)] {
            cases.push(Case {
                case,
                variant,
                menu: Menu::FirstBets,
                open,
                stacks: [18_000; 2],
                ranges: [VALUE_BLUFF, CATCHER],
                raked,
            });
        }
    }
    cases
}

#[derive(Clone, Copy, Serialize)]
struct Combo {
    cards: [Card; 2],
    combo: usize,
    weight: f64,
    range_index: usize,
}

#[derive(Serialize)]
struct Pair {
    combo: [usize; 2],
    weight: f64,
    prob: f64,
}

fn rotate_card(card: Card, seed: u8) -> Card {
    (card & !3) | ((card + seed) & 3)
}

fn make_ranges(spec: [RangeSpec; 2], seed: u8) -> [Vec<Combo>; 2] {
    spec.map(|support| {
        support
            .iter()
            .enumerate()
            .map(|(range_index, (cards, weight))| {
                let cards: [Card; 2] = parse_cards(cards).unwrap().try_into().unwrap();
                let cards = cards.map(|c| rotate_card(c, seed));
                Combo {
                    cards,
                    combo: combo_index(cards[0], cards[1]),
                    weight: *weight,
                    range_index,
                }
            })
            .collect()
    })
}

fn compatible(a: [Card; 2], b: [Card; 2]) -> bool {
    a.iter().all(|c| !b.contains(c))
}

fn initial_hand(case: &Case, seed: u8) -> Hand {
    let board = parse_cards("2c 7h 9s Jh 4c").unwrap();
    let board: Vec<Card> = board.into_iter().map(|c| rotate_card(c, seed)).collect();
    let mut unseen = fresh_deck().into_iter().filter(|c| !board.contains(c));
    let deck = std::array::from_fn(|i| {
        if (16..21).contains(&i) {
            board[i - 16]
        } else {
            unseen.next().unwrap()
        }
    });
    let cfg = HandConfig {
        num_players: 8,
        stack: 18_000,
        ..Default::default()
    };
    let rules = ZoomRules {
        rake_bps: if case.raked { 500 } else { 0 },
        ..Default::default()
    };
    let mut stacks = [18_000; 8];
    [stacks[6], stacks[0]] = case.stacks;
    let mut hand = Hand::new_zoom8(&cfg, 1, deck, &stacks, &rules);
    for action in [
        PlayerAction::Fold,
        PlayerAction::RaiseTo(case.open),
        PlayerAction::Fold,
        PlayerAction::CheckCall,
        PlayerAction::Fold,
        PlayerAction::Fold,
        PlayerAction::Fold,
        PlayerAction::Fold,
    ] {
        hand.apply(action);
    }
    while hand.board().len() < 5 {
        hand.apply(PlayerAction::CheckCall);
    }
    assert_eq!(
        (hand.to_act(), hand.live_count(), hand.pot()),
        (6, 2, 2 * case.open + 350)
    );
    if matches!(case.menu, Menu::Facing) {
        hand.apply(PlayerAction::RaiseTo(hand.pot() / 2));
    }
    hand
}

fn concrete_menu(hand: &Hand, mode: Menu) -> Vec<PlayerAction> {
    let mut acts = Vec::with_capacity(4);
    if !hand.can_check() {
        acts.push(PlayerAction::Fold);
    }
    acts.push(PlayerAction::CheckCall);
    let Some((lo, hi)) = hand.raise_bounds() else {
        return acts;
    };
    let targets = match mode {
        Menu::FirstBets if hand.n_raises() == 0 && hand.to_act() == 6 => vec![hand.pot() / 2],
        Menu::EitherBets if hand.n_raises() == 0 => vec![hand.pot() / 2],
        Menu::Multi if hand.n_raises() == 0 && hand.to_act() == 6 => {
            vec![hand.pot() / 2, hand.pot(), hi]
        }
        Menu::Multi if hand.n_raises() == 1 && hand.current_bet() == 576 => vec![hi],
        _ => Vec::new(),
    };
    for target in targets {
        let action = PlayerAction::RaiseTo(target.clamp(lo, hi));
        if !acts.contains(&action) {
            acts.push(action);
        }
    }
    acts
}

fn child_ref(child: Kid) -> Value {
    match child {
        Kid::Node(node) => json!({"node": node}),
        Kid::End(terminal) => json!({"terminal": terminal}),
    }
}

fn label(action: PlayerAction, child: Kid, hand: &Hand) -> Value {
    match action {
        PlayerAction::Fold => json!({"kind": "fold", "child": child_ref(child)}),
        PlayerAction::CheckCall => {
            let kind = if hand.can_check() { "check" } else { "call" };
            json!({"kind": kind, "child": child_ref(child)})
        }
        PlayerAction::RaiseTo(to) => json!({"kind": "raise", "to": to, "child": child_ref(child)}),
    }
}

struct Fixture<'a> {
    case: &'a Case,
    seats: [usize; 2],
    ranges: [Vec<Combo>; 2],
    pairs: Vec<Pair>,
    nodes: Vec<Value>,
    terminals: Vec<Value>,
}

impl Fixture<'_> {
    fn describe_tree(&mut self, solver: &RiverSolver, hand: &Hand, at: Kid) {
        match at {
            Kid::Node(ni) => {
                let node = &solver.nodes[ni];
                assert_eq!(self.seats[node.player], hand.to_act());
                let actions = concrete_menu(hand, self.case.menu);
                assert_eq!(actions.len(), node.kids.len());
                self.nodes[ni] = json!({
                    "actor": node.player, "seat": hand.to_act(), "pot": hand.pot(),
                    "to_call": hand.to_call(), "current_bet": hand.current_bet(),
                    "n_raises": hand.n_raises(),
                    "actions": actions.iter().zip(&node.kids).map(|(&a, &kid)| label(a, kid, hand)).collect::<Vec<_>>(),
                });
                for (action, &kid) in actions.into_iter().zip(&node.kids) {
                    let mut next = hand.clone();
                    next.apply(action);
                    self.describe_tree(solver, &next, kid);
                }
            }
            Kid::End(ti) => {
                assert!(hand.is_terminal());
                let rules = hand.zoom_rules().unwrap();
                let rows: Vec<_> = self
                    .pairs
                    .iter()
                    .map(|pair| {
                        let cards = std::array::from_fn(|u| {
                            self.ranges[u]
                                .iter()
                                .find(|combo| combo.combo == pair.combo[u])
                                .unwrap()
                                .cards
                        });
                        let [a, b]: [[Card; 2]; 2] = cards;
                        let mut assigned = [None; MAX_PLAYERS];
                        assigned[self.seats[0]] = Some(a);
                        assigned[self.seats[1]] = Some(b);
                        let mut dealt = hand.clone();
                        dealt.resample_hidden_with(&assigned, &mut SmallRng::seed_from_u64(7));
                        let rank = cards
                            .map(|hole| eval_hole_board(&hole, hand.board().try_into().unwrap()));
                        let production_solver_utility: [f64; 2] = std::array::from_fn(|u| {
                            let mut opp = vec![0.; NUM_COMBOS];
                            opp[pair.combo[1 - u]] = 1.;
                            solver.terminal_values(ti, u, &opp)[pair.combo[u]]
                        });
                        json!({
                            "combo": pair.combo, "rank": rank, "utility": dealt.utilities(),
                            "production_solver_utility": production_solver_utility,
                        })
                    })
                    .collect();
                let folded: [bool; MAX_PLAYERS] = std::array::from_fn(|p| hand.folded(p));
                let commit: [u32; MAX_PLAYERS] = std::array::from_fn(|p| hand.hand_commit(p));
                let payoff_table = match &solver.terminals[ti] {
                    Terminal::Fold { util } => json!({"fold": util}),
                    Terminal::Showdown { payoffs } => json!({"showdown": payoffs}),
                };
                self.terminals[ti] = json!({
                    "commit": commit, "folded": folded, "live_count": hand.live_count(),
                    "button": hand.button(), "bb": hand.big_blind(), "rake_bps": rules.rake_bps,
                    "cap_bb": rules.cap_bb, "rake_preflop": rules.rake_preflop,
                    "board_len": hand.board().len(), "rake": hand.rake_chips(),
                    "utility_by_pair": rows, "payoff_table": payoff_table,
                });
            }
        }
    }
}

struct InfoValues {
    children: Vec<Vec<f64>>,
    opponent_reach: Vec<f64>,
    own_reach: Vec<f64>,
}

fn profile_values(
    solver: &RiverSolver,
    at: Kid,
    player: usize,
    reach: [&[f64]; 2],
    profile: &[Vec<f64>],
    info: &mut [Option<InfoValues>],
) -> Vec<f64> {
    let ni = match at {
        Kid::Node(ni) => ni,
        Kid::End(ti) => return solver.terminal_values(ti, player, reach[1 - player]),
    };
    let node = &solver.nodes[ni];
    let n_actions = node.kids.len();
    let sigma = &profile[ni];
    let mut values = vec![0.; NUM_COMBOS];
    let mut children = Vec::with_capacity(n_actions);
    for (a, &kid) in node.kids.iter().enumerate() {
        let next = (0..NUM_COMBOS)
            .map(|ci| reach[node.player][ci] * sigma[ci * n_actions + a])
            .collect::<Vec<_>>();
        let mut child_reach = reach;
        child_reach[node.player] = &next;
        let child = profile_values(solver, kid, player, child_reach, profile, info);
        for (ci, v) in values.iter_mut().enumerate() {
            *v += child[ci]
                * if node.player == player {
                    sigma[ci * n_actions + a]
                } else {
                    1.
                };
        }
        if node.player == player {
            children.push(child);
        }
    }
    if node.player == player {
        info[ni] = Some(InfoValues {
            children,
            opponent_reach: reach[1 - player].to_vec(),
            own_reach: reach[player].to_vec(),
        });
    }
    values
}

fn empty_values(solver: &RiverSolver) -> Vec<Option<InfoValues>> {
    (0..solver.nodes.len()).map(|_| None).collect()
}

fn all_profile_values(
    solver: &RiverSolver,
    profile: &[Vec<f64>],
) -> (Vec<Option<InfoValues>>, [Vec<f64>; 2]) {
    let mut info = empty_values(solver);
    let root = std::array::from_fn(|player| {
        profile_values(
            solver,
            Kid::Node(solver.root()),
            player,
            [&solver.range[0], &solver.range[1]],
            profile,
            &mut info,
        )
    });
    (info, root)
}

fn rm_pass(player: usize, deadline: Option<Instant>) -> Pass {
    Pass {
        player,
        weight: 1.,
        qre_lambda: None,
        deadline,
    }
}

fn strategy(solver: &RiverSolver, pass: Pass) -> Vec<Vec<f64>> {
    (0..solver.nodes.len())
        .map(|ni| solver.node_sigma(ni, pass))
        .collect()
}

fn action_vector(values: &InfoValues, combo: usize) -> Vec<f64> {
    values.children.iter().map(|child| child[combo]).collect()
}

fn compatible_mass(combo: Combo, opp: &[Combo], mass: &[f64]) -> f64 {
    opp.iter()
        .filter(|other| compatible(combo.cards, other.cards))
        .map(|other| mass[other.combo])
        .sum()
}

fn first_pass_trace(
    solver: &mut RiverSolver,
    ranges: &[Vec<Combo>; 2],
    deadline: Instant,
) -> Vec<Value> {
    let root = Kid::Node(solver.root());
    let weights = solver.range.clone();
    (0..=1).map(|player| {
        let pass = rm_pass(player, Some(deadline));
        let used = strategy(solver, pass);
        let (values, predicted_root) = all_profile_values(solver, &used);
        let actual_root = solver.walk(root, &weights[player], &weights[1 - player], pass).unwrap();
        let mut infosets = Vec::new();
        for (ni, node) in solver.nodes.iter().enumerate().filter(|(_, node)| node.player == player) {
            let pending = node.pending.as_ref().unwrap();
            let values = values[ni].as_ref().unwrap();
            for combo in &ranges[player] {
                let ci = combo.combo;
                let n = node.kids.len();
                let span = ci * n..(ci + 1) * n;
                infosets.push(json!({
                    "node":ni, "combo":ci, "strategy": &used[ni][span.clone()],
                    "action_values": action_vector(values, ci), "own_reach": values.own_reach[ci],
                    "regret_before": &node.regret[span.clone()], "regret_after": &pending.regret[span.clone()],
                    "strat_before": &node.strat[span.clone()], "strat_after": &pending.strat[span],
                }));
            }
        }
        let roots: Vec<_> = ranges[player].iter().map(|c| json!({
            "combo":c.combo, "actual":actual_root[c.combo], "profile":predicted_root[player][c.combo],
        })).collect();
        json!({"player":player, "infosets":infosets, "root_values": roots})
    }).collect()
}

fn snapshot(solver: &RiverSolver, ranges: &[Vec<Combo>; 2]) -> Value {
    let average: Vec<_> = (0..solver.nodes.len())
        .map(|ni| solver.node_avg_sigma(ni))
        .collect();
    let current = strategy(solver, rm_pass(0, None));
    let (avg_values, avg_root) = all_profile_values(solver, &average);
    let (current_values, _) = all_profile_values(solver, &current);
    let mut infosets = Vec::new();
    for (ni, node) in solver.nodes.iter().enumerate() {
        let avg = avg_values[ni].as_ref().unwrap();
        let curr = current_values[ni].as_ref().unwrap();
        let n = node.kids.len();
        for &combo in &ranges[node.player] {
            let ci = combo.combo;
            let span = ci * n..(ci + 1) * n;
            infosets.push(json!({
                "node": ni, "combo": ci, "current": &current[ni][span.clone()],
                "average": &average[ni][span.clone()], "regret": &node.regret[span.clone()],
                "strat_sum": &node.strat[span],
                "action_values": action_vector(avg, ci),
                "current_action_values": action_vector(curr, ci),
                "compat_mass": compatible_mass(combo, &ranges[1 - node.player], &avg.opponent_reach),
            }));
        }
    }
    let mut best_response = Vec::new();
    for (player, support) in ranges.iter().enumerate() {
        let values = solver.best_response_values(player);
        let compat_mass = solver.compat_mass(player);
        let root_vals = solver.root_values(player);
        for combo in support {
            let ci = combo.combo;
            best_response.push(json!({
                "combo": ci, "player": player, "value": values[ci], "compat_mass": compat_mass[ci],
                "average_profile_value": avg_root[player][ci],
                "train_average_root_value_normalized": root_vals[ci],
            }));
        }
    }
    json!({
        "iterations": solver.iterations(), "infosets": infosets, "best_response": best_response,
        "root_samples": if solver.iterations() == 96 { root_samples(solver, &ranges[0]) } else { Vec::new() },
    })
}

fn decision_draw(key: u64) -> f64 {
    // Replay the key transform in the CFR experiment's root selection.
    let mut x = (key ^ 0x9e1b_6c54_d772_c817).wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    SmallRng::seed_from_u64(x ^ (x >> 31)).random()
}

fn root_samples(solver: &RiverSolver, support: &[Combo]) -> Vec<Value> {
    support
        .iter()
        .map(|combo| {
            let (actions, probabilities) = solver.root_concrete_strategy(combo.cards).unwrap();
            let mut counts = vec![0; actions.len()];
            let mut missing = 0;
            let mut examples = Vec::new();
            for key in 0..ROOT_SAMPLE_DRAWS {
                let draw = decision_draw(key);
                let mut residual = draw;
                let action_index = probabilities.iter().position(|&p| {
                    residual -= p;
                    residual < 0.
                });
                if let Some(index) = action_index {
                    counts[index] += 1;
                } else {
                    missing += 1;
                }
                if key < 8 {
                    examples.push(json!({"key":key, "draw":draw, "action_index":action_index}));
                }
            }
            json!({
                "combo":combo.combo, "draws":ROOT_SAMPLE_DRAWS, "counts":counts, "missing":missing,
                "sample_keys":"0..draws", "source":"replay of experiment's CFR selection",
                "examples":examples,
            })
        })
        .collect()
}

fn export_case(case: &Case, seed: u8) -> Value {
    let hand = initial_hand(case, seed);
    let seats = RiverSolver::live_seats(&hand).unwrap();
    let ranges = make_ranges(case.ranges, seed);
    let weights: [Vec<f64>; 2] = std::array::from_fn(|u| {
        let mut w = vec![0.; NUM_COMBOS];
        for combo in &ranges[u] {
            assert!(combo.cards.iter().all(|c| !hand.board().contains(c)));
            w[combo.combo] = combo.weight;
        }
        w
    });
    let mut pairs = Vec::new();
    for a in &ranges[0] {
        for b in &ranges[1] {
            if compatible(a.cards, b.cards) {
                pairs.push(Pair {
                    combo: [a.combo, b.combo],
                    weight: a.weight * b.weight,
                    prob: 0.,
                });
            }
        }
    }
    let total: f64 = pairs.iter().map(|p| p.weight).sum();
    assert!(total > 0.);
    for p in &mut pairs {
        p.prob = p.weight / total;
    }
    let deadline = Instant::now() + Duration::from_secs(120);
    let mut solver = RiverSolver::build_zoom(
        &hand,
        [&weights[0], &weights[1]],
        &|h| concrete_menu(h, case.menu),
        128,
        deadline,
    )
    .unwrap();
    let root = solver.root();
    let mut fixture = Fixture {
        case,
        seats,
        ranges,
        pairs,
        nodes: vec![Value::Null; solver.nodes.len()],
        terminals: vec![Value::Null; solver.terminals.len()],
    };
    fixture.describe_tree(&solver, &hand, Kid::Node(root));
    let trace = first_pass_trace(&mut solver, &fixture.ranges, deadline);
    let mut snapshots = Vec::new();
    for iterations in CHECKPOINTS {
        let remaining = iterations - solver.iterations() as usize;
        assert_eq!(solver.solve_until(remaining, deadline), remaining);
        snapshots.push(snapshot(&solver, &fixture.ranges));
    }
    json!({
        "name":format!("{}:{}:{}", case.case, case.variant, seed), "case":case.case,
        "variant":case.variant, "suit_seed":seed, "board":hand.board(), "seats":seats,
        "pot_chips":hand.pot(), "root":root, "ranges":fixture.ranges, "chance":fixture.pairs,
        "nodes":fixture.nodes, "terminals":fixture.terminals, "snapshots":snapshots, "trace":trace,
    })
}

#[test]
fn river_correctness_fixture_export() {
    let Some(output) = std::env::var_os("EIGHTZOOM_RIVER_PROBE_OUT").map(PathBuf::from) else {
        return;
    };
    let cases = fixtures();
    let mut fixtures = Vec::new();
    for case in &cases {
        for suit_seed in 0..4 {
            fixtures.push(export_case(case, suit_seed));
        }
    }
    let report = json!({
        "version":1, "rank_order":["win", "tie", "loss"], "fixtures":fixtures,
        "action_values_scope":"raw counterfactual chip values weighted by incoming opponent reach",
        "iterations": CHECKPOINTS,
    });
    let mut file = std::io::BufWriter::new(std::fs::File::create(&output).unwrap());
    serde_json::to_writer(&mut file, &report).unwrap();
    file.flush().unwrap();
    println!(
        "Exported {} river audit fixtures to {}",
        cases.len() * 4,
        output.display()
    );
}
