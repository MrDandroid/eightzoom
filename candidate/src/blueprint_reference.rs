//! Known-answer adapters that exercise the production sampling kernel.
use crate::blueprint_mccfr::{step, Algorithm, Clock, Game, Limits, Stop, Table, EXPLORATION};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde_json::{json, Value};
use std::{fs::File, io::BufWriter, time::Instant};

const BINARY: [u16; 2] = [0, 1];
const THREE: [u16; 3] = [0, 1, 2];
const CALL_FOLD: [u16; 2] = [2, 3];
const CHECKPOINTS: [u64; 3] = [1_000, 10_000, 50_000];
const SEEDS: [u64; 3] = [0, 1, 2];
const GRADIENT_SAMPLES: u64 = 30_000;
const AVERAGE_SAMPLES: u64 = 80_000;

#[derive(Clone, Copy)]
enum Toy {
    Pennies,
    Rps,
    Kuhn,
    Weighted,
    Average,
    DeterministicGain,
}

#[derive(Clone, Default)]
struct Position {
    cards: [u8; 2],
    weighted_type: u8,
    history: Vec<u16>,
}

impl Toy {
    fn name(self) -> &'static str {
        match self {
            Self::Pennies => "matching_pennies",
            Self::Rps => "rock_paper_scissors",
            Self::Kuhn => "three_card_kuhn",
            Self::Weighted => "weighted_chance_three_player",
            Self::Average => "own_reach_average",
            Self::DeterministicGain => "deterministic_gain",
        }
    }

    fn infosets(self) -> Vec<(String, Vec<u16>)> {
        if matches!(self, Self::Kuhn) {
            return (0..3)
                .flat_map(|card| {
                    [
                        (format!("p0:{card}:root"), BINARY.to_vec()),
                        (format!("p0:{card}:check_bet"), CALL_FOLD.to_vec()),
                        (format!("p1:{card}:check"), BINARY.to_vec()),
                        (format!("p1:{card}:bet"), CALL_FOLD.to_vec()),
                    ]
                })
                .collect();
        }
        let actions = if matches!(self, Self::Rps) {
            THREE.to_vec()
        } else {
            BINARY.to_vec()
        };
        vec![("p0".into(), actions.clone()), ("p1".into(), actions)]
    }
}

impl Game for Toy {
    type State = Position;
    type Key = String;

    fn root(&self, seed: u64) -> Position {
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut pos = Position::default();
        if matches!(self, Self::Kuhn) {
            let deals = [[0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1]];
            pos.cards = deals[rng.random_range(0..deals.len())];
        }
        if matches!(self, Self::Weighted) {
            pos.weighted_type = u8::from(rng.random_range(0..4) == 0);
        }
        pos
    }

    fn players(&self) -> usize {
        if matches!(self, Self::Weighted) {
            3
        } else {
            2
        }
    }

    fn player(&self, pos: &Position) -> Option<usize> {
        match self {
            Self::Pennies | Self::Rps | Self::DeterministicGain => {
                (pos.history.len() < 2).then_some(pos.history.len())
            }
            Self::Kuhn => match pos.history.as_slice() {
                [] | [0, 1] => Some(0),
                [0] | [1] => Some(1),
                _ => None,
            },
            Self::Weighted => [1, 2, 0].get(pos.history.len()).copied(),
            Self::Average => match pos.history.as_slice() {
                [] => Some(1),
                [0] | [0, 0] => Some(0),
                _ => None,
            },
        }
    }

    fn actions(&self, pos: &Position) -> Vec<u16> {
        match self {
            Self::Rps => THREE.to_vec(),
            Self::Kuhn if matches!(pos.history.as_slice(), [1] | [0, 1]) => CALL_FOLD.to_vec(),
            Self::DeterministicGain if pos.history.len() == 1 => vec![0],
            _ => BINARY.to_vec(),
        }
    }

    fn apply(&self, pos: &mut Position, action: u16) {
        debug_assert!(self.player(pos).is_some() && self.actions(pos).contains(&action));
        pos.history.push(action);
    }

    fn payoff(&self, pos: &Position, player: usize) -> f64 {
        let h = &pos.history;
        let p0 = match self {
            Self::Pennies => {
                if h[0] == h[1] {
                    1.
                } else {
                    -1.
                }
            }
            Self::Rps => [0., 1., -1.][usize::from((h[0] + 3 - h[1]) % 3)],
            Self::DeterministicGain => {
                if h[0] == 0 {
                    1.
                } else {
                    -1.
                }
            }
            Self::Average => 0.,
            Self::Kuhn => {
                let winner = if pos.cards[0] > pos.cards[1] { 1. } else { -1. };
                match h.as_slice() {
                    [0, 0] => winner,
                    [1, 2] | [0, 1, 2] => 2. * winner,
                    [1, 3] => 1.,
                    [0, 1, 3] => -1.,
                    _ => unreachable!(),
                }
            }
            Self::Weighted => {
                let t = f64::from(pos.weighted_type);
                let [x, y, a] = [h[0], h[1], h[2]].map(f64::from);
                let pivot = 4. * t - 1. + 7. * x - 2. + 2. * y - 1.;
                return match player {
                    0 => pivot * (1. - 2. * a) + x - y,
                    1 => t + 2. * x - y + 3. * a,
                    _ => 2. - t + y + x - a,
                };
            }
        };
        if player == 0 {
            p0
        } else {
            -p0
        }
    }

    fn key(&self, pos: &Position) -> String {
        let actor = self.player(pos).unwrap();
        match self {
            Self::Kuhn => {
                let public = match pos.history.as_slice() {
                    [] => "root",
                    [0] => "check",
                    [1] => "bet",
                    [0, 1] => "check_bet",
                    _ => unreachable!(),
                };
                format!("p{actor}:{}:{public}", pos.cards[actor])
            }
            Self::Average => match pos.history.len() {
                0 => "gate".into(),
                1 => "continue".into(),
                _ => "target".into(),
            },
            _ => format!("p{actor}"),
        }
    }
}

fn limits() -> Limits {
    Limits {
        max_nodes: 1_000,
        deadline: None,
    }
}

fn advance(game: &Toy, table: &mut Table<String>, clock: &mut Clock, algorithm: Algorithm) {
    assert!(step(game, table, clock, algorithm, limits()).is_ok());
}

fn run(game: Toy, seed: u64, plus: bool) -> Value {
    let mut table = Table::default();
    let mut clock = Clock::new(seed);
    let mut checkpoints = Vec::new();
    for completed in CHECKPOINTS {
        while clock.completed() < completed {
            let algorithm = if plus {
                Algorithm::CfrPlus
            } else {
                Algorithm::Linear
            };
            advance(&game, &mut table, &mut clock, algorithm);
        }
        let policies: Vec<_> = game
            .infosets()
            .into_iter()
            .map(|(key, actions)| {
                let row = table.test_row(&key).unwrap();
                json!({
                    "key": key, "actions": actions, "current": table.current(&key, &actions),
                    "average": table.average(&key, &actions).unwrap(),
                    "strategy_sum": row.strategy_sum, "average_visits": row.average_visits,
                    "regret_visits": row.regret_visits,
                })
            })
            .collect();
        checkpoints.push(json!({"steps": completed, "policies": policies}));
    }
    json!({"game": game.name(), "seed": seed,
        "algorithm": if plus { "cfr_plus" } else { "linear" }, "checkpoints": checkpoints})
}

fn enumerate_terminals(game: Toy, state: Position, out: &mut Vec<Value>) {
    if game.player(&state).is_none() {
        let utility: Vec<_> = (0..game.players())
            .map(|p| game.payoff(&state, p))
            .collect();
        out.push(json!({"history": state.history, "cards": state.cards,
            "weighted_type": state.weighted_type, "utility": utility}));
    } else {
        for action in game.actions(&state) {
            let mut next = state.clone();
            game.apply(&mut next, action);
            enumerate_terminals(game, next, out);
        }
    }
}

fn terminal_wire(game: Toy) -> Value {
    let mut rows = Vec::new();
    match game {
        Toy::Kuhn => {
            for a in 0..3 {
                for b in 0..3 {
                    if a != b {
                        enumerate_terminals(
                            game,
                            Position {
                                cards: [a, b],
                                ..Default::default()
                            },
                            &mut rows,
                        );
                    }
                }
            }
        }
        Toy::Weighted => {
            for weighted_type in 0..2 {
                enumerate_terminals(
                    game,
                    Position {
                        weighted_type,
                        ..Default::default()
                    },
                    &mut rows,
                );
            }
        }
        _ => enumerate_terminals(game, Position::default(), &mut rows),
    }
    json!({"game":game.name(),"rows":rows})
}

fn first_step(plus: bool) -> Value {
    let mut table = Table::default();
    let mut clock = (5817..)
        .map(Clock::new)
        .find(|clock| clock.plan(2).traverser == 0)
        .unwrap();
    advance(
        &Toy::DeterministicGain,
        &mut table,
        &mut clock,
        if plus {
            Algorithm::CfrPlus
        } else {
            Algorithm::Linear
        },
    );
    let key = "p0".to_string();
    let row = table.test_row(&key).unwrap();
    json!({"algorithm": if plus { "cfr_plus" } else { "linear" },
           "actions":row.actions,"regrets":row.regrets,"strategy_sum":row.strategy_sum,
           "current":table.current(&key,&BINARY),"average":table.average(&key,&BINARY)})
}

fn second_step(algorithm: Algorithm) -> Value {
    let mut table = Table::default();
    let mut clock = (5817..)
        .map(Clock::new)
        .find(|clock| clock.plan(2).traverser == 1)
        .unwrap();
    advance(&Toy::DeterministicGain, &mut table, &mut clock, algorithm);
    assert_eq!(clock.plan(2).traverser, 0);
    advance(&Toy::DeterministicGain, &mut table, &mut clock, algorithm);
    let key = "p0".to_string();
    let row = table.test_row(&key).unwrap();
    json!({"algorithm":algorithm,"regrets":row.regrets,"strategy_sum":row.strategy_sum,
           "current":table.current(&key,&BINARY),"average":table.average(&key,&BINARY)})
}

fn rollback() -> Value {
    let mut original = Table::default();
    original.test_set_regrets("p0".to_string(), &BINARY, &[0.25, 0.75]);
    let clock_before = Clock::new(17);
    let snapshot = |table: &Table<String>| serde_json::to_vec(table).unwrap();
    let cases = [
        (
            Limits {
                max_nodes: 1,
                deadline: None,
            },
            Stop::NodeBudget,
        ),
        (
            Limits {
                max_nodes: 1_000,
                deadline: Some(Instant::now()),
            },
            Stop::Deadline,
        ),
    ];
    let reports: Vec<_> = cases
        .into_iter()
        .map(|(limit, expected)| {
            let mut table = original.clone();
            let mut clock = clock_before;
            let a = step(
                &Toy::DeterministicGain,
                &mut table,
                &mut clock,
                Algorithm::Linear,
                limit,
            );
            let unchanged = snapshot(&table) == snapshot(&original) && clock == clock_before;
            let mut fresh = original.clone();
            let mut fresh_clock = clock_before;
            advance(
                &Toy::DeterministicGain,
                &mut table,
                &mut clock,
                Algorithm::Linear,
            );
            advance(
                &Toy::DeterministicGain,
                &mut fresh,
                &mut fresh_clock,
                Algorithm::Linear,
            );
            json!({"expected":expected,"actual":a.err(),"state_unchanged":unchanged,
               "retry_matches_uninterrupted": snapshot(&table) == snapshot(&fresh)
                   && clock == fresh_clock})
        })
        .collect();
    json!(reports)
}

fn moments(values: &[[f64; 2]]) -> Value {
    let len = values.len();
    let sums: [f64; 2] = std::array::from_fn(|i| values.iter().map(|v| v[i]).sum());
    let squares: [f64; 2] = std::array::from_fn(|i| values.iter().map(|v| v[i] * v[i]).sum());
    json!({"n":len,"sum":sums,"sum_squares":squares})
}

fn gradient() -> Value {
    let mut values = Vec::with_capacity(GRADIENT_SAMPLES as usize);
    let mut drawn_types = [0u64; 2];
    let keys = ["p0", "p1", "p2"].map(str::to_string);
    let clocks = (910_000..)
        .map(Clock::new)
        .filter(|clock| clock.plan(Toy::Weighted.players()).traverser == 0);
    for mut clock in clocks.take(GRADIENT_SAMPLES as usize) {
        let mut table = Table::default();
        let plan = clock.plan(Toy::Weighted.players());
        assert_eq!(plan.traverser, 0);
        drawn_types[Toy::Weighted.root(plan.deal_seed).weighted_type as usize] += 1;
        table.test_set_regrets(keys[0].clone(), &BINARY, &[30., 30.]);
        table.test_set_regrets(keys[1].clone(), &BINARY, &[9., 1.]);
        table.test_set_regrets(keys[2].clone(), &BINARY, &[1., 4.]);
        advance(&Toy::Weighted, &mut table, &mut clock, Algorithm::CfrPlus);
        let row = table.test_row(&keys[0]).unwrap();
        values.push([row.regrets[0] - 30., row.regrets[1] - 30.]);
    }
    json!({"game":Toy::Weighted.name(),"moments":moments(&values),"type_counts":drawn_types,
           "traverser":0, "opponent_sampler":"current_strategy",
           "strategy_before":[[0.5,0.5],[0.9,0.1],[0.2,0.8]]})
}

fn average() -> Value {
    let mut table = Table::default();
    let mut clock = Clock::new(9951);
    let [gate, prior, target] = ["gate", "continue", "target"].map(str::to_string);
    let mut n = [0u64; 2];
    let mut visits = [0u64; 2];
    let mut sample_sums = [[0f64; 2]; 2];
    let mut sample_squares = [[0f64; 2]; 2];
    let mut sum_weights = [0f64; 2];
    let mut sum_squared_weights = [0f64; 2];
    let mut previous = [0.; 2];
    while clock.completed() < AVERAGE_SAMPLES {
        // Use two-step blocks to avoid aliasing a regime to one traverser.
        let group = (clock.completed() / 2 % 2) as usize;
        let [q, own, act] = [[0.85, 0.65, 0.9], [0.15, 0.35, 0.1]][group];
        for (key, p) in [(&gate, q), (&prior, own), (&target, act)] {
            table.test_set_regrets(key.clone(), &BINARY, &[p, 1. - p]);
        }
        let weight = (clock.completed() + 1) as f64;
        advance(&Toy::Average, &mut table, &mut clock, Algorithm::Linear);
        let row = table.test_row(&target).unwrap();
        let sample: [f64; 2] = std::array::from_fn(|i| row.strategy_sum[i] - previous[i]);
        previous.copy_from_slice(&row.strategy_sum);
        for i in 0..2 {
            sample_sums[group][i] += sample[i];
            sample_squares[group][i] += sample[i] * sample[i];
        }
        n[group] += 1;
        visits[group] += u64::from(sample[0] + sample[1] > 0.);
        sum_weights[group] += weight;
        sum_squared_weights[group] += weight * weight;
    }
    json!({"game":Toy::Average.name(),"steps":AVERAGE_SAMPLES,
           "strategy_parameters":[[0.85,0.65,0.9],[0.15,0.35,0.1]],
           "regime_steps":n, "regime_visits":visits, "sum_weights":sum_weights,
           "sum_squared_weights":sum_squared_weights, "sum":sample_sums, "sum_squares":sample_squares,
           "average":table.average(&target,&BINARY).unwrap(),"last":table.current(&target,&BINARY)})
}

#[test]
fn blueprint_reference_export() {
    let Some(path) = std::env::var_os("EIGHTZOOM_BLUEPRINT_REFERENCE_OUT") else {
        // Always exercise the actual sampler with a tiny deterministic case.
        for plus in [false, true] {
            let report = first_step(plus);
            assert_eq!(report["regrets"][0], 1.0);
            assert_eq!(report["regrets"][1], if plus { 0.0 } else { -1.0 });
        }
        return;
    };
    let mut studies = Vec::new();
    for game in [Toy::Pennies, Toy::Rps, Toy::Kuhn] {
        for plus in [false, true] {
            for seed in SEEDS {
                studies.push(run(game, seed, plus));
            }
        }
    }
    let terminal: Vec<_> = [Toy::Pennies, Toy::Rps, Toy::Kuhn, Toy::Weighted]
        .into_iter()
        .map(terminal_wire)
        .collect();
    let report = json!({
        "format":"zoom8-blueprint-kernel-reference-v1","exploration":EXPLORATION,
        "terminals":terminal,"studies":studies,"first_step":[first_step(false),first_step(true)],
        "second_step":[second_step(Algorithm::Linear),second_step(Algorithm::CfrPlus)],
        "rollback":rollback(),
        "gradient":gradient(),"average":average(),
    });
    let output = File::create(path).unwrap();
    serde_json::to_writer(BufWriter::new(output), &report).unwrap();
}
