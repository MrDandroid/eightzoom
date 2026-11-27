//! Exact serial update comparison on a bounded real Zoom8 betting tree.
use sha_cards::Rng;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering::Relaxed;
use zoom8_mccfr::game::{
    abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State, Street,
    MAX_PLAYERS,
};
use zoom8_mccfr::store::{infoset_key, Store};
use zoom8_mccfr::trainer::{Bucketer, Schedule, Trainer};

const LIMIT: u64 = 12;
const CAPACITY: usize = 1 << 15;

struct TwoBuckets;

impl Bucketer for TwoBuckets {
    fn bucket(&self, _: Street, hole: [u8; 2], board: &[u8]) -> u32 {
        hole.into_iter()
            .chain(board.iter().copied())
            .map(|card| u32::from(card / 4))
            .sum::<u32>()
            % 2
    }

    fn n_buckets(&self, _: Street) -> u32 {
        2
    }
}

fn game() -> (GameConfig, BetSizing) {
    (
        GameConfig {
            stacks: [501; MAX_PLAYERS],
            ..GameConfig::default()
        },
        BetSizing {
            max_raises: [1, 0, 0, 1],
            ..BetSizing::default()
        },
    )
}

enum Node {
    Terminal { history: u64, state: Box<State> },
    Turn(Turn),
}

struct Turn {
    history: u64,
    actor: usize,
    street: Street,
    folded_loss: [Option<f32>; MAX_PLAYERS],
    children: Vec<(Action, Node)>,
}

impl Node {
    // Compile the whole legal betting tree once. The reference traversals then resolve against
    // this immutable tree, including the branches the production traversal did not visit.
    fn compile(state: State, sizing: &BetSizing, history: HistKey, count: &mut usize) -> Self {
        *count += 1;
        assert!(*count < 100_000, "fixture exceeded its finite-tree budget");
        let Some(actor) = state.to_act() else {
            return Self::Terminal {
                history: history.key(),
                state: Box::new(state),
            };
        };

        let mut menu = ActionList::new();
        abstract_actions(&state, sizing, &mut menu);
        let children = menu
            .as_slice()
            .iter()
            .enumerate()
            .map(|(index, &action)| {
                let mut next = state.clone();
                next.apply(action);
                (
                    action,
                    Self::compile(next, sizing, history.pushed(index), count),
                )
            })
            .collect();
        Self::Turn(Turn {
            history: history.key(),
            actor,
            street: state.street(),
            folded_loss: std::array::from_fn(|seat| {
                state
                    .is_folded(seat)
                    .then(|| -(state.contributed(seat) as f32))
            }),
            children,
        })
    }

    fn turn(&self) -> &Turn {
        let Self::Turn(turn) = self else {
            panic!("expected a nonterminal fixture node");
        };
        turn
    }
}

type Key = (u64, u32);

impl Turn {
    fn key(&self, deal: &Deal) -> Key {
        (
            self.history,
            TwoBuckets.bucket(
                self.street,
                deal.holes[self.actor],
                &deal.board[..self.street.board_len()],
            ),
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Row {
    regrets: Vec<i32>,
    phi: Option<Vec<i32>>,
}

impl Row {
    fn current_policy(&self) -> Vec<f32> {
        let mass: Vec<f32> = self.regrets.iter().map(|&r| r.max(0) as f32).collect();
        let normalizer: f32 = mass.iter().sum();
        if normalizer == 0.0 {
            return vec![1.0 / mass.len() as f32; mass.len()];
        }
        mass.into_iter().map(|weight| weight / normalizer).collect()
    }
}

fn choose(policy: &[f32], rng: &mut Rng) -> usize {
    // Select by a draw on the mass of the finite policy, using the same f32 draw primitive.
    let mass: f32 = policy.iter().sum();
    let mut remainder = rng.f32() * mass;
    policy
        .iter()
        .position(|&weight| {
            if remainder < weight {
                return true;
            }
            remainder -= weight;
            false
        })
        .unwrap_or(policy.len() - 1)
}

#[derive(Debug, Default)]
struct Coverage {
    visits: [u64; 4],
    updates: [u64; 4],
    positive: usize,
    negative_uniform: usize,
    skipped: usize,
    skipped_with_positive_probability: usize,
    protected_terminal: usize,
    protected_fold: usize,
    protected_river: usize,
    prune_on: usize,
    prune_off_after_gate: usize,
    rounded_up: usize,
    rounded_down: usize,
    chance_changes: usize,
    average_triggers: u64,
    extra_average_triggers: u64,
    extra_average_increments: usize,
    discounted_regrets: usize,
    discounted_phi: usize,
}

#[derive(Default)]
struct Reference {
    rows: BTreeMap<Key, Row>,
    terminal_values: BTreeMap<(u64, usize), i64>,
    coverage: Coverage,
    extra_average: Option<ExtraAverage>,
}

#[derive(Clone, Copy)]
struct ExtraAverage {
    seed: u64,
    interval: u64,
}

impl ExtraAverage {
    fn seed_for(self, iteration: u64, seat: usize) -> u64 {
        fn avalanche(x: u64) -> u64 {
            let a = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let b = (a ^ (a >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            b ^ (b >> 31)
        }
        // The stream specification namespaces the base seed, iteration, and seat separately.
        let tick = avalanche(0x271F_385A_0CB9_6ED4 ^ iteration);
        let player = avalanche(0xD50E_6A93_7B42_1FC8 ^ seat as u64);
        avalanche(0x8347_E92A_6C15_BD03 ^ self.seed ^ tick ^ player)
    }
}

#[derive(Clone, Copy)]
enum OpponentBranches {
    Supported,
    All,
}

impl Reference {
    fn sample_value(
        &mut self,
        node: &Node,
        deal: &Deal,
        seat: usize,
        cutoff: Option<i32>,
        rng: &mut Rng,
    ) -> f32 {
        let turn = match node {
            Node::Terminal { history, state } => {
                let value = state.payoffs(deal)[seat];
                if self
                    .terminal_values
                    .insert((*history, seat), value)
                    .is_some_and(|old| old != value)
                {
                    self.coverage.chance_changes += 1;
                }
                return value as f32;
            }
            Node::Turn(turn) => turn,
        };
        if let Some(loss) = turn.folded_loss[seat] {
            return loss;
        }
        let street = turn.street.idx();
        self.coverage.visits[street] += 1;
        let key = turn.key(deal);
        let initial = self.rows.entry(key).or_insert_with(|| Row {
            regrets: vec![0; turn.children.len()],
            phi: (turn.street == Street::Preflop).then(|| vec![0; turn.children.len()]),
        });
        assert_eq!(initial.regrets.len(), turn.children.len());
        let policy = initial.current_policy();
        self.coverage.positive += usize::from(initial.regrets.iter().any(|&r| r > 0));
        self.coverage.negative_uniform += usize::from(
            initial.regrets.iter().all(|&r| r <= 0) && initial.regrets.iter().any(|&r| r < 0),
        );
        if turn.actor != seat {
            let child = &turn.children[choose(&policy, rng)].1;
            return self.sample_value(child, deal, seat, cutoff, rng);
        }

        let immediate_regrets = initial.regrets.clone();
        let values: Vec<_> = turn
            .children
            .iter()
            .zip(immediate_regrets)
            .zip(&policy)
            .map(|(((action, child), regret), &probability)| {
                if cutoff.is_some_and(|threshold| regret <= threshold) {
                    match (turn.street, action, child) {
                        (_, _, Node::Terminal { .. }) => self.coverage.protected_terminal += 1,
                        (_, Action::Fold, _) => self.coverage.protected_fold += 1,
                        (Street::River, _, _) => self.coverage.protected_river += 1,
                        _ => {
                            self.coverage.skipped += 1;
                            self.coverage.skipped_with_positive_probability +=
                                usize::from(probability > 0.0);
                            return None;
                        }
                    }
                }
                Some(self.sample_value(child, deal, seat, cutoff, rng))
            })
            .collect();
        let baseline: f32 = values
            .iter()
            .zip(policy)
            .filter_map(|(value, probability)| value.map(|v| v * probability))
            .sum();
        let row = self.rows.get_mut(&key).unwrap();
        for (regret, value) in row.regrets.iter_mut().zip(values) {
            if let Some(value) = value {
                let delta = value - baseline;
                let rounded = delta.round();
                self.coverage.rounded_up += usize::from(delta > 0.0 && rounded > delta);
                self.coverage.rounded_down += usize::from(delta < 0.0 && rounded < delta);
                *regret = (i64::from(*regret) + rounded as i64)
                    .clamp(-310_000_000, i64::from(i32::MAX)) as i32;
                self.coverage.updates[street] += 1;
            }
        }
        baseline
    }

    fn average(
        &mut self,
        tree: &Node,
        deal: &Deal,
        seat: usize,
        rng: &mut Rng,
        branches: OpponentBranches,
    ) -> usize {
        let mut increments = 0;
        let mut pending = vec![tree];
        while let Some(node) = pending.pop() {
            let Node::Turn(turn) = node else { continue };
            if turn.street != Street::Preflop || turn.folded_loss[seat].is_some() {
                continue;
            }
            let Some(row) = self.rows.get_mut(&turn.key(deal)) else {
                continue;
            };
            let policy = row.current_policy();
            if turn.actor == seat {
                let action = choose(&policy, rng);
                let count = &mut row.phi.as_mut().unwrap()[action];
                increments += usize::from(*count < i32::MAX);
                *count = count.saturating_add(1);
                pending.push(&turn.children[action].1);
            } else {
                pending.extend(turn.children.iter().zip(policy).rev().filter_map(
                    |((_, child), p)| {
                        (matches!(branches, OpponentBranches::All) || p > 0.0).then_some(child)
                    },
                ));
            }
        }
        increments
    }

    fn iteration(&mut self, tree: &Node, schedule: &Schedule, t: u64, rng: &mut Rng) {
        for seat in 0..MAX_PLAYERS {
            if t >= schedule.avg_after {
                if t % schedule.strategy_interval == 0 {
                    self.coverage.average_triggers += 1;
                    let deal = Deal::random(rng);
                    self.average(tree, &deal, seat, rng, OpponentBranches::Supported);
                } else if let Some(extra) =
                    self.extra_average.filter(|extra| t % extra.interval == 0)
                {
                    self.coverage.extra_average_triggers += 1;
                    let mut stream = Rng::new(extra.seed_for(t, seat));
                    let deal = Deal::random(&mut stream);
                    self.coverage.extra_average_increments +=
                        self.average(tree, &deal, seat, &mut stream, OpponentBranches::Supported);
                }
            }
            let mut cutoff = None;
            if t > schedule.prune_after {
                if rng.f32() < schedule.prune_prob {
                    self.coverage.prune_on += 1;
                    cutoff = Some(schedule.prune_threshold);
                } else {
                    self.coverage.prune_off_after_gate += 1;
                }
            }
            let deal = Deal::random(rng);
            self.sample_value(tree, &deal, seat, cutoff, rng);
        }
    }

    fn scale(&mut self, completed_intervals: u64) {
        let factor = completed_intervals as f64 / (completed_intervals + 1) as f64;
        for row in self.rows.values_mut() {
            for regret in &mut row.regrets {
                let scaled = (f64::from(*regret) * factor).trunc() as i32;
                self.coverage.discounted_regrets += usize::from(scaled != *regret);
                *regret = scaled;
            }
            for count in row.phi.iter_mut().flatten() {
                let scaled = (f64::from(*count) * factor).trunc() as i32;
                self.coverage.discounted_phi += usize::from(scaled != *count);
                *count = scaled;
            }
        }
    }
}

fn plant(reference: &mut Reference, stores: &[&Store], turn: &Turn, bucket: u32, regrets: &[i32]) {
    assert_eq!(regrets.len(), turn.children.len());
    let with_phi = turn.street == Street::Preflop;
    for store in stores {
        let slot = store.infoset(turn.history, bucket, regrets.len(), 2, with_phi);
        for (cell, &prior) in store.regrets(slot).iter().zip(regrets) {
            cell.store(prior, Relaxed);
        }
    }
    assert!(reference
        .rows
        .insert(
            (turn.history, bucket),
            Row {
                regrets: regrets.to_vec(),
                phi: with_phi.then(|| vec![0; regrets.len()]),
            }
        )
        .is_none());
}

fn compare(
    trainer: &Trainer<'_, TwoBuckets>,
    reference: &Reference,
    seed: u64,
    completed: u64,
    phase: &str,
) {
    let context = format!("seed {seed}, completed {completed}, {phase}");
    assert!(!trainer.resource_halt.load(Relaxed), "{context}");
    assert!(!trainer.store.is_full(), "{context}");
    assert_eq!(trainer.store.collisions(), 0, "{context}");
    let mut expected: BTreeMap<_, _> = reference
        .rows
        .iter()
        .map(|(&(history, bucket), row)| (infoset_key(history, bucket), row))
        .collect();
    assert_eq!(
        expected.len(),
        reference.rows.len(),
        "reference key alias in {context}"
    );
    let entries = trainer.store.entries();
    assert_eq!(entries.len(), expected.len(), "row count in {context}");
    for (key, slot) in entries {
        let actual = Row {
            regrets: trainer
                .store
                .regrets(slot)
                .iter()
                .map(|v| v.load(Relaxed))
                .collect(),
            phi: slot.with_avg.then(|| {
                trainer
                    .store
                    .avg(slot)
                    .iter()
                    .map(|v| v.load(Relaxed))
                    .collect()
            }),
        };
        assert_eq!(
            Some(&actual),
            expected.remove(&key),
            "key {key:#018x} in {context}"
        );
    }
    assert!(expected.is_empty(), "missing rows in {context}");
    let coverage = &reference.coverage;
    assert_eq!(trainer.iterations.load(Relaxed), completed, "{context}");
    assert_eq!(
        trainer.nodes.load(Relaxed),
        coverage.visits.iter().sum::<u64>(),
        "{context}"
    );
    assert_eq!(
        trainer.visits_by_street.each_ref().map(|v| v.load(Relaxed)),
        coverage.visits,
        "{context}"
    );
    assert_eq!(
        trainer.regret_updates.each_ref().map(|v| v.load(Relaxed)),
        coverage.updates,
        "{context}"
    );
    assert_eq!(
        trainer.base_average_triggers.load(Relaxed),
        coverage.average_triggers,
        "{context}"
    );
    assert_eq!(
        trainer.average_triggers.load(Relaxed),
        coverage.average_triggers + coverage.extra_average_triggers,
        "{context}"
    );
    assert_eq!(
        trainer.extra_average_triggers.load(Relaxed),
        coverage.extra_average_triggers,
        "{context}"
    );
}

fn check_river_exemption(game: &GameConfig, sizing: &BetSizing, tree: &Node) {
    let seed = 11;
    let schedule = Schedule {
        discount_interval: 2,
        lcfr_until: 0,
        prune_after: 0,
        prune_prob: 1.0,
        prune_threshold: -20,
        strategy_interval: 3,
        avg_after: 4,
    };
    let trainer = Trainer::new(
        game.clone(),
        sizing.clone(),
        schedule.clone(),
        &TwoBuckets,
        CAPACITY,
        seed,
    );
    let mut reference = Reference::default();
    let stores = [&*trainer.store];
    let mut node = tree;
    while node.turn().street != Street::River {
        let turn = node.turn();
        let call = turn
            .children
            .iter()
            .position(|(action, _)| *action == Action::CheckCall)
            .unwrap();
        if turn.street == Street::Preflop {
            let mut regrets = vec![-1_000_000; turn.children.len()];
            regrets[call] = 1_000_000;
            if turn.actor == 0 {
                // Player 0 traverses first. Here uniform fallback gives a positive weight
                // to its equality-at-cutoff raise, which must still be pruned.
                regrets.fill(-20);
                regrets[call] = -19;
            }
            for bucket in 0..2 {
                plant(&mut reference, &stores, turn, bucket, &regrets);
            }
        } else {
            assert_eq!(turn.children.len(), 1);
        }
        node = &turn.children[call].1;
    }
    let river = node.turn();
    assert_eq!(river.actor, 0);
    assert_eq!(river.children[1].0, Action::RaiseTo(101));
    assert!(matches!(river.children[1].1, Node::Turn(_)));
    for bucket in 0..2 {
        plant(&mut reference, &stores, river, bucket, &[100, -20]);
    }

    let mut actual_rng = Rng::new(seed);
    let mut expected_rng = Rng::new(seed);
    trainer.iteration(1, &mut actual_rng);
    reference.iteration(tree, &schedule, 1, &mut expected_rng);
    compare(&trainer, &reference, seed, 1, "river pruning exemption");
    assert_eq!(actual_rng.next_u64(), expected_rng.next_u64());
    assert!(reference.coverage.protected_river > 0);
    assert!(reference.coverage.skipped_with_positive_probability > 0);
    eprintln!(
        "forced prune: river nonterminal exemptions={}, skipped with positive policy mass={}",
        reference.coverage.protected_river, reference.coverage.skipped_with_positive_probability
    );
}

fn audit_schedule() -> Schedule {
    Schedule {
        discount_interval: 2,
        lcfr_until: 10,
        prune_after: 3,
        prune_prob: 0.6,
        prune_threshold: -20,
        strategy_interval: 3,
        avg_after: 4,
    }
}

#[test]
fn complete_rows_match_each_iteration_and_lcfr_boundary() {
    complete_rows_match_each_iteration(false);
}

#[test]
fn atomic_rows_match_independent_reference_each_iteration_and_lcfr_boundary() {
    complete_rows_match_each_iteration(true);
}

fn complete_rows_match_each_iteration(atomic: bool) {
    let (game, sizing) = game();
    let mut nodes = 0;
    let tree = Node::compile(State::new(&game), &sizing, HistKey::new(), &mut nodes);
    assert_eq!(tree.turn().actor, 3);
    assert_eq!(
        tree.turn()
            .children
            .iter()
            .map(|(a, _)| *a)
            .collect::<Vec<_>>(),
        [Action::Fold, Action::CheckCall, Action::RaiseTo(501)]
    );
    let schedule = audit_schedule();
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        for seed in [11u64, 22, 33] {
            let make_trainer = || {
                let mut trainer = Trainer::new(game.clone(), sizing.clone(), schedule.clone(), &TwoBuckets, CAPACITY, seed);
                trainer.atomic_regret_updates = atomic;
                trainer
            };
            let direct = make_trainer();
            let mut runner = make_trainer();
            assert_eq!(direct.atomic_regret_updates, atomic);
            assert_eq!(runner.atomic_regret_updates, atomic);
            runner.batch_size = 1;
            let mut reference = Reference::default();
            let stores = [&*direct.store, &*runner.store];
            plant(&mut reference, &stores, tree.turn(), 0, &[37, 17, -20]);
            plant(&mut reference, &stores, tree.turn(), 1, &[-21, -20, -19]);

            let mut checkpoints = Vec::new();
            let mut discounts = Vec::new();
            runner.run(0, LIMIT, |trainer, completed, _| {
                checkpoints.push(completed);
                let t = completed - 1;
                let iteration_seed = seed ^ t.wrapping_mul(0xD1B5_4A32_D192_ED03);
                let mut actual_rng = Rng::new(iteration_seed);
                let mut expected_rng = Rng::new(iteration_seed);
                direct.iteration(t, &mut actual_rng);
                reference.iteration(&tree, &schedule, t, &mut expected_rng);
                for draw in 0..8 {
                    assert_eq!(actual_rng.next_u64(), expected_rng.next_u64(), "RNG continuation {draw}, seed {seed}, iteration {t}");
                }
                compare(&direct, &reference, seed, completed, "iteration before LCFR");

                // Explicit fixture boundaries keep this check independent of Trainer::run's schedule logic.
                if [2, 4, 6, 8].contains(&completed) {
                    discounts.push(completed);
                    let k = completed / 2;
                    reference.scale(k);
                    // Keep the direct-iteration control at the same state for the next iteration.
                    // Its discount implementation is not consulted when building the expected rows.
                    direct.store.discount(k as f64 / (k + 1) as f64);
                }
                compare(trainer, &reference, seed, completed, "run callback after LCFR");
                assert_eq!(reference.coverage.average_triggers, match completed {
                    1..=6 => 0,
                    7..=9 => 8,
                    _ => 16,
                }, "base averaging trigger at {completed}");
            });
            assert_eq!(checkpoints, (1..=LIMIT).collect::<Vec<_>>());
            let coverage = reference.coverage;
            assert!(coverage.updates.iter().all(|&count| count > 0));
            assert!(coverage.positive > 0 && coverage.negative_uniform > 0);
            assert!(coverage.rounded_up > 0 && coverage.rounded_down > 0);
            assert!(coverage.chance_changes > 0);
            assert!(coverage.prune_on > 0 && coverage.prune_off_after_gate > 0);
            assert!(coverage.skipped > 0);
            assert!(coverage.protected_fold > 0);
            if seed == 33 {
                assert!(coverage.protected_terminal > 0);
            }
            assert!(coverage.discounted_regrets > 0 && coverage.discounted_phi > 0);
            eprintln!("atomic={atomic} seed={seed} tree_nodes={nodes} final_rows={} completed={checkpoints:?} discounts={discounts:?} {coverage:?}", reference.rows.len());
        }
        check_river_exemption(&game, &sizing, &tree);
    });
}

#[test]
fn extra_average_rows_match_without_advancing_the_primary_rng() {
    let (game, sizing) = game();
    let tree = Node::compile(State::new(&game), &sizing, HistKey::new(), &mut 0);
    let schedule = audit_schedule();
    let interval = 2;
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        for seed in [11u64, 22, 33] {
            let make_trainer = || Trainer::new(game.clone(), sizing.clone(), schedule.clone(), &TwoBuckets, CAPACITY, seed);
            let control = make_trainer();
            let mut direct = make_trainer();
            let mut runner = make_trainer();
            direct.extra_average_interval = Some(interval);
            runner.extra_average_interval = Some(interval);
            runner.batch_size = 1;
            let mut reference = Reference {
                extra_average: Some(ExtraAverage { seed, interval }),
                ..Reference::default()
            };
            let stores = [&*control.store, &*direct.store, &*runner.store];
            plant(&mut reference, &stores, tree.turn(), 0, &[37, 17, -20]);
            plant(&mut reference, &stores, tree.turn(), 1, &[-21, -20, -19]);

            let mut checkpoints = Vec::new();
            runner.run(0, LIMIT, |trainer, completed, _| {
                checkpoints.push(completed);
                let t = completed - 1;
                let iteration_seed = seed ^ t.wrapping_mul(0xD1B5_4A32_D192_ED03);
                let mut streams = [Rng::new(iteration_seed), Rng::new(iteration_seed), Rng::new(iteration_seed)];
                control.iteration(t, &mut streams[0]);
                direct.iteration(t, &mut streams[1]);
                reference.iteration(&tree, &schedule, t, &mut streams[2]);
                for draw in 0..8 {
                    let [baseline, actual, expected] = streams.each_mut().map(Rng::next_u64);
                    assert_eq!(actual, baseline, "extra averaging changed draw {draw}, seed {seed}, iteration {t}");
                    assert_eq!(actual, expected, "reference RNG draw {draw}, seed {seed}, iteration {t}");
                }
                compare(&direct, &reference, seed, completed, "extra iteration before LCFR");
                if [2, 4, 6, 8].contains(&completed) {
                    let k = completed / 2;
                    reference.scale(k);
                    let factor = k as f64 / (k + 1) as f64;
                    control.store.discount(factor);
                    direct.store.discount(factor);
                }
                compare(trainer, &reference, seed, completed, "extra run callback after LCFR");
                let base = [6, 9].into_iter().filter(|&tick| tick <= t).count() as u64 * 8;
                // t=6 is due on both streams and must be served by the base stream only.
                let extra = [4, 8, 10].into_iter().filter(|&tick| tick <= t).count() as u64 * 8;
                assert_eq!(trainer.base_average_triggers.load(Relaxed), base, "base at {t}");
                assert_eq!(trainer.extra_average_triggers.load(Relaxed), extra, "extra at {t}");
            });
            assert_eq!(checkpoints, (1..=LIMIT).collect::<Vec<_>>());
            assert!(reference.coverage.extra_average_increments > 0, "no exact extra phi samples at seed {seed}");
            eprintln!("extra seed={seed} final_rows={} base_triggers={} extra_triggers={} extra_phi_increments={}", reference.rows.len(), reference.coverage.average_triggers, reference.coverage.extra_average_triggers, reference.coverage.extra_average_increments);
        }
    });
}

#[test]
fn zero_probability_opponent_branch_changes_unweighted_preflop_phi() {
    let (game, sizing) = game();
    let mut nodes = 0;
    let tree = Node::compile(State::new(&game), &sizing, HistKey::new(), &mut nodes);
    let root = tree.turn();
    assert_eq!(root.actor, 3);
    assert_eq!(root.children[0].0, Action::Fold);
    assert_eq!(root.children[1].0, Action::CheckCall);
    let excluded = root.children[0].1.turn();
    let included = root.children[1].1.turn();
    assert_eq!(excluded.actor, 4);
    assert_eq!(included.actor, 4);
    assert_eq!(excluded.children[1].0, Action::CheckCall);
    assert_eq!(included.children[1].0, Action::CheckCall);

    let deal = Deal::random(&mut Rng::new(11));
    let compute = |branches| {
        let mut reference = Reference::default();
        plant(&mut reference, &[], root, root.key(&deal).1, &[-1, 1, -1]);
        plant(
            &mut reference,
            &[],
            excluded,
            excluded.key(&deal).1,
            &[-1, 1, -1],
        );
        plant(
            &mut reference,
            &[],
            included,
            included.key(&deal).1,
            &[-1, 1, -1],
        );
        reference.average(&tree, &deal, 4, &mut Rng::new(90), branches);
        (
            reference.rows[&excluded.key(&deal)].phi.clone().unwrap(),
            reference.rows[&included.key(&deal)].phi.clone().unwrap(),
        )
    };
    assert_eq!(
        compute(OpponentBranches::Supported),
        (vec![0, 0, 0], vec![0, 1, 0])
    );
    assert_eq!(
        compute(OpponentBranches::All),
        (vec![0, 1, 0], vec![0, 1, 0])
    );
}
