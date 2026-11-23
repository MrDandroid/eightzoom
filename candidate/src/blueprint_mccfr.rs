//! Single-thread external-sampling MCCFR with a separately sampled average.
//!
//! Each iteration samples chance once at the root. The regret pass samples
//! opponents from their current strategies and enumerates the traverser's
//! actions. The average pass samples all actions with full support. At a
//! visited information set its contribution is
//! `iteration * own_strategy_reach / proposal_action_reach * strategy`.
//! The expected contribution is the realization-weighted strategy times
//! the fixed chance mass of that information set. This cancels when a row
//! is normalized. The key must retain the acting player's own action and
//! observation history, so their strategy reach is common to the set.
//! CFR+ clips a stochastic regret update. The deterministic full-tree CFR+
//! convergence result does not apply to this clipping or to multiplayer cash.

use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::hash::Hash;
use std::time::Instant;

pub(crate) const EXPLORATION: f64 = 0.2;

pub(crate) trait Game {
    type State: Clone;
    type Key: Clone + Eq + Hash + Ord;

    fn root(&self, seed: u64) -> Self::State;
    fn players(&self) -> usize;
    fn player(&self, state: &Self::State) -> Option<usize>;
    fn actions(&self, state: &Self::State) -> Vec<u16>;
    fn apply(&self, state: &mut Self::State, action: u16);
    fn payoff(&self, state: &Self::State, player: usize) -> f64;
    fn key(&self, state: &Self::State) -> Self::Key;
    fn key_for_actions(&self, state: &Self::State, _actions: &[u16]) -> Self::Key {
        self.key(state)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Algorithm {
    #[default]
    Linear,
    Vanilla,
    CfrPlus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Clock {
    seed: u64,
    completed: u64,
}

pub(crate) struct Iteration {
    pub(crate) traverser: usize,
    pub(crate) deal_seed: u64,
    regret_seed: u64,
    average_seed: u64,
}

pub(crate) fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

impl Clock {
    pub(crate) fn new(seed: u64) -> Self {
        Self { seed, completed: 0 }
    }

    pub(crate) fn seed(&self) -> u64 {
        self.seed
    }

    pub(crate) fn completed(&self) -> u64 {
        self.completed
    }

    pub(crate) fn plan(&self, players: usize) -> Iteration {
        let cycle = self.completed / players as u64;
        let mut order: Vec<_> = (0..players).collect();
        order.shuffle(&mut SmallRng::seed_from_u64(mix(
            self.seed ^ mix(cycle ^ 0xad50_2b29_fda1_c2af)
        )));
        let index = mix(self.completed ^ 0x708e_26b2_a535_58a5) ^ self.seed;
        Iteration {
            traverser: order[(self.completed % players as u64) as usize],
            deal_seed: mix(index ^ 0xc791_47dc_bd72_28d5),
            regret_seed: mix(index ^ 0x3042_599b_f8ab_ba47),
            average_seed: mix(index ^ 0x73ea_cb52_5624_37f7),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub(crate) max_nodes: usize,
    pub(crate) deadline: Option<Instant>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Stop {
    NodeBudget,
    Deadline,
    InvalidGame,
    Numerical,
    CounterOverflow,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Step {
    pub(crate) traverser: usize,
    pub(crate) regret_visits: u64,
    pub(crate) average_visits: u64,
    pub(crate) terminal_visits: u64,
    pub(crate) external_decisions: u64,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Row {
    pub(crate) actions: Vec<u16>,
    pub(crate) regrets: Vec<f64>,
    pub(crate) strategy_sum: Vec<f64>,
    pub(crate) regret_visits: u64,
    pub(crate) average_visits: u64,
}

impl Row {
    fn new(actions: &[u16]) -> Self {
        Self {
            actions: actions.to_vec(),
            regrets: vec![0.; actions.len()],
            strategy_sum: vec![0.; actions.len()],
            regret_visits: 0,
            average_visits: 0,
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(bound(deserialize = "K: Ord + Deserialize<'de>"))]
pub(crate) struct Table<K> {
    pub(crate) rows: BTreeMap<K, Row>,
}

impl<K> Default for Table<K> {
    fn default() -> Self {
        Self {
            rows: BTreeMap::new(),
        }
    }
}

pub(crate) fn normalized(weights: &[f64]) -> Option<Vec<f64>> {
    let total = weights.iter().sum::<f64>();
    if total > 0. && total.is_finite() {
        Some(weights.iter().map(|w| w / total).collect())
    } else {
        None
    }
}

pub(crate) fn regret_matching(regrets: &[f64]) -> Vec<f64> {
    let pos: Vec<_> = regrets.iter().map(|&r| r.max(0.)).collect();
    normalized(&pos).unwrap_or_else(|| uniform(regrets.len()))
}

fn uniform(n: usize) -> Vec<f64> {
    vec![1. / n as f64; n]
}

impl<K: Ord> Table<K> {
    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    pub(crate) fn current(&self, key: &K, actions: &[u16]) -> Vec<f64> {
        self.rows
            .get(key)
            .filter(|row| row.actions == actions)
            .map_or_else(
                || uniform(actions.len()),
                |row| regret_matching(&row.regrets),
            )
    }

    pub(crate) fn average(&self, key: &K, actions: &[u16]) -> Option<Vec<f64>> {
        let row = self.rows.get(key).filter(|row| row.actions == actions)?;
        normalized(&row.strategy_sum)
    }

    #[cfg(test)]
    pub(crate) fn test_row(&self, key: &K) -> Option<&Row> {
        self.rows.get(key)
    }

    #[cfg(test)]
    pub(crate) fn test_set_regrets(&mut self, key: K, actions: &[u16], regrets: &[f64]) {
        assert_eq!(actions.len(), regrets.len());
        let row = self.rows.entry(key).or_insert_with(|| Row::new(actions));
        assert_eq!(row.actions, actions);
        row.regrets.copy_from_slice(regrets);
    }
}

pub(crate) fn sample_index(probabilities: &[f64], rng: &mut SmallRng) -> usize {
    let mut ticket = rng.random::<f64>();
    for (index, &p) in probabilities.iter().enumerate() {
        ticket -= p;
        if ticket < 0. {
            return index;
        }
    }
    probabilities
        .iter()
        .rposition(|&p| p > 0.)
        .expect("nonempty strategy")
}

struct Traversal<'a, G: Game> {
    game: &'a G,
    table: &'a Table<G::Key>,
    pending: BTreeMap<G::Key, Row>,
    new_nodes: usize,
    limits: Limits,
    stats: Step,
}

impl<G: Game> Traversal<'_, G> {
    fn check_time(&self) -> Result<(), Stop> {
        if self
            .limits
            .deadline
            .is_some_and(|time| Instant::now() >= time)
        {
            Err(Stop::Deadline)
        } else {
            Ok(())
        }
    }

    fn decision(
        &self,
        state: &G::State,
        player: usize,
    ) -> Result<(G::Key, Vec<u16>, Vec<f64>), Stop> {
        let actions = self.game.actions(state);
        let key = self.game.key_for_actions(state, &actions);
        if player >= self.game.players()
            || actions.is_empty()
            || actions
                .iter()
                .enumerate()
                .any(|(i, id)| actions[..i].contains(id))
            || self
                .table
                .rows
                .get(&key)
                .is_some_and(|row| row.actions != actions)
            || self
                .pending
                .get(&key)
                .is_some_and(|row| row.actions != actions)
        {
            return Err(Stop::InvalidGame);
        }
        let sigma = self.table.current(&key, &actions);
        Ok((key, actions, sigma))
    }

    fn delta(&mut self, key: G::Key, actions: &[u16]) -> Result<&mut Row, Stop> {
        use std::collections::btree_map::Entry;
        match self.pending.entry(key) {
            Entry::Occupied(entry) => Ok(entry.into_mut()),
            Entry::Vacant(entry) => {
                if !self.table.rows.contains_key(entry.key()) {
                    if self.new_nodes >= self.limits.max_nodes - self.table.len() {
                        return Err(Stop::NodeBudget);
                    }
                    self.new_nodes += 1;
                }
                Ok(entry.insert(Row::new(actions)))
            }
        }
    }

    fn regret(
        &mut self,
        mut state: G::State,
        weight: f64,
        rng: &mut SmallRng,
    ) -> Result<f64, Stop> {
        self.check_time()?;
        let Some(actor) = self.game.player(&state) else {
            self.stats.terminal_visits += 1;
            let v = self.game.payoff(&state, self.stats.traverser);
            return if v.is_finite() {
                Ok(v)
            } else {
                Err(Stop::Numerical)
            };
        };
        self.stats.external_decisions += 1;
        let (key, actions, sigma) = self.decision(&state, actor)?;
        if actor != self.stats.traverser {
            self.game
                .apply(&mut state, actions[sample_index(&sigma, rng)]);
            return self.regret(state, weight, rng);
        }
        // Reserve the row before enumerating children to stop early on the cap.
        self.delta(key.clone(), &actions)?;
        let mut values = Vec::with_capacity(actions.len());
        for &a in &actions {
            let mut child = state.clone();
            self.game.apply(&mut child, a);
            values.push(self.regret(child, weight, rng)?);
        }
        let expected = values.iter().zip(sigma).map(|(&v, p)| v * p).sum::<f64>();
        let row = self.delta(key, &actions)?;
        for (r, v) in row.regrets.iter_mut().zip(values) {
            *r += weight * (v - expected);
        }
        row.regret_visits += 1;
        self.stats.regret_visits += 1;
        Ok(expected)
    }

    fn average(
        &mut self,
        mut state: G::State,
        weight: f64,
        rng: &mut SmallRng,
    ) -> Result<(), Stop> {
        let mut log_own = vec![0.; self.game.players()];
        let mut log_proposal = 0.;
        let log_weight = weight.ln();
        while let Some(actor) = self.game.player(&state) {
            self.check_time()?;
            let (key, actions, sigma) = self.decision(&state, actor)?;
            let importance = (log_weight + log_own[actor] - log_proposal).exp();
            if !importance.is_finite() {
                return Err(Stop::Numerical);
            }
            if importance > 0. {
                let row = self.delta(key, &actions)?;
                for (sum, &p) in row.strategy_sum.iter_mut().zip(&sigma) {
                    *sum += importance * p;
                }
                row.average_visits += 1;
                self.stats.average_visits += 1;
            }
            let floor = EXPLORATION / actions.len() as f64;
            let proposal: Vec<_> = sigma
                .iter()
                .map(|&p| (1. - EXPLORATION) * p + floor)
                .collect();
            let i = sample_index(&proposal, rng);
            log_own[actor] += sigma[i].ln();
            log_proposal += proposal[i].ln();
            self.game.apply(&mut state, actions[i]);
        }
        self.check_time()
    }

    fn checked_changes(&self, algorithm: Algorithm) -> Result<(), Stop> {
        for (key, change) in &self.pending {
            self.check_time()?;
            let old = self.table.rows.get(key);
            if (0..change.actions.len()).any(|i| {
                let regret = old.map_or(0., |r| r.regrets[i]) + change.regrets[i];
                let average = old.map_or(0., |r| r.strategy_sum[i]) + change.strategy_sum[i];
                !regret.is_finite() || !average.is_finite()
            }) {
                return Err(Stop::Numerical);
            }
            let sum = (0..change.actions.len())
                .map(|i| old.map_or(0., |r| r.strategy_sum[i]) + change.strategy_sum[i])
                .sum::<f64>();
            if !sum.is_finite() {
                return Err(Stop::Numerical);
            }
            if algorithm == Algorithm::CfrPlus
                && old.is_some_and(|r| r.regrets.iter().any(|&x| x < 0.))
            {
                return Err(Stop::InvalidGame);
            }
        }
        self.check_time()
    }
}

pub(crate) fn step<G: Game>(
    game: &G,
    table: &mut Table<G::Key>,
    clock: &mut Clock,
    algorithm: Algorithm,
    limits: Limits,
) -> Result<Step, Stop> {
    if game.players() < 2 {
        return Err(Stop::InvalidGame);
    }
    if table.len() > limits.max_nodes {
        return Err(Stop::NodeBudget);
    }
    let next = clock
        .completed
        .checked_add(1)
        .ok_or(Stop::CounterOverflow)?;
    let iteration = clock.plan(game.players());
    let mut pass = Traversal {
        game,
        table,
        pending: BTreeMap::new(),
        new_nodes: 0,
        limits,
        stats: Step {
            traverser: iteration.traverser,
            ..Default::default()
        },
    };
    pass.check_time()?;
    let root = game.root(iteration.deal_seed);
    let average_weight = next as f64;
    let regret_weight = match algorithm {
        Algorithm::Linear => average_weight,
        Algorithm::Vanilla | Algorithm::CfrPlus => 1.,
    };
    pass.regret(
        root.clone(),
        regret_weight,
        &mut SmallRng::seed_from_u64(iteration.regret_seed),
    )?;
    pass.average(
        root,
        average_weight,
        &mut SmallRng::seed_from_u64(iteration.average_seed),
    )?;
    pass.checked_changes(algorithm)?;
    let Traversal { pending, stats, .. } = pass;
    // This publication contains no fallible work. A deadline never interrupts it.
    for (key, change) in pending {
        let row = table
            .rows
            .entry(key)
            .or_insert_with(|| Row::new(&change.actions));
        for i in 0..row.actions.len() {
            row.regrets[i] += change.regrets[i];
            if algorithm == Algorithm::CfrPlus {
                row.regrets[i] = row.regrets[i].max(0.);
            }
            row.strategy_sum[i] += change.strategy_sum[i];
        }
        row.regret_visits = row.regret_visits.saturating_add(change.regret_visits);
        row.average_visits = row.average_visits.saturating_add(change.average_visits);
    }
    clock.completed = next;
    Ok(stats)
}

// Compact pilot: identical transactional regret pass, without perfect-recall averaging.
pub(crate) fn step_regret_only<G: Game>(
    game: &G,
    table: &mut Table<G::Key>,
    clock: &mut Clock,
    algorithm: Algorithm,
    limits: Limits,
) -> Result<Step, Stop> {
    if game.players() < 2 {
        return Err(Stop::InvalidGame);
    }
    if table.len() > limits.max_nodes {
        return Err(Stop::NodeBudget);
    }
    let next = clock
        .completed
        .checked_add(1)
        .ok_or(Stop::CounterOverflow)?;
    let iteration = clock.plan(game.players());
    let mut pass = Traversal {
        game,
        table,
        pending: BTreeMap::new(),
        new_nodes: 0,
        limits,
        stats: Step {
            traverser: iteration.traverser,
            ..Default::default()
        },
    };
    pass.check_time()?;
    let root = game.root(iteration.deal_seed);
    let average_weight = next as f64;
    let regret_weight = match algorithm {
        Algorithm::Linear => average_weight,
        Algorithm::Vanilla | Algorithm::CfrPlus => 1.,
    };
    pass.regret(
        root.clone(),
        regret_weight,
        &mut SmallRng::seed_from_u64(iteration.regret_seed),
    )?;
    pass.checked_changes(algorithm)?;
    let Traversal { pending, stats, .. } = pass;
    // This publication contains no fallible work. A deadline never interrupts it.
    for (key, change) in pending {
        let row = table
            .rows
            .entry(key)
            .or_insert_with(|| Row::new(&change.actions));
        for i in 0..row.actions.len() {
            row.regrets[i] += change.regrets[i];
            if algorithm == Algorithm::CfrPlus {
                row.regrets[i] = row.regrets[i].max(0.);
            }
            row.strategy_sum[i] += change.strategy_sum[i];
        }
        row.regret_visits = row.regret_visits.saturating_add(change.regret_visits);
        row.average_visits = row.average_visits.saturating_add(change.average_visits);
    }
    clock.completed = next;
    Ok(stats)
}
