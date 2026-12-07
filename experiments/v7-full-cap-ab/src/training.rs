//! Diagnostic adapter for V7's external-sampling traversal. The frozen interval
//! lies between discounts and precedes average-policy accumulation.
use crate::storage::{RowId, Store};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::{io, time::Instant};
use zoom8_mccfr::{
    game::{abstract_actions, ActionList, BetSizing, Deal, GameConfig, HistKey, State, Step, Street},
    mixed, sha_abstraction::tables::BucketTables, sha_cards::Rng,
};

const START: u64 = 2_571_670;
const FIRST_DISCOUNT: u64 = 83_333 * 31;
const SEED: u64 = 11;
const PRUNE_THRESHOLD: i32 = -300_000_000;
const ITER_DOMAIN: u64 = 0xd1b5_4a32_d192_ed03;

trait Access: Sync {
    type Id;
    fn read(&self, state: &State, hist: &HistKey, menu: &ActionList, bucket: u32)
        -> io::Result<(Option<Self::Id>, [i32; 8])>;
    fn add(&self, id: Self::Id, delta: &[f32]);
}

impl Access for Store {
    type Id = RowId;
    fn read(&self, state: &State, hist: &HistKey, menu: &ActionList, bucket: u32)
        -> io::Result<(Option<Self::Id>, [i32; 8])>
    {
        let row = self.lookup(state, hist, menu, bucket, true)?;
        Ok((row.id, row.regrets))
    }
    fn add(&self, id: RowId, delta: &[f32]) {
        self.update(id, delta);
    }
}

#[derive(Default)]
struct Stats {
    nodes: [u64; 4],
    rejected: [u64; 4],
    updated_actions: [u64; 4],
    terminals: u64,
}
impl Stats {
    fn merge(mut self, other: Self) -> Self {
        for s in 0..4 {
            self.nodes[s] += other.nodes[s];
            self.rejected[s] += other.rejected[s];
            self.updated_actions[s] += other.updated_actions[s];
        }
        self.terminals += other.terminals;
        self
    }
}

fn strategy(regrets: &[i32], output: &mut [f32]) {
    for (r, p) in regrets.iter().zip(output.iter_mut()) {
        *p = (*r).max(0) as f32;
    }
    let total: f32 = output.iter().sum();
    if total == 0. {
        output.fill(1. / output.len() as f32);
    } else {
        for p in output {
            *p /= total;
        }
    }
}

struct Traversal<'a, A> {
    store: &'a A,
    sizing: &'a BetSizing,
    deal: Deal,
    buckets: [[u32; 4]; 8],
    player: usize,
    prune: bool,
    stats: &'a mut Stats,
}

impl<A: Access> Traversal<'_, A> {
    fn walk(&mut self, state: State, hist: HistKey, rng: &mut Rng) -> io::Result<f32> {
        if state.is_terminal() {
            self.stats.terminals += 1;
            return Ok(state.payoffs(&self.deal)[self.player] as f32);
        }
        if state.is_folded(self.player) {
            return Ok(-state.contributed(self.player) as f32);
        }
        let actor = state.to_act().unwrap();
        let street = state.street().idx();
        self.stats.nodes[street] += 1;
        let mut menu = ActionList::new();
        abstract_actions(&state, self.sizing, &mut menu);
        let n = menu.len();
        if !(1..=8).contains(&n) {
            return Err(io::Error::other("unexpected menu width"));
        }
        let (id, regrets) = self.store.read(&state, &hist, &menu, self.buckets[actor][street])?;
        let child = |a: usize| {
            let next_hist = mixed::advance_menu_history(mixed::FORMAT_V7, &state, hist, &menu, a);
            let mut next = state.clone();
            let step = next.apply(menu.get(a));
            (next, next_hist, step)
        };
        let Some(id) = id else {
            // Match the upstream full-table branch, even if the actor is the traverser.
            self.stats.rejected[street] += 1;
            let (next, next_hist, _) = child(rng.below(n as u32) as usize);
            return self.walk(next, next_hist, rng);
        };
        let mut probabilities = [0.; 8];
        strategy(&regrets[..n], &mut probabilities[..n]);
        if actor != self.player {
            let (next, next_hist, _) = child(rng.sample_weighted(&probabilities[..n]));
            return self.walk(next, next_hist, rng);
        }
        let mut delta = [0.; 8];
        let mut explored = [false; 8];
        let mut value = 0.;
        for a in 0..n {
            let (next, next_hist, step) = child(a);
            if self.prune && state.street() != Street::River && step != Step::Terminal
                && !next.is_folded(self.player) && regrets[a] <= PRUNE_THRESHOLD
            {
                continue;
            }
            delta[a] = self.walk(next, next_hist, rng)?;
            explored[a] = true;
            value += probabilities[a] * delta[a];
        }
        for a in 0..n {
            if explored[a] {
                delta[a] -= value;
                self.stats.updated_actions[street] += 1;
            }
        }
        self.store.add(id, &delta[..n]);
        Ok(value)
    }
}

fn iteration<A: Access>(
    store: &A, root: State, sizing: &BetSizing, rng: &mut Rng,
    bucket: impl Fn([u8; 2], &[u8]) -> u32,
) -> io::Result<Stats> {
    let mut stats = Stats::default();
    for player in 0..8 {
        let prune = rng.f32() < 0.95;
        let deal = Deal::random(rng);
        let buckets = std::array::from_fn(|seat| {
            std::array::from_fn(|street| {
                bucket(deal.holes[seat], &deal.board[..Street::ALL[street].board_len()])
            })
        });
        Traversal {store, sizing, deal, buckets, player, prune, stats: &mut stats}
            .walk(root.clone(), HistKey::new(), rng)?;
    }
    Ok(stats)
}

pub fn run(
    game: &GameConfig, sizing: &BetSizing, tables: &BucketTables, store: &Store,
    start: u64, end: u64, threads: usize,
) -> io::Result<Value> {
    if start < START || end <= start || end >= FIRST_DISCOUNT || threads == 0 {
        return Err(io::Error::other("pilot interval outside frozen same-schedule window"));
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()
        .map_err(io::Error::other)?;
    let timer = Instant::now();
    let s = pool.install(|| {
        (start..end).into_par_iter().map(|it| {
            let mut rng = Rng::new(SEED ^ it.wrapping_mul(ITER_DOMAIN));
            iteration(store, mixed::root(game, SEED, it), sizing, &mut rng, |h,b| tables.bucket(h,b))
        }).try_reduce(Stats::default, |a,b| Ok(a.merge(b)))
    })?;
    let seconds = timer.elapsed().as_secs_f64();
    Ok(json!({
        "start": start, "end": end, "iterations":end-start, "player_traversals":(end-start)*8,
        "threads":threads, "seconds":seconds, "iterations_per_second":(end-start) as f64/seconds,
        "nodes_by_street":s.nodes, "missing_sampled_by_street":s.rejected,
        "updated_actions_by_street":s.updated_actions, "terminal_payoffs_evaluated":s.terminals,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;
    use zoom8_mccfr::{
        store::{Slot, Store as Native},
        trainer::{add_regret_atomic, Bucketer, Schedule, Trainer},
    };

    // Small deterministic mapping shared by the two trainers in this parity test.
    struct Fixture;
    impl Bucketer for Fixture {
        fn iteration_root(&self, game: &GameConfig, seed: u64, it: u64) -> State {
            mixed::root(game, seed, it)
        }
        fn bucket(&self, _: Street, hole: [u8; 2], board: &[u8]) -> u32 {
            (u32::from(hole[0]) + u32::from(hole[1]) + board.iter().map(|x| u32::from(*x)).sum::<u32>()) % 4
        }
        fn n_buckets(&self, _: Street) -> u32 { 4 }
        fn history_key(&self, s: &State, h: &HistKey, sizing: &BetSizing) -> u64 {
            mixed::history_key_v7(s, h, sizing)
        }
        fn advance_history(&self, s: &State, h: HistKey, m: &ActionList, a: usize) -> HistKey {
            mixed::advance_menu_history(mixed::FORMAT_V7, s, h, m, a)
        }
    }
    struct OracleRows<'a> { store: Native, sizing: &'a BetSizing }
    impl Access for OracleRows<'_> {
        type Id = Slot;
        fn read(&self, s: &State, h: &HistKey, m: &ActionList, b: u32)
            -> io::Result<(Option<Slot>, [i32; 8])>
        {
            let slot = self.store.infoset(mixed::history_key_v7(s,h,self.sizing), b,
                m.len(), 4, s.street() == Street::Preflop);
            let mut r = [0;8];
            for (v, cell) in r.iter_mut().zip(self.store.regrets(slot)) { *v=cell.load(Relaxed); }
            Ok((Some(slot),r))
        }
        fn add(&self, id: Slot, delta: &[f32]) {
            for (a, d) in delta.iter().enumerate() { add_regret_atomic(&self.store,id,a,*d); }
        }
    }
    fn rows(st: &Native) -> Vec<(u64,Vec<i32>)> {
        let mut rows: Vec<_> = st.entries().into_iter().map(|(key, slot)|
            (key,st.regrets(slot).iter().map(|v| v.load(Relaxed)).collect())).collect();
        rows.sort_by_key(|r| r.0);
        rows
    }
    struct AlwaysFull;
    impl Access for AlwaysFull {
        type Id = ();
        fn read(&self, _: &State, _: &HistKey, _: &ActionList, _: u32)
            -> io::Result<(Option<()>, [i32;8])> { Ok((None,[0;8])) }
        fn add(&self, _: (), _: &[f32]) { panic!("rejected node received a regret update") }
    }
    #[test]
    fn fully_rejected_traverser_samples_one_legal_branch() {
        let root = mixed::root(&GameConfig::default(), SEED, START);
        let player = root.to_act().unwrap();
        let deal = Deal::random(&mut Rng::new(732));
        let sizing = mixed::formal_sizing(mixed::FORMAT_V7).unwrap();
        let mut stats = Stats::default();
        let mut rng = Rng::new(1942);
        let actual = Traversal { store:&AlwaysFull, sizing:&sizing, deal,
            buckets:[[0;4];8], player, prune:true, stats:&mut stats }
            .walk(root.clone(), HistKey::new(), &mut rng).unwrap();
        let mut control_rng = Rng::new(1942);
        let mut state = root;
        let mut visited = [0;4];
        while !state.is_terminal() && !state.is_folded(player) {
            visited[state.street().idx()] += 1;
            let mut menu=ActionList::new();
            abstract_actions(&state,&sizing,&mut menu);
            state.apply(menu.get(control_rng.below(menu.len() as u32) as usize));
        }
        let expected = if state.is_terminal() {state.payoffs(&deal)[player]} else {-state.contributed(player)};
        assert_eq!(actual,expected as f32);
        assert_eq!(stats.rejected,visited);
        assert_eq!(stats.updated_actions,[0;4]);
        assert_eq!(rng.below(65535),control_rng.below(65535));
    }
    #[test]
    fn diagnostic_matches_actual_v7_key_regrets_and_traversal_counts() {
        let game = GameConfig::default();
        let sizing = mixed::formal_sizing(mixed::FORMAT_V7).unwrap();
        let schedule = Schedule { discount_interval:83333, lcfr_until:3571428, prune_after:1724137,
            prune_prob:0.95, prune_threshold:PRUNE_THRESHOLD, strategy_interval:10000, avg_after:6944000 };
        let mut reference = Trainer::new(game.clone(), sizing.clone(), schedule, &Fixture, 600_000, SEED);
        reference.atomic_regret_updates = true;
        let tested = OracleRows { store: Native::new(600_000), sizing:&sizing };
        let mut nodes = 0;
        for it in START..START+12 {
            let seed = SEED ^ it.wrapping_mul(ITER_DOMAIN);
            reference.iteration(it,&mut Rng::new(seed));
            let s = iteration(&tested,mixed::root(&game,SEED,it),&sizing,&mut Rng::new(seed),
                |hole, board| Fixture.bucket(Street::Preflop,hole,board)).unwrap();
            nodes += s.nodes.iter().sum::<u64>();
        }
        assert!(!reference.resource_halt.load(Relaxed));
        assert!(nodes>0);
        assert_eq!(nodes,reference.nodes.load(Relaxed));
        assert_eq!(rows(&tested.store), rows(&reference.store));
    }
}
