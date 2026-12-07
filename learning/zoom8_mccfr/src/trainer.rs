//! Adaptation of fixed Sharingan trainer6a11d9 for existing eight-seat production engine.
//! Structural adapter edits and resource stop are recorded in upstream-trainer.patch.
//! Parallel external-sampling MCCFR with linear discounting and negative-regret pruning —
//! supplementary Algorithm 1 (MCCFR-P) on the abstract six-player NLHE game.
//!
//! Each iteration runs one traversal per player. A traversal samples a full deal up front
//! (external sampling samples chance once per traversal, so pre-dealing is equivalent),
//! enumerates the traverser's abstract actions and samples every opponent action from the
//! current regret-matching strategy. Threads share one `Store` and update it hogwild, as the
//! paper's 64-core run did.
//!
//! The paper schedules in wall-clock minutes; we schedule in iterations (`Schedule`), with
//! `Schedule::paper(iters_per_minute)` mapping the paper's minutes onto our measured speed.

use crate::store::{Slot, Store, REGRET_FLOOR};
use sha_cards::{Card, Rng};
use crate::game::{abstract_actions, ActionList, BetSizing, HistKey, MAX_ACTIONS};
use crate::game::{Deal, GameConfig, State, Step, Street, MAX_PLAYERS};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
#[path = "pl_recording.rs"]
mod pl_recording;
pub use pl_recording::PlRecorder;

/// Add one rounded regret delta without losing concurrent updates to this cell.
/// Uses the inherited floor and i32 cap. Relaxed ordering preserves the trainer's
/// asynchronous reads; this makes each cell update atomic, not a traversal.
#[inline(always)]
pub fn add_regret_atomic(store: &Store, slot: Slot, action: usize, delta: f32) {
    changed_regret_atomic(store, slot, action, delta);
}

#[inline]
fn changed_regret_atomic(store: &Store, slot: Slot, action: usize, delta: f32) -> bool {
    let cell = store.regrets(slot).at(action);
    let rounded = delta.round() as i64;
    let next = |current| i64::from(current).saturating_add(rounded)
        .clamp(i64::from(REGRET_FLOOR), i64::from(i32::MAX)) as i32;
    let old = cell.try_update(Relaxed, Relaxed, |v| Some(next(v)))
        .expect("bounded regret updates always produce a value");
    next(old) != old
}

/// Card abstraction used by the trainer: bucket of a player's private cards + visible board.
pub trait Bucketer: Sync {
    fn stop_before_batch(&self) -> bool { false }
    /// Public chance at the start of an iteration. All sampled deals in that iteration
    /// use this root, including the separate average-strategy traversals.
    fn iteration_root(&self, game: &GameConfig, _seed:u64, _iteration:u64) -> State {
        State::new(game)
    }
    /// Legacy by default; experiments may replace only postflop public history.
    fn history_key(&self, _state: &State, hist: &HistKey, _sizing: &BetSizing) -> u64 { hist.key() }
    fn advance_history(&self, _state: &State, hist: HistKey, _menu: &ActionList, index: usize) -> HistKey {
        hist.pushed(index)
    }
    /// `board` holds exactly the cards visible on `street` (0, 3, 4 or 5).
    fn bucket(&self, street: Street, hole: [Card; 2], board: &[Card]) -> u32;
    /// Number of buckets on `street` (bucket ids are `< n_buckets`).
    fn n_buckets(&self, street: Street) -> u32;
}

/// Iteration-based version of the paper's minute-based schedule.
#[derive(Clone, Debug)]
pub struct Schedule {
    /// Discount regrets and φ every `discount_interval` iterations while `t < lcfr_until`.
    pub discount_interval: u64,
    pub lcfr_until: u64,
    /// Start negative-regret pruning after this many iterations.
    pub prune_after: u64,
    /// Fraction of post-`prune_after` iterations that prune (paper: 0.95).
    pub prune_prob: f32,
    /// Regret threshold below which actions are skipped (paper: −300,000,000).
    pub prune_threshold: i32,
    /// Preflop average-strategy update every `strategy_interval` iterations (paper: 10,000).
    pub strategy_interval: u64,
    /// Only accumulate φ after this many iterations (paper: after 800 minutes).
    pub avg_after: u64,
}

impl Schedule {
    /// Paper schedule with minutes converted to iterations at `ipm` iterations per minute.
    pub fn paper(ipm: u64) -> Schedule {
        Schedule {
            discount_interval: 10 * ipm,
            lcfr_until: 400 * ipm,
            prune_after: 200 * ipm,
            prune_prob: 0.95,
            prune_threshold: -300_000_000,
            strategy_interval: 10_000,
            avg_after: 800 * ipm,
        }
    }
}

pub struct Trainer<'a, B: Bucketer> {
    pub game: GameConfig,
    pub sizing: BetSizing,
    pub sched: Schedule,
    pub bucketer: &'a B,
    pub store: std::sync::Arc<Store>,
    pub iterations: AtomicU64,
    pub nodes: AtomicU64,
    pub seed: u64,
    /// Opt-in CAS regret additions; false preserves the original load/store path.
    pub atomic_regret_updates: bool,
    /// Mixed-depth long runs stop before publishing an overflowing preflop average counter.
    pub guard_average_count:bool,
    pub average_full:std::sync::atomic::AtomicBool,
    pub deadline: Option<std::time::Instant>,
    pub batch_size: u64,
    /// Publish traversal diagnostics at the end of each iteration. The default
    /// keeps the legacy per-node atomics for a matched performance comparison.
    pub local_traversal_stats: bool,
    pub visits_by_street: [AtomicU64; 4],
    pub regret_updates: [AtomicU64; 4],
    pub average_triggers: AtomicU64,
    /// Optional independent preflop averaging stream; None preserves the original stream.
    pub extra_average_interval: Option<u64>,
    pub base_average_triggers: AtomicU64,
    pub extra_average_triggers: AtomicU64,
    pub resource_halt: std::sync::atomic::AtomicBool,
    pub index_guard_pct: usize,
    pub snapshot_every: u64,
    pub snapshot_after: u64,
    pub capture_updates: std::sync::Arc<crate::capture_updates::CaptureUpdates>,
    pub pl_recording: Option<PlRecorder>,
    pub street_stats: Option<crate::street_stats::StreetStats>,
}

thread_local! {
    /// Nodes visited by this thread since the last flush. A shared atomic bumped per node by
    /// 128 threads made one contended cache line the dominant cost of training (measured).
    static NODES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Per-traversal sampled chance outcome.
struct Ctx {
    deal: Deal,
    /// `buckets[seat][street]`.
    buckets: [[u32; 4]; MAX_PLAYERS],
}

#[derive(Default)]
struct IterationStats {
    visits: [u64; 4],
    updates: [u64; 4],
}

/// Independent extra-averaging domain, recorded in checkpoint diagnostics.
pub const EXTRA_AVERAGE_DOMAIN: u64 = 0x8347_E92A_6C15_BD03;
pub const DEFAULT_INDEX_GUARD_PCT: usize = 65;
pub const SERIAL_INDEX_GUARD_MAX_PCT: usize = 80;

fn extra_average_seed(seed: u64, iteration: u64, player: usize) -> u64 {
    let mix = |mut x: u64| {
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    };
    mix(seed ^ EXTRA_AVERAGE_DOMAIN ^ mix(iteration ^ 0x271F_385A_0CB9_6ED4)
        ^ mix((player as u64) ^ 0xD50E_6A93_7B42_1FC8))
}

impl<'a, B: Bucketer> Trainer<'a, B> {
    pub fn new(game: GameConfig, sizing: BetSizing, sched: Schedule, bucketer: &'a B, capacity: usize, seed: u64) -> Self {
        Self::with_store(game, sizing, sched, bucketer, Store::new(capacity), seed)
    }

    pub fn with_store(game: GameConfig, sizing: BetSizing, sched: Schedule, bucketer: &'a B, store: Store, seed: u64) -> Self {
        Trainer { game, sizing, sched, bucketer, store: std::sync::Arc::new(store), iterations: AtomicU64::new(0), nodes: AtomicU64::new(0), seed, atomic_regret_updates: false, guard_average_count:false,average_full:Default::default(),deadline: None, batch_size: 4096, local_traversal_stats: false, visits_by_street: std::array::from_fn(|_| AtomicU64::new(0)), regret_updates: std::array::from_fn(|_| AtomicU64::new(0)), average_triggers: AtomicU64::new(0), extra_average_interval: None, base_average_triggers: AtomicU64::new(0), extra_average_triggers: AtomicU64::new(0), resource_halt: std::sync::atomic::AtomicBool::new(false), index_guard_pct: DEFAULT_INDEX_GUARD_PCT, snapshot_every: 5000, snapshot_after: 10000,capture_updates:std::sync::Arc::new(Default::default()),pl_recording:None,street_stats:None }
    }

    fn sample_ctx(&self, rng: &mut Rng) -> Ctx {
        let deal = Deal::random(rng);
        let mut buckets = [[0u32; 4]; MAX_PLAYERS];
        for (p, row) in buckets.iter_mut().enumerate().take(self.game.players) {
            for s in Street::ALL {
                row[s.idx()] = self.bucketer.bucket(s, deal.holes[p], &deal.board[..s.board_len()]);
            }
        }
        Ctx { deal, buckets }
    }

    /// Apply the same base counter update in normal and supplemented recording.
    fn record_base_action(&self, slot: Slot, action: usize) -> bool {
        if !self.guard_average_count {
            self.store.bump_avg(slot, action);
            return true;
        }
        if self.store.avg(slot).at(action).try_update(Relaxed, Relaxed, |n| n.checked_add(1)).is_err() {
            self.average_full.store(true, Relaxed);
            self.resource_halt.store(true, Relaxed);
            return false;
        }
        true
    }

    /// The acting player's infoset, or `None` if the store is full and it was never visited.
    #[inline]
    fn slot(&self, st: &State, hist: &HistKey, ctx: &Ctx, n: usize, traverser: usize) -> Option<Slot> {
        let bucket = ctx.buckets[st.to_act().unwrap()][st.street().idx()];
        self.slot_for_bucket(st, hist, bucket, n, traverser)
    }

    /// Resolve a strategy row using the actor's current visible-card bucket.
    #[inline]
    pub fn slot_for_bucket(&self, st: &State, hist: &HistKey, bucket: u32, n: usize, traverser: usize) -> Option<Slot> {
        // Reserve substantial headroom before the inherited Store allocator can race at capacity.
        // The entire in-flight batch is discarded when this flag is set.
        if self.resource_halt.load(Relaxed)
            || self.store.used_slots() > self.store.capacity() as u64 * 4 / 5
            || self.store.infosets() > self.store.index_capacity() * self.index_guard_pct / 100 {
            self.resource_halt.store(true, Relaxed);
            return None;
        }
        let actor = st.to_act().unwrap();
        let nb = self.bucketer.n_buckets(st.street()) as usize;
        let history=self.bucketer.history_key(st,hist,&self.sizing);
        let slot=self.observe_strategy_row(st.street(), history, bucket, n, nb)?;
        self.capture_updates.observe(history,bucket,slot,actor==traverser);
        Some(slot)
    }

    #[inline]
    pub fn observe_strategy_row(&self, street: Street, history: u64, bucket: u32, actions: usize, buckets: usize) -> Option<Slot> {
        let preflop = street == Street::Preflop;
        if let Some(stats) = &self.street_stats {
            let (slot, inserted) = self.store.try_packed_infoset_status(history, bucket, actions, preflop)?;
            stats.observe(street, slot, inserted);
            Some(slot)
        } else {
            self.store.try_infoset(history, bucket, actions, buckets, preflop)
        }
    }

    #[inline]
    pub fn update_regret(&self, street: Street, slot: Slot, action: usize, delta: f32) -> bool {
        let changed = changed_regret_atomic(&self.store, slot, action, delta);
        if changed {
            if let Some(stats) = &self.street_stats { stats.mark_updated(street, slot); }
        }
        changed
    }

    /// TRAVERSE-MCCFR / TRAVERSE-MCCFR-P. Returns the traverser's utility in chips.
    fn traverse<const LOCAL: bool>(&self, st: State, hist: HistKey, ctx: &Ctx, p: usize,
                                    prune: bool, rng: &mut Rng, counts: &mut IterationStats) -> f32 {
        if st.is_terminal() {
            return st.payoffs(&ctx.deal)[p] as f32;
        }
        if st.is_folded(p) {
            // Pi no longer in the hand: remaining actions are irrelevant to its payoff.
            return -st.contributed(p) as f32;
        }
        if LOCAL {
            counts.visits[st.street().idx()] += 1;
        } else {
            NODES.with(|c| c.set(c.get() + 1));
            self.visits_by_street[st.street().idx()].fetch_add(1, Relaxed);
        }
        let mut list = ActionList::new();
        abstract_actions(&st, &self.sizing, &mut list);
        let n = list.len();
        let mut sigma = [0f32; MAX_ACTIONS];
        let Some(slot) = self.slot(&st, &hist, ctx, n, p) else {
            // Store full and infoset never allocated: play uniformly, learn nothing here.
            let a = rng.below(n as u32) as usize;
            let mut s2 = st.clone();
            s2.apply(list.get(a));
            let h2 = self.bucketer.advance_history(&st, hist, &list, a);
            return self.traverse::<LOCAL>(s2, h2, ctx, p, prune, rng, counts);
        };
        self.store.strategy(slot, &mut sigma[..n]);

        if st.to_act() == Some(p) {
            let regrets = self.store.regrets(slot);
            let river = st.street() == Street::River;
            let mut va = [0f32; MAX_ACTIONS];
            let mut explored = [false; MAX_ACTIONS];
            let mut v = 0f32;
            for a in 0..n {
                let mut s2 = st.clone();
                let step = s2.apply(list.get(a));
                if prune && !river && step != Step::Terminal && !s2.is_folded(p) && regrets.at(a).load(Relaxed) <= self.sched.prune_threshold {
                    continue;
                }
                let h2 = self.bucketer.advance_history(&st, hist, &list, a);
                va[a] = self.traverse::<LOCAL>(s2, h2, ctx, p, prune, rng, counts);
                explored[a] = true;
                v += sigma[a] * va[a];
            }
            for a in 0..n {
                if explored[a] {
                    if self.atomic_regret_updates || self.street_stats.is_some() {
                        self.update_regret(st.street(), slot, a, va[a] - v);
                    } else {
                        self.store.add_regret(slot, a, va[a] - v);
                    }
                    if LOCAL {
                        counts.updates[st.street().idx()] += 1;
                    } else {
                        self.regret_updates[st.street().idx()].fetch_add(1, Relaxed);
                    }
                }
            }
            v
        } else {
            let a = rng.sample_weighted(&sigma[..n]);
            let mut s2 = st.clone();
            s2.apply(list.get(a));
            let h2 = self.bucketer.advance_history(&st, hist, &list, a);
            self.traverse::<LOCAL>(s2, h2, ctx, p, prune, rng, counts)
        }
    }

    /// UPDATE-STRATEGY: accumulate the first-round average strategy φ for player `p`.
    /// Samples `p`'s own actions and enumerates everyone else's, stopping at the end of preflop.
    ///
    /// Two cost controls (measured: the literal version cut throughput 35–62% with large
    /// preflop menus): (1) opponent actions with probability exactly 0 under the current
    /// strategy are skipped — histories behind them are unreachable now and contribute no
    /// weight; (2) infosets are only *read* here, never allocated: an infoset the traversals
    /// never created has no regrets to average.
    fn update_strategy(&self, st: State, hist: HistKey, ctx: &Ctx, p: usize, rng: &mut Rng) {
        if st.is_terminal() || st.is_folded(p) || st.street() != Street::Preflop {
            return;
        }
        let mut list = ActionList::new();
        abstract_actions(&st, &self.sizing, &mut list);
        let n = list.len();
        let actor = st.to_act().unwrap();
        let Some(slot) = self.store.lookup(self.bucketer.history_key(&st, &hist, &self.sizing), ctx.buckets[actor][0]) else { return };
        if slot.n_actions as usize != n || !slot.with_avg {
            return; // key collision with an infoset of another shape (see Store::try_infoset)
        }
        let mut sigma = [0f32; MAX_ACTIONS];
        self.store.strategy(slot, &mut sigma[..n]);
        if actor == p {
            let a = rng.sample_weighted(&sigma[..n]);
            if !self.record_base_action(slot, a) {return;}
            let mut s2 = st.clone();
            s2.apply(list.get(a));
            self.update_strategy(s2, self.bucketer.advance_history(&st, hist, &list, a), ctx, p, rng);
        } else {
            for a in 0..n {
                if sigma[a] == 0.0 {
                    continue;
                }
                let mut s2 = st.clone();
                s2.apply(list.get(a));
                self.update_strategy(s2, self.bucketer.advance_history(&st, hist, &list, a), ctx, p, rng);
            }
        }
    }

    /// One MCCFR iteration `t`: one traversal per player.
    pub fn iteration(&self, t: u64, rng: &mut Rng) {
        if self.local_traversal_stats {
            self.iteration_counted::<true>(t, rng);
        } else {
            self.iteration_counted::<false>(t, rng);
        }
    }

    fn iteration_counted<const LOCAL: bool>(&self, t: u64, rng: &mut Rng) {
        let mut counts = IterationStats::default();
        let root = self.bucketer.iteration_root(&self.game,self.seed,t);
        for p in 0..self.game.players {
            let base_average = t % self.sched.strategy_interval == 0 && t >= self.sched.avg_after;
            if base_average {
                self.average_triggers.fetch_add(1, Relaxed);
                self.base_average_triggers.fetch_add(1, Relaxed);
                let ctx = self.sample_ctx(rng);
                if self.pl_recording.is_some() {
                    self.paired_average(root.clone(), HistKey::new(), &ctx, p, rng, t);
                } else {
                    self.update_strategy(root.clone(), HistKey::new(), &ctx, p, rng);
                }
            }
            if !base_average && t >= self.sched.avg_after {
                if let Some(interval) = self.extra_average_interval {
                    assert!(interval > 0, "extra averaging interval must be positive");
                    if t % interval == 0 {
                        self.average_triggers.fetch_add(1, Relaxed);
                        self.extra_average_triggers.fetch_add(1, Relaxed);
                        // No primary RNG reads: extra UPDATE-STRATEGY only reads existing
                        // infosets/current regrets and increments phi, never allocating.
                        let mut extra_rng = Rng::new(extra_average_seed(self.seed, t, p));
                        let ctx = self.sample_ctx(&mut extra_rng);
                        self.update_strategy(root.clone(), HistKey::new(), &ctx, p, &mut extra_rng);
                    }
                }
            }
            let prune = t > self.sched.prune_after && rng.f32() < self.sched.prune_prob;
            let ctx = self.sample_ctx(rng);
            self.traverse::<LOCAL>(root.clone(), HistKey::new(), &ctx, p, prune, rng, &mut counts);
        }
        let n = if LOCAL {
            for i in 0..4 {
                self.visits_by_street[i].fetch_add(counts.visits[i], Relaxed);
                self.regret_updates[i].fetch_add(counts.updates[i], Relaxed);
            }
            counts.visits.iter().sum()
        } else {
            NODES.with(|c| c.replace(0))
        };
        // Flush rarely-contended totals once per iteration.
        self.nodes.fetch_add(n, Relaxed);
        self.iterations.fetch_add(1, Relaxed);
    }

    /// Run iterations `[from, to)` in parallel, applying the LCFR discount at interval
    /// boundaries and calling `on_progress` between batches.
    pub fn run(&self, from: u64, to: u64, mut on_progress: impl FnMut(&Self, u64, f64)) {
        self.run_while(from, to, |trainer, iteration, elapsed| {
            on_progress(trainer, iteration, elapsed);
            true
        });
    }

    /// A false callback result stops before another batch is dispatched. The callback
    /// never sees a partial batch and runs after scheduled discounting and worker joins.
    pub fn run_while(&self, from: u64, to: u64, mut on_progress: impl FnMut(&Self, u64, f64) -> bool) {
        assert!((1..=SERIAL_INDEX_GUARD_MAX_PCT).contains(&self.index_guard_pct), "index guard must be in 1..=80");
        assert!(self.index_guard_pct <= DEFAULT_INDEX_GUARD_PCT || rayon::current_num_threads() == 1,
            "index guard above 65 requires one Rayon worker");
        let start = Instant::now();
        let mut t = from;
        let batch = self.batch_size.max(1);
        while t < to {
            if self.resource_halt.load(Relaxed) || self.store.is_full() || self.deadline.is_some_and(|d| Instant::now() >= d) || self.bucketer.stop_before_batch() { break; }
            // Never let a batch straddle a discount boundary.
            let mut end = (t + batch).min(to);
            if t < self.snapshot_after {
                end = end.min(self.snapshot_after);
            } else {
                end = end.min((t / self.snapshot_every + 1) * self.snapshot_every);
            }
            let di = self.sched.discount_interval;
            if t < self.sched.lcfr_until {
                end = end.min((t / di + 1) * di);
            }
            let seed = self.seed;
            // One independent RNG stream per iteration (rayon may split work arbitrarily, so a
            // per-thread seed would replay identical deals across splits).
            (t..end).into_par_iter().for_each(|it| {
                let mut rng = Rng::new(seed ^ it.wrapping_mul(0xD1B5_4A32_D192_ED03));
                self.iteration(it, &mut rng)
            });
            if self.resource_halt.load(Relaxed) || self.store.is_full() { break; }
            t = end;
            if t < self.sched.lcfr_until && t % di == 0 {
                let k = (t / di) as f64;
                self.store.discount(k / (k + 1.0));
                if let Some(recorder) = &self.pl_recording {recorder.discount_formal(k / (k + 1.0));}
                self.capture_updates.mark_discount();
            }
            if !on_progress(self, t, start.elapsed().as_secs_f64()) { break; }
        }
    }
}

#[cfg(test)]
mod public_key_tests {
    use super::*;
    use crate::public_state::{history_key,InformationMode};
    struct Legacy;
    impl Bucketer for Legacy {
        fn bucket(&self,_:Street,_:[Card;2],_:&[Card])->u32 {0}
        fn n_buckets(&self,_:Street)->u32 {1}
    }
    fn statistics_trainer(local: bool) -> Trainer<'static, Legacy> {
        let game = GameConfig { stacks: [450; 8], ..GameConfig::default() };
        let mut trainer = Trainer::new(game, BetSizing::default(), Schedule::paper(1), &Legacy, 1 << 16, 11);
        trainer.local_traversal_stats = local;
        trainer.atomic_regret_updates = true;
        trainer.sched.strategy_interval = 2;
        trainer.sched.avg_after = 2;
        trainer
    }
    fn visits(t: &Trainer<Legacy>) -> [u64; 4] { t.visits_by_street.each_ref().map(|n| n.load(Relaxed)) }
    fn updates(t: &Trainer<Legacy>) -> [u64; 4] { t.regret_updates.each_ref().map(|n| n.load(Relaxed)) }

    #[test]
    fn local_statistics_preserve_rng_regrets_average_and_all_counters() {
        let old = statistics_trainer(false);
        let new = statistics_trainer(true);
        for t in 1..=8 {
            let mut a = Rng::new(37 * t);
            let mut b = a.clone();
            old.iteration(t, &mut a);
            new.iteration(t, &mut b);
            assert_eq!(a.next_u64(), b.next_u64());
            assert_eq!(visits(&old), visits(&new));
            assert_eq!(updates(&old), updates(&new));
            assert_eq!(old.nodes.load(Relaxed), new.nodes.load(Relaxed));
            assert_eq!(new.nodes.load(Relaxed), visits(&new).iter().sum::<u64>());
            assert_eq!(old.average_triggers.load(Relaxed), new.average_triggers.load(Relaxed));
            assert_eq!(old.iterations.load(Relaxed), new.iterations.load(Relaxed));
        }
        assert!(!old.resource_halt.load(Relaxed));
        assert!(updates(&old).iter().any(|&v| v > 0));
        let rows = old.store.entries();
        assert_eq!(rows, new.store.entries());
        for (_, slot) in rows {
            for (a, b) in old.store.regrets(slot).iter().zip(new.store.regrets(slot).iter()) {
                assert_eq!(a.load(Relaxed), b.load(Relaxed));
            }
            if slot.with_avg {
                for (a, b) in old.store.avg(slot).iter().zip(new.store.avg(slot).iter()) {
                    assert_eq!(a.load(Relaxed), b.load(Relaxed));
                }
            }
        }
    }

    #[test]
    fn local_statistics_include_visits_on_missing_slot_paths_across_workers() {
        let old = statistics_trainer(false);
        let new = statistics_trainer(true);
        // Each node follows the unallocated-row return path even when multiple
        // workers finish their iterations concurrently. Deals determine all actions.
        old.resource_halt.store(true, Relaxed);
        new.resource_halt.store(true, Relaxed);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        for trainer in [&old, &new] {
            pool.install(|| (1..=32u64).into_par_iter().for_each(|t| trainer.iteration(t, &mut Rng::new(59*t))));
        }
        assert_eq!(visits(&old), visits(&new));
        assert_ne!(visits(&new), [0; 4]);
        assert_eq!(updates(&new), [0; 4]);
        assert_eq!(new.nodes.load(Relaxed), visits(&old).iter().sum::<u64>());
        assert_eq!(new.iterations.load(Relaxed), 32);
    }
    #[test]
    fn default_bucketer_history_is_exact_on_every_street() {
        let mut s=State::new(&GameConfig::default());let z=BetSizing::default();let mut h=HistKey::new();
        while !s.is_terminal() {
            assert_eq!(Legacy.history_key(&s,&h,&z),h.key());
            let mut list=ActionList::new();abstract_actions(&s,&z,&mut list);
            let index=list.as_slice().iter().position(|&a|a==crate::game::Action::CheckCall).unwrap();
            s.apply(list.get(index));h=h.pushed(index);
        }
    }
    struct Compact;
    #[test]
    fn paired_preflop_recording_keeps_the_original_overflow_guard() {
        let g = GameConfig { stacks: [450; 8], ..GameConfig::default() };
        let mut t = Trainer::new(g.clone(), BetSizing::default(), Schedule::paper(1), &Legacy, 65536, 11);
        t.guard_average_count = true;
        t.pl_recording = Some(PlRecorder::new(50_000));
        let state = State::new(&g);
        let hist = HistKey::new();
        let player = state.to_act().unwrap();
        let mut menu = ActionList::new();
        abstract_actions(&state, &t.sizing, &mut menu);
        let slot = t.store.infoset(hist.key(), 0, menu.len(), 1, true);
        for cell in t.store.avg(slot) { cell.store(i32::MAX, Relaxed); }
        let ctx = t.sample_ctx(&mut Rng::new(17));
        t.paired_average(state, hist, &ctx, player, &mut Rng::new(1), 10_000);
        assert!(t.resource_halt.load(Relaxed) && t.average_full.load(Relaxed));
        assert!(t.store.avg(slot).iter().all(|v| v.load(Relaxed) == i32::MAX));
    }
    #[test]
    fn paired_recording_counts_only_the_new_opponent_branches() {
        let g=GameConfig { stacks:[450;8], ..GameConfig::default() };
        let mut trainer=Trainer::new(g.clone(),BetSizing::default(),Schedule::paper(1),&Legacy,65536,11);
        let root=State::new(&g);
        let hist=HistKey::new();
        let mut menu=ActionList::new(); abstract_actions(&root,&trainer.sizing,&mut menu);
        let fold=menu.as_slice().iter().position(|&a|a==crate::game::Action::Fold).unwrap();
        let call=menu.as_slice().iter().position(|&a|a==crate::game::Action::CheckCall).unwrap();
        let root_slot=trainer.store.infoset(hist.key(),0,menu.len(),1,true);
        trainer.store.regrets(root_slot).at(call).store(9,Relaxed);
        let mut child=root.clone();child.apply(menu.get(fold));
        let player=child.to_act().unwrap();
        let mut second=ActionList::new();abstract_actions(&child,&trainer.sizing,&mut second);
        let slot=trainer.store.infoset(hist.pushed(fold).key(),0,second.len(),1,true);
        let child_fold=second.as_slice().iter().position(|&a|a==crate::game::Action::Fold).unwrap();
        trainer.store.regrets(slot).at(child_fold).store(5,Relaxed);
        let mut ordinary=root.clone(); ordinary.apply(menu.get(call));
        assert_eq!(ordinary.to_act(),Some(player));
        let mut ordinary_menu=ActionList::new();abstract_actions(&ordinary,&trainer.sizing,&mut ordinary_menu);
        let common_slot=trainer.store.infoset(hist.pushed(call).key(),0,ordinary_menu.len(),1,true);
        let before=trainer.store.infosets();
        let ctx=trainer.sample_ctx(&mut Rng::new(11));
        let mut old_rng=Rng::new(43);
        trainer.update_strategy(root.clone(),hist,&ctx,player,&mut old_rng);
        assert_eq!(trainer.store.avg(slot).at(child_fold).load(Relaxed),0);
        let canonical:Vec<_>=trainer.store.avg(common_slot).iter().map(|v|v.swap(0,Relaxed)).collect();
        assert_eq!(canonical.iter().sum::<i32>(),1);
        trainer.pl_recording=Some(PlRecorder::new(5_000_000));
        let mut paired_rng=Rng::new(43);
        trainer.paired_average(root,hist,&ctx,player,&mut paired_rng,12_000);
        assert_eq!(paired_rng.next_u64(),old_rng.next_u64());
        assert_eq!(trainer.store.infosets(),before);
        assert_eq!(trainer.store.avg(slot).at(child_fold).load(Relaxed),0);
        assert_eq!(trainer.store.avg(common_slot).iter().map(|v|v.load(Relaxed)).collect::<Vec<_>>(),canonical);
        let recorder=trainer.pl_recording.as_ref().unwrap();
        assert_eq!(recorder.extra_at(slot.offset+child_fold as u64),1);
        assert_eq!(trainer.store.regrets(slot).at(child_fold).load(Relaxed),5);
        assert!(!trainer.resource_halt.load(Relaxed));
    }
    #[test]
    fn paired_recording_crosses_absent_opponents_without_allocating_absent_own_rows() {
        let g=GameConfig { stacks:[450;8], ..GameConfig::default() };
        let mut t=Trainer::new(g.clone(),BetSizing::default(),Schedule::paper(1),&Legacy,65536,11);
        let state=State::new(&g); let history=HistKey::new();
        let mut menu=ActionList::new(); abstract_actions(&state,&t.sizing,&mut menu);
        let fold=menu.as_slice().iter().position(|&a|a==crate::game::Action::Fold).unwrap();
        let mut reached=state.clone(); reached.apply(menu.get(fold));
        let player=reached.to_act().unwrap();
        let mut latest=ActionList::new();abstract_actions(&reached,&t.sizing,&mut latest);
        let slot=t.store.infoset(history.pushed(fold).key(),0,latest.len(),1,true);
        // Only the Hero row after Fold exists. It has no positive regrets.
        assert!(t.store.lookup(history.key(),0).is_none());
        t.pl_recording=Some(PlRecorder::new(5_000_000));
        let ctx=t.sample_ctx(&mut Rng::new(1)); let mut main=Rng::new(154);
        let mut untouched=main.clone();
        t.paired_average(state,history,&ctx,player,&mut main,10_000);
        assert_eq!(main.next_u64(),untouched.next_u64());
        assert_eq!(t.store.infosets(),1);
        assert_eq!(t.store.avg(slot).iter().map(|v|v.load(Relaxed)).sum::<i32>(),0);
        let recorder=t.pl_recording.as_ref().unwrap();
        assert_eq!((0..latest.len()).map(|a|recorder.extra_at(slot.offset+a as u64)).sum::<u64>(),1);
        recorder.apply_to(&t.store);
        assert_eq!(t.store.avg(slot).iter().map(|v|v.load(Relaxed)).sum::<i32>(),1);
    }
    #[test]
    fn all_actions_ledger_matches_separate_exact_enumeration_on_small_stack_tree() {
        use std::collections::BTreeMap;
        let g=GameConfig { stacks:[450;8], ..GameConfig::default() };
        let mut trainer=Trainer::new(g.clone(),BetSizing::default(),Schedule::paper(1),&Legacy,1<<20,11);
        let player=7;
        let root=State::new(&g);
        let mut pending=vec![(root.clone(),HistKey::new())];
        let mut expected=BTreeMap::new();
        // Every policy is pure check/call. Enumerate each counterfactual opponent action
        // with an independent stack walk; only one's own check/call path gets sampled.
        while let Some((st,hist))=pending.pop() {
            if st.is_terminal() || st.street()!=Street::Preflop || st.is_folded(player) || st.hand().stack(player)==0 {continue;}
            let mut list=ActionList::new();abstract_actions(&st,&trainer.sizing,&mut list);
            let take=list.as_slice().iter().position(|&a|a==crate::game::Action::CheckCall).unwrap();
            let slot=trainer.store.infoset(hist.key(),0,list.len(),1,true);
            trainer.store.regrets(slot).at(take).store(7,Relaxed);
            let own=st.to_act()==Some(player);
            if own {*expected.entry(slot.offset+take as u64).or_insert(0i64)+=1;}
            for i in 0..list.len() {
                if own && i!=take {continue;}
                let mut child=st.clone();child.apply(list.get(i));pending.push((child,hist.pushed(i)));
            }
        }
        assert!(expected.len()>10);
        let ctx=trainer.sample_ctx(&mut Rng::new(67));
        trainer.pl_recording=Some(PlRecorder::formal());
        trainer.paired_average(root.clone(),HistKey::new(),&ctx,player,&mut Rng::new(23),10_000);
        trainer.pl_recording.as_ref().unwrap().with_fill_counts(|supplement| {
            assert!(!supplement.is_empty());
            trainer.store.par_scan(0,trainer.store.table_len(),|_,slot| {
                for (action,base) in trainer.store.avg(slot).iter().enumerate() {
                    let offset=slot.offset+action as u64;
                    let total=base.swap(0,Relaxed) as u64 + supplement.get(&offset).copied().unwrap_or(0);
                    assert_eq!(total,expected.get(&offset).copied().unwrap_or(0) as u64);
                }
            });
        });
        trainer.pl_recording=Some(PlRecorder::new(10_000_000));
        trainer.paired_average(root,HistKey::new(),&ctx,player,&mut Rng::new(23),10_000);
        assert!(!trainer.resource_halt.load(Relaxed));
        trainer.pl_recording.as_ref().unwrap().apply_to(&trainer.store);
        trainer.store.par_scan(0,trainer.store.table_len(),|_,s|{
            for (a,value) in trainer.store.avg(s).iter().enumerate(){
                assert_eq!(i64::from(value.load(Relaxed)),*expected.get(&(s.offset+a as u64)).unwrap_or(&0));
            }
        });
    }
    impl Bucketer for Compact {
        fn bucket(&self,_:Street,_:[Card;2],_:&[Card])->u32 {0}
        fn n_buckets(&self,_:Street)->u32 {1}
        fn history_key(&self,s:&State,h:&HistKey,z:&BetSizing)->u64 {history_key(InformationMode::PublicStateV1,s,h,z)}
    }
    #[test]
    fn trainer_allocates_at_shared_inference_key() {
        let z=BetSizing::default();let cfg=GameConfig::default();
        let t=Trainer::new(cfg.clone(),z.clone(),Schedule::paper(1),&Compact,1024,1);
        let mut s=State::new(&cfg);for _ in 0..8 {s.apply(crate::game::Action::CheckCall);}
        let h=HistKey::new();let expected=history_key(InformationMode::PublicStateV1,&s,&h,&z);
        let ctx=t.sample_ctx(&mut Rng::new(11));let mut list=ActionList::new();abstract_actions(&s,&z,&mut list);
        t.slot(&s,&h,&ctx,list.len(),s.to_act().unwrap()).unwrap();
        assert!(t.store.lookup(expected,0).is_some(),"trainer must allocate at evaluator's shared key");
    }
}


