//! Exact river resolving over range vectors (ReBeL-style public belief
//! state solving, specialized to the river where no cards remain to come).
//!
//! With two live players, the remaining game is a small public betting tree.
//! Instead of sampling one hole-card combo per traversal (MCCFR), we solve
//! for *all* 1326 combos of both players simultaneously with vector-form
//! CFR+ over their tracked ranges. Showdown terminals are evaluated in O(N)
//! per pass with a sorted sweep plus blocker inclusion-exclusion, verified
//! against a naive O(N^2) evaluator in the tests.
//!
//! With `qre_lambda`, the opponent plays a logit quantal response (softmax
//! over its regrets) instead of regret matching — an exploitation model of
//! bounded rationality; the hero still regret-matches and thus best-responds
//! to it.

use crate::abstraction::{AbsAction, Abstraction};
use crate::cards::Card;
use crate::cfr::qre_distribution;
use crate::engine::{Hand, PlayerAction, MAX_PLAYERS};
use crate::eval::eval_hole_board;
use crate::search::{all_combos, combo_index, NUM_COMBOS};
use rand::{rngs::SmallRng, SeedableRng};
use std::time::Instant;

#[cfg(test)]
#[path = "river_correctness_probe.rs"]
mod correctness_probe;

#[derive(Clone, Copy)]
enum Kid {
    Node(usize),
    End(usize),
}

struct Node {
    /// Solver player (0/1) to act.
    player: usize,
    acts: Vec<AbsAction>,
    kids: Vec<Kid>,
    /// Flattened [combo][action].
    regret: Vec<f64>,
    strat: Vec<f64>,
    /// Zoom uses scratch buffers so both alternating passes can finish before
    /// publishing any updates from a time-bounded iteration.
    pending: Option<NodeStrategy>,
    /// Flattened [combo][action] policy at a locked opponent node.
    fixed_response: Option<Vec<f64>>,
}

struct NodeStrategy {
    regret: Vec<f64>,
    strat: Vec<f64>,
}

type FixedResponse<'a> = dyn Fn(&Hand, [Card; 2], &[PlayerAction]) -> Vec<f64> + 'a;

#[derive(Clone, Copy)]
struct Pass {
    player: usize,
    weight: f64,
    qre_lambda: Option<f64>,
    deadline: Option<Instant>,
}

enum Terminal {
    /// Betting ended by a fold: per-solver-player net chips (hole-independent).
    Fold { util: [f64; 2] },
    /// Per-player net chips in [win, tie, loss] order.
    Showdown { payoffs: [[f64; 3]; 2] },
}

/// Resolving gadget (Burch et al. 2014): before entering the subgame, the
/// opponent may instead take a per-combo alternative payoff (their safety
/// value under the strategy being replaced). Solving the gadget game bounds
/// the opponent's best response against the resolved strategy by those
/// alternatives — resolving cannot increase exploitability.
struct Gadget {
    /// Per-combo alternative payoff for solver player 1, in chips.
    alt: Vec<f64>,
    /// RM+ regrets per combo for [enter, take-alternative].
    regret: Vec<f64>,
    /// Linear-averaged enter probability numerator/denominator.
    enter_sum: Vec<f64>,
    weight_sum: f64,
}

pub struct RiverSolver {
    combos: Vec<[Card; 2]>,
    /// Initial (unnormalized) range per solver player, board conflicts zeroed.
    range: [Vec<f64>; 2],
    /// Combo indices sorted by river hand rank; invalid combos excluded.
    sorted: Vec<u32>,
    rank: Vec<u32>,
    nodes: Vec<Node>,
    terminals: Vec<Terminal>,
    concrete_root: Option<Vec<PlayerAction>>,
    gadget: Option<Gadget>,
    /// Linear-weighted root counterfactual value sums per solver player.
    root_vals: [Vec<f64>; 2],
    weight_sum: f64,
    iters: u64,
}

impl RiverSolver {
    /// Build the river tree from a decision point `h` (river, exactly two
    /// live players, `h.to_act()` becomes solver player 0). `ranges` are the
    /// tracked weights (indexed by `combo_index`) for [to_act, other].
    pub fn build(h: &Hand, abs: &Abstraction, ranges: [&[f64]; 2]) -> Option<RiverSolver> {
        let seats = Self::live_seats(h)?;
        let mut solver = Self::from_ranges(h, ranges, None)?;
        solver.expand(h.clone(), abs, seats);
        Some(solver)
    }

    /// Build a concrete-action river game in seat order [to_act, other].
    /// Both public decision nodes and terminals count against the tree cap.
    pub(crate) fn build_zoom(
        h: &Hand,
        ranges: [&[f64]; 2],
        menu: &impl Fn(&Hand) -> Vec<PlayerAction>,
        max_nodes: usize,
        deadline: Instant,
    ) -> Option<RiverSolver> {
        Self::build_zoom_with_response(h, ranges, menu, max_nodes, deadline, None)
    }

    /// Build the concrete game with an optional fixed opponent policy.
    /// The policy receives the public state, the opponent's hypothesized hole,
    /// and the ordered legal actions. Other hole cards are placeholders.
    pub(crate) fn build_zoom_with_response(
        h: &Hand,
        ranges: [&[f64]; 2],
        menu: &impl Fn(&Hand) -> Vec<PlayerAction>,
        max_nodes: usize,
        deadline: Instant,
        response: Option<&FixedResponse<'_>>,
    ) -> Option<RiverSolver> {
        if !h.is_zoom8() || max_nodes == 0 || Instant::now() >= deadline {
            return None;
        }
        let seats = Self::live_seats(h)?;
        let mut solver = Self::from_ranges(h, ranges, Some(deadline))?;
        if Instant::now() >= deadline {
            return None;
        }
        let acts = menu(h);
        let mut remaining = max_nodes;
        solver.expand_zoom(h, &acts, menu, seats, &mut remaining, deadline, response)?;
        if Instant::now() >= deadline {
            return None;
        }
        solver.concrete_root = Some(acts);
        Some(solver)
    }

    fn live_seats(h: &Hand) -> Option<[usize; 2]> {
        if h.board().len() != 5 || h.is_terminal() || h.live_count() != 2 {
            return None;
        }
        let hero = h.to_act();
        let villain = (0..h.num_players()).find(|&p| p != hero && !h.folded(p))?;
        Some([hero, villain])
    }

    fn from_ranges(h: &Hand, ranges: [&[f64]; 2], deadline: Option<Instant>) -> Option<Self> {
        let combos = all_combos();
        let board: Vec<Card> = h.board().to_vec();
        let mut on_board = [false; 52];
        for &c in &board {
            on_board[c as usize] = true;
        }
        let valid = |c: &[Card; 2]| !on_board[c[0] as usize] && !on_board[c[1] as usize];

        let mut range = [vec![0.0; NUM_COMBOS], vec![0.0; NUM_COMBOS]];
        for (pi, r) in range.iter_mut().enumerate() {
            let src = ranges[pi];
            if deadline.is_some() && src.len() != NUM_COMBOS {
                return None;
            }
            let mut total = 0.0;
            for (ci, combo) in combos.iter().enumerate() {
                if valid(combo) && src[ci] > 0.0 {
                    r[ci] = src[ci];
                    total += src[ci];
                }
            }
            if deadline.is_some() && (!total.is_finite() || total <= 0.0) {
                return None;
            }
            if total <= 0.0 {
                // Degenerate tracked range: fall back to uniform over valid.
                for (ci, combo) in combos.iter().enumerate() {
                    r[ci] = if valid(combo) { 1.0 } else { 0.0 };
                }
            }
        }

        let board5: [Card; 5] = board.as_slice().try_into().ok()?;
        let mut rank = vec![0; NUM_COMBOS];
        for (ci, c) in combos.iter().enumerate() {
            if ci % 32 == 0 && deadline.is_some_and(|limit| Instant::now() >= limit) {
                return None;
            }
            if valid(c) {
                rank[ci] = eval_hole_board(c, &board5);
            }
        }
        let mut sorted: Vec<u32> = (0..NUM_COMBOS as u32)
            .filter(|&ci| valid(&combos[ci as usize]))
            .collect();
        sorted.sort_by_key(|&ci| rank[ci as usize]);

        Some(RiverSolver {
            combos,
            range,
            sorted,
            rank,
            nodes: Vec::new(),
            terminals: Vec::new(),
            concrete_root: None,
            gadget: None,
            root_vals: [vec![0.0; NUM_COMBOS], vec![0.0; NUM_COMBOS]],
            weight_sum: 0.0,
            iters: 0,
        })
    }

    /// Enable safe resolving: `alt[ci]` is solver player 1's per-combo
    /// alternative payoff (chips) — its safety value under the strategy
    /// being replaced.
    pub fn with_gadget(mut self, alt: Vec<f64>) -> RiverSolver {
        debug_assert_eq!(alt.len(), NUM_COMBOS);
        self.gadget = Some(Gadget {
            alt,
            regret: vec![0.0; NUM_COMBOS * 2],
            enter_sum: vec![0.0; NUM_COMBOS],
            weight_sum: 0.0,
        });
        self
    }

    /// Recursively expand the betting tree. Returns the root ref.
    fn expand(&mut self, h: Hand, abs: &Abstraction, seats: [usize; 2]) -> Kid {
        if h.is_terminal() {
            let t = if h.live_count() == 1 {
                let u = h.utilities();
                Terminal::Fold {
                    util: [u[seats[0]] as f64, u[seats[1]] as f64],
                }
            } else {
                let (c0, c1) = (
                    h.hand_commit(seats[0]) as f64,
                    h.hand_commit(seats[1]) as f64,
                );
                let matched = c0.min(c1);
                Terminal::Showdown {
                    payoffs: [legacy_showdown_payoffs(matched, h.pot() as f64 - c0 - c1); 2],
                }
            };
            self.terminals.push(t);
            return Kid::End(self.terminals.len() - 1);
        }
        let seat = h.to_act();
        let player = if seat == seats[0] { 0 } else { 1 };
        debug_assert!(seat == seats[player]);
        let acts = abs.abstract_actions(&h);
        let kids: Vec<Kid> = acts
            .iter()
            .map(|&a| {
                let mut child = h.clone();
                child.apply(abs.concrete(&h, a));
                self.expand(child, abs, seats)
            })
            .collect();
        let n_acts = acts.len();
        self.nodes.push(Node {
            player,
            acts,
            kids,
            regret: vec![0.0; NUM_COMBOS * n_acts],
            strat: vec![0.0; NUM_COMBOS * n_acts],
            pending: None,
            fixed_response: None,
        });
        Kid::Node(self.nodes.len() - 1)
    }

    fn expand_zoom(
        &mut self,
        h: &Hand,
        acts: &[PlayerAction],
        menu: &impl Fn(&Hand) -> Vec<PlayerAction>,
        seats: [usize; 2],
        remaining: &mut usize,
        deadline: Instant,
        response: Option<&FixedResponse<'_>>,
    ) -> Option<Kid> {
        if *remaining == 0 || Instant::now() >= deadline {
            return None;
        }
        *remaining -= 1;
        if h.is_terminal() {
            let terminal = if h.live_count() == 1 {
                let u = h.utilities_with_ranks([0; MAX_PLAYERS]);
                Terminal::Fold {
                    util: seats.map(|p| u[p] as f64),
                }
            } else {
                let mut payoffs = [[0.0; 3]; 2];
                for (outcome, [r0, r1]) in [[2, 1], [1, 1], [1, 2]].into_iter().enumerate() {
                    let mut ranks = [0; MAX_PLAYERS];
                    ranks[seats[0]] = r0;
                    ranks[seats[1]] = r1;
                    let u = h.utilities_with_ranks(ranks);
                    payoffs[0][outcome] = u[seats[0]] as f64;
                    payoffs[1][2 - outcome] = u[seats[1]] as f64;
                }
                Terminal::Showdown { payoffs }
            };
            self.terminals.push(terminal);
            return Some(Kid::End(self.terminals.len() - 1));
        }
        if acts.is_empty() || acts.len() > *remaining {
            return None;
        }

        let player = usize::from(h.to_act() != seats[0]);
        debug_assert_eq!(h.to_act(), seats[player]);
        let mut kids = Vec::with_capacity(acts.len());
        for &action in acts {
            if *remaining == 0 || Instant::now() >= deadline {
                return None;
            }
            let mut child = h.clone();
            child.apply(action);
            let child_acts = if child.is_terminal() {
                Vec::new()
            } else {
                menu(&child)
            };
            kids.push(self.expand_zoom(
                &child,
                &child_acts,
                menu,
                seats,
                remaining,
                deadline,
                response,
            )?);
        }

        let strategy_len = NUM_COMBOS * acts.len();
        let fixed_response = match response {
            Some(policy) if player == 1 => Some(self.fixed_response(h, acts, policy, deadline)?),
            _ => None,
        };
        self.nodes.push(Node {
            player,
            acts: Vec::new(),
            kids,
            regret: vec![0.0; strategy_len],
            strat: vec![0.0; strategy_len],
            pending: Some(NodeStrategy {
                regret: vec![0.0; strategy_len],
                strat: vec![0.0; strategy_len],
            }),
            fixed_response,
        });
        Some(Kid::Node(self.nodes.len() - 1))
    }

    fn fixed_response(
        &self,
        h: &Hand,
        acts: &[PlayerAction],
        policy: &FixedResponse<'_>,
        deadline: Instant,
    ) -> Option<Vec<f64>> {
        let action_count = acts.len();
        let mut result = vec![1.0 / action_count as f64; NUM_COMBOS * action_count];
        let mut public = h.clone();
        let actor = h.to_act();
        let mut assigned = [None; MAX_PLAYERS];
        for (ci, &hole) in self.combos.iter().enumerate() {
            if self.range[1][ci] <= 0.0 {
                continue;
            }
            if Instant::now() >= deadline {
                return None;
            }
            assigned[actor] = Some(hole);
            public.resample_hidden_with(&assigned, &mut SmallRng::seed_from_u64(0));
            // Rebuild the deck from the public board and hypothetical holes.
            public.install_board_prefix(h.board(), &[actor]).ok()?;
            let mut row = policy(&public, hole, acts);
            if Instant::now() >= deadline
                || row.len() != action_count
                || row.iter().any(|&p| !p.is_finite() || p < 0.0)
            {
                return None;
            }
            // Scale before summing so even large finite input weights normalize.
            let max = row.iter().copied().fold(0.0, f64::max);
            if max <= 0.0 {
                return None;
            }
            for p in &mut row {
                *p /= max;
            }
            let total = row.iter().sum::<f64>();
            let out = &mut result[ci * action_count..(ci + 1) * action_count];
            for (p, weight) in out.iter_mut().zip(row) {
                *p = weight / total;
            }
        }
        Some(result)
    }

    fn root(&self) -> usize {
        self.nodes.len() - 1 // root is pushed last by post-order expansion
    }

    /// Run alternating-updates vector CFR+ for a time/iteration budget.
    /// `qre_lambda`: model solver player 1 (the opponent) as lambda-rational.
    /// With a gadget, player 1's subgame reach is scaled by its current
    /// enter probability and the enter/alternative choice is regret-matched.
    pub fn solve(&mut self, max_iters: u64, time_ms: u64, qre_lambda: Option<f64>) {
        let start = Instant::now();
        while self.iters < max_iters && (start.elapsed().as_millis() as u64) < time_ms {
            self.iters += 1;
            let t = self.iters as f64;
            let enter = self.gadget_enter_probs();

            let reach_own = self.range[0].clone();
            let reach_opp: Vec<f64> = self.range[1]
                .iter()
                .zip(&enter)
                .map(|(&w, &e)| w * e)
                .collect();
            let pass = Pass {
                player: 0,
                weight: t,
                qre_lambda,
                deadline: None,
            };
            let v0 = self
                .walk(Kid::Node(self.root()), &reach_own, &reach_opp, pass)
                .unwrap();
            for (acc, &x) in self.root_vals[0].iter_mut().zip(&v0) {
                *acc += t * x;
            }

            let reach_own: Vec<f64> = self.range[1]
                .iter()
                .zip(&enter)
                .map(|(&w, &e)| w * e)
                .collect();
            let reach_opp = self.range[0].clone();
            let pass = Pass { player: 1, ..pass };
            let v_enter = self
                .walk(Kid::Node(self.root()), &reach_own, &reach_opp, pass)
                .unwrap();
            for (acc, &x) in self.root_vals[1].iter_mut().zip(&v_enter) {
                *acc += t * x;
            }
            if self.gadget.is_some() {
                self.update_gadget(&v_enter, &enter, t);
            }
            self.weight_sum += t;
        }
    }

    /// Run bounded alternating CFR+ on a concrete tree, publishing full
    /// iterations only. Returns the number of new iterations completed.
    pub(crate) fn solve_until(&mut self, max_iters: usize, deadline: Instant) -> usize {
        if max_iters == 0 || self.concrete_root.is_none() || Instant::now() >= deadline {
            return 0;
        }
        let [r0, r1] = self.range.clone();
        let root = Kid::Node(self.root());
        let mut completed = 0;
        for _ in 0..max_iters {
            let t = (self.iters + 1) as f64;
            let pass = Pass {
                player: 0,
                weight: t,
                qre_lambda: None,
                deadline: Some(deadline),
            };
            let Some(v0) = self.walk(root, &r0, &r1, pass) else {
                break;
            };
            let Some(v1) = self.walk(root, &r1, &r0, Pass { player: 1, ..pass }) else {
                break;
            };
            if Instant::now() >= deadline {
                break;
            }
            for node in &mut self.nodes {
                let pending = node.pending.as_mut().unwrap();
                std::mem::swap(&mut node.regret, &mut pending.regret);
                std::mem::swap(&mut node.strat, &mut pending.strat);
            }
            for (values, pass_values) in self.root_vals.iter_mut().zip([v0, v1]) {
                for (acc, x) in values.iter_mut().zip(pass_values) {
                    *acc += t * x;
                }
            }
            self.iters += 1;
            self.weight_sum += t;
            completed += 1;
        }
        completed
    }

    /// Metareasoning staged solve: spend `PROBE_FRAC` of the time budget,
    /// then stop early if `hole`'s root strategy is already near-pure
    /// (max action probability ≥ `threshold`) — more compute cannot change
    /// a decision that is already settled. Otherwise continue to the full
    /// budget. Returns whether it exited early.
    pub fn solve_adaptive(
        &mut self,
        max_iters: u64,
        time_ms: u64,
        qre_lambda: Option<f64>,
        hole: [Card; 2],
        threshold: f64,
    ) -> bool {
        const PROBE_FRAC: u64 = 8;
        self.solve(
            (max_iters / PROBE_FRAC).max(1),
            (time_ms / PROBE_FRAC).max(1),
            qre_lambda,
        );
        if let Some((_, s)) = self.root_strategy(hole) {
            if s.iter().cloned().fold(0.0, f64::max) >= threshold {
                return true;
            }
        }
        self.solve(
            max_iters,
            time_ms.saturating_sub(time_ms / PROBE_FRAC),
            qre_lambda,
        );
        false
    }

    /// Per-combo expected chip value at the root (counterfactual value
    /// normalized by compatible opponent mass; for player 1 this is the
    /// value of ENTERING the subgame).
    pub fn root_values(&self, u: usize) -> Vec<f64> {
        let compat = self.compat_mass(u);
        (0..NUM_COMBOS)
            .map(|ci| {
                if self.weight_sum <= 0.0 || compat[ci] <= 0.0 {
                    0.0
                } else {
                    self.root_vals[u][ci] / self.weight_sum / compat[ci]
                }
            })
            .collect()
    }

    /// Current per-combo probability that solver player 1 enters the
    /// subgame (1.0 everywhere without a gadget).
    fn gadget_enter_probs(&self) -> Vec<f64> {
        match &self.gadget {
            None => vec![1.0; NUM_COMBOS],
            Some(g) => (0..NUM_COMBOS)
                .map(|ci| {
                    let (re, ra) = (g.regret[ci * 2], g.regret[ci * 2 + 1]);
                    let tot = re + ra;
                    if tot > 0.0 {
                        re / tot
                    } else {
                        0.5
                    }
                })
                .collect(),
        }
    }

    /// RM+ update of the gadget's enter/alternative regrets after a player-1
    /// pass returned `v_enter` (compat-weighted CFVs of entering).
    fn update_gadget(&mut self, v_enter: &[f64], enter: &[f64], t: f64) {
        // Alternative CFVs: alt chips × hero-compatible mass, matching the
        // scale of walk() values.
        let hero = &self.range[0];
        let mut total = 0.0f64;
        let mut card = [0.0f64; 52];
        for (ci, combo) in self.combos.iter().enumerate() {
            let w = hero[ci];
            if w > 0.0 {
                total += w;
                card[combo[0] as usize] += w;
                card[combo[1] as usize] += w;
            }
        }
        let compats: Vec<f64> = self
            .combos
            .iter()
            .enumerate()
            .map(|(ci, c)| total - card[c[0] as usize] - card[c[1] as usize] + hero[ci])
            .collect();
        let g = self.gadget.as_mut().unwrap();
        for ci in 0..NUM_COMBOS {
            let va = g.alt[ci] * compats[ci];
            let e = enter[ci];
            let v_mix = e * v_enter[ci] + (1.0 - e) * va;
            g.regret[ci * 2] = (g.regret[ci * 2] + v_enter[ci] - v_mix).max(0.0);
            g.regret[ci * 2 + 1] = (g.regret[ci * 2 + 1] + va - v_mix).max(0.0);
            g.enter_sum[ci] += t * e;
        }
        g.weight_sum += t;
    }

    /// Exact per-combo best-response values for player `u` against the
    /// other player's linear-average strategy — same compat-weighted units
    /// as walk(); divide by `compat_mass(u)` for chips per combo. When a
    /// gadget is active and `u == 0`, player 1's reach is scaled by its
    /// average enter probability (the exploiter itself, `u == 1`, is
    /// unconstrained: it knows the hero's strategy).
    pub fn best_response_values(&self, u: usize) -> Vec<f64> {
        let mut reach_opp = self.range[1 - u].clone();
        if u == 0 {
            if let Some(g) = &self.gadget {
                if g.weight_sum > 0.0 {
                    for (w, s) in reach_opp.iter_mut().zip(&g.enter_sum) {
                        *w *= s / g.weight_sum;
                    }
                }
            }
        }
        self.br_walk(Kid::Node(self.root()), u, &reach_opp)
    }

    fn br_walk(&self, at: Kid, u: usize, reach_opp: &[f64]) -> Vec<f64> {
        let ni = match at {
            Kid::End(ti) => return self.terminal_values(ti, u, reach_opp),
            Kid::Node(ni) => ni,
        };
        let node = &self.nodes[ni];
        let n_acts = node.kids.len();
        if node.player == u {
            let mut vals = vec![f64::NEG_INFINITY; NUM_COMBOS];
            for a in 0..n_acts {
                let kid = match &node.kids[a] {
                    Kid::Node(x) => Kid::Node(*x),
                    Kid::End(x) => Kid::End(*x),
                };
                let v = self.br_walk(kid, u, reach_opp);
                for (o, &x) in vals.iter_mut().zip(&v) {
                    if x > *o {
                        *o = x;
                    }
                }
            }
            vals
        } else {
            let sigma = self.node_avg_sigma(ni);
            let mut vals = vec![0.0; NUM_COMBOS];
            for a in 0..n_acts {
                let mut opp = vec![0.0; NUM_COMBOS];
                for ci in 0..NUM_COMBOS {
                    opp[ci] = reach_opp[ci] * sigma[ci * n_acts + a];
                }
                let kid = match &node.kids[a] {
                    Kid::Node(x) => Kid::Node(*x),
                    Kid::End(x) => Kid::End(*x),
                };
                let v = self.br_walk(kid, u, &opp);
                for (o, &x) in vals.iter_mut().zip(&v) {
                    *o += x;
                }
            }
            vals
        }
    }

    /// Per-combo linear-average strategy at a node (uniform where unvisited).
    fn node_avg_sigma(&self, ni: usize) -> Vec<f64> {
        let node = &self.nodes[ni];
        if let Some(fixed) = &node.fixed_response {
            return fixed.clone();
        }
        let n_acts = node.kids.len();
        let mut sigma = vec![0.0; NUM_COMBOS * n_acts];
        for ci in 0..NUM_COMBOS {
            let s = &node.strat[ci * n_acts..(ci + 1) * n_acts];
            let total: f64 = s.iter().sum();
            let out = &mut sigma[ci * n_acts..(ci + 1) * n_acts];
            if total > 0.0 {
                for (o, &x) in out.iter_mut().zip(s) {
                    *o = x / total;
                }
            } else {
                out.fill(1.0 / n_acts as f64);
            }
        }
        sigma
    }

    /// Compatible opponent mass per combo for player `u` (the divisor that
    /// converts compat-weighted values into chips per combo).
    pub fn compat_mass(&self, u: usize) -> Vec<f64> {
        let opp = &self.range[1 - u];
        let mut total = 0.0f64;
        let mut card = [0.0f64; 52];
        for (ci, combo) in self.combos.iter().enumerate() {
            let w = opp[ci];
            if w > 0.0 {
                total += w;
                card[combo[0] as usize] += w;
                card[combo[1] as usize] += w;
            }
        }
        self.combos
            .iter()
            .enumerate()
            .map(|(ci, c)| total - card[c[0] as usize] - card[c[1] as usize] + opp[ci])
            .collect()
    }

    #[allow(dead_code)] // used by tests; useful for diagnostics
    pub fn iterations(&self) -> u64 {
        self.iters
    }

    /// Average strategy at the root for solver player 0's `hole`, aligned
    /// with the root's action list. None if the combo never got weight.
    pub fn root_strategy(&self, hole: [Card; 2]) -> Option<(Vec<AbsAction>, Vec<f64>)> {
        let node = &self.nodes[self.root()];
        if node.acts.is_empty() {
            return None;
        }
        Some((node.acts.clone(), self.root_probabilities(hole)?))
    }

    pub(crate) fn root_concrete_strategy(
        &self,
        hole: [Card; 2],
    ) -> Option<(Vec<PlayerAction>, Vec<f64>)> {
        let acts = self.concrete_root.as_ref()?;
        Some((acts.clone(), self.root_probabilities(hole)?))
    }

    fn root_probabilities(&self, hole: [Card; 2]) -> Option<Vec<f64>> {
        if hole[0] == hole[1] || hole.iter().any(|&c| c >= 52) {
            return None;
        }
        let node = &self.nodes[self.root()];
        debug_assert_eq!(node.player, 0);
        let n_acts = node.kids.len();
        let ci = combo_index(hole[0], hole[1]);
        let s = &node.strat[ci * n_acts..(ci + 1) * n_acts];
        let total: f64 = s.iter().sum();
        if !total.is_finite() || total <= 0.0 {
            return None;
        }
        Some(s.iter().map(|&x| x / total).collect())
    }

    /// One CFR pass updating player `u`. Returns counterfactual values per
    /// `u`-combo (already weighted by opponent reach and card removal).
    fn walk(
        &mut self,
        at: Kid,
        reach_own: &[f64],
        reach_opp: &[f64],
        pass: Pass,
    ) -> Option<Vec<f64>> {
        if pass.deadline.is_some_and(|limit| Instant::now() >= limit) {
            return None;
        }
        let u = pass.player;
        let ni = match at {
            Kid::End(ti) => return Some(self.terminal_values(ti, u, reach_opp)),
            Kid::Node(ni) => ni,
        };
        let n_acts = self.nodes[ni].kids.len();
        let player = self.nodes[ni].player;

        // Current strategy per combo: RM+ for the updating player and the
        // hero; logit QRE for the modeled opponent (player 1) if enabled.
        let sigma = self.node_sigma(ni, pass);

        if player == u {
            let mut vals = vec![0.0; NUM_COMBOS];
            let mut act_vals: Vec<Vec<f64>> = Vec::with_capacity(n_acts);
            for a in 0..n_acts {
                let mut own = vec![0.0; NUM_COMBOS];
                for ci in 0..NUM_COMBOS {
                    own[ci] = reach_own[ci] * sigma[ci * n_acts + a];
                }
                let kid = self.nodes[ni].kids[a];
                let v = self.walk(kid, &own, reach_opp, pass)?;
                for ci in 0..NUM_COMBOS {
                    vals[ci] += sigma[ci * n_acts + a] * v[ci];
                }
                act_vals.push(v);
            }
            // RM+ regret update and linear strategy averaging.
            let node = &mut self.nodes[ni];
            if node.fixed_response.is_some() {
                return Some(vals);
            }
            let mut pending = node.pending.as_mut().filter(|_| pass.deadline.is_some());
            for ci in 0..NUM_COMBOS {
                if ci % 128 == 0 && pass.deadline.is_some_and(|limit| Instant::now() >= limit) {
                    return None;
                }
                for (a, av) in act_vals.iter().enumerate() {
                    let idx = ci * n_acts + a;
                    let regret = (node.regret[idx] + av[ci] - vals[ci]).max(0.0);
                    let strat = node.strat[idx] + pass.weight * reach_own[ci] * sigma[idx];
                    if let Some(pending) = pending.as_deref_mut() {
                        pending.regret[idx] = regret;
                        pending.strat[idx] = strat;
                    } else {
                        node.regret[idx] = regret;
                        node.strat[idx] = strat;
                    }
                }
            }
            Some(vals)
        } else {
            // Opponent node on u's pass: weight opponent reach by their
            // strategy and sum child values.
            let mut vals = vec![0.0; NUM_COMBOS];
            for a in 0..n_acts {
                let mut opp = vec![0.0; NUM_COMBOS];
                for ci in 0..NUM_COMBOS {
                    opp[ci] = reach_opp[ci] * sigma[ci * n_acts + a];
                }
                let kid = self.nodes[ni].kids[a];
                let v = self.walk(kid, reach_own, &opp, pass)?;
                for ci in 0..NUM_COMBOS {
                    vals[ci] += v[ci];
                }
            }
            Some(vals)
        }
    }

    /// Per-combo strategy at a node: regret matching+ (or logit QRE for the
    /// modeled opponent, solver player 1).
    fn node_sigma(&self, ni: usize, pass: Pass) -> Vec<f64> {
        let node = &self.nodes[ni];
        if let Some(fixed) = &node.fixed_response {
            return fixed.clone();
        }
        let n_acts = node.kids.len();
        let mut sigma = vec![0.0; NUM_COMBOS * n_acts];
        let qre = pass.qre_lambda.filter(|_| node.player == 1);
        // In the second alternating pass, player 0 uses the regrets from
        // the first pass of this iteration even though they are still staged.
        let regret = match &node.pending {
            Some(pending) if pass.deadline.is_some() && pass.player == 1 && node.player == 0 => {
                &pending.regret
            }
            _ => &node.regret,
        };
        let mut buf = Vec::with_capacity(n_acts);
        for ci in 0..NUM_COMBOS {
            let r = &regret[ci * n_acts..(ci + 1) * n_acts];
            match qre {
                Some(l) => qre_distribution(r, l, &mut buf),
                None => {
                    buf.clear();
                    let total: f64 = r.iter().sum(); // RM+: regrets already >= 0
                    if total > 0.0 {
                        buf.extend(r.iter().map(|&x| x / total));
                    } else {
                        buf.extend(std::iter::repeat_n(1.0 / n_acts as f64, n_acts));
                    }
                }
            }
            sigma[ci * n_acts..(ci + 1) * n_acts].copy_from_slice(&buf);
        }
        sigma
    }

    /// Counterfactual values per u-combo at a terminal, given the opponent's
    /// reach vector. Card removal is exact via inclusion-exclusion.
    fn terminal_values(&self, ti: usize, u: usize, reach_opp: &[f64]) -> Vec<f64> {
        let mut total = 0.0f64;
        let mut card = [0.0f64; 52];
        for (ci, combo) in self.combos.iter().enumerate() {
            let w = reach_opp[ci];
            if w > 0.0 {
                total += w;
                card[combo[0] as usize] += w;
                card[combo[1] as usize] += w;
            }
        }

        match &self.terminals[ti] {
            Terminal::Fold { util } => {
                let mut vals = vec![0.0; NUM_COMBOS];
                for &ci in &self.sorted {
                    let ci = ci as usize;
                    let c = self.combos[ci];
                    let excl = total - card[c[0] as usize] - card[c[1] as usize] + reach_opp[ci];
                    vals[ci] = util[u] * excl;
                }
                vals
            }
            Terminal::Showdown { payoffs } => showdown_sweep_payoffs(
                &self.combos,
                &self.sorted,
                &self.rank,
                reach_opp,
                total,
                &card,
                payoffs[u],
            ),
        }
    }

    #[cfg(test)]
    fn showdown_values(
        &self,
        _u: usize,
        reach_opp: &[f64],
        total: f64,
        card: &[f64; 52],
        matched: f64,
        dead: f64,
    ) -> Vec<f64> {
        showdown_sweep(
            &self.combos,
            &self.sorted,
            &self.rank,
            reach_opp,
            total,
            card,
            matched,
            dead,
        )
    }

    #[cfg(test)]
    /// Naive O(N^2) showdown evaluation for differential testing.
    fn showdown_values_naive(&self, reach_opp: &[f64], matched: f64, dead: f64) -> Vec<f64> {
        let mut vals = vec![0.0; NUM_COMBOS];
        for &ci in &self.sorted {
            let ci = ci as usize;
            let c = self.combos[ci];
            let mut v = 0.0;
            for &oi in &self.sorted {
                let oi = oi as usize;
                if oi == ci {
                    continue;
                }
                let o = self.combos[oi];
                if o[0] == c[0] || o[0] == c[1] || o[1] == c[0] || o[1] == c[1] {
                    continue;
                }
                let w = reach_opp[oi];
                let payoff = match self.rank[ci].cmp(&self.rank[oi]) {
                    std::cmp::Ordering::Greater => matched + dead,
                    std::cmp::Ordering::Equal => dead / 2.0,
                    std::cmp::Ordering::Less => -matched,
                };
                v += w * payoff;
            }
            vals[ci] = v;
        }
        vals
    }
}

/// O(N) sorted-sweep showdown evaluation with exact card-removal blocker
/// effects via inclusion-exclusion — shared by the river and turn solvers.
/// `sorted` lists valid combo indices ascending by `rank`; `total`/`card`
/// aggregate `reach_opp` overall and per card.
#[allow(clippy::too_many_arguments)]
pub(crate) fn showdown_sweep(
    combos: &[[Card; 2]],
    sorted: &[u32],
    rank: &[u32],
    reach_opp: &[f64],
    total: f64,
    card: &[f64; 52],
    matched: f64,
    dead: f64,
) -> Vec<f64> {
    showdown_sweep_payoffs(
        combos,
        sorted,
        rank,
        reach_opp,
        total,
        card,
        legacy_showdown_payoffs(matched, dead),
    )
}

fn legacy_showdown_payoffs(matched: f64, dead: f64) -> [f64; 3] {
    [matched + dead, dead / 2.0, -matched]
}

fn showdown_sweep_payoffs(
    combos: &[[Card; 2]],
    sorted: &[u32],
    rank: &[u32],
    reach_opp: &[f64],
    total: f64,
    card: &[f64; 52],
    [win_v, tie_v, lose_v]: [f64; 3],
) -> Vec<f64> {
    let mut vals = vec![0.0; NUM_COMBOS];
    let mut below_total = 0.0f64;
    let mut below_card = [0.0f64; 52];

    let mut i = 0;
    while i < sorted.len() {
        // Group of equal rank.
        let r = rank[sorted[i] as usize];
        let mut j = i;
        let mut grp_total = 0.0f64;
        let mut grp_card = [0.0f64; 52];
        while j < sorted.len() && rank[sorted[j] as usize] == r {
            let ci = sorted[j] as usize;
            let w = reach_opp[ci];
            if w > 0.0 {
                grp_total += w;
                let c = combos[ci];
                grp_card[c[0] as usize] += w;
                grp_card[c[1] as usize] += w;
            }
            j += 1;
        }
        for &ck in &sorted[i..j] {
            let ci = ck as usize;
            let c = combos[ci];
            let (c0, c1) = (c[0] as usize, c[1] as usize);
            // Opponent combos not sharing a card with ours:
            let valid_total = total - card[c0] - card[c1] + reach_opp[ci];
            let weaker = below_total - below_card[c0] - below_card[c1];
            let tie = grp_total - grp_card[c0] - grp_card[c1] + reach_opp[ci];
            let stronger = valid_total - weaker - tie;
            vals[ci] = weaker * win_v + tie * tie_v + stronger * lose_v;
        }
        below_total += grp_total;
        for c in 0..52 {
            below_card[c] += grp_card[c];
        }
        i = j;
    }
    vals
}

// ---------------------------------------------------------------------------
// Tests (written first, TDD)
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::abstraction::AbsConfig;
    use crate::cards::{fresh_deck, parse_cards};
    use crate::engine::{HandConfig, PlayerAction};
    use rand::rngs::SmallRng;
    use rand::{Rng, SeedableRng};
    use std::time::{Duration, Instant};

    fn zoom_river(hole0: &str, hole6: &str, reverse_unseen: bool) -> Hand {
        let hole0 = parse_cards(hole0).unwrap();
        let hole6 = parse_cards(hole6).unwrap();
        let board = parse_cards("2c 7h 9s Jh 4c").unwrap();
        let known: Vec<Card> = hole0.iter().chain(&hole6).chain(&board).copied().collect();
        let mut unseen: Vec<Card> = fresh_deck()
            .into_iter()
            .filter(|c| !known.contains(c))
            .collect();
        if reverse_unseen {
            unseen.reverse();
        }
        let mut deck = fresh_deck();
        deck[..2].copy_from_slice(&hole0);
        deck[2..12].copy_from_slice(&unseen[..10]);
        deck[12..14].copy_from_slice(&hole6);
        deck[14..16].copy_from_slice(&unseen[10..12]);
        deck[16..21].copy_from_slice(&board);
        deck[21..].copy_from_slice(&unseen[12..]);
        let cfg = HandConfig {
            num_players: 8,
            ..HandConfig::default()
        };
        let rules = crate::engine::ZoomRules {
            cap_bb: 3,
            ..Default::default()
        };
        let mut stacks = [10_000; 8];
        stacks[0] = 4000;
        let mut hand = Hand::new_zoom8(&cfg, 1, deck, &stacks, &rules);
        for action in [
            PlayerAction::Fold,
            PlayerAction::RaiseTo(401),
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
        assert_eq!((hand.to_act(), hand.live_count(), hand.pot()), (6, 2, 1152));
        hand
    }

    fn zoom_fold_call(hand: &Hand) -> Vec<PlayerAction> {
        if hand.can_check() {
            vec![PlayerAction::CheckCall]
        } else {
            vec![PlayerAction::Fold, PlayerAction::CheckCall]
        }
    }

    #[test]
    fn zoom_solver_showdown_uses_odd_chip_and_exact_capped_refund_in_both_orientations() {
        let h = zoom_river("Ks Kh", "As Ah", false);
        let ranges = vec![1.0; NUM_COMBOS];
        let deadline = Instant::now() + Duration::from_secs(10);
        let check =
            RiverSolver::build_zoom(&h, [&ranges, &ranges], &zoom_fold_call, 3, deadline).unwrap();
        let mut checked = h.clone();
        checked.apply(PlayerAction::CheckCall);
        let reverse =
            RiverSolver::build_zoom(&checked, [&ranges, &ranges], &zoom_fold_call, 2, deadline)
                .unwrap();
        for (solver, seats, tie) in [
            (&check, [6, 0], [147.0, 146.0]),
            (&reverse, [0, 6], [146.0, 147.0]),
        ] {
            let mut tie_hand = zoom_river("Ad Ac", "As Ah", true);
            tie_hand.apply(PlayerAction::CheckCall);
            tie_hand.apply(PlayerAction::CheckCall);
            let actual = tie_hand.utilities();
            assert_eq!(seats.map(|p| actual[p] as f64), tie);
            for (u, (own, opp)) in [("As Ah", "Ad Ac"), ("Ad Ac", "As Ah")]
                .into_iter()
                .enumerate()
            {
                let own = parse_cards(own).unwrap();
                let opp = parse_cards(opp).unwrap();
                let mut reach = vec![0.0; NUM_COMBOS];
                reach[combo_index(opp[0], opp[1])] = 1.0;
                let v = solver.terminal_values(0, u, &reach);
                assert_eq!(v[combo_index(own[0], own[1])], tie[u]);
            }
        }

        let mut shove = h.clone();
        shove.apply(PlayerAction::RaiseTo(8000));
        assert_eq!(shove.to_act(), 0);
        let solver =
            RiverSolver::build_zoom(&shove, [&ranges, &ranges], &zoom_fold_call, 3, deadline)
                .unwrap();
        for (hole0, hole6, expected) in [
            ("Ks Kh", "As Ah", [-4000, 4050]),
            ("As Ah", "Ks Kh", [4050, -4000]),
            ("Ad Ac", "As Ah", [25, 25]),
        ] {
            let mut terminal = zoom_river(hole0, hole6, true);
            terminal.apply(PlayerAction::RaiseTo(8000));
            terminal.apply(PlayerAction::CheckCall);
            assert_eq!(terminal.rake_chips(), 300);
            assert_eq!([terminal.utilities()[0], terminal.utilities()[6]], expected);
            let holes = [terminal.hole(0), terminal.hole(6)];
            for u in 0..2 {
                let own = holes[u];
                let opp = holes[1 - u];
                let mut reach = vec![0.0; NUM_COMBOS];
                reach[combo_index(opp[0], opp[1])] = 1.0;
                let ci = combo_index(own[0], own[1]);
                assert_eq!(solver.terminal_values(0, u, &reach)[ci], [-401.0, 694.0][u]);
                assert_eq!(solver.terminal_values(1, u, &reach)[ci], expected[u] as f64);
            }
        }
    }

    #[test]
    fn zoom_solver_budget_and_concrete_strategy_depend_only_on_public_cards_and_ranges() {
        let a = zoom_river("Ks Kh", "As Ah", false);
        let b = zoom_river("As Ah", "Ks Kh", true);
        let ranges = vec![1.0; NUM_COMBOS];
        let expired = Instant::now();
        let deadline = expired + Duration::from_secs(10);
        let menu = |hand: &Hand| {
            assert_eq!(hand.board().len(), 5);
            let mut acts = zoom_fold_call(hand);
            if let Some((_, hi)) = hand.raise_bounds().filter(|_| hand.n_raises() == 0) {
                acts.push(PlayerAction::RaiseTo(8000.min(hi)));
            }
            acts
        };
        assert!(RiverSolver::build_zoom(&a, [&ranges, &ranges], &menu, 8, deadline).is_none());
        assert!(RiverSolver::build_zoom(&a, [&ranges, &ranges], &menu, 9, expired).is_none());
        let mut a = RiverSolver::build_zoom(&a, [&ranges, &ranges], &menu, 9, deadline).unwrap();
        let mut b = RiverSolver::build_zoom(&b, [&ranges, &ranges], &menu, 9, deadline).unwrap();
        let hole = parse_cards("As Ah").unwrap().try_into().unwrap();
        assert_eq!(
            a.range
                .iter()
                .map(|r| r.iter().sum::<f64>())
                .collect::<Vec<_>>(),
            vec![1081.0, 1081.0]
        );
        let [r0, r1] = a.range.clone();
        let pass = Pass {
            player: 0,
            weight: 1.0,
            qre_lambda: None,
            deadline: Some(deadline),
        };
        a.walk(Kid::Node(a.root()), &r0, &r1, pass).unwrap();
        assert_eq!(a.solve_until(20, expired), 0);
        assert!(a.root_concrete_strategy(hole).is_none());
        assert_eq!(a.solve_until(20, deadline), 20);
        b.solve(20, 10_000, None);
        let (acts, probs) = a.root_concrete_strategy(hole).unwrap();
        assert_eq!(
            acts,
            vec![PlayerAction::CheckCall, PlayerAction::RaiseTo(8000)]
        );
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(Some((acts, probs)), b.root_concrete_strategy(hole));
    }

    #[test]
    fn zoom_fixed_response_makes_a_losing_bluff_bet_only_when_opponent_folds() {
        let h = zoom_river("Ks Kh", "As Ah", false);
        let weak: [Card; 2] = parse_cards("8c 6d").unwrap().try_into().unwrap();
        let strong: [Card; 2] = parse_cards("Ad Ac").unwrap().try_into().unwrap();
        let mut ranges = [vec![0.; NUM_COMBOS], vec![0.; NUM_COMBOS]];
        ranges[0][combo_index(weak[0], weak[1])] = 1.;
        ranges[1][combo_index(strong[0], strong[1])] = 1.;
        let menu = |hand: &Hand| {
            if hand.to_act() == 6 {
                vec![PlayerAction::CheckCall, PlayerAction::RaiseTo(600)]
            } else {
                zoom_fold_call(hand)
            }
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        for (fixed, wanted) in [(PlayerAction::Fold, 1), (PlayerAction::CheckCall, 0)] {
            let response = |hand: &Hand, hole: [Card; 2], actions: &[PlayerAction]| {
                assert_eq!(hand.to_act(), 0);
                assert_eq!(
                    combo_index(hole[0], hole[1]),
                    combo_index(strong[0], strong[1])
                );
                assert_eq!(hand.hole(hand.to_act()), hole);
                actions
                    .iter()
                    .map(|&action| {
                        if actions.len() == 1 || action == fixed {
                            3.
                        } else {
                            0.
                        }
                    })
                    .collect()
            };
            let mut solver = RiverSolver::build_zoom_with_response(
                &h,
                [&ranges[0], &ranges[1]],
                &menu,
                8,
                deadline,
                Some(&response),
            )
            .unwrap();
            assert_eq!(solver.solve_until(32, deadline), 32);
            let (_, prob) = solver.root_concrete_strategy(weak).unwrap();
            assert!(prob[wanted] > 0.99, "{fixed:?}: {prob:?}");
            let Kid::Node(ni) = solver.nodes[solver.root()].kids[1] else {
                panic!("bet response is a decision node")
            };
            let ci = combo_index(strong[0], strong[1]);
            let locked = if fixed == PlayerAction::Fold {
                [1., 0.]
            } else {
                [0., 1.]
            };
            assert_eq!(solver.node_avg_sigma(ni)[ci * 2..(ci + 1) * 2], locked);
        }

        for row in [vec![f64::NAN], vec![-1.], vec![0.], vec![]] {
            let response = |_: &Hand, _: [Card; 2], _: &[PlayerAction]| row.clone();
            assert!(RiverSolver::build_zoom_with_response(
                &h,
                [&ranges[0], &ranges[1]],
                &menu,
                8,
                deadline,
                Some(&response),
            )
            .is_none());
        }
    }

    fn abs_small() -> Abstraction {
        Abstraction::new(AbsConfig {
            postflop_buckets: 6,
            equity_rollouts: 40,
            cache_cap: 100_000,
            ..AbsConfig::default()
        })
    }

    /// Heads-up hand (board Qs Js Ts 3h 4d) checked to p1's river decision:
    /// p0 limps, BB checks, flop and turn check through. p1 is to act on the
    /// river (non-button acts first postflop).
    fn river_p1_to_act() -> (Hand, Abstraction) {
        let front = parse_cards("As Ks 2c 7d Qs Js Ts 3h 4d").unwrap();
        let mut deck = fresh_deck();
        let mut used = [false; 52];
        for (i, &c) in front.iter().enumerate() {
            deck[i] = c;
            used[c as usize] = true;
        }
        let mut idx = front.len();
        for c in 0..52u8 {
            if !used[c as usize] {
                deck[idx] = c;
                idx += 1;
            }
        }
        let cfg = HandConfig {
            num_players: 2,
            stack: 2_000,
            sb: 50,
            bb: 100,
        };
        let mut h = Hand::new(&cfg, 0, deck);
        h.apply(PlayerAction::CheckCall); // p0 limps
        h.apply(PlayerAction::CheckCall); // p1 checks the option
        for _ in 0..2 {
            h.apply(PlayerAction::CheckCall); // p1 checks flop/turn
            h.apply(PlayerAction::CheckCall); // p0 checks behind
        }
        assert_eq!(h.street(), crate::engine::Street::River);
        assert_eq!(h.to_act(), 1);
        (h, abs_small())
    }

    /// p1 checks the river; p0 to act with the full betting tree ahead.
    fn river_checked_to_p0() -> (Hand, Abstraction) {
        let (mut h, abs) = river_p1_to_act();
        h.apply(PlayerAction::CheckCall);
        assert_eq!(h.to_act(), 0);
        (h, abs)
    }

    /// p1 shoves the river; p0 faces an all-in with only fold/call.
    fn river_facing_shove() -> (Hand, Abstraction) {
        let (mut h, abs) = river_p1_to_act();
        let (_, hi) = h.raise_bounds().unwrap();
        h.apply(PlayerAction::RaiseTo(hi));
        assert_eq!(h.to_act(), 0);
        (h, abs)
    }

    #[test]
    fn showdown_sweep_matches_naive() {
        let (h, abs) = river_facing_shove();
        let uni = vec![1.0; NUM_COMBOS];
        let solver = RiverSolver::build(&h, &abs, [&uni, &uni]).unwrap();

        let mut rng = SmallRng::seed_from_u64(55);
        for _ in 0..3 {
            let reach: Vec<f64> = (0..NUM_COMBOS)
                .map(|_| {
                    if rng.random::<f64>() < 0.3 {
                        0.0
                    } else {
                        rng.random::<f64>()
                    }
                })
                .collect();
            let (matched, dead) = (1900.0, 0.0);
            let mut total = 0.0;
            let mut card = [0.0f64; 52];
            for (ci, c) in solver.combos.iter().enumerate() {
                let w = if solver.rank[ci] > 0 { reach[ci] } else { 0.0 };
                if w > 0.0 {
                    total += w;
                    card[c[0] as usize] += w;
                    card[c[1] as usize] += w;
                }
            }
            let masked: Vec<f64> = (0..NUM_COMBOS)
                .map(|ci| if solver.rank[ci] > 0 { reach[ci] } else { 0.0 })
                .collect();
            let fast = solver.showdown_values(0, &masked, total, &card, matched, dead);
            let naive = solver.showdown_values_naive(&masked, matched, dead);
            for &ci in &solver.sorted {
                let ci = ci as usize;
                assert!(
                    (fast[ci] - naive[ci]).abs() < 1e-6 * (1.0 + naive[ci].abs()),
                    "combo {ci}: fast {} vs naive {}",
                    fast[ci],
                    naive[ci]
                );
            }
        }
    }

    /// Facing a river shove with the stone-cold nuts, the solved strategy
    /// must call; with the worst hands it must mostly fold.
    #[test]
    fn nuts_call_and_air_folds_facing_shove() {
        let (h, abs) = river_facing_shove();
        let uni = vec![1.0; NUM_COMBOS];
        let mut solver = RiverSolver::build(&h, &abs, [&uni, &uni]).unwrap();
        solver.solve(400, 10_000, None);
        assert!(solver.iterations() >= 100, "must complete iterations");

        // Board Qs Js Ts 3h 4d. Holding Ks blocks the royal, so Ks 9s (a
        // king-high straight flush) is the effective nuts — and we can query
        // ANY combo, that's the point of range-vector solving.
        let nuts = parse_cards("Ks 9s").unwrap();
        let (acts, s) = solver.root_strategy([nuts[0], nuts[1]]).unwrap();
        assert_eq!(acts[0], AbsAction::Fold);
        assert!(
            s[1] > 0.95,
            "nuts must call the shove, got {:?} for {:?}",
            s,
            acts
        );

        let air = parse_cards("2d 6h").unwrap(); // six-high, no pair
        let (_, s_air) = solver.root_strategy([air[0], air[1]]).unwrap();
        assert!(
            s_air[0] > 0.7,
            "worthless hand should usually fold, got {:?}",
            s_air
        );
    }

    /// Strategies are proper distributions for every valid combo at the root.
    #[test]
    fn root_strategies_are_normalized() {
        let (h, abs) = river_facing_shove();
        let uni = vec![1.0; NUM_COMBOS];
        let mut solver = RiverSolver::build(&h, &abs, [&uni, &uni]).unwrap();
        solver.solve(50, 5_000, None);
        let mut checked = 0;
        for &ci in solver.sorted.clone().iter().step_by(37) {
            let c = solver.combos[ci as usize];
            if let Some((_, s)) = solver.root_strategy(c) {
                assert!((s.iter().sum::<f64>() - 1.0).abs() < 1e-9);
                assert!(s.iter().all(|&p| (0.0..=1.0).contains(&p)));
                checked += 1;
            }
        }
        assert!(checked > 10);
    }

    /// Adaptive staging: a decision that is already pure after the probe
    /// (the nuts facing a shove) exits early on a fraction of the iteration
    /// budget; with an unreachable purity threshold it must run the full
    /// budget instead.
    #[test]
    fn adaptive_solve_exits_early_only_when_pure() {
        let (h, abs) = river_facing_shove();
        let uni = vec![1.0; NUM_COMBOS];
        let nuts = parse_cards("Ks 9s").unwrap();

        let mut quick = RiverSolver::build(&h, &abs, [&uni, &uni]).unwrap();
        let early = quick.solve_adaptive(400, 60_000, None, [nuts[0], nuts[1]], 0.97);
        assert!(early, "nuts facing a shove must be settled by the probe");
        assert!(
            quick.iterations() < 100,
            "early exit must not burn the budget, used {}",
            quick.iterations()
        );

        let mut full = RiverSolver::build(&h, &abs, [&uni, &uni]).unwrap();
        let early = full.solve_adaptive(400, 60_000, None, [nuts[0], nuts[1]], 1.01);
        assert!(!early, "impossible threshold can never exit early");
        assert_eq!(full.iterations(), 400, "must run the full budget");
        // Same action either way.
        let (_, s) = quick.root_strategy([nuts[0], nuts[1]]).unwrap();
        assert!(s[1] > 0.9, "probe solve already calls: {s:?}");
    }

    /// lambda = 0 models a uniform-random opponent (folds to bets far too
    /// often, calls with anything). The hero's exploit response must bet the
    /// river dramatically more than the equilibrium strategy does.
    #[test]
    fn qre_lambda_changes_hero_response() {
        let (h, abs) = river_checked_to_p0();
        let uni = vec![1.0; NUM_COMBOS];

        let mut nash = RiverSolver::build(&h, &abs, [&uni, &uni]).unwrap();
        nash.solve(200, 20_000, None);
        let mut exploit = RiverSolver::build(&h, &abs, [&uni, &uni]).unwrap();
        exploit.solve(200, 20_000, Some(0.0));

        // Range-weighted frequency of betting (any non-check action) at root.
        let bet_freq = |s: &RiverSolver| {
            let (mut bet, mut total) = (0.0, 0.0);
            for &ci in &s.sorted {
                let combo = s.combos[ci as usize];
                if let Some((acts, probs)) = s.root_strategy(combo) {
                    for (a, p) in acts.iter().zip(&probs) {
                        if !matches!(a, AbsAction::CheckCall) {
                            bet += *p;
                        }
                    }
                    total += 1.0;
                }
            }
            bet / total
        };
        let (f_nash, f_exp) = (bet_freq(&nash), bet_freq(&exploit));
        assert!(
            f_exp > f_nash + 0.1,
            "vs a uniform-random opponent the hero must bet much more: \
             nash {f_nash:.3} exploit {f_exp:.3}"
        );
    }
}
