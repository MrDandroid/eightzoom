//! Independent eight-seat no-limit cash blueprint on a finite betting menu.
//!
//! Self-play uses the complete production deal/settlement. The key compresses
//! public board texture and each earlier private card observation into
//! street buckets, and retains the entire abstract betting sequence. This
//! recalls earlier abstract observations and own actions, not exact cards
//! or off-tree raise sizes. It is a lossy approximation of the full game.

#[path = "compact_blueprint.rs"]
pub(crate) mod compact;

pub(crate) use crate::blueprint_mccfr::Algorithm;
use crate::blueprint_mccfr::{self as core, Clock, Game, Table};
use crate::cards::{fresh_deck, rank, suit, Card};
use crate::engine::{Hand, HandConfig, PlayerAction, Street, ZoomRules};
use crate::zoom8::BB;
use crate::zoom8mix::{self, Fees};
use rand::{rngs::SmallRng, seq::SliceRandom, SeedableRng};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

const SEATS: usize = 8;
const VERSION: u32 = 1;
const CHECKPOINT: &[u8; 8] = b"Z8BPCHK1";
const POLICY: &[u8; 8] = b"Z8BPPOL1";
const MAX_FILE_BYTES: u64 = 3 * 1024 * 1024 * 1024;
const MAX_FILE_NODES: usize = 10_000_000;
pub(crate) const ACTION_NAMES: [&str; 13] = [
    "fold",
    "check_call",
    "min_raise",
    "jam",
    "open_0",
    "open_1",
    "preflop_raise_0",
    "preflop_raise_1",
    "preflop_raise_2",
    "postflop_raise_0",
    "postflop_raise_1",
    "postflop_raise_2",
    "postflop_raise_3",
];
const FOLD: u16 = 0;
const CHECK_CALL: u16 = 1;
const MIN_RAISE: u16 = 2;
const JAM: u16 = 3;
const OPEN_START: u16 = 4;
const PREFLOP_START: u16 = 6;
const POSTFLOP_START: u16 = 9;
const OFF_TREE: u16 = ACTION_NAMES.len() as u16;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Profile {
    pub(crate) stacks: [u32; SEATS],
    pub(crate) sb: u32,
    pub(crate) bb: u32,
    pub(crate) rake_bps: u32,
    pub(crate) cap_bb: u32,
    pub(crate) rake_preflop: bool,
    pub(crate) max_raises: [u8; 4],
    pub(crate) preflop_open_bb: [u32; 2],
    pub(crate) preflop_raise_multipliers: [[u32; 2]; 3],
    pub(crate) postflop_fractions: [[u32; 2]; 4],
}

impl Default for Profile {
    fn default() -> Self {
        let fees = Fees::default();
        Self {
            stacks: [100 * BB; SEATS],
            sb: BB / 2,
            bb: BB,
            rake_bps: fees.rake_bps,
            cap_bb: fees.cap_bb,
            rake_preflop: fees.rake_preflop,
            max_raises: [3, 2, 2, 2],
            preflop_open_bb: [4, 5],
            preflop_raise_multipliers: [[2, 1], [5, 2], [3, 1]],
            postflop_fractions: [[1, 3], [1, 2], [3, 4], [1, 1]],
        }
    }
}

impl Profile {
    pub(crate) fn validate(&self) -> Result<(), String> {
        let miss = |text: &str| Err(format!("invalid blueprint profile: {text}"));
        if self.sb == 0
            || self.sb.checked_mul(2) != Some(self.bb)
            || self.bb.checked_mul(2).is_none()
        {
            return miss("SB must be half the BB; the engine fixes the straddle to two BB");
        }
        if self.rake_bps > 10_000 || self.cap_bb > 1_000_000 {
            return miss("rake must be at most 10,000 bps and cap at most 1,000,000 BB");
        }
        if self.stacks.iter().any(|&n| n == 0)
            || self.stacks.iter().map(|&x| u64::from(x)).sum::<u64>() > u64::from(u32::MAX) / 2
        {
            return miss(
                "all eight stacks must be positive and their sum must fit the chip domain",
            );
        }
        if self.max_raises.iter().any(|&x| x > 8)
            || self
                .preflop_open_bb
                .iter()
                .any(|&n| !(1..=100).contains(&n))
            || self
                .preflop_raise_multipliers
                .iter()
                .chain(&self.postflop_fractions)
                .any(|&[a, b]| a == 0 || b == 0 || a > 100 || b > 100)
        {
            return miss("invalid raise cap, open size, or sizing fraction");
        }
        Ok(())
    }

    fn fees(&self) -> Fees {
        Fees {
            rake_bps: self.rake_bps,
            cap_bb: self.cap_bb,
            rake_preflop: self.rake_preflop,
        }
    }

    fn rules(&self) -> ZoomRules {
        ZoomRules {
            rake_bps: self.rake_bps,
            cap_bb: self.cap_bb,
            rake_preflop: self.rake_preflop,
        }
    }

    /// Replays start from these profile stacks, indexed by position before
    /// posting. The public-state lookup reconstructs commitments from that
    /// start and the action prefix. A caller evaluating different starting
    /// depths must construct that alternate hand explicitly and treat its
    /// resulting lookup coverage as out of profile.
    pub(crate) fn deal(&self, deck: [Card; 52], button: usize) -> Hand {
        let stacks = std::array::from_fn(|seat| self.stacks[position(seat, button)]);
        if self.bb == BB {
            return zoom8mix::deal(deck, &stacks, &self.fees(), button);
        }
        let config = HandConfig {
            num_players: SEATS,
            stack: stacks[0],
            sb: self.sb,
            bb: self.bb,
        };
        Hand::new_zoom8(&config, button, deck, &stacks, &self.rules())
    }

    pub(crate) fn menu(&self, hand: &Hand) -> Vec<PlayerAction> {
        self.concrete_menu(hand)
            .into_iter()
            .map(|(_, a)| a)
            .collect()
    }

    fn concrete_menu(&self, hand: &Hand) -> Vec<(u16, PlayerAction)> {
        if hand.is_terminal() {
            return Vec::new();
        }
        let mut menu = Vec::with_capacity(8);
        if !hand.can_check() {
            menu.push((FOLD, PlayerAction::Fold));
        }
        menu.push((CHECK_CALL, PlayerAction::CheckCall));
        if hand.n_raises() >= self.max_raises[hand.street() as usize] {
            return menu;
        }
        let Some((lo, hi)) = hand.raise_bounds() else {
            return menu;
        };
        let mut offer = |id, chips: u64| {
            let chips = chips.clamp(u64::from(lo), u64::from(hi)) as u32;
            if chips < hi && !menu.iter().any(|&(_, a)| a == PlayerAction::RaiseTo(chips)) {
                menu.push((id, PlayerAction::RaiseTo(chips)));
            }
        };
        let current = u64::from(hand.current_bet());
        if hand.street() == Street::Preflop && hand.n_raises() == 0 {
            for (i, &size) in self.preflop_open_bb.iter().enumerate() {
                offer(
                    OPEN_START + i as u16,
                    u64::from(size) * u64::from(hand.big_blind()),
                );
            }
        } else if hand.street() == Street::Preflop {
            for (i, &size) in self.preflop_raise_multipliers.iter().enumerate() {
                offer(PREFLOP_START + i as u16, fraction(current, size));
            }
        } else {
            let after_call =
                u64::from(hand.pot()) + u64::from(hand.to_call().min(hand.stack(hand.to_act())));
            for (i, &size) in self.postflop_fractions.iter().enumerate() {
                offer(
                    POSTFLOP_START + i as u16,
                    current + fraction(after_call, size),
                );
            }
        }
        offer(MIN_RAISE, u64::from(lo));
        menu.push((JAM, PlayerAction::RaiseTo(hi)));
        menu.sort_unstable_by_key(|&(id, _)| id);
        menu
    }

    fn action(&self, hand: &Hand, id: u16) -> PlayerAction {
        match id {
            FOLD => PlayerAction::Fold,
            CHECK_CALL => PlayerAction::CheckCall,
            id => {
                let (lo, hi) = hand.raise_bounds().expect("sampled raise is legal");
                let current = u64::from(hand.current_bet());
                let chips = match id {
                    MIN_RAISE => u64::from(lo),
                    JAM => u64::from(hi),
                    OPEN_START..=5 => {
                        u64::from(self.preflop_open_bb[(id - OPEN_START) as usize])
                            * u64::from(hand.big_blind())
                    }
                    PREFLOP_START..=8 => fraction(
                        current,
                        self.preflop_raise_multipliers[(id - PREFLOP_START) as usize],
                    ),
                    POSTFLOP_START..=12 => {
                        let after_call = u64::from(hand.pot())
                            + u64::from(hand.to_call().min(hand.stack(hand.to_act())));
                        current
                            + fraction(
                                after_call,
                                self.postflop_fractions[(id - POSTFLOP_START) as usize],
                            )
                    }
                    _ => unreachable!("unknown action ID"),
                };
                PlayerAction::RaiseTo(chips.clamp(u64::from(lo), u64::from(hi)) as u32)
            }
        }
    }
}

fn fraction(amount: u64, [num, den]: [u32; 2]) -> u64 {
    amount * u64::from(num) / u64::from(den)
}

fn position(seat: usize, button: usize) -> usize {
    (seat + SEATS - button) % SEATS
}

/// Public abstract action recall. The 128-bit rolling identity includes
/// every ordered actor/action/street token, including forced checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct History([u64; 2]);

impl Default for History {
    fn default() -> Self {
        Self([0x56ff_4695_a812_e32e, 0x98af_499b_9acd_07a2])
    }
}

impl History {
    pub(crate) fn record(&mut self, profile: &Profile, before: &Hand, action: PlayerAction) {
        if before.is_terminal() {
            return;
        }
        let id = match action {
            PlayerAction::Fold if before.can_check() => CHECK_CALL,
            PlayerAction::Fold => FOLD,
            PlayerAction::CheckCall => CHECK_CALL,
            PlayerAction::RaiseTo(chips) => profile
                .concrete_menu(before)
                .into_iter()
                .filter_map(|(id, a)| match a {
                    PlayerAction::RaiseTo(to) => Some((chips.abs_diff(to), id)),
                    _ => None,
                })
                .min()
                .map_or(OFF_TREE, |(_, id)| id),
        };
        self.record_id(before, id);
    }

    fn record_id(&mut self, before: &Hand, id: u16) {
        let actor = position(before.to_act(), before.button()) as u64;
        let token = u64::from(id)
            | (actor << 8)
            | ((before.street() as u64) << 11)
            | (u64::from(before.can_check()) << 13);
        self.0[0] = core::mix(self.0[0] ^ token ^ 0x19d9_b56b_97b7_0bf1);
        self.0[1] = core::mix(self.0[1] ^ token ^ 0xc8e2_ba38_567b_31ff);
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
pub(crate) struct Key {
    history: [u64; 2],
    private: u32,
    public_board: u32,
    geometry: u32,
    actions: u16,
    street: u8,
    position: u8,
}

fn straight_windows() -> impl Iterator<Item = u16> {
    std::iter::once((1 << 12) | 15).chain((0..=8).map(|i| 31 << i))
}

#[derive(Default)]
struct Shape {
    ranks: [u8; 13],
    suits: [u8; 4],
    mask: u16,
}

impl Shape {
    fn add(&mut self, card: Card) {
        let r = rank(card);
        self.ranks[r as usize] += 1;
        self.suits[suit(card) as usize] += 1;
        self.mask |= 1 << r;
    }

    fn category(&self) -> u8 {
        let mut pairs = 0;
        let mut trips = 0;
        for &n in &self.ranks {
            match n {
                4 => return 7,
                3 => trips += 1,
                2 => pairs += 1,
                _ => (),
            }
        }
        if trips > 1 || (trips > 0 && pairs > 0) {
            6
        } else if self.suits.iter().any(|&n| n == 5 || n > 5) {
            5
        } else if straight_windows().any(|w| self.mask & w == w) {
            4
        } else if trips > 0 {
            3
        } else {
            pairs.min(2)
        }
    }

    fn texture(&self) -> u8 {
        let paired = self.ranks.iter().any(|&n| n >= 2);
        let suit_count = self
            .suits
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        let near_straight = straight_windows().any(|w| (w & self.mask).count_ones() >= 3);
        let high = self.ranks.iter().rposition(|&n| n > 0).unwrap_or(0);
        u8::from(paired)
            | (suit_count << 1)
            | (u8::from(near_straight) << 4)
            | ((high as u8 / 4) << 5)
    }
}

fn preflop_bucket(hole: [Card; 2]) -> u8 {
    let high = rank(hole[0]).max(rank(hole[1]));
    let low = rank(hole[0]).min(rank(hole[1]));
    if high == low {
        return 20 + high / 3;
    }
    let suited = u8::from(suit(hole[0]) == suit(hole[1]));
    let value = 3 * high + low + 4 * u8::from(high - low <= 2);
    (value / 6).min(9) * 2 + suited
}

fn postflop_bucket(hole: [Card; 2], board: &[Card]) -> (u8, u8) {
    let mut shape = Shape::default();
    for &c in board {
        shape.add(c);
    }
    let texture = shape.texture();
    let board_made = shape.category();
    let board_rank = shape.ranks;
    let board_mask = shape.mask;
    let board_suits = shape.suits;
    for c in hole {
        shape.add(c);
    }
    let made = shape.category();
    let top = board_rank.iter().rposition(|&n| n > 0).unwrap_or(0) as u8;
    let high_hole = rank(hole[0]).max(rank(hole[1]));
    let improved = made > board_made;
    let draw = board.len() < 5
        && (shape
            .suits
            .iter()
            .zip(board_suits)
            .any(|(&n, b)| n == 4 && b < 4)
            || straight_windows()
                .any(|w| (w & shape.mask).count_ones() == 4 && (w & board_mask).count_ones() < 4));
    let bucket = if improved && made >= 2 {
        9 + made
    } else if improved && made == 1 {
        let pair = shape.ranks.iter().rposition(|&n| n == 2).unwrap_or(0) as u8;
        let over = board_rank[pair as usize + 1..]
            .iter()
            .filter(|&&n| n > 0)
            .count();
        [9, 7, 5][over.min(2)] + u8::from(draw)
    } else if draw {
        3 + u8::from(high_hole >= top)
    } else if board_made >= 2 && hole.iter().any(|&c| board_rank[rank(c) as usize] > 0) {
        5
    } else {
        u8::from(high_hole >= 11) + u8::from(high_hole > top)
    };
    (bucket, texture)
}

fn bin(value: u32, thresholds: &[u32]) -> u32 {
    thresholds.partition_point(|&x| x <= value) as u32
}

fn key(hand: &Hand, history: History, actions: &[u16]) -> Key {
    let hole = hand.hole(hand.to_act());
    let mut private = u32::from(preflop_bucket(hole));
    let board = hand.board();
    let mut public_board = 0;
    for n in 3..=board.len() {
        let (bucket, texture) = postflop_bucket(hole, &board[..n]);
        private |= u32::from(bucket) << ((n - 2) * 8);
        public_board |= u32::from(texture) << ((n - 2) * 8);
    }
    let mut live = 0u32;
    let mut all_in = 0u32;
    let mut largest_opponent = 0;
    for p in 0..SEATS {
        if !hand.folded(p) {
            let index = position(p, hand.button());
            live |= 1 << index;
            all_in |= u32::from(hand.all_in(p)) << index;
            if p != hand.to_act() {
                largest_opponent = largest_opponent.max(hand.stack(p));
            }
        }
    }
    let bb = hand.big_blind();
    let pot = bin(hand.pot() / bb, &[4, 8, 16, 32, 64, 128, 256, 512]);
    let effective = bin(
        hand.stack(hand.to_act()).min(largest_opponent) / bb,
        &[1, 5, 15, 30, 60, 100, 175, 250],
    );
    let price = bin(
        hand.to_call().saturating_mul(16) / hand.pot().max(1),
        &[1, 2, 4, 6, 8, 12, 16],
    );
    Key {
        history: history.0,
        private,
        public_board,
        geometry: live | all_in << 8 | pot << 16 | effective << 20 | price << 24,
        actions: actions.iter().fold(0, |mask, &id| mask | (1 << id)),
        street: hand.street() as u8,
        position: position(hand.to_act(), hand.button()) as u8,
    }
}

#[derive(Clone)]
pub(crate) struct Deal {
    hand: Hand,
    history: History,
}

impl Game for Profile {
    type State = Deal;
    type Key = Key;

    fn root(&self, seed: u64) -> Deal {
        let mut deck = fresh_deck();
        deck.shuffle(&mut SmallRng::seed_from_u64(seed));
        Deal {
            hand: self.deal(deck, 0),
            history: History::default(),
        }
    }

    fn players(&self) -> usize {
        SEATS
    }

    fn player(&self, state: &Deal) -> Option<usize> {
        (!state.hand.is_terminal()).then(|| state.hand.to_act())
    }

    fn actions(&self, state: &Deal) -> Vec<u16> {
        self.concrete_menu(&state.hand)
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    }

    fn apply(&self, state: &mut Deal, action: u16) {
        let concrete = self.action(&state.hand, action);
        state.history.record_id(&state.hand, action);
        state.hand.apply(concrete);
    }

    fn payoff(&self, state: &Deal, player: usize) -> f64 {
        state.hand.utilities()[player] as f64 / f64::from(self.bb)
    }

    fn key(&self, state: &Deal) -> Key {
        key(&state.hand, state.history, &self.actions(state))
    }

    fn key_for_actions(&self, state: &Deal, actions: &[u16]) -> Key {
        key(&state.hand, state.history, actions)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TrainLimits {
    pub(crate) traversals: u64,
    pub(crate) max_nodes: usize,
    pub(crate) deadline: Option<Instant>,
}

#[derive(Clone, Default, Deserialize, Serialize)]
struct Counters {
    traversers: [u64; SEATS],
    regret_visits: u64,
    average_visits: u64,
    terminal_visits: u64,
    external_decisions: u64,
}

impl Counters {
    fn add(&mut self, step: core::Step) {
        self.traversers[step.traverser] = self.traversers[step.traverser].saturating_add(1);
        self.regret_visits = self.regret_visits.saturating_add(step.regret_visits);
        self.average_visits = self.average_visits.saturating_add(step.average_visits);
        self.terminal_visits = self.terminal_visits.saturating_add(step.terminal_visits);
        self.external_decisions = self
            .external_decisions
            .saturating_add(step.external_decisions);
    }
}

#[derive(Serialize)]
pub(crate) struct TrainSummary {
    pub(crate) requested: u64,
    pub(crate) completed: u64,
    pub(crate) total_completed: u64,
    pub(crate) nodes: usize,
    pub(crate) stop: Option<core::Stop>,
    pub(crate) elapsed_seconds: f64,
    pub(crate) traversals_per_second: f64,
    pub(crate) traversers: [u64; SEATS],
    pub(crate) regret_visits: u64,
    pub(crate) average_visits: u64,
    pub(crate) terminal_visits: u64,
    pub(crate) external_decisions: u64,
}

#[derive(Clone, Serialize, Deserialize)]
struct Identity {
    version: u32,
    profile: Profile,
    algorithm: Algorithm,
    clock: Clock,
    counters: Counters,
}

#[derive(Default, Serialize)]
struct Coverage {
    by_street: [u64; 4],
    by_seat: [u64; SEATS],
    by_action_id: [u64; ACTION_NAMES.len()],
    actions: u64,
    average_nodes: u64,
    average_by_street: [u64; 4],
    average_by_seat: [u64; SEATS],
    street_diagnostics: [StreetDiagnostics; 4],
}

#[derive(Default, Serialize)]
struct Visits {
    total: u64,
    visited_rows: u64,
    repeated_rows: u64,
    max_per_row: u64,
}

impl Visits {
    fn record(&mut self, visits: u64) {
        self.total += visits;
        self.visited_rows += u64::from(visits > 0);
        self.repeated_rows += u64::from(visits >= 2);
        self.max_per_row = self.max_per_row.max(visits);
    }
}

#[derive(Default, Serialize)]
struct StreetDiagnostics {
    average_visits: Visits,
    regret_visits: Option<Visits>,
    rows_with_average_and_regret: Option<u64>,
    zero_average_rows: u64,
    uniform_multi_action_average_rows: u64,
    forced_action_rows: u64,
}

impl Coverage {
    fn for_checkpoint() -> Self {
        let mut coverage = Self::default();
        for stage in &mut coverage.street_diagnostics {
            stage.regret_visits = Some(Visits::default());
            stage.rows_with_average_and_regret = Some(0);
        }
        coverage
    }

    fn record(
        &mut self,
        key: &Key,
        acts: &[u16],
        average: Option<&[f64]>,
        average_visits: u64,
        regret_visits: Option<u64>,
    ) {
        let street = usize::from(key.street);
        self.by_street[street] += 1;
        self.by_seat[usize::from(key.position)] += 1;
        self.actions += acts.len() as u64;
        for &act in acts {
            self.by_action_id[usize::from(act)] += 1;
        }
        let stage = &mut self.street_diagnostics[street];
        stage.average_visits.record(average_visits);
        stage.forced_action_rows += u64::from(acts.len() == 1);
        if let Some(n) = regret_visits {
            stage.regret_visits.as_mut().unwrap().record(n);
            *stage.rows_with_average_and_regret.as_mut().unwrap() +=
                u64::from(average.is_some() && n > 0);
        }
        if let Some(average) = average {
            self.average_nodes += 1;
            self.average_by_street[street] += 1;
            self.average_by_seat[usize::from(key.position)] += 1;
            let uniform = 1. / acts.len() as f64;
            stage.uniform_multi_action_average_rows +=
                u64::from(acts.len() > 1 && average.iter().all(|&p| (p - uniform).abs() <= 1e-12));
        } else {
            stage.zero_average_rows += 1;
        }
    }
}

#[derive(Default, Serialize)]
struct RegretMagnitude {
    positive_l1: f64,
    negative_l1: f64,
    max_absolute: f64,
}

impl RegretMagnitude {
    fn record(&mut self, value: f64) {
        self.positive_l1 += value.max(0.);
        self.negative_l1 += (-value).max(0.);
        self.max_absolute = self.max_absolute.max(value.abs());
    }
}

#[derive(Default, Serialize)]
struct Regrets {
    positive: u64,
    negative: u64,
    zero: u64,
    nodes_with_updates: u64,
    mean_current_vs_average_tv: f64,
    magnitudes: RegretMagnitude,
    magnitudes_by_street: [RegretMagnitude; 4],
}

#[derive(Serialize)]
pub(crate) struct Inspection<'a> {
    kind: &'static str,
    profile: &'a Profile,
    algorithm: Algorithm,
    seed: u64,
    completed: u64,
    nodes: usize,
    action_ids: [&'static str; ACTION_NAMES.len()],
    coverage: Coverage,
    counters: &'a Counters,
    regrets: Option<Regrets>,
}

fn inspect<'a>(
    kind: &'static str,
    id: &'a Identity,
    nodes: usize,
    coverage: Coverage,
    regrets: Option<Regrets>,
) -> Inspection<'a> {
    Inspection {
        kind,
        profile: &id.profile,
        algorithm: id.algorithm,
        seed: id.clock.seed(),
        completed: id.clock.completed(),
        nodes,
        action_ids: ACTION_NAMES,
        coverage,
        counters: &id.counters,
        regrets,
    }
}

pub(crate) struct Training {
    id: Identity,
    table: Table<Key>,
}

impl Training {
    pub(crate) fn new(profile: Profile, seed: u64, algorithm: Algorithm) -> Result<Self, String> {
        profile.validate()?;
        Ok(Self {
            id: Identity {
                version: VERSION,
                profile,
                algorithm,
                clock: Clock::new(seed),
                counters: Counters::default(),
            },
            table: Table::default(),
        })
    }

    pub(crate) fn completed(&self) -> u64 {
        self.id.clock.completed()
    }
    pub(crate) fn nodes(&self) -> usize {
        self.table.len()
    }
    pub(crate) fn seed(&self) -> u64 {
        self.id.clock.seed()
    }
    pub(crate) fn algorithm(&self) -> Algorithm {
        self.id.algorithm
    }
    pub(crate) fn profile(&self) -> &Profile {
        &self.id.profile
    }

    pub(crate) fn train(&mut self, limits: TrainLimits) -> TrainSummary {
        let start = Instant::now();
        let mut stop = None;
        let mut completed = 0;
        let mut counters = Counters::default();
        let actual_limits = core::Limits {
            max_nodes: limits.max_nodes.min(MAX_FILE_NODES),
            deadline: limits.deadline,
        };
        for _ in 0..limits.traversals {
            match core::step(
                &self.id.profile,
                &mut self.table,
                &mut self.id.clock,
                self.id.algorithm,
                actual_limits,
            ) {
                Ok(step) => {
                    self.id.counters.add(step);
                    counters.add(step);
                    completed += 1;
                }
                Err(reason) => {
                    stop = Some(reason);
                    break;
                }
            }
        }
        let seconds = start.elapsed().as_secs_f64();
        TrainSummary {
            requested: limits.traversals,
            completed,
            total_completed: self.completed(),
            nodes: self.nodes(),
            stop,
            elapsed_seconds: seconds,
            traversals_per_second: completed as f64 / seconds.max(f64::EPSILON),
            traversers: counters.traversers,
            regret_visits: counters.regret_visits,
            average_visits: counters.average_visits,
            terminal_visits: counters.terminal_visits,
            external_decisions: counters.external_decisions,
        }
    }

    pub(crate) fn inspect(&self) -> Inspection<'_> {
        let mut coverage = Coverage::for_checkpoint();
        let mut regrets = Regrets::default();
        for (key, row) in &self.table.rows {
            let average = core::normalized(&row.strategy_sum);
            coverage.record(
                key,
                &row.actions,
                average.as_deref(),
                row.average_visits,
                Some(row.regret_visits),
            );
            for &r in &row.regrets {
                regrets.magnitudes.record(r);
                regrets.magnitudes_by_street[usize::from(key.street)].record(r);
                if r > 0. {
                    regrets.positive += 1;
                } else if r < 0. {
                    regrets.negative += 1;
                } else {
                    regrets.zero += 1;
                }
            }
            regrets.nodes_with_updates += u64::from(row.regret_visits > 0);
            if let Some(average) = average {
                let current = core::regret_matching(&row.regrets);
                regrets.mean_current_vs_average_tv += average
                    .iter()
                    .zip(current)
                    .map(|(&a, b)| (a - b).abs())
                    .sum::<f64>()
                    * 0.5;
            }
        }
        regrets.mean_current_vs_average_tv /= coverage.average_nodes.max(1) as f64;
        inspect(
            "checkpoint",
            &self.id,
            self.nodes(),
            coverage,
            Some(regrets),
        )
    }

    pub(crate) fn save(&self, path: &Path) -> Result<(), String> {
        write_artifact(path, CHECKPOINT, &self.id, |out| {
            encode(out, &(self.nodes() as u64))?;
            for (key, row) in &self.table.rows {
                encode(out, key)?;
                encode(out, row)?;
            }
            Ok(())
        })
    }

    pub(crate) fn load(path: &Path, expected: &Profile) -> Result<Self, String> {
        let (id, mut file, n) = open_artifact(path, CHECKPOINT, expected)?;
        let mut table = Table::default();
        for _ in 0..n {
            let row_key: Key = decode(&mut file)?;
            let row: core::Row = decode(&mut file)?;
            validate_row(&row_key, &row.actions, &row.strategy_sum)?;
            if row.regrets.len() != row.actions.len()
                || row.regrets.iter().any(|x| !x.is_finite())
                || (id.algorithm == Algorithm::CfrPlus && row.regrets.iter().any(|&x| x < 0.))
                || table.rows.insert(row_key, row).is_some()
            {
                return Err("invalid or duplicated checkpoint row".into());
            }
        }
        require_eof(&mut file)?;
        Ok(Self { id, table })
    }

    pub(crate) fn export(&self, path: &Path) -> Result<(), String> {
        write_artifact(path, POLICY, &self.id, |out| {
            let count = self
                .table
                .rows
                .values()
                .filter(|row| row.average_visits > 0)
                .count();
            encode(out, &(count as u64))?;
            for (key, row) in self
                .table
                .rows
                .iter()
                .filter(|(_, row)| row.average_visits > 0)
            {
                let probabilities =
                    core::normalized(&row.strategy_sum).ok_or("invalid sampled average")?;
                encode(out, key)?;
                encode(
                    out,
                    &PolicyRow {
                        actions: row.actions.clone(),
                        probabilities,
                        visits: row.average_visits,
                    },
                )?;
            }
            Ok(())
        })
    }
}

#[derive(Serialize, Deserialize)]
struct PolicyRow {
    actions: Vec<u16>,
    probabilities: Vec<f64>,
    visits: u64,
}

pub(crate) struct Policy {
    id: Identity,
    rows: BTreeMap<Key, PolicyRow>,
}

#[derive(Default)]
struct StrategyDrift {
    shared: usize,
    new: usize,
    lost: usize,
    total_tv: f64,
    max_tv: f64,
}

impl StrategyDrift {
    fn record_shared(&mut self, tv: f64) {
        self.shared += 1;
        self.total_tv += tv;
        self.max_tv = self.max_tv.max(tv);
    }

    fn report(&self) -> serde_json::Value {
        serde_json::json!({
            "shared": self.shared,
            "new": self.new,
            "lost": self.lost,
            "mean_tv": (self.shared > 0).then(|| self.total_tv / self.shared as f64),
            "max_tv": (self.shared > 0).then_some(self.max_tv),
        })
    }
}

impl Policy {
    pub(crate) fn load(path: &Path, expected: &Profile) -> Result<Self, String> {
        let (id, mut file, n) = open_artifact(path, POLICY, expected)?;
        let mut rows = BTreeMap::new();
        for _ in 0..n {
            let row_key: Key = decode(&mut file)?;
            let row: PolicyRow = decode(&mut file)?;
            validate_row(&row_key, &row.actions, &row.probabilities)?;
            if row.visits == 0
                || (row.probabilities.iter().sum::<f64>() - 1.).abs() > 1e-9
                || rows.insert(row_key, row).is_some()
            {
                return Err("invalid or duplicated mean policy row".into());
            }
        }
        require_eof(&mut file)?;
        Ok(Self { id, rows })
    }

    pub(crate) fn completed(&self) -> u64 {
        self.id.clock.completed()
    }
    pub(crate) fn nodes(&self) -> usize {
        self.rows.len()
    }
    pub(crate) fn seed(&self) -> u64 {
        self.id.clock.seed()
    }
    pub(crate) fn profile(&self) -> &Profile {
        &self.id.profile
    }

    pub(crate) fn inspect(&self) -> Inspection<'_> {
        let mut coverage = Coverage::default();
        for (key, row) in &self.rows {
            coverage.record(
                key,
                &row.actions,
                Some(&row.probabilities),
                row.visits,
                None,
            );
        }
        inspect("average_policy", &self.id, self.nodes(), coverage, None)
    }

    /// Compare exported average distributions. Each shared key has equal
    /// weight; new and lost keys do not contribute a strategy distance.
    pub(crate) fn drift(&self, other: &Self) -> Result<serde_json::Value, String> {
        if self.profile() != other.profile() {
            return Err("blueprint policy profiles differ".into());
        }
        let mut all = StrategyDrift::default();
        let mut street: [StrategyDrift; 4] = Default::default();
        for (key, left) in &self.rows {
            let stage = &mut street[usize::from(key.street)];
            if let Some(right) = other.rows.get(key) {
                if left.actions != right.actions {
                    return Err("blueprint policies disagree on actions at a shared key".into());
                }
                let tv = 0.5
                    * left
                        .probabilities
                        .iter()
                        .zip(&right.probabilities)
                        .map(|(&a, &b)| (a - b).abs())
                        .sum::<f64>();
                all.record_shared(tv);
                stage.record_shared(tv);
            } else {
                all.lost += 1;
                stage.lost += 1;
            }
        }
        for key in other
            .rows
            .keys()
            .filter(|key| !self.rows.contains_key(*key))
        {
            all.new += 1;
            street[usize::from(key.street)].new += 1;
        }
        let by_street = ["preflop", "flop", "turn", "river"]
            .iter()
            .zip(&street)
            .map(|(&name, data)| (name.to_owned(), data.report()))
            .collect::<serde_json::Map<_, _>>();
        Ok(serde_json::json!({
            "format": "eightzoom-blueprint-average-policy-drift-v1",
            "left": {"seed": self.seed(), "completed": self.completed(), "nodes": self.nodes()},
            "right": {"seed": other.seed(), "completed": other.completed(), "nodes": other.nodes()},
            "total": all.report(),
            "by_street": by_street,
            "weighting": "unweighted over shared average-policy keys",
        }))
    }

    fn accepts(&self, hand: &Hand) -> bool {
        hand.is_zoom8()
            && !hand.is_terminal()
            && hand.big_blind() == self.profile().bb
            && hand.zoom_rules() == Some(self.profile().rules())
    }

    pub(crate) fn probabilities(
        &self,
        hand: &Hand,
        history: &History,
    ) -> Option<Vec<(PlayerAction, f64)>> {
        if !self.accepts(hand) {
            return None;
        }
        let menu = self.profile().concrete_menu(hand);
        let ids: Vec<_> = menu.iter().map(|&(id, _)| id).collect();
        let row = self.rows.get(&key(hand, *history, &ids))?;
        if row.actions != ids {
            return None;
        }
        Some(
            menu.into_iter()
                .zip(&row.probabilities)
                .map(|((_, a), &p)| (a, p))
                .collect(),
        )
    }

    pub(crate) fn choose(&self, hand: &Hand, history: &History, seed: u64) -> Option<PlayerAction> {
        let p = self.probabilities(hand, history)?;
        let sigma: Vec<_> = p.iter().map(|&(_, p)| p).collect();
        Some(p[core::sample_index(&sigma, &mut SmallRng::seed_from_u64(seed))].0)
    }

    pub(crate) fn choose_or_uniform(
        &self,
        hand: &Hand,
        history: &History,
        seed: u64,
    ) -> Option<PlayerAction> {
        use rand::Rng;
        if !self.accepts(hand) {
            return None;
        }
        self.choose(hand, history, seed).or_else(|| {
            let menu = self.profile().menu(hand);
            Some(menu[SmallRng::seed_from_u64(seed).random_range(0..menu.len())])
        })
    }
}

fn encode<W: Write, T: Serialize>(out: &mut W, value: &T) -> Result<(), String> {
    bincode::serialize_into(out, value).map_err(|e| e.to_string())
}

fn decode<R: Read, T: DeserializeOwned>(file: &mut R) -> Result<T, String> {
    use bincode::Options;
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .with_limit(MAX_FILE_BYTES)
        .deserialize_from(file)
        .map_err(|e| e.to_string())
}

fn write_artifact(
    path: &Path,
    kind: &[u8; 8],
    identity: &Identity,
    write_rows: impl FnOnce(&mut BufWriter<File>) -> Result<(), String>,
) -> Result<(), String> {
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
    let sequence = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    let mut suffix = path.as_os_str().to_owned();
    suffix.push(format!(".{}.{}.tmp", std::process::id(), sequence));
    let temp = PathBuf::from(suffix);
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(|e| e.to_string())?;
    let mut out = BufWriter::new(file);
    let result = (|| {
        out.write_all(kind).map_err(|e| e.to_string())?;
        encode(&mut out, identity)?;
        write_rows(&mut out)?;
        out.flush().map_err(|e| e.to_string())?;
        out.get_ref().sync_all().map_err(|e| e.to_string())?;
        Ok::<_, String>(())
    })();
    drop(out);
    // Policies are immutable. A completed checkpoint may atomically replace
    // its previous generation when a training caller updates the same slot.
    let result = result.and_then(|_| {
        if kind == POLICY {
            fs::hard_link(&temp, path)
        } else {
            fs::rename(&temp, path)
        }
        .map_err(|e| e.to_string())
    });
    let _ = fs::remove_file(&temp);
    result
}

fn open_artifact(
    path: &Path,
    kind: &[u8; 8],
    expected: &Profile,
) -> Result<(Identity, BufReader<File>, usize), String> {
    expected.validate()?;
    let file = File::open(path).map_err(|e| e.to_string())?;
    if file.metadata().map_err(|e| e.to_string())?.len() > MAX_FILE_BYTES {
        return Err("blueprint artifact is too large".into());
    }
    let mut file = BufReader::new(file);
    let mut magic = [0; 8];
    file.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != kind {
        return Err("unexpected blueprint artifact kind".into());
    }
    let id: Identity = decode(&mut file)?;
    if id.version != VERSION || &id.profile != expected {
        return Err("blueprint artifact version or training profile differs".into());
    }
    if id
        .counters
        .traversers
        .iter()
        .map(|&n| u128::from(n))
        .sum::<u128>()
        != u128::from(id.clock.completed())
    {
        return Err("invalid blueprint artifact traversal counters".into());
    }
    let n = usize::try_from(decode::<_, u64>(&mut file)?).map_err(|e| e.to_string())?;
    if n > MAX_FILE_NODES {
        return Err("blueprint artifact node limit exceeded".into());
    }
    Ok((id, file, n))
}

fn require_eof(file: &mut impl Read) -> Result<(), String> {
    let n = file.read(&mut [0]).map_err(|e| e.to_string())?;
    if n == 0 {
        Ok(())
    } else {
        Err("trailing blueprint artifact data".into())
    }
}

fn validate_row(key: &Key, actions: &[u16], sum: &[f64]) -> Result<(), String> {
    if key.street >= 4
        || usize::from(key.position) >= SEATS
        || actions.is_empty()
        || actions.len() != sum.len()
        || actions
            .iter()
            .any(|&a| usize::from(a) >= ACTION_NAMES.len())
        || actions.windows(2).any(|pair| pair[0] >= pair[1])
        || sum.iter().any(|&v| !v.is_finite() || v < 0.)
        || !sum.iter().sum::<f64>().is_finite()
        || actions.iter().fold(0, |mask, &id| mask | (1 << id)) != key.actions
    {
        return Err("invalid blueprint strategy row".into());
    }
    Ok(())
}

#[cfg(test)]
#[path = "blueprint_tests.rs"]
mod tests;
