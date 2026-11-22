//! Learned action likelihoods and a public-history card posterior.
use super::*;
use crate::cards::Card;
use crate::search::{all_combos, combo_index, NUM_COMBOS};

pub(super) type PlayerId = u64;
pub(super) const ACTION_CLASSES: [&str; 7] = [
    "fold",
    "check",
    "call",
    "raise_small",
    "raise_medium",
    "raise_large",
    "raise_all_in",
];
const ACTIONS: usize = ACTION_CLASSES.len();
const STRENGTHS: usize = 13;
const LEVELS: usize = 5;
const VERSION: u32 = 1;
const PROFILE_ROW_CAP: f64 = 256.;
const PROFILE_LIMIT: usize = 2048;
type Probabilities = [f64; ACTIONS];
type Counts = [u32; ACTIONS];

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Config {
    pub(super) shrinkage: [f64; LEVELS],
    pub(super) uniform_mix: f64,
    pub(super) profile_shrinkage: f64,
    pub(super) profile_min_observations: f64,
    pub(super) world_attempts: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            shrinkage: [28., 38., 55., 75., 100.],
            uniform_mix: 0.020,
            profile_shrinkage: 48.,
            profile_min_observations: 20.,
            world_attempts: 256,
        }
    }
}

impl Config {
    fn bounded(mut self) -> Self {
        let default = Self::default();
        let finite = |x: f64, prior: f64, lo: f64, hi: f64| {
            if x.is_finite() {
                x.clamp(lo, hi)
            } else {
                prior
            }
        };
        self.shrinkage =
            std::array::from_fn(|i| finite(self.shrinkage[i], default.shrinkage[i], 1., 4096.));
        self.uniform_mix = finite(self.uniform_mix, default.uniform_mix, 0.001, 0.20);
        self.profile_shrinkage =
            finite(self.profile_shrinkage, default.profile_shrinkage, 4., 4096.);
        self.profile_min_observations = finite(
            self.profile_min_observations,
            default.profile_min_observations,
            1.,
            256.,
        );
        self.world_attempts = self.world_attempts.clamp(1, 1024);
        self
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Context {
    street: u8,
    position: u8,
    live: u8,
    pressure: u8,
    price: u8,
    depth: u8,
    spr: u8,
    texture: u8,
    legal: u8,
}

fn raise_class(current: u32, pot_after_call: u32, target: u32) -> usize {
    let added = u64::from(target - current);
    let pot = u64::from(pot_after_call);
    if added * 2 <= pot {
        3
    } else if added <= pot {
        4
    } else {
        5
    }
}

pub(super) fn action_class(hand: &Hand, action: PlayerAction) -> Option<usize> {
    if hand.is_terminal() {
        return None;
    }
    match action {
        PlayerAction::Fold => (!hand.can_check()).then_some(0),
        PlayerAction::CheckCall => Some(if hand.can_check() { 1 } else { 2 }),
        PlayerAction::RaiseTo(target) => {
            let (lo, hi) = hand.raise_bounds()?;
            (lo <= target && target <= hi).then(|| {
                if target == hi {
                    6
                } else {
                    let call = hand.to_call().min(hand.stack(hand.to_act()));
                    raise_class(hand.current_bet(), hand.pot() + call, target)
                }
            })
        }
    }
}

impl Context {
    fn new(hand: &Hand, board: &Board) -> Self {
        let seat = hand.to_act();
        let street = hand.street() as u8;
        let stack = hand.stack(seat);
        let call = hand.to_call().min(stack);
        let pot = hand.pot() + call;
        let bb = hand.big_blind().max(1);
        let stack_behind = stack - call;
        let other_behind = (0..hand.num_players())
            .filter(|&p| p != seat && !hand.folded(p))
            .map(|p| (hand.stack(p) + hand.street_commit(p)).saturating_sub(hand.current_bet()))
            .max()
            .unwrap_or(0);
        let effective = stack_behind.min(other_behind);
        let price = if call == 0 {
            0
        } else {
            1 + [0.15, 0.28, 0.40]
                .iter()
                .take_while(|&&limit| f64::from(call) > limit * f64::from(pot))
                .count() as u8
        };
        let raises = hand.n_raises().min(3);
        let pressure = if street == 0 {
            raises
        } else {
            4 + u8::from(raises > 1) * 5 + price
        };
        let mut legal = if hand.can_check() {
            1 << 1
        } else {
            (1 << 0) | (1 << 2)
        };
        if let Some((lo, hi)) = hand.raise_bounds() {
            legal |= 1 << 6;
            if lo < hi {
                let first = raise_class(hand.current_bet(), pot, lo);
                let last = raise_class(hand.current_bet(), pot, hi - 1);
                for class in first..=last {
                    legal |= 1 << class;
                }
            }
        }
        Self {
            street,
            position: ((seat + hand.num_players() - hand.button()) % hand.num_players()) as u8,
            live: hand.live_count().min(5) as u8,
            pressure,
            price,
            depth: [25, 60, 120, 200]
                .iter()
                .take_while(|&&n| effective / bb >= n)
                .count() as u8,
            spr: [1, 3, 7, 15]
                .iter()
                .take_while(|&&n| effective / pot.max(1) >= n)
                .count() as u8,
            texture: board.texture(),
            legal,
        }
    }

    fn keys(self) -> [u64; LEVELS] {
        let street = u64::from(self.street);
        let pressure = street | (u64::from(self.pressure) << 2);
        let position = pressure | (u64::from(self.position) << 6) | (u64::from(self.live) << 9);
        let geometry = position
            | (u64::from(self.price) << 12)
            | (u64::from(self.depth) << 15)
            | (u64::from(self.spr) << 18);
        [
            street,
            pressure,
            position,
            geometry,
            geometry | (u64::from(self.texture) << 21) | (u64::from(self.legal) << 24),
        ]
    }

    fn profile_keys(self) -> [u16; 3] {
        let situation = u16::from(self.street) * 16 + u16::from(self.pressure);
        [
            0,
            1 + situation,
            65 + situation * 8 + u16::from(self.position),
        ]
    }
}

#[derive(Clone, Copy)]
struct Board {
    len: usize,
    rank_count: [u8; 13],
    rank_mask: u16,
    suit_count: [u8; 4],
    cards: u64,
    made: u8,
}

fn lines() -> impl Iterator<Item = u16> {
    std::iter::once((1 << 12) | 15).chain((0..=8).map(|i| 31 << i))
}

fn category(ranks: &[u8; 13], mask: u16, suits: &[u8; 4]) -> u8 {
    let mut pairs = 0;
    let mut trips = 0;
    for &count in ranks {
        match count {
            4 => return 7,
            3 => trips += 1,
            2 => pairs += 1,
            _ => (),
        }
    }
    if trips > 1 || (trips > 0 && pairs > 0) {
        6
    } else if suits.iter().any(|&n| n >= 5) {
        5
    } else if lines().any(|run| mask & run == run) {
        4
    } else if trips > 0 {
        3
    } else {
        pairs.min(2)
    }
}

impl Board {
    fn new(cards: &[Card]) -> Self {
        let mut board = Self {
            len: cards.len(),
            rank_count: [0; 13],
            rank_mask: 0,
            suit_count: [0; 4],
            cards: 0,
            made: 0,
        };
        for &card in cards {
            board.rank_count[rank(card) as usize] += 1;
            board.suit_count[suit(card) as usize] += 1;
            board.rank_mask |= 1 << rank(card);
            board.cards |= 1 << card;
        }
        board.made = category(&board.rank_count, board.rank_mask, &board.suit_count);
        board
    }

    fn texture(self) -> u8 {
        let paired = self.rank_count.iter().any(|&n| n > 1);
        let suited = self.suit_count.iter().any(|&n| n > 2);
        let connected = lines().any(|run| (self.rank_mask & run).count_ones() >= 3);
        u8::from(paired) | (u8::from(suited) << 1) | (u8::from(connected) << 2)
    }

    fn accepts(self, hole: [Card; 2]) -> bool {
        hole[0] < 52 && hole[1] < 52 && hole[0] != hole[1] && self.cards & card_mask(hole) == 0
    }

    fn strength(self, hole: [Card; 2]) -> usize {
        let hi = rank(hole[0]).max(rank(hole[1]));
        let lo = rank(hole[0]).min(rank(hole[1]));
        if self.len == 0 {
            let suited = i32::from(suit(hole[0]) == suit(hole[1]));
            let connected = i32::from(hi - lo <= 2 && hi > 3);
            let score = if hi == lo {
                29 + 4 * i32::from(hi)
            } else {
                3 * i32::from(hi) + i32::from(lo) + 8 * suited + 5 * connected
            };
            return [10, 17, 23, 29, 34, 39, 44, 49, 54, 59, 65, 72]
                .iter()
                .take_while(|&&cut| score >= cut)
                .count();
        }
        let mut ranks = self.rank_count;
        let mut suits = self.suit_count;
        let mut mask = self.rank_mask;
        for c in hole {
            ranks[rank(c) as usize] += 1;
            suits[suit(c) as usize] += 1;
            mask |= 1 << rank(c);
        }
        let made = category(&ranks, mask, &suits);
        if made > self.made {
            match made {
                1 => {
                    let pair = ranks.iter().rposition(|&n| n >= 2).unwrap();
                    let overcards = self.rank_count[pair + 1..]
                        .iter()
                        .filter(|&&n| n > 0)
                        .count();
                    return 7 - overcards.min(2);
                }
                2..=4 => return usize::from(made) + 6,
                5 => return 11,
                6.. => return 12,
                _ => (),
            }
        } else if made >= 2 && hole.iter().any(|&c| self.rank_count[rank(c) as usize] > 0) {
            // The board's category can stay unchanged when a hole upgrades a rank.
            return 7;
        }
        let four_flush = hole.iter().any(|&c| {
            let s = suit(c) as usize;
            suits[s] == 4 && self.suit_count[s] < 4
        });
        let four_straight = lines()
            .any(|run| (mask & run).count_ones() == 4 && (self.rank_mask & run).count_ones() < 4);
        if self.len < 5 && (four_straight || four_flush) {
            return if four_flush && four_straight { 4 } else { 3 };
        }
        let highest_board = (15 - self.rank_mask.leading_zeros()) as u8;
        if lo > highest_board {
            2
        } else if hi > highest_board || hi >= 11 {
            1
        } else {
            0
        }
    }
}

fn card_mask(hole: [Card; 2]) -> u64 {
    (1u64 << hole[0]) | (1u64 << hole[1])
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Observation {
    context: Context,
    strength: u8,
    action: u8,
}

impl Observation {
    /// The hole must be a labelled simulated deal used for training.
    pub(super) fn from_deal(hand: &Hand, action: PlayerAction, hole: [Card; 2]) -> Option<Self> {
        if !hand.is_zoom8() {
            return None;
        }
        let class = action_class(hand, action)?;
        let board = Board::new(hand.board());
        if !board.accepts(hole) {
            return None;
        }
        Some(Self {
            context: Context::new(hand, &board),
            strength: board.strength(hole) as u8,
            action: class as u8,
        })
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub(super) struct PlayerProfile {
    rows: BTreeMap<u16, Probabilities>,
    last_seen: u64,
}

impl PlayerProfile {
    pub(super) fn observations(&self) -> f64 {
        self.rows.get(&0).map_or(0., |row| row.iter().sum())
    }

    fn update(&mut self, context: Context, action: usize) {
        for key in context.profile_keys() {
            let row = self.rows.entry(key).or_default();
            if row.iter().sum::<f64>() >= PROFILE_ROW_CAP {
                for n in row.iter_mut() {
                    *n *= 0.96875;
                }
            }
            row[action] += 1.;
        }
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub(super) struct Profiles {
    sequence: u64,
    players: BTreeMap<PlayerId, PlayerProfile>,
}

impl Profiles {
    pub(super) fn get(&self, id: PlayerId) -> Option<&PlayerProfile> {
        self.players.get(&id)
    }

    pub(super) fn observe(&mut self, id: PlayerId, hand: &Hand, action: PlayerAction) {
        if !hand.is_zoom8() {
            return;
        }
        let Some(class) = action_class(hand, action) else {
            return;
        };
        if self.players.len() >= PROFILE_LIMIT && !self.players.contains_key(&id) {
            if let Some((&oldest, _)) = self
                .players
                .iter()
                .min_by_key(|&(id, row)| (row.last_seen, *id))
            {
                self.players.remove(&oldest);
            }
        }
        self.sequence = self.sequence.saturating_add(1);
        let profile = self.players.entry(id).or_default();
        profile.last_seen = self.sequence;
        profile.update(Context::new(hand, &Board::new(hand.board())), class);
    }
}

#[derive(Clone, Default, Serialize)]
pub(super) struct Metrics {
    pub(super) opponents: usize,
    pub(super) empty: usize,
    pub(super) uniform: usize,
    pub(super) cold: usize,
    pub(super) low_confidence: usize,
    pub(super) ignored_events: usize,
    pub(super) history_events: usize,
    pub(super) average_prior_tv: f64,
}

#[derive(Clone, Serialize)]
pub(super) struct TraceRow {
    pub(super) seat: usize,
    pub(super) street: u8,
    pub(super) action_class: usize,
    pub(super) confidence: f64,
    pub(super) total_variation: f64,
    pub(super) weights_before: Vec<f64>,
    pub(super) weights_after: Vec<f64>,
}

pub(super) struct Prepared {
    hero: usize,
    hero_hole: [Card; 2],
    board: Vec<Card>,
    public_mask: u64,
    weights: [Vec<f64>; 8],
    cumulative: [Vec<(f64, [Card; 2])>; 8],
    world_attempts: usize,
    pub(super) metrics: Metrics,
    pub(super) trace: Vec<TraceRow>,
}

impl Prepared {
    pub(super) fn weights(&self, seat: usize) -> &[f64] {
        &self.weights[seat]
    }

    /// Draw independently from each posterior, rejecting incompatible joint
    /// deals. Conditioning the whole deal preserves the product posterior.
    pub(super) fn world(&self, hand: &Hand, rng: &mut SmallRng) -> Option<Hand> {
        if !hand.is_zoom8()
            || hand.is_terminal()
            || hand.to_act() != self.hero
            || hand.board() != self.board
            || hand.hole(self.hero) != self.hero_hole
        {
            return None;
        }
        'world: for _ in 0..self.world_attempts {
            let mut known = [None; 8];
            let mut used = self.public_mask;
            for (seat, prior) in self.cumulative.iter().enumerate() {
                if seat == self.hero {
                    known[seat] = Some(self.hero_hole);
                    continue;
                }
                let ticket = rng.random::<f64>() * prior.last()?.0;
                let i = prior
                    .partition_point(|&(p, _)| p <= ticket)
                    .min(prior.len() - 1);
                let hole = prior[i].1;
                let cards = card_mask(hole);
                if cards & used != 0 {
                    continue 'world;
                }
                used |= cards;
                known[seat] = Some(hole);
            }
            let mut world = hand.clone();
            world.resample_hidden_with(&known, rng);
            return Some(world);
        }
        None
    }
}

#[derive(Serialize)]
pub(super) struct PublicForecast {
    pub(super) probabilities: Probabilities,
    pub(super) weights: Vec<f64>,
    pub(super) confidence: f64,
    pub(super) evidence_events: usize,
}

struct Inference {
    combos: Vec<[Card; 2]>,
    weights: [Vec<f64>; 8],
    metrics: Metrics,
    trace: Vec<TraceRow>,
    events: [usize; 8],
}

#[derive(Clone, Copy)]
enum PrivateView {
    Hero(usize, [Card; 2]),
    PublicFor(usize),
}

impl PrivateView {
    fn tracks(self, seat: usize) -> bool {
        match self {
            Self::Hero(hero, _) => seat != hero,
            Self::PublicFor(actor) => seat == actor,
        }
    }

    fn blocked(self) -> u64 {
        match self {
            Self::Hero(_, cards) => card_mask(cards),
            Self::PublicFor(_) => 0,
        }
    }
}

fn tv(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>() * 0.5
}

impl Model {
    pub(super) fn prepare(
        &self,
        hand: &Hand,
        path: &[(Hand, PlayerAction)],
        profiles: &Profiles,
        ids: &[PlayerId; 8],
        deadline: Instant,
    ) -> Option<Prepared> {
        self.prepare_internal(hand, path, profiles, ids, deadline, false)
    }

    pub(super) fn prepare_with_trace(
        &self,
        hand: &Hand,
        path: &[(Hand, PlayerAction)],
        profiles: &Profiles,
        ids: &[PlayerId; 8],
        deadline: Instant,
    ) -> Option<Prepared> {
        self.prepare_internal(hand, path, profiles, ids, deadline, true)
    }

    fn prepare_internal(
        &self,
        hand: &Hand,
        path: &[(Hand, PlayerAction)],
        profiles: &Profiles,
        ids: &[PlayerId; 8],
        deadline: Instant,
        trace: bool,
    ) -> Option<Prepared> {
        if !self.accepts(hand, deadline) {
            return None;
        }
        let hero = hand.to_act();
        let hero_hole = hand.hole(hero);
        if !Board::new(hand.board()).accepts(hero_hole) {
            return None;
        }
        let config = self.config.clone().bounded();
        let mut fit = self.infer(
            hand,
            path,
            profiles,
            ids,
            PrivateView::Hero(hero, hero_hole),
            deadline,
            trace,
            &config,
        )?;
        fit.weights[hero][combo_index(hero_hole[0], hero_hole[1])] = 1.;
        let cumulative = std::array::from_fn(|seat| {
            if seat == hero {
                return Vec::new();
            }
            let mut total = 0.;
            fit.combos
                .iter()
                .zip(&fit.weights[seat])
                .filter_map(|(&c, &w)| {
                    if w <= 0. {
                        return None;
                    }
                    total += w;
                    Some((total, c))
                })
                .collect()
        });
        (Instant::now() < deadline).then_some(Prepared {
            hero,
            hero_hole,
            board: hand.board().to_vec(),
            public_mask: Board::new(hand.board()).cards | card_mask(hero_hole),
            weights: fit.weights,
            cumulative,
            world_attempts: config.world_attempts,
            metrics: fit.metrics,
            trace: fit.trace,
        })
    }

    pub(super) fn public_forecast(
        &self,
        hand: &Hand,
        path: &[(Hand, PlayerAction)],
        profiles: &Profiles,
        ids: &[PlayerId; 8],
        deadline: Instant,
    ) -> Option<PublicForecast> {
        if !self.accepts(hand, deadline) {
            return None;
        }
        let actor = hand.to_act();
        let config = self.config.clone().bounded();
        let mut fit = self.infer(
            hand,
            path,
            profiles,
            ids,
            PrivateView::PublicFor(actor),
            deadline,
            false,
            &config,
        )?;
        let weights = std::mem::take(&mut fit.weights[actor]);
        let board = Board::new(hand.board());
        let context = Context::new(hand, &board);
        let likelihood = self.likelihood(context, profiles.get(ids[actor]), &config);
        let mut probabilities = [0.; ACTIONS];
        for (i, (&hole, &weight)) in fit.combos.iter().zip(&weights).enumerate() {
            if i % 64 == 0 && Instant::now() >= deadline {
                return None;
            }
            if weight > 0. {
                let values = likelihood.by_strength[board.strength(hole)];
                for a in 0..ACTIONS {
                    probabilities[a] += weight * values[a];
                }
            }
        }
        (Instant::now() < deadline).then_some(PublicForecast {
            probabilities,
            weights,
            confidence: likelihood.confidence,
            evidence_events: fit.events[actor],
        })
    }

    fn accepts(&self, hand: &Hand, deadline: Instant) -> bool {
        self.version == VERSION
            && hand.is_zoom8()
            && !hand.is_terminal()
            && Instant::now() < deadline
    }

    fn infer(
        &self,
        hand: &Hand,
        path: &[(Hand, PlayerAction)],
        profiles: &Profiles,
        ids: &[PlayerId; 8],
        view: PrivateView,
        deadline: Instant,
        trace: bool,
        config: &Config,
    ) -> Option<Inference> {
        let board_mask = Board::new(hand.board()).cards;
        let blocked = board_mask | view.blocked();
        let combos = all_combos();
        let mut prior: Vec<_> = combos
            .iter()
            .map(|&c| f64::from(card_mask(c) & blocked == 0))
            .collect();
        let support: f64 = prior.iter().sum();
        if support == 0. {
            return None;
        }
        for weight in &mut prior {
            *weight /= support;
        }
        let mut weights: [Vec<f64>; 8] = std::array::from_fn(|seat| {
            if view.tracks(seat) {
                prior.clone()
            } else {
                vec![0.; NUM_COMBOS]
            }
        });
        let profile: [_; 8] = std::array::from_fn(|seat| profiles.get(ids[seat]));
        let mut metrics = Metrics::default();
        let mut traces = Vec::new();
        let mut events = [0; 8];
        let mut confidence_sum = [0.; 8];
        let mut empty = [false; 8];
        let mut strength_by_street: [Option<Vec<usize>>; 4] = Default::default();
        for (before, action) in path {
            if Instant::now() >= deadline {
                return None;
            }
            if !before.is_zoom8()
                || before.is_terminal()
                || before.button() != hand.button()
                || before.big_blind() != hand.big_blind()
                || !hand.board().starts_with(before.board())
            {
                metrics.ignored_events += 1;
                continue;
            }
            let seat = before.to_act();
            if !view.tracks(seat) {
                continue;
            }
            let Some(class) = action_class(before, *action) else {
                metrics.ignored_events += 1;
                continue;
            };
            let board = Board::new(before.board());
            let context = Context::new(before, &board);
            let likelihood = self.likelihood(context, profile[seat], config);
            let strength =
                strength_by_street[usize::from(context.street)].get_or_insert_with(|| {
                    combos
                        .iter()
                        .zip(&prior)
                        .map(|(&hole, &p)| if p > 0. { board.strength(hole) } else { 0 })
                        .collect()
                });
            let row = &mut weights[seat];
            let previous = trace.then(|| row.clone());
            let mut total = 0.;
            for (w, &s) in row.iter_mut().zip(strength.iter()) {
                *w *= likelihood.by_strength[s][class];
                total += *w;
            }
            if !total.is_finite() || total <= 0. {
                empty[seat] = true;
                row.clone_from(&prior);
            } else {
                for w in row.iter_mut() {
                    *w /= total;
                }
            }
            if let Some(previous) = previous {
                traces.push(TraceRow {
                    seat,
                    street: context.street,
                    action_class: class,
                    confidence: likelihood.confidence,
                    total_variation: tv(&previous, row),
                    weights_before: previous,
                    weights_after: row.clone(),
                });
            }
            events[seat] += 1;
            confidence_sum[seat] += likelihood.confidence;
            metrics.history_events += 1;
        }
        for p in 0..8 {
            if !view.tracks(p) {
                continue;
            }
            let distance = tv(&prior, &weights[p]);
            metrics.opponents += 1;
            metrics.empty += usize::from(empty[p]);
            metrics.uniform += usize::from(distance < 1e-8);
            metrics.cold += usize::from(
                profile[p].map_or(0., PlayerProfile::observations)
                    < config.profile_min_observations,
            );
            metrics.low_confidence +=
                usize::from(events[p] == 0 || confidence_sum[p] < 0.4 * events[p] as f64);
            metrics.average_prior_tv += distance;
        }
        metrics.average_prior_tv /= metrics.opponents.max(1) as f64;
        (Instant::now() < deadline).then_some(Inference {
            combos,
            weights,
            metrics,
            trace: traces,
            events,
        })
    }
}

#[cfg(test)]
#[path = "zoom8fit_public_range_tests.rs"]
mod tests;

#[derive(Clone, Default, Serialize, Deserialize)]
struct Row {
    count: Counts,
    by_strength: [Counts; STRENGTHS],
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Model {
    version: u32,
    config: Config,
    tables: [BTreeMap<u64, Row>; LEVELS],
}

#[derive(Clone, Serialize)]
pub(super) struct Prediction {
    pub(super) probabilities: Probabilities,
    pub(super) confidence: f64,
    pub(super) strength: usize,
}

struct Likelihood {
    by_strength: [Probabilities; STRENGTHS],
    confidence: f64,
}

fn legal_probabilities(legal: u8) -> Probabilities {
    let p = 1. / f64::from(legal.count_ones());
    std::array::from_fn(|k| if legal & (1 << k) == 0 { 0. } else { p })
}

fn smoothed(
    counts: Probabilities,
    prior: Probabilities,
    mass: f64,
    legal: u8,
) -> (Probabilities, f64) {
    let counts = std::array::from_fn::<_, ACTIONS, _>(|a| {
        if legal & (1 << a) != 0 {
            counts[a].max(0.)
        } else {
            0.
        }
    });
    let n: f64 = counts.iter().sum();
    let dist = std::array::from_fn(|i| (counts[i] + mass * prior[i]) / (n + mass));
    (dist, n)
}

impl Model {
    pub(super) fn fit(observations: &[Observation], config: Config) -> Self {
        let mut tables: [BTreeMap<u64, Row>; LEVELS] = Default::default();
        for item in observations {
            let strength = usize::from(item.strength);
            let action = usize::from(item.action);
            if strength >= STRENGTHS || action >= ACTIONS || item.context.legal & (1 << action) == 0
            {
                continue;
            }
            for (table, key) in tables.iter_mut().zip(item.context.keys()) {
                let row = table.entry(key).or_default();
                row.count[action] = row.count[action].saturating_add(1);
                let observed = &mut row.by_strength[strength][action];
                *observed = observed.saturating_add(1);
            }
        }
        Self {
            version: VERSION,
            config: config.bounded(),
            tables,
        }
    }

    fn likelihood(
        &self,
        context: Context,
        profile: Option<&PlayerProfile>,
        config: &Config,
    ) -> Likelihood {
        let uniform = legal_probabilities(context.legal);
        let mut marginal = uniform;
        let mut by_strength = [uniform; STRENGTHS];
        let mut confidence: f64 = 0.;
        for (level, (table, key)) in self.tables.iter().zip(context.keys()).enumerate() {
            let Some(row) = table.get(&key) else { continue };
            let shrink = config.shrinkage[level];
            let (next, n) = smoothed(row.count.map(f64::from), marginal, shrink, context.legal);
            marginal = next;
            if level > 0 {
                confidence = confidence.max(n / (n + shrink));
            }
            for (bin, p) in by_strength.iter_mut().enumerate() {
                let prior = std::array::from_fn(|a| 0.85 * p[a] + 0.15 * marginal[a]);
                (*p, _) = smoothed(
                    row.by_strength[bin].map(f64::from),
                    prior,
                    shrink,
                    context.legal,
                );
            }
        }
        let mut tilt = [1.; ACTIONS];
        if let Some(profile) = profile {
            let keys = context.profile_keys();
            let mut adjusted = marginal;
            let mut evidence: f64 = 0.;
            for key in [keys[1], keys[2]] {
                if let Some(counts) = profile.rows.get(&key) {
                    let (next, n) =
                        smoothed(*counts, adjusted, config.profile_shrinkage, context.legal);
                    adjusted = next;
                    evidence = evidence.max(n);
                }
            }
            let trust = evidence / (evidence + config.profile_min_observations);
            for a in 0..ACTIONS {
                if uniform[a] > 0. {
                    let shift = (adjusted[a] / marginal[a].max(1e-9)).clamp(0.5, 2.) - 1.;
                    tilt[a] += trust * shift;
                }
            }
        }
        for p in &mut by_strength {
            let total: f64 = p.iter().zip(tilt).map(|(&v, t)| v * t).sum();
            for a in 0..ACTIONS {
                p[a] = (1. - config.uniform_mix) * p[a] * tilt[a] / total
                    + config.uniform_mix * uniform[a];
            }
        }
        Likelihood {
            by_strength,
            confidence,
        }
    }

    pub(super) fn predict_action(
        &self,
        hand: &Hand,
        hole: [Card; 2],
        profile: Option<&PlayerProfile>,
    ) -> Option<Prediction> {
        if self.version != VERSION || !hand.is_zoom8() || hand.is_terminal() {
            return None;
        }
        let board = Board::new(hand.board());
        if !board.accepts(hole) {
            return None;
        }
        let context = Context::new(hand, &board);
        let strength = board.strength(hole);
        let likelihood = self.likelihood(context, profile, &self.config.clone().bounded());
        Some(Prediction {
            probabilities: likelihood.by_strength[strength],
            confidence: likelihood.confidence,
            strength,
        })
    }
}
