//! Public action likelihoods and opponent continuations for adaptive search.
use super::*;
use crate::search::{all_combos, NUM_COMBOS};

pub(super) const MODELS: [&str; 3] = ["tight_value", "loose_passive", "polarized_pressure"];

const RANDOM_RAISE_SIZE: f64 = 0.015;
// BTN, SB, BB, straddle, UTG+1, LJ, HJ, CO.
const PREFLOP_POSITION: [f64; 8] = [-0.032, 0.016, 0.006, -0.010, 0.026, 0.019, 0.008, -0.014];
const POSTFLOP_POSITION: [f64; 8] = [-0.028, 0.022, 0.016, 0.010, 0.004, 0.0, -0.008, -0.017];

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum Observed {
    Fold,
    Check,
    Call,
    RaiseTo(u32),
}

#[derive(Clone, Copy, Serialize)]
struct Context {
    seat: usize,
    position: usize,
    street: usize,
    players: usize,
    raises: u8,
    big_blind: u32,
    pot_after_call: u32,
    current_bet: u32,
    to_call: u32,
    paid_call: u32,
    stack: u32,
    effective_behind: u32,
    bounds: Option<(u32, u32)>,
}

impl Context {
    fn new(hand: &Hand) -> Self {
        let seat = hand.to_act();
        let stack = hand.stack(seat);
        let to_call = hand.to_call();
        let paid_call = to_call.min(stack);
        let effective_behind = (0..hand.num_players())
            .filter(|&p| p != seat && !hand.folded(p))
            .map(|p| hand.stack(p) + hand.street_commit(p))
            .max()
            .unwrap_or(0)
            .saturating_sub(hand.current_bet())
            .min(stack - paid_call);
        Self {
            seat,
            position: (seat + hand.num_players() - hand.button()) % hand.num_players(),
            street: hand.street() as usize,
            players: hand.live_count(),
            raises: hand.n_raises(),
            big_blind: hand.big_blind(),
            pot_after_call: public_pot(hand) + paid_call,
            current_bet: hand.current_bet(),
            to_call,
            paid_call,
            stack,
            effective_behind,
            bounds: hand.raise_bounds(),
        }
    }
}

#[derive(Clone, Serialize)]
pub(in super::super) struct Event {
    #[serde(flatten)]
    context: Context,
    board: Vec<u8>,
    action: Observed,
}

impl Event {
    pub(in super::super) fn action(&self) -> PlayerAction {
        match self.action {
            Observed::Fold => PlayerAction::Fold,
            Observed::Check | Observed::Call => PlayerAction::CheckCall,
            Observed::RaiseTo(amount) => PlayerAction::RaiseTo(amount),
        }
    }
}

pub(in super::super) type History = Vec<Event>;

pub(in super::super) fn record(hand: &Hand, action: PlayerAction) -> Event {
    let context = Context::new(hand);
    let passive = if hand.can_check() {
        Observed::Check
    } else {
        Observed::Call
    };
    let action = match action {
        PlayerAction::Fold if !hand.can_check() => Observed::Fold,
        PlayerAction::RaiseTo(amount) => context
            .bounds
            .map_or(passive, |(lo, hi)| Observed::RaiseTo(amount.clamp(lo, hi))),
        _ => passive,
    };
    Event {
        context,
        board: hand.board().to_vec(),
        action,
    }
}

#[derive(Clone, Copy, Default)]
struct SeatPrior {
    opens: f64,
    enters: f64,
}

impl SeatPrior {
    fn from_profile(profile: &opponents::Profile, seat: usize) -> Self {
        let (own, population, _) = profile.opening_evidence(seat);
        let total = |counts: [u32; 3]| counts.into_iter().map(f64::from).sum::<f64>();
        let n = total(own);
        if n < 24.0 {
            return Self::default();
        }
        let population_n = total(population);
        let population_open = (f64::from(population[2]) + 6.0) / (population_n + 40.0);
        let population_entry =
            (f64::from(population[1]) + f64::from(population[2]) + 13.0) / (population_n + 40.0);
        let trust = n / (n + 80.0);
        Self {
            opens: (f64::from(own[2]) / n - population_open).clamp(-0.45, 0.65) * trust,
            enters: ((f64::from(own[1]) + f64::from(own[2])) / n - population_entry)
                .clamp(-0.55, 0.65)
                * trust,
        }
    }
}

#[derive(Clone, Copy)]
struct Strength {
    made: f64,
    draw: f64,
    blocker: f64,
}

impl Strength {
    fn new(hole: [u8; 2], board: &[u8]) -> Self {
        if board.is_empty() {
            let suited = suit(hole[0]) == suit(hole[1]);
            let connected = rank(hole[0]).abs_diff(rank(hole[1])) == 1;
            return Self {
                made: preflop(hole),
                draw: 0.035 * f64::from(suited) + 0.025 * f64::from(connected),
                blocker: f64::from(rank(hole[0]).max(rank(hole[1])) >= 11),
            };
        }
        let mut board_ranks = 0u16;
        let mut board_suits = [0u8; 4];
        for &card in board {
            board_ranks |= 1 << rank(card);
            board_suits[suit(card) as usize] += 1;
        }
        let (high, low) = if rank(hole[0]) >= rank(hole[1]) {
            (hole[0], hole[1])
        } else {
            (hole[1], hole[0])
        };
        let mut suits = board_suits;
        suits[suit(high) as usize] += 1;
        suits[suit(low) as usize] += 1;
        let ranks = board_ranks | (1 << rank(high)) | (1 << rank(low));
        let top = 15 - board_ranks.leading_zeros();
        let mut draw = 0.0;
        let mut included_draw = 0.0;
        if board.len() < 5 {
            if let Some(flush_suit) = suits.iter().position(|&count| count == 4) {
                included_draw += 0.15;
                if board_suits[flush_suit] < 4 {
                    draw += 0.16;
                }
            }
            if (0..=8).any(|shift| ((ranks >> shift) & 31).count_ones() == 4) {
                included_draw += 0.085;
            }
            // Unique completing ranks separate open-enders from gutshots.
            let mut outs = 0u16;
            for line in (0..=8).map(|shift| 31u16 << shift).chain([0x100f]) {
                let missing = line & !ranks;
                if missing.count_ones() == 1 && (line & board_ranks).count_ones() < 4 {
                    outs |= missing;
                }
            }
            draw += match outs.count_ones() {
                0 => 0.0,
                1 => 0.055,
                _ => 0.105,
            };
        }
        let blocker = if rank(high) >= 11 && board_suits[suit(high) as usize] >= 3 {
            1.0
        } else if u32::from(rank(high)) > top {
            0.35
        } else {
            0.0
        };
        let mut made = crate::zoom8policy::visible_strength(hole, board) - included_draw;
        if board.len() == 5 {
            // A straight or flush played by the board alone is weak value.
            let played =
                crate::eval::eval7(&[board[0], board[1], board[2], board[3], board[4], high, low]);
            let cat = crate::eval::category(played);
            let leading = (played >> 16) & 15;
            let straight_ranks = if leading == 3 {
                0x100f
            } else {
                31 << leading.saturating_sub(4)
            };
            let shared_straight =
                cat == crate::eval::CAT_STRAIGHT && board_ranks & straight_ranks == straight_ranks;
            let shared_flush = cat == crate::eval::CAT_FLUSH
                && board_suits.contains(&5)
                && hole.iter().all(|&card| {
                    suit(card) != suit(board[0])
                        || rank(card) < board.iter().map(|&c| rank(c)).min().unwrap()
                });
            if shared_straight || shared_flush {
                made = 0.34;
            }
        }
        Self {
            made,
            draw,
            blocker,
        }
    }
}

struct Style {
    continue_shift: f64,
    raise_shift: f64,
    thin_value: f64,
    bluff_budget: f64,
    draw_weight: f64,
    large_share: f64,
    sizes: [f64; 2],
    jam_share: f64,
}

const STYLES: [Style; MODELS.len()] = [
    Style {
        continue_shift: 0.035,
        raise_shift: 0.015,
        thin_value: 0.67,
        bluff_budget: 0.024,
        draw_weight: 0.75,
        large_share: 0.60,
        sizes: [0.48, 1.03],
        jam_share: 0.72,
    },
    Style {
        continue_shift: -0.075,
        raise_shift: 0.065,
        thin_value: 0.45,
        bluff_budget: 0.008,
        draw_weight: 1.15,
        large_share: 0.35,
        sizes: [0.39, 0.87],
        jam_share: 0.60,
    },
    Style {
        continue_shift: 0.005,
        raise_shift: 0.008,
        thin_value: 0.74,
        bluff_budget: 0.30,
        draw_weight: 0.95,
        large_share: 0.60,
        sizes: [0.55, 1.18],
        jam_share: 0.86,
    },
];

fn step(value: f64, low: f64, high: f64) -> f64 {
    let x = ((value - low) / (high - low)).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

// The sum of two uniform discrete draws is a triangular distribution with
// mass at every chip in its support. Truncate by moving the whole support.
#[derive(Clone, Copy)]
struct SizeBand {
    start: u32,
    width: u32,
}

impl SizeBand {
    fn new(center: u32, radius: u32, lo: u32, hi: u32) -> Self {
        let half = radius.min((hi - lo) / 2);
        Self {
            start: center.saturating_sub(half).clamp(lo, hi - 2 * half),
            width: half + 1,
        }
    }

    fn probability(self, amount: u32) -> f64 {
        let distance = amount.abs_diff(self.start + self.width - 1);
        f64::from(self.width.saturating_sub(distance)) / f64::from(self.width).powi(2)
    }

    fn sample(self, key: u64) -> u32 {
        self.start + uniform(self.width, key) + uniform(self.width, scramble(key))
    }
}

struct RaiseSizes {
    lo: u32,
    hi: u32,
    small: SizeBand,
    big: SizeBand,
    big_mass: f64,
    jam_mass: f64,
}

impl RaiseSizes {
    fn new(context: &Context, style: &Style, value: f64, bluff: f64) -> Option<Self> {
        let (lo, hi) = context.bounds?;
        let short = 1.0
            - step(
                f64::from(context.effective_behind) / f64::from(context.pot_after_call),
                0.70,
                3.25,
            );
        let jam_mass = (0.002 + short * style.jam_share) * (0.12 + 0.88 * value);
        let big_mass = (0.09 + style.large_share * value + 0.40 * bluff) * (1.0 - jam_mass);
        let [small, big] = style.sizes.map(|ratio| {
            let increment = (ratio * f64::from(context.pot_after_call)).round() as u32;
            let center = context.current_bet.saturating_add(increment);
            let radius = (context.pot_after_call / 3).max(context.big_blind / 2);
            SizeBand::new(center, radius, lo, hi)
        });
        Some(Self {
            lo,
            hi,
            small,
            big,
            big_mass,
            jam_mass,
        })
    }

    fn relative_likelihood(&self, amount: u32) -> f64 {
        let allowed = f64::from(self.hi - self.lo) + 1.0;
        let small_mass = 1.0 - self.jam_mass - self.big_mass;
        let p = self.jam_mass * f64::from(amount == self.hi)
            + self.big_mass * self.big.probability(amount)
            + small_mass * self.small.probability(amount);
        // The uniform probability depends only on the public raise bounds.
        // Dividing by it preserves all ratios across worlds and hypotheses.
        RANDOM_RAISE_SIZE + (1.0 - RANDOM_RAISE_SIZE) * allowed * p
    }

    fn sample(&self, key: u64) -> u32 {
        let draw = unit(key);
        let size_key = scramble(key ^ 0xcdeb_ba51_c64d_bf20);
        if draw < RANDOM_RAISE_SIZE {
            return self.lo + uniform(self.hi - self.lo + 1, size_key);
        }
        let draw = (draw - RANDOM_RAISE_SIZE) / (1.0 - RANDOM_RAISE_SIZE);
        if draw < self.jam_mass {
            self.hi
        } else if draw < self.jam_mass + self.big_mass {
            self.big.sample(size_key)
        } else {
            self.small.sample(size_key)
        }
    }
}

fn unit(key: u64) -> f64 {
    (scramble(key) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

fn uniform(width: u32, key: u64) -> u32 {
    ((u128::from(scramble(key)) * u128::from(width)) >> 64) as u32
}

struct Response {
    fold: f64,
    raise: f64,
    value: f64,
    bluff: f64,
}

impl Response {
    fn new(context: &Context, strength: Strength, prior: SeatPrior, style: &Style) -> Self {
        let preflop = context.street == 0;
        let opens = preflop && context.raises == 0;
        let position = if preflop {
            PREFLOP_POSITION[context.position]
        } else {
            POSTFLOP_POSITION[context.position]
        };
        let price = f64::from(context.paid_call) / f64::from(context.pot_after_call);
        let commitment = f64::from(context.paid_call) / f64::from(context.stack);
        let raises = f64::from(context.raises.min(4));
        let extra_opponents = context.players.saturating_sub(2) as f64;
        let profile_scale = if opens { 1.0 } else { 0.24 };
        let continue_bar = if opens {
            0.49 + 0.11 * price + 0.04 * commitment
        } else if preflop {
            0.47 + 0.24 * price + 0.029 * raises + 0.075 * commitment
        } else {
            0.24 + 0.64 * price
                + 0.018 * extra_opponents
                + 0.021 * (context.street - 1) as f64
                + 0.045 * commitment
                + 0.03 * (raises - 1.0).max(0.0)
        } + style.continue_shift
            + position
            - 0.11 * profile_scale * prior.enters;
        let continue_strength =
            strength.made + style.draw_weight * strength.draw * if preflop { 0.42 } else { 1.0 };
        let window = if preflop { 0.075 } else { 0.16 };
        let stays = if context.to_call == 0 {
            1.0
        } else {
            0.004
                + 0.992
                    * step(
                        continue_strength,
                        continue_bar - window,
                        continue_bar + window,
                    )
        };
        let raise_bar = if preflop {
            0.59 + 0.040 * raises + 0.042 * commitment
        } else {
            0.55 + 0.072 * raises + 0.025 * extra_opponents + 0.022 * (context.street - 1) as f64
        } + style.raise_shift
            + position
            - 0.17 * profile_scale * prior.opens;
        let value = step(strength.made, raise_bar - window, raise_bar + window);
        let polar = 1.0 - step(strength.made, raise_bar - 0.09, raise_bar + 0.07);
        let bluff_quality = (0.10 + 2.5 * strength.draw + 0.46 * strength.blocker).min(1.0);
        let bluff = if context.bounds.is_some() {
            polar * bluff_quality * style.bluff_budget
                / (1.0 + raises + if preflop { 0.0 } else { 0.55 * extra_opponents })
        } else {
            0.0
        };
        let raise = if context.bounds.is_some() {
            // Polarized bluffs can come from hands which would otherwise
            // fold, while value raises displace mostly calls or checks.
            let fold_to_bluff = if context.to_call > 0 { 0.8 } else { 0.0 };
            0.002
                + style.thin_value * value * stays
                + bluff * (stays + fold_to_bluff * (1.0 - stays))
        } else {
            0.0
        };
        let fold = (1.0 - stays) * (1.0 - bluff * 0.8);
        Self {
            fold,
            raise: raise.min(1.0 - fold),
            value,
            bluff,
        }
    }

    fn probability(&self, context: &Context, style: &Style, action: Observed) -> f64 {
        match action {
            Observed::Fold => self.fold,
            Observed::Call | Observed::Check => 1.0 - self.fold - self.raise,
            Observed::RaiseTo(amount) => {
                let sizes = RaiseSizes::new(context, style, self.value, self.bluff).unwrap();
                self.raise * sizes.relative_likelihood(amount)
            }
        }
    }
}

pub(in super::super) struct RangePair {
    pub weights: [Vec<f64>; 2],
    pub evidence_events: [usize; 2],
    pub uniform: [bool; 2],
}

pub(in super::super) struct Beliefs {
    hero: usize,
    prior: [SeatPrior; 8],
}

impl Beliefs {
    pub(in super::super) fn new(hand: &Hand, profile: &opponents::Profile) -> Self {
        Self {
            hero: hand.to_act(),
            prior: std::array::from_fn(|seat| SeatPrior::from_profile(profile, seat)),
        }
    }

    pub(super) fn weights(&self, imagined: &Hand, history: &[Event]) -> [f64; 3] {
        let mut weights = [1.0; 3];
        let mut strength = [[None; 8]; 4];
        for event in history {
            let c = &event.context;
            if c.seat == self.hero {
                continue;
            }
            let power = *strength[c.street][c.seat]
                .get_or_insert_with(|| Strength::new(imagined.hole(c.seat), &event.board));
            for (weight, style) in weights.iter_mut().zip(&STYLES) {
                let response = Response::new(c, power, self.prior[c.seat], style);
                *weight *= response.probability(c, style, event.action);
            }
        }
        weights
    }

    /// Public river posteriors for [to_act, other live seat], in combo-index order.
    pub(in super::super) fn paired_ranges(
        &self,
        hand: &Hand,
        full: &[Event],
        deadline: Instant,
    ) -> Option<RangePair> {
        if Instant::now() >= deadline
            || hand.is_terminal()
            || hand.board().len() != 5
            || hand.live_count() != 2
        {
            return None;
        }
        let hero = hand.to_act();
        let opponent = (0..hand.num_players()).find(|&seat| seat != hero && !hand.folded(seat))?;
        let seats = [hero, opponent];
        let mut evidence_events = [0; 2];
        let events: Vec<_> = full
            .iter()
            .filter_map(|event| {
                let side = seats.iter().position(|&seat| seat == event.context.seat)?;
                evidence_events[side] += 1;
                Some((side, event))
            })
            .collect();

        let on_board = hand
            .board()
            .iter()
            .fold(0u64, |bits, &card| bits | 1u64 << card);
        let mut logs =
            std::array::from_fn::<_, 2, _>(|_| vec![[f64::NEG_INFINITY; MODELS.len()]; NUM_COMBOS]);
        let mut maxima = [[f64::NEG_INFINITY; MODELS.len()]; 2];
        for (ci, combo) in all_combos().into_iter().enumerate() {
            if on_board & (1u64 << combo[0] | 1u64 << combo[1]) != 0 {
                continue;
            }
            if Instant::now() >= deadline {
                return None;
            }
            let mut combo_logs = [[0.0; MODELS.len()]; 2];
            let mut previous_board: Option<(&[u8], Strength)> = None;
            for &(side, event) in &events {
                let context = &event.context;
                let board = event.board.as_slice();
                let power = match previous_board {
                    Some((cached_board, strength)) if cached_board == board => strength,
                    _ => {
                        let strength = Strength::new(combo, board);
                        previous_board = Some((board, strength));
                        strength
                    }
                };
                for (log_weight, style) in combo_logs[side].iter_mut().zip(&STYLES) {
                    let response = Response::new(context, power, self.prior[context.seat], style);
                    *log_weight += response.probability(context, style, event.action).ln();
                }
            }
            for (side, model_logs) in combo_logs.into_iter().enumerate() {
                for (maximum, model_log) in maxima[side].iter_mut().zip(model_logs) {
                    *maximum = maximum.max(model_log);
                }
                logs[side][ci] = model_logs;
            }
        }

        // Each style contributes equally after its own posterior is normalized.
        let mut weights = std::array::from_fn(|_| vec![0.0; NUM_COMBOS]);
        for (side, model_logs) in logs.iter_mut().enumerate() {
            let mut totals = [0.0; MODELS.len()];
            for combo_logs in model_logs.iter_mut() {
                for (model, log_weight) in combo_logs.iter_mut().enumerate() {
                    *log_weight = (*log_weight - maxima[side][model]).exp();
                    totals[model] += *log_weight;
                }
            }
            if totals
                .iter()
                .any(|&total| !total.is_finite() || total <= 0.0)
            {
                return None;
            }
            let scales = totals.map(|total| 1.0 / (MODELS.len() as f64 * total));
            for (weight, shifted) in weights[side].iter_mut().zip(model_logs) {
                *weight = shifted
                    .iter()
                    .zip(scales)
                    .map(|(mass, scale)| mass * scale)
                    .sum();
            }
        }
        (Instant::now() < deadline).then_some(RangePair {
            weights,
            evidence_events,
            uniform: evidence_events.map(|count| count == 0),
        })
    }

    pub(super) fn action(&self, hand: &Hand, scenario: usize, key: u64) -> PlayerAction {
        let context = Context::new(hand);
        let power = Strength::new(hand.hole(context.seat), hand.board());
        let style = &STYLES[scenario];
        let response = Response::new(&context, power, self.prior[context.seat], style);
        let draw = unit(key);
        if draw < response.fold {
            PlayerAction::Fold
        } else if draw < response.fold + response.raise {
            let sizes = RaiseSizes::new(&context, style, response.value, response.bluff).unwrap();
            PlayerAction::RaiseTo(sizes.sample(key ^ 0x1ade_7bb2_84ab_b733))
        } else {
            PlayerAction::CheckCall
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use PlayerAction::{CheckCall, Fold, RaiseTo};

    fn cold() -> opponents::Profile {
        opponents::Profile {
            own: opponents::Counts::default(),
            population: opponents::Counts::default(),
        }
    }

    fn seat_four_cards(cards: [&str; 2], stack: u32) -> Hand {
        let mut deck = fresh_deck();
        let wanted = [
            (8, cards[0]),
            (9, cards[1]),
            (16, "Ac"),
            (17, "9d"),
            (18, "4s"),
        ];
        for (slot, text) in wanted {
            let card = crate::cards::parse_card(text).unwrap();
            let from = deck.iter().position(|&c| c == card).unwrap();
            deck.swap(slot, from);
        }
        let mut stacks = [100 * BB; 8];
        stacks[4] = stack;
        deal(deck, &stacks, &Fees::default(), 0)
    }

    #[test]
    fn opponent_ranges_favor_premium_holes_more_after_a_large_open() {
        let strong = seat_four_cards(["As", "Ah"], 100 * BB);
        let weak = seat_four_cards(["7s", "2h"], 100 * BB);
        let small = record(&strong, RaiseTo(4 * BB));
        let big = record(&strong, RaiseTo(8 * BB));
        let mut decision = strong.clone();
        decision.apply(RaiseTo(8 * BB));
        let beliefs = Beliefs::new(&decision, &cold());
        let small_strong = beliefs.weights(&strong, &[small.clone()]);
        let small_weak = beliefs.weights(&weak, &[small]);
        let big_strong = beliefs.weights(&strong, &[big.clone()]);
        let big_weak = beliefs.weights(&weak, &[big]);
        for i in 0..MODELS.len() {
            assert!(small_strong[i] > small_weak[i]);
            assert!(big_strong[i] / big_weak[i] > small_strong[i] / small_weak[i]);
        }
    }

    #[test]
    fn hidden_opponent_cards_and_runout_do_not_change_the_public_model() {
        let mut hand = seat_four_cards(["Ks", "Qs"], 100 * BB);
        let actor = (hand.to_act() + 1) % 8;
        let mut other = hand.clone();
        other.resample_hidden(Some(actor), &mut SmallRng::seed_from_u64(88));
        assert_ne!(hand.hole(hand.to_act()), other.hole(other.to_act()));
        let action = RaiseTo(5 * BB);
        let public_a = record(&hand, action);
        let public_b = record(&other, action);
        assert_eq!(public_a.action(), action);
        assert_eq!(
            serde_json::to_value(&public_a).unwrap(),
            serde_json::to_value(&public_b).unwrap()
        );
        hand.apply(action);
        other.apply(action);
        assert_eq!(hand.to_act(), actor);
        let beliefs_a = Beliefs::new(&hand, &cold());
        let beliefs_b = Beliefs::new(&other, &cold());
        let mut sample_a = hand.clone();
        let mut sample_b = other.clone();
        sample_a.resample_hidden(Some(actor), &mut SmallRng::seed_from_u64(14));
        sample_b.resample_hidden(Some(actor), &mut SmallRng::seed_from_u64(14));
        let weights = beliefs_a.weights(&sample_a, &[public_a]);
        assert_ne!(weights, [1.0; 3]);
        assert_eq!(weights, beliefs_b.weights(&sample_b, &[public_b]));
        for scenario in 0..MODELS.len() {
            for key in 0..128 {
                assert_eq!(
                    beliefs_a.action(&hand, scenario, key),
                    beliefs_b.action(&other, scenario, key)
                );
            }
        }
    }

    #[test]
    fn paired_river_ranges_use_each_seats_public_actions_with_no_hidden_cards() {
        let mut hand = seat_four_cards(["As", "Ah"], 100 * BB);
        let mut history = Vec::new();
        for action in [
            RaiseTo(4 * BB),
            Fold,
            Fold,
            Fold,
            Fold,
            Fold,
            Fold,
            CheckCall,
            CheckCall,
            RaiseTo(4 * BB),
            CheckCall,
            CheckCall,
            CheckCall,
            CheckCall,
            RaiseTo(8 * BB),
        ] {
            history.push(record(&hand, action));
            hand.apply(action);
        }
        let hero = hand.to_act();
        let opponent = (0..hand.num_players())
            .find(|&seat| seat != hero && !hand.folded(seat))
            .unwrap();
        assert_eq!(hand.board().len(), 5);
        assert_eq!(hand.live_count(), 2);
        assert_eq!(history.last().unwrap().context.seat, opponent);

        let mut other = hand.clone();
        other.resample_hidden(None, &mut SmallRng::seed_from_u64(88));
        for seat in [hero, opponent] {
            assert_ne!(hand.hole(seat), other.hole(seat));
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        let beliefs = Beliefs::new(&hand, &cold());
        let ranges = beliefs.paired_ranges(&hand, &history, deadline).unwrap();
        let other_ranges = Beliefs::new(&other, &cold())
            .paired_ranges(&other, &history, deadline)
            .unwrap();
        assert_eq!(ranges.weights, other_ranges.weights);
        assert_eq!(ranges.evidence_events, [5, 4]);
        assert_eq!(ranges.uniform, [false, false]);
        for weights in &ranges.weights {
            let combos = crate::search::all_combos();
            assert_eq!(weights.len(), combos.len());
            assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            for (weight, combo) in weights.iter().zip(combos) {
                if combo.iter().any(|c| hand.board().contains(c)) {
                    assert_eq!(*weight, 0.0);
                } else {
                    assert!(*weight > 0.0);
                }
            }
        }
        let before_bet = beliefs
            .paired_ranges(&hand, &history[..history.len() - 1], deadline)
            .unwrap();
        assert_eq!(before_bet.weights[0], ranges.weights[0]);
        assert_ne!(before_bet.weights[1], ranges.weights[1]);

        let river_bet_alone = beliefs
            .paired_ranges(&hand, &history[history.len() - 1..], deadline)
            .unwrap();
        assert_eq!(river_bet_alone.evidence_events, [0, 1]);
        assert_eq!(river_bet_alone.uniform, [true, false]);
        assert_ne!(river_bet_alone.weights[0], ranges.weights[0]);
        assert_ne!(river_bet_alone.weights[1], ranges.weights[1]);
        let uniform_weight = 1.0 / 1081.0; // C(47, 2)
        for &weight in &river_bet_alone.weights[0] {
            assert!(weight == 0.0 || (weight - uniform_weight).abs() < 1e-15);
        }
        assert!(beliefs
            .paired_ranges(&hand, &history, Instant::now())
            .is_none());
    }

    #[test]
    fn a_flop_bet_updates_the_bettors_range_after_their_preflop_call() {
        let enter_flop = |hand: &mut Hand| {
            let opening_call = record(hand, CheckCall);
            hand.apply(CheckCall);
            for _ in 0..6 {
                hand.apply(Fold);
            }
            hand.apply(CheckCall); // Straddle checks their option.
            assert_eq!(hand.board().len(), 3);
            hand.apply(CheckCall); // Straddle checks the flop.
            assert_eq!(hand.to_act(), 4);
            opening_call
        };
        let mut strong = seat_four_cards(["As", "Ah"], 100 * BB);
        let mut weak = seat_four_cards(["7s", "2h"], 100 * BB);
        let pre = enter_flop(&mut strong);
        enter_flop(&mut weak);
        let bet = RaiseTo(4 * BB);
        let flop = record(&strong, bet);
        strong.apply(bet);
        weak.apply(bet);
        let beliefs = Beliefs::new(&strong, &cold());
        let before = [pre.clone()];
        let after = [pre, flop];
        let ratio = |history: &[Event]| {
            let a = beliefs.weights(&strong, history);
            let b = beliefs.weights(&weak, history);
            std::array::from_fn::<_, 3, _>(|i| a[i] / b[i])
        };
        for (prior, posterior) in ratio(&before).into_iter().zip(ratio(&after)) {
            assert!(posterior > prior);
        }
    }

    #[test]
    fn responders_use_legal_choices_including_reraises_and_all_ins() {
        let short = seat_four_cards(["As", "Ah"], 6 * BB);
        let beliefs = Beliefs::new(&short, &cold());
        let mut jam = false;
        let mut reraise = false;
        for scenario in 0..MODELS.len() {
            for key in 0..256 {
                let mut hand = short.clone();
                while !hand.is_terminal() {
                    let action = beliefs.action(&hand, scenario, key + u64::from(hand.pot()));
                    match action {
                        Fold => assert!(!hand.can_check()),
                        CheckCall => {}
                        RaiseTo(amount) => {
                            let (lo, hi) = hand.raise_bounds().expect("raise must be legal");
                            assert!((lo..=hi).contains(&amount));
                            jam |= amount == hi;
                            reraise |= hand.n_raises() > 0;
                        }
                    }
                    hand.apply(action);
                }
            }
        }
        assert!(jam);
        assert!(reraise);
    }

    #[test]
    fn unsupported_opening_profile_uses_the_cold_prior() {
        let hand = seat_four_cards(["Ks", "Qs"], 100 * BB);
        let cold_beliefs = Beliefs::new(&hand, &cold());
        let mut observed = cold();
        for _ in 0..10 {
            observed.own.record(&hand, RaiseTo(4 * BB));
        }
        let sparse_beliefs = Beliefs::new(&hand, &observed);
        for scenario in 0..MODELS.len() {
            for key in 0..256 {
                assert_eq!(
                    cold_beliefs.action(&hand, scenario, key),
                    sparse_beliefs.action(&hand, scenario, key)
                );
            }
        }
        for _ in 0..100 {
            observed.own.record(&hand, RaiseTo(4 * BB));
            observed.population.record(&hand, Fold);
        }
        let supported_beliefs = Beliefs::new(&hand, &observed);
        let raised = |beliefs: &Beliefs| {
            (0..512)
                .filter(|&key| matches!(beliefs.action(&hand, 0, key), RaiseTo(_)))
                .count()
        };
        assert!(raised(&supported_beliefs) > raised(&cold_beliefs));
        assert!(raised(&supported_beliefs) < 512);
        let mut next = hand.clone();
        next.apply(Fold);
        for scenario in 0..MODELS.len() {
            for key in 0..256 {
                assert_eq!(
                    supported_beliefs.action(&next, scenario, key),
                    cold_beliefs.action(&next, scenario, key)
                );
            }
        }
    }

    #[test]
    fn behavioral_hypotheses_disagree_on_marginal_calls_and_bluffs() {
        let hand = seat_four_cards(["9s", "8s"], 100 * BB);
        let beliefs = Beliefs::new(&hand, &cold());
        let count = |scenario| {
            let mut counts = [0; 3];
            for key in 0..1024 {
                let i = match beliefs.action(&hand, scenario, key) {
                    Fold => 0,
                    CheckCall => 1,
                    RaiseTo(_) => 2,
                };
                counts[i] += 1;
            }
            counts
        };
        assert!(count(0)[0] > count(1)[0]);
        assert!(count(1)[1] > count(2)[1]);
        assert!(count(2)[2] > count(0)[2]);
    }
}
