//! Disjoint synthetic calibration of action likelihoods and river responses.
use super::super::*;
use crate::search::{all_combos, NUM_COMBOS};
use std::time::Instant;

const CLASSES: usize = 6;
const STRENGTH: usize = 12;
const CONTEXTS: usize = 4 * 2 * 2 * 6 * 3;
const RANGE_HANDS: u32 = 7_200;
const RESPONSE_HANDS: u32 = 12_600;
const VALIDATION_HANDS: u32 = 3_500;
const RANGE_DOMAIN: u64 = 0x0194_4d87_c1d9_5bd3;
const RESPONSE_DOMAIN: u64 = 0x7a11_8349_ae0f_9825;
const RANGE_VALIDATION: u64 = 0x4cdb_f280_2875_afd1;
const RESPONSE_VALIDATION: u64 = 0x951c_650b_d732_e688;
const POPULATION_DOMAIN: u64 = 0xa0d4_1b71_6c23_01bf;
const STACK_DOMAIN: u64 = 0x01c1_7a12_8af4_6b23;
const VALID_NAMES: [&str; CLASSES] = [
    "fold",
    "check_or_call",
    "small_raise",
    "pot_raise",
    "large_raise",
    "jam",
];

type Counts = [u32; CLASSES];
type Frequencies = [f64; CLASSES];

#[derive(Clone, Copy, Default)]
struct Shown {
    ranks: [u8; 13],
    suited: [u16; 4],
    rank_mask: u16,
}

impl Shown {
    fn from_board(board: &[u8]) -> Self {
        let mut result = Self::default();
        for &card in board {
            result.add(card);
        }
        result
    }

    fn add(&mut self, card: u8) {
        let rank = rank(card) as usize;
        let bit = 1u16 << rank;
        self.ranks[rank] += 1;
        self.suited[suit(card) as usize] |= bit;
        self.rank_mask |= bit;
    }

    fn strength(self, hole: [u8; 2]) -> usize {
        let high = rank(hole[0]).max(rank(hole[1])) as usize;
        let low = rank(hole[0]).min(rank(hole[1])) as usize;
        let is_suited = suit(hole[0]) == suit(hole[1]);
        if self.rank_mask == 0 {
            if high == low {
                return 7 + high / 3;
            }
            let quality =
                3 * high + 2 * low + 4 * usize::from(is_suited) + (4 - (high - low).min(4));
            return (quality / 9).min(7);
        }
        let mut made = self;
        made.add(hole[0]);
        made.add(hole[1]);
        let count = |level| made.ranks.iter().filter(|&&n| n >= level).count();
        let top = 15 - self.rank_mask.leading_zeros() as usize;
        let private_pair = high == low;
        let overlap = self.ranks[high] > 0 || self.ranks[low] > 0;
        let connects = |n: u32| {
            let mask = made.rank_mask;
            (0..=8).any(|i| ((mask >> i) & 31).count_ones() >= n)
                || (mask & 0x100f).count_ones() >= n
        };
        let flush = made.suited.iter().map(|m| m.count_ones()).max().unwrap();
        if count(4) > 0 || (count(3) > 0 && count(2) > 1) {
            11
        } else if flush >= 5 || connects(5) {
            10
        } else if count(3) > 0 && (overlap || private_pair) {
            9
        } else if count(2) > 1 && (overlap || private_pair) {
            8
        } else if (self.ranks[high] > 0 && high == top)
            || (self.ranks[low] > 0 && low == top)
            || private_pair && high > top
        {
            7
        } else if overlap || private_pair {
            5 + usize::from(high >= 9)
        } else if count(2) > 0 {
            3 + usize::from(high >= 11)
        } else if flush >= 4 || connects(4) {
            3
        } else {
            usize::from(high >= 9) + usize::from(high >= 11 && low >= 8)
        }
    }
}

#[derive(Clone, Copy)]
struct Situation {
    street: usize,
    position: usize,
    facing: bool,
    raise: Option<(u32, u32)>,
    ctx: usize,
    call_pot: u32,
    current_bet: u32,
    shown: Shown,
}

impl Situation {
    fn new(h: &Hand) -> Self {
        let actor = h.to_act();
        let street = h.street() as usize;
        let position = (actor + h.num_players() - h.button()) % h.num_players();
        let call = h.to_call().min(h.stack(actor));
        let call_pot = public_pot(h).saturating_add(call).max(1);
        let facing = call > 0;
        let raise = h.raise_bounds();
        let price = if call == 0 {
            0
        } else if 10 * call <= call_pot {
            1
        } else if 5 * call <= call_pot {
            2
        } else if 3 * call <= call_pot {
            3
        } else if 5 * call <= 2 * call_pot {
            4
        } else {
            5
        };
        let pressure = usize::from(h.n_raises().min(2));
        Self {
            street,
            position,
            facing,
            raise,
            ctx: street
                + 4 * (usize::from(facing)
                    + 2 * (usize::from(raise.is_some()) + 2 * (price + 6 * pressure))),
            call_pot,
            current_bet: h.current_bet(),
            shown: Shown::from_board(h.board()),
        }
    }

    fn size(self, amount: u32) -> f64 {
        f64::from(amount.saturating_sub(self.current_bet)) / f64::from(self.call_pot)
    }

    fn category(self, action: PlayerAction) -> usize {
        match action {
            PlayerAction::Fold => 0,
            PlayerAction::CheckCall => 1,
            PlayerAction::RaiseTo(amount) if self.raise.is_some_and(|(_, hi)| amount == hi) => 5,
            PlayerAction::RaiseTo(amount) => {
                let relative = self.size(amount);
                if relative <= 0.67 {
                    2
                } else if relative <= 1.25 {
                    3
                } else {
                    4
                }
            }
        }
    }

    fn legal_classes(self) -> [bool; CLASSES] {
        [
            self.facing,
            true,
            self.raise.is_some(),
            self.raise.is_some(),
            self.raise.is_some(),
            self.raise.is_some(),
        ]
    }
}

struct Tables {
    pooled: [Counts; 16],
    public: Vec<Counts>,
    strength: Vec<Counts>,
    positions: Vec<Counts>,
    by_street: [Counts; 4],
}

impl Tables {
    fn new() -> Self {
        Self {
            pooled: [[0; CLASSES]; 16],
            public: vec![[0; CLASSES]; CONTEXTS],
            strength: vec![[0; CLASSES]; CONTEXTS * STRENGTH],
            positions: vec![[0; CLASSES]; CONTEXTS * STRENGTH * 8],
            by_street: [[0; CLASSES]; 4],
        }
    }

    fn indices(spot: Situation, hypothetical: [u8; 2]) -> (usize, usize) {
        let strength = spot.ctx * STRENGTH + spot.shown.strength(hypothetical);
        (strength, strength * 8 + spot.position)
    }

    fn record(&mut self, spot: Situation, hypothetical: [u8; 2], class: usize) {
        let (strength, position) = Self::indices(spot, hypothetical);
        self.pooled[spot.ctx % 16][class] += 1;
        self.public[spot.ctx][class] += 1;
        self.strength[strength][class] += 1;
        self.positions[position][class] += 1;
        self.by_street[spot.street][class] += 1;
    }

    fn base(&self, spot: Situation) -> Frequencies {
        let allowed = spot.legal_classes();
        let observed = self.pooled[spot.ctx % 16];
        let total = observed
            .iter()
            .zip(allowed)
            .filter(|(_, allow)| *allow)
            .map(|(&n, _)| 1. + f64::from(n))
            .sum::<f64>();
        std::array::from_fn(|i| {
            if allowed[i] {
                (1. + f64::from(observed[i])) / total
            } else {
                0.
            }
        })
    }

    fn predict(&self, spot: Situation, hypothetical: [u8; 2]) -> Frequencies {
        let smooth = |counts: Counts, prior: Frequencies, mass: f64| {
            let sum = counts.iter().copied().map(f64::from).sum::<f64>() + mass;
            std::array::from_fn::<_, CLASSES, _>(|i| (f64::from(counts[i]) + mass * prior[i]) / sum)
        };
        let (strength, position) = Self::indices(spot, hypothetical);
        let public = smooth(self.public[spot.ctx], self.base(spot), 42.);
        let strength = smooth(self.strength[strength], public, 26.);
        smooth(self.positions[position], strength, 36.)
    }
}

fn observe(
    domain: u64,
    count: u32,
    fees: &Fees,
    mut callback: impl FnMut(&Hand, Situation, [u8; 2], usize),
) {
    let population =
        audit_behavior::Population::new(league::policy_seed(domain ^ POPULATION_DOMAIN), fees);
    for i in 0..count {
        let deck_key = league::policy_seed(domain ^ u64::from(i));
        let mut rng = SmallRng::seed_from_u64(league::policy_seed(deck_key ^ STACK_DOMAIN));
        let mut hand = initial(deck_key, random_stacks(&mut rng), fees);
        let mut ordinals = Ordinals::default();
        let pool = i as usize % audit_behavior::POOLS.len();
        while !hand.is_terminal() {
            let key = decision_seed(&hand, &mut ordinals, league::policy_seed(deck_key));
            let chosen = population.action(&hand, pool, key);
            let spot = Situation::new(&hand);
            // The actor hole is a synthetic training/validation label only.
            let hypothetical = hand.hole(hand.to_act());
            callback(&hand, spot, hypothetical, spot.category(chosen));
            hand.apply(chosen);
        }
    }
}

#[derive(Clone, Copy, Default, Serialize)]
struct Score {
    cases: u64,
    pooled_sum: f64,
    conditioned_sum: f64,
}

impl Score {
    fn add(&mut self, pooled: f64, conditioned: f64) {
        self.cases += 1;
        self.pooled_sum -= pooled.max(1e-15).ln();
        self.conditioned_sum -= conditioned.max(1e-15).ln();
    }

    fn report(self) -> serde_json::Value {
        let mean = |sum| (self.cases > 0).then(|| sum / self.cases as f64);
        serde_json::json!({
            "labels": self.cases,
            "pooled_log_loss": mean(self.pooled_sum),
            "conditioned_log_loss": mean(self.conditioned_sum),
        })
    }
}

fn fit(domain: u64, count: u32, fees: &Fees, river_response: bool) -> Tables {
    let mut model = Tables::new();
    observe(domain, count, fees, |h, spot, hole, class| {
        if !river_response || (spot.street == 3 && h.live_count() == 2) {
            model.record(spot, hole, class);
        }
    });
    model
}

fn validate(model: &Tables, domain: u64, fees: &Fees, river_response: bool) -> [Score; 4] {
    let mut total = [Score::default(); 4];
    observe(domain, VALIDATION_HANDS, fees, |h, spot, hole, class| {
        if !river_response || (spot.street == 3 && h.live_count() == 2) {
            total[spot.street].add(model.base(spot)[class], model.predict(spot, hole)[class]);
        }
    });
    total
}

pub(super) struct Calibration {
    range: Tables,
    response: Tables,
    combos: Vec<[u8; 2]>,
    range_measured: [Score; 4],
    response_measured: [Score; 4],
}

impl Calibration {
    pub(super) fn fit(teacher: &Teacher<'_>) -> Self {
        let (range, response) = rayon::join(
            || fit(RANGE_DOMAIN, RANGE_HANDS, teacher.fees, false),
            || fit(RESPONSE_DOMAIN, RESPONSE_HANDS, teacher.fees, true),
        );
        let (range_measured, response_measured) = rayon::join(
            || validate(&range, RANGE_VALIDATION, teacher.fees, false),
            || validate(&response, RESPONSE_VALIDATION, teacher.fees, true),
        );
        Self {
            range,
            response,
            combos: all_combos(),
            range_measured,
            response_measured,
        }
    }

    pub(super) fn paired_ranges(
        &self,
        hand: &Hand,
        path: &[(Hand, PlayerAction)],
        deadline: Instant,
    ) -> Option<[Vec<f64>; 2]> {
        if Instant::now() >= deadline
            || hand.is_terminal()
            || hand.board().len() != 5
            || hand.live_count() != 2
        {
            return None;
        }
        let hero = hand.to_act();
        let opposite = (0..hand.num_players()).find(|&p| p != hero && !hand.folded(p))?;
        let seats = [hero, opposite];
        let events: [Vec<_>; 2] = seats.map(|actor| {
            path.iter()
                .filter(|(state, _)| state.to_act() == actor)
                .map(|(state, action)| {
                    let spot = Situation::new(state);
                    (spot, spot.category(*action))
                })
                .collect()
        });
        let board_mask = hand
            .board()
            .iter()
            .fold(0u64, |mask, &card| mask | (1 << card));
        let mut result = std::array::from_fn(|_| vec![f64::NEG_INFINITY; NUM_COMBOS]);
        let mut max_log = [f64::NEG_INFINITY; 2];
        for (i, &hole) in self.combos.iter().enumerate() {
            if i % 32 == 0 && Instant::now() >= deadline {
                return None;
            }
            if hole.iter().any(|&card| board_mask & (1 << card) != 0) {
                continue;
            }
            for p in 0..2 {
                let weight = events[p]
                    .iter()
                    .map(|&(spot, action)| self.range.predict(spot, hole)[action].max(1e-15).ln())
                    .sum::<f64>();
                max_log[p] = max_log[p].max(weight);
                result[p][i] = weight;
            }
        }
        for (scores, max) in result.iter_mut().zip(max_log) {
            for score in scores.iter_mut() {
                *score = (*score - max).exp();
            }
            let total: f64 = scores.iter().sum();
            if !total.is_finite() || total <= 0. {
                return None;
            }
            for score in scores {
                *score /= total;
            }
        }
        (Instant::now() < deadline).then_some(result)
    }

    pub(super) fn response(&self, h: &Hand, hole: [u8; 2], menu: &[PlayerAction]) -> Vec<f64> {
        if menu.is_empty() {
            return Vec::new();
        }
        let spot = Situation::new(h);
        let mass = self.response.predict(spot, hole);
        let mut weights = vec![1e-12; menu.len()];
        for (class, probability) in mass.into_iter().enumerate() {
            let slot = if class < 2 {
                let action = if class == 0 {
                    PlayerAction::Fold
                } else {
                    PlayerAction::CheckCall
                };
                menu.iter().position(|&a| a == action)
            } else {
                let target = [0.48, 0.95, 1.55, 3.1][class - 2];
                menu.iter()
                    .enumerate()
                    .filter_map(|(index, &action)| {
                        let PlayerAction::RaiseTo(size) = action else {
                            return None;
                        };
                        let estimated = if class == 5 && spot.category(action) == 5 {
                            0.
                        } else {
                            (spot.size(size).ln_1p() - f64::ln_1p(target)).abs()
                        };
                        Some((index, estimated))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(index, _)| index)
            };
            if let Some(i) = slot {
                weights[i] += probability;
            }
        }
        let sum = weights.iter().sum::<f64>();
        weights.iter_mut().for_each(|weight| *weight /= sum);
        weights
    }

    pub(super) fn report(&self) -> serde_json::Value {
        serde_json::json!({
            "format": "zoom8-independent-river-calibration-v1",
            "label_source": "independent frozen audit opponents with simulated actor holes, all action categories",
            "action_classes": VALID_NAMES,
            "range_training_hands": RANGE_HANDS,
            "response_training_hands": RESPONSE_HANDS,
            "validation_hands_per_model": VALIDATION_HANDS,
            "range_training_by_street": self.range.by_street,
            "response_training_by_street": self.response.by_street,
            "range_validation_by_street": self.range_measured.map(Score::report),
            "response_validation_by_street": self.response_measured.map(Score::report),
            "domains": {
                "range_training": format!("{RANGE_DOMAIN:016x}"),
                "response_training": format!("{RESPONSE_DOMAIN:016x}"),
                "range_validation": format!("{RANGE_VALIDATION:016x}"),
                "response_validation": format!("{RESPONSE_VALIDATION:016x}"),
            },
            "features": "street, BTN-relative seat, call price, raise availability and pressure, binned hypothetical made strength and draw",
            "smoothing": "add-one legal pooled frequencies; hierarchical shrinkage by public context, strength and position",
            "inference_inputs": "public prefix and board for range updates; hypothetical cards only for response",
        })
    }
}
