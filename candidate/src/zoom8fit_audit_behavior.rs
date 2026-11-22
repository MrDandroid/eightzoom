//! Independent audit behavior for the eight-seat game.
use super::*;

pub(super) const POOLS: [&str; 7] = [
    "tight-aggressive",
    "loose-aggressive",
    "loose-passive",
    "tight-weak",
    "mixed",
    "random-parameterized",
    "unseen-combinations",
];
const WARMUP_HANDS: u64 = 1200;
const PARAMETER_DOMAIN: u64 = 0x756c_da73_a660_bca8;
const WARMUP_DOMAIN: u64 = 0x319e_d7fb_61ac_5285;
const STACK_DOMAIN: u64 = 0x1d66_4951_926e_376f;
const ACTION_DOMAIN: u64 = 0x770f_81ae_1865_af23;
const FULL_BAND_RATE: f64 = 0.045;

// These domains and all behavior coefficients were specified for this reference.
// Nothing is fitted to Teacher, Student, or their evaluation hands.
fn mix_key(mut key: u64) -> u64 {
    key ^= key >> 30;
    key = key.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    key ^= key >> 27;
    key = key.wrapping_mul(0x94d0_49bb_1331_11eb);
    key ^ (key >> 31)
}

fn roll(key: u64) -> f64 {
    (mix_key(key) >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum Family {
    SequentialLogistic,
    BoundedThreshold,
    CompetingUtilities,
}

#[derive(Clone, Copy, Serialize)]
struct Seat {
    family: Family,
    entry: f64,
    aggression: f64,
    bluff: f64,
    price_sensitivity: f64,
    draw_weight: f64,
    noise: f64,
    sizing: f64,
    jam: f64,
}

const TIGHT_AGGRESSIVE: Seat = Seat {
    family: Family::SequentialLogistic,
    entry: 0.56,
    aggression: 0.76,
    bluff: 0.095,
    price_sensitivity: 0.98,
    draw_weight: 1.03,
    noise: 0.043,
    sizing: 0.77,
    jam: 0.095,
};
const LOOSE_AGGRESSIVE: Seat = Seat {
    family: Family::CompetingUtilities,
    entry: 0.42,
    aggression: 0.85,
    bluff: 0.20,
    price_sensitivity: 0.77,
    draw_weight: 1.16,
    noise: 0.06,
    sizing: 0.92,
    jam: 0.17,
};
const LOOSE_PASSIVE: Seat = Seat {
    family: Family::BoundedThreshold,
    entry: 0.40,
    aggression: 0.18,
    bluff: 0.025,
    price_sensitivity: 0.63,
    draw_weight: 1.11,
    noise: 0.071,
    sizing: 0.53,
    jam: 0.04,
};
const TIGHT_WEAK: Seat = Seat {
    family: Family::BoundedThreshold,
    entry: 0.60,
    aggression: 0.24,
    bluff: 0.027,
    price_sensitivity: 1.16,
    draw_weight: 0.71,
    noise: 0.052,
    sizing: 0.47,
    jam: 0.025,
};

fn vary_recipe(mut seat: Seat, key: u64) -> Seat {
    let shift = |domain, radius| (2. * roll(key ^ mix_key(domain)) - 1.) * radius;
    seat.entry += shift(1, 0.026);
    seat.aggression += shift(2, 0.062);
    seat.bluff *= 1. + shift(3, 0.25);
    seat.price_sensitivity *= 1. + shift(4, 0.13);
    seat.draw_weight *= 1. + shift(5, 0.20);
    seat.sizing *= 1. + shift(6, 0.18);
    seat.jam *= 1. + shift(7, 0.25);
    seat
}

fn random_seat(key: u64, crossed: bool) -> Seat {
    let draw = |index: u64, low, high| low + (high - low) * roll(key ^ mix_key(index));
    let family = match mix_key(key ^ 0x6118) % 3 {
        0 => Family::SequentialLogistic,
        1 => Family::BoundedThreshold,
        _ => Family::CompetingUtilities,
    };
    // Cross the attributes that are coupled in the named styles. The reserved
    // pool has tight entry with frequent bluffs, or loose entry with price-
    // sensitive calls, and uses the opposite sizing tendency of each style.
    if crossed {
        let tight = key & 1 == 0;
        return Seat {
            family,
            entry: if tight {
                draw(1, 0.58, 0.66)
            } else {
                draw(1, 0.36, 0.45)
            },
            aggression: if tight {
                draw(2, 0.47, 0.67)
            } else {
                draw(2, 0.24, 0.47)
            },
            bluff: if tight {
                draw(3, 0.24, 0.34)
            } else {
                draw(3, 0.035, 0.08)
            },
            price_sensitivity: if tight {
                draw(4, 0.48, 0.72)
            } else {
                draw(4, 1.15, 1.40)
            },
            draw_weight: draw(5, 0.46, 1.36),
            noise: draw(6, 0.045, 0.075),
            sizing: if tight {
                draw(7, 0.37, 0.56)
            } else {
                draw(7, 1.03, 1.32)
            },
            jam: if tight {
                draw(8, 0.015, 0.05)
            } else {
                draw(8, 0.12, 0.24)
            },
        };
    }
    Seat {
        family,
        entry: draw(1, 0.40, 0.60),
        aggression: draw(2, 0.16, 0.84),
        bluff: draw(3, 0.025, 0.22),
        price_sensitivity: draw(4, 0.59, 1.23),
        draw_weight: draw(5, 0.65, 1.25),
        noise: draw(6, 0.04, 0.08),
        sizing: draw(7, 0.43, 1.02),
        jam: draw(8, 0.02, 0.17),
    }
}

struct Strength {
    made: f64,
    draw: f64,
    blocker: f64,
}

#[derive(Clone, Copy, Default)]
struct Cards {
    ranks: u16,
    pairs: u16,
    trips: u16,
    quads: u16,
    suits: [u16; 4],
}

impl Cards {
    fn add(&mut self, card: u8) {
        let bit = 1 << rank(card);
        self.quads |= self.trips & bit;
        self.trips |= self.pairs & bit;
        self.pairs |= self.ranks & bit;
        self.ranks |= bit;
        self.suits[suit(card) as usize] |= bit;
    }

    fn full_house(self) -> Option<(u16, u16)> {
        let trips = top_bit(self.trips);
        let pair = top_bit(self.pairs ^ trips);
        (trips != 0 && pair != 0).then_some((trips, pair))
    }
}

fn top_bit(mask: u16) -> u16 {
    if mask == 0 {
        0
    } else {
        1 << (15 - mask.leading_zeros())
    }
}

fn wheel_ranks(mask: u16) -> u16 {
    (mask << 1) | (mask >> 12)
}

fn straight_high(mask: u16) -> u8 {
    let ranks = wheel_ranks(mask);
    (0..=9)
        .rev()
        .find(|&shift| ranks & (31 << shift) == 31 << shift)
        .map_or(0, |shift| shift + 1)
}

fn strength(hole: [u8; 2], board: &[u8]) -> Strength {
    let high = rank(hole[0]).max(rank(hole[1]));
    let low = rank(hole[0]).min(rank(hole[1]));
    let suited = suit(hole[0]) == suit(hole[1]);
    if board.is_empty() {
        let gap = f64::from((high - low).saturating_sub(1).min(5));
        let suited = f64::from(suited);
        let made = if high == low {
            0.51 + 0.037 * f64::from(high)
        } else {
            0.030
                + 0.034 * f64::from(high)
                + 0.023 * f64::from(low)
                + 0.060 * f64::from(high == 12)
                + 0.072 * suited
                + 0.057 * (1.0 - gap / 5.0)
        };
        return Strength {
            made,
            draw: 0.035 * suited,
            blocker: f64::from(high >= 11) * 0.27,
        };
    }

    let mut public = Cards::default();
    for &card in board {
        public.add(card);
    }
    let mut both = public;
    for card in hole {
        both.add(card);
    }
    let private_ranks = (1 << high) | (1 << low);
    let private_pair = private_ranks & both.pairs;
    let top_board = top_bit(public.ranks);
    let straight = straight_high(both.ranks);
    let mut flush = 0.0_f64;
    let mut flush_draw = 0.0_f64;
    let mut blocker = 0.0_f64;
    for card in hole {
        let s = suit(card) as usize;
        let r = rank(card);
        let matching = both.suits[s].count_ones();
        let on_board = public.suits[s].count_ones();
        if matching >= 5 && (on_board < 5 || public.suits[s] >> r != public.suits[s]) {
            // A distinctive strength on a five-flush board requires beating a
            // public card of that suit. Low flushes on four-flush boards are fragile.
            let beats_public_low = public.suits[s].trailing_zeros() < u32::from(r);
            if on_board < 5 || beats_public_low {
                let value = 0.81 + 0.012 * f64::from(r) - 0.067 * f64::from(on_board >= 4);
                flush = flush.max(value);
            }
        }
        if matching == 4 && board.len() < 5 {
            flush_draw = flush_draw.max(0.10 + 0.004 * f64::from(r));
        }
        if on_board >= 3 && r >= 10 {
            blocker = blocker.max(0.32 + 0.13 * f64::from(r - 10));
        }
    }
    let made = if both.quads & private_ranks != 0 && both.quads != public.quads {
        0.996
    } else if both.full_house() > public.full_house() {
        0.952
    } else if flush > 0.0 {
        flush
    } else if straight > 0 && straight > straight_high(public.ranks) {
        0.77 + 0.012 * f64::from(straight)
    } else if both.trips & !public.trips != 0 {
        0.77 + 0.007 * f64::from(high)
    } else if private_pair != 0 && both.pairs.count_ones() >= 2 && both.pairs != public.pairs {
        let side_pair = private_pair == 1 << low && low < high && public.pairs != 0;
        0.68 + 0.006 * f64::from(high) - 0.13 * f64::from(side_pair)
    } else if private_pair >= top_board {
        0.62 + 0.007 * f64::from(high)
    } else if private_pair != 0 {
        let overpairs = (public.ranks >> (1 + (15 - private_pair.leading_zeros()))).count_ones();
        0.44 + 0.008 * f64::from(high) - 0.040 * f64::from(overpairs.min(3))
    } else {
        0.055 + 0.010 * f64::from(high) + 0.005 * f64::from(low)
    };
    let mut straight_outs = 0_u16;
    if board.len() < 5 && straight == 0 {
        let ranks = wheel_ranks(both.ranks);
        let added = ranks ^ wheel_ranks(public.ranks);
        for shift in 0..=9 {
            let window = 31_u16 << shift;
            if added & window != 0 && (ranks & window).count_ones() == 4 {
                let missing = window & !ranks;
                straight_outs |= (missing >> 1) | ((missing & 1) << 12);
            }
        }
    }
    let street_factor = if board.len() == 3 { 1.0 } else { 0.72 };
    let draw = street_factor * (flush_draw + 0.057 * f64::from(straight_outs.count_ones().min(2)));
    Strength {
        made,
        draw,
        blocker,
    }
}

struct Spot {
    strength: Strength,
    call: u32,
    pot: u32,
    odds: f64,
    commitment: f64,
    other: f64,
    early: f64,
    raises: f64,
    preflop: bool,
    bounds: Option<(u32, u32)>,
}

impl Spot {
    fn new(hand: &Hand) -> Self {
        let actor = hand.to_act();
        let board = hand.board();
        let preflop = board.is_empty();
        let call = hand.to_call().min(hand.stack(actor));
        let cap = hand.hand_commit(actor) + call;
        let pot = hand.pot();
        let mut contestable = call;
        let mut other = 0;
        let mut early = 0;
        // Table order starts left of the button on later streets and left of
        // the straddle before the flop. Only public activity enters the model.
        let first = (hand.button() + if preflop { 4 } else { 1 }) % 8;
        let actor_offset = (actor + 8 - first) % 8;
        for seat in 0..8 {
            contestable += hand.hand_commit(seat).min(cap);
            if seat == actor || hand.folded(seat) {
                continue;
            }
            other += 1;
            if (seat + 8 - first) % 8 > actor_offset && !hand.all_in(seat) {
                early += 1;
            }
        }
        let rake = hand
            .zoom_rules()
            .filter(|rules| !preflop || rules.rake_preflop)
            .map_or(0, |rules| {
                (u64::from(contestable) * u64::from(rules.rake_bps) / 10_000)
                    .min(u64::from(rules.cap_bb) * u64::from(BB)) as u32
            });
        Self {
            strength: strength(hand.hole(actor), board),
            call,
            pot,
            odds: f64::from(call) / f64::from((contestable - rake).max(1)),
            commitment: f64::from(call) / f64::from(hand.stack(actor).max(1)),
            other: f64::from(other),
            early: f64::from(early),
            raises: f64::from(hand.n_raises()),
            preflop,
            bounds: hand.raise_bounds(),
        }
    }

    fn probabilities(&self, seat: &Seat) -> [f64; 3] {
        let Strength {
            made,
            draw,
            blocker,
        } = self.strength;
        let price = seat.price_sensitivity * (self.odds.min(0.95) + 0.16 * self.commitment);
        let multiway = (self.other - 1.0) / 6.0;
        let position_cost = 0.011 * self.early;
        let developed = made + seat.draw_weight * draw;
        let (continue_at, value_at) = if self.preflop {
            let reraised = 0.063 * self.raises.min(4.0);
            (
                seat.entry + position_cost + 0.19 * price + reraised,
                seat.entry + position_cost + 0.22 * price + reraised + 0.18
                    - 0.13 * seat.aggression,
            )
        } else {
            let pressure = 0.055 * (self.raises - 1.0).clamp(0.0, 3.0);
            (
                0.27 + 0.59 * price
                    + 0.105 * multiway
                    + position_cost
                    + pressure
                    + 0.47 * (seat.entry - 0.50),
                0.59 + 0.31 * price + 0.15 * multiway + position_cost + pressure
                    - 0.11 * seat.aggression,
            )
        };
        let bluff = seat.bluff * (0.26 + blocker + 2.5 * draw) * (1.0 - 0.78 * multiway)
            / (1.0 + 0.9 * self.raises);
        let value = made + 0.69 * seat.draw_weight * draw;
        let facing = self.call != 0;
        let raising = self.bounds.is_some();
        let (fold, raise) = match seat.family {
            Family::SequentialLogistic => {
                let play = if facing {
                    smooth_logistic((developed - continue_at) / seat.noise)
                } else {
                    1.0
                };
                let value_raise = smooth_logistic((value - value_at) / (seat.noise * 1.20))
                    * (0.17 + 0.80 * seat.aggression);
                let raise = if raising {
                    play * value_raise + (1.0 - play * value_raise) * bluff
                } else {
                    0.0
                };
                ((1.0 - play) * (1.0 - bluff * f64::from(raising)), raise)
            }
            Family::BoundedThreshold => {
                let draw_price = 0.24 * draw * (1.0 - self.commitment);
                let play = if facing {
                    smooth_threshold(
                        (made + 0.68 * seat.draw_weight * draw + draw_price - continue_at)
                            / seat.noise,
                    )
                } else {
                    1.0
                };
                let value_raise = smooth_threshold((made - value_at - 0.039) / (seat.noise * 1.65))
                    * (0.11 + 0.75 * seat.aggression);
                let attack =
                    (value_raise + (1.0 - value_raise) * bluff * 0.55) * f64::from(raising);
                ((1.0 - attack) * (1.0 - play), attack)
            }
            Family::CompetingUtilities => {
                let call_value = developed - continue_at;
                let attack_value = 1.05 * (value - value_at) - 0.34 * call_value;
                let fold_weight = if facing {
                    (-call_value / (1.45 * seat.noise)).clamp(-8.0, 8.0).exp()
                } else {
                    0.0
                };
                let raise_weight = if raising {
                    (0.095 + 0.52 * seat.aggression)
                        * (attack_value / seat.noise).clamp(-8.0, 4.0).exp()
                        + bluff * (1.0 + fold_weight)
                } else {
                    0.0
                };
                let total = 1.0 + fold_weight + raise_weight;
                (fold_weight / total, raise_weight / total)
            }
        };
        // Preserve nonzero support over every legal category for the separate
        // range-conditioning check. This uniform component is part of the bot.
        let floor = 0.004 / (1.0 + f64::from(facing) + f64::from(raising));
        [
            0.996 * fold + floor * f64::from(facing),
            0.996 * (1.0 - fold - raise) + floor,
            0.996 * raise + floor * f64::from(raising),
        ]
    }

    fn size(&self, hand: &Hand, seat: &Seat, key: u64, lo: u32, hi: u32) -> u32 {
        if lo == hi {
            return lo;
        }
        let key = mix_key(key);
        let variety = roll(key ^ 0x87e6_bfc1_a58b_07de);
        if variety < FULL_BAND_RATE {
            return lo + (mix_key(key ^ 0x093b_50f5_6724_26b1) % (u64::from(hi - lo) + 1)) as u32;
        }
        let pot = f64::from(self.pot + self.call);
        let effective_spr = f64::from(hi - hand.current_bet()) / pot.max(f64::from(BB));
        let value = self.strength.made.powi(4);
        let jam = seat.jam * value * (0.20 + (1.1 / effective_spr).min(1.7));
        if variety < FULL_BAND_RATE + jam {
            return hi;
        }
        let increment = if self.preflop && self.raises == 0.0 {
            f64::from(BB) * (1.9 + seat.sizing + 0.41 * (self.other - self.early - 1.0).max(0.0))
        } else {
            pot * seat.sizing * (0.82 + 0.40 * value)
        };
        let jitter =
            0.62 + 0.48 * (roll(key ^ 0x509c_5c09_de33_1b26) + roll(key ^ 0x178e_3216_1e5d_67a2));
        (f64::from(hand.current_bet()) + increment * jitter)
            .round()
            .clamp(f64::from(lo), f64::from(hi)) as u32
    }
}

fn smooth_logistic(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn smooth_threshold(x: f64) -> f64 {
    let x = (0.5 + 0.38 * x).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

fn action(hand: &Hand, seat: &Seat, key: u64) -> PlayerAction {
    let spot = Spot::new(hand);
    let [fold, passive, _] = spot.probabilities(seat);
    let category = roll(key ^ 0x9a44_f0cd_1477_e57f);
    if category < fold {
        return PlayerAction::Fold;
    }
    if category < fold + passive {
        return PlayerAction::CheckCall;
    }
    match spot.bounds {
        Some((lo, hi)) => PlayerAction::RaiseTo(spot.size(hand, seat, key, lo, hi)),
        None => PlayerAction::CheckCall,
    }
}

pub(super) struct Population {
    seed: u64,
    seats: [[Seat; 8]; POOLS.len()],
    profiles: [opponents::Profile; POOLS.len()],
}

impl Population {
    pub(super) fn new(seed: u64, fees: &Fees) -> Self {
        let recipes = [
            TIGHT_AGGRESSIVE,
            LOOSE_AGGRESSIVE,
            LOOSE_PASSIVE,
            TIGHT_WEAK,
        ];
        let seats = std::array::from_fn(|pool| {
            std::array::from_fn(|seat| {
                let key = mix_key(seed ^ PARAMETER_DOMAIN ^ ((pool as u64) << 8) ^ seat as u64);
                match pool {
                    0..=3 => vary_recipe(recipes[pool], key),
                    4 => vary_recipe(recipes[(seat + (seed % 4) as usize) % recipes.len()], key),
                    5 => random_seat(key, false),
                    _ => random_seat(key, true),
                }
            })
        });
        let warmups: Vec<_> = (0..POOLS.len())
            .into_par_iter()
            .map(|pool| {
                let mut counts = opponents::Counts::default();
                for hand_index in 0..WARMUP_HANDS {
                    let deal_key =
                        mix_key(seed ^ WARMUP_DOMAIN ^ ((pool as u64) << 32) ^ hand_index);
                    let mut deck = fresh_deck();
                    deck.shuffle(&mut SmallRng::seed_from_u64(deal_key));
                    let mut stack_rng = SmallRng::seed_from_u64(mix_key(deal_key ^ STACK_DOMAIN));
                    let stacks =
                        std::array::from_fn(|_| stack_rng.random_range(50 * BB..=300 * BB));
                    let mut hand = deal(deck, &stacks, fees, 0);
                    let mut turn = 0;
                    while !hand.is_terminal() {
                        let key = mix_key(deal_key ^ ACTION_DOMAIN ^ mix_key(turn));
                        let sample = action(&hand, &seats[pool][hand.to_act()], key);
                        counts.record(&hand, sample);
                        hand.apply(sample);
                        turn += 1;
                    }
                }
                counts
            })
            .collect();
        let profiles = std::array::from_fn(|pool| {
            let mut population = opponents::Counts::default();
            for (index, warmup) in warmups.iter().enumerate() {
                if index != pool {
                    population.merge(warmup);
                }
            }
            opponents::Profile {
                own: warmups[pool].clone(),
                population,
            }
        });
        Self {
            seed,
            seats,
            profiles,
        }
    }

    pub(super) fn action(&self, hand: &Hand, pool: usize, key: u64) -> PlayerAction {
        action(hand, &self.seats[pool][hand.to_act()], key)
    }

    pub(super) fn category_probabilities(&self, hand: &Hand, pool: usize) -> [f64; 3] {
        Spot::new(hand).probabilities(&self.seats[pool][hand.to_act()])
    }

    pub(super) fn profile(&self, pool: usize) -> opponents::Profile {
        self.profiles[pool].clone()
    }

    pub(super) fn parameters(&self) -> serde_json::Value {
        let lineups: Vec<_> = POOLS.iter().enumerate().map(|(pool, name)| {
            let profile = &self.profiles[pool];
            let opener_counts = std::array::from_fn::<_, 8, _>(|seat| profile.opening_evidence(seat));
            serde_json::json!({
                "name": name,
                "seat_parameters_btn_first": self.seats[pool],
                "public_action_observations": profile.own.observations(),
                "opening_evidence": opener_counts,
                "opening_evidence_order": ["seat_fold_call_raise_counts", "other_pools_fold_call_raise_counts", "profile_pressure_flag"]
            })
        }).collect();
        serde_json::json!({
            "format": "zoom8-independent-behavior-v1",
            "seed": self.seed,
            "provenance": "Hand-authored coefficients, independent private hand and public board feature calculations, no learned weights or Teacher policy dependencies",
            "information": "Acting seat hole cards plus visible board and public game state",
            "warmup_hands_per_pool": WARMUP_HANDS,
            "warmup_stack_chips_inclusive": [50 * BB, 300 * BB],
            "warmup_button": 0,
            "warmup_seed_domains_hex": {
                "parameters": format!("{PARAMETER_DOMAIN:016x}"),
                "deal": format!("{WARMUP_DOMAIN:016x}"),
                "stacks": format!("{STACK_DOMAIN:016x}"),
                "action": format!("{ACTION_DOMAIN:016x}")
            },
            "profile_prior": "Public actions from disjoint warmups of the other six lineups",
            "reference_parameterization": "Each seeded named lineup varies entry, aggression, bluff, price, draw, sizing and jam per seat within fixed style bands",
            "every_legal_raise_amount_probability_component": FULL_BAND_RATE,
            "lineups": lineups
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampled_behavior_is_legal_and_blind_to_hidden_cards() {
        let fees = Fees::default();
        let bots = Population::new(870171, &fees);
        let mut rng = SmallRng::seed_from_u64(79573);
        let mut seen = [false; 4];
        for pool in 0..POOLS.len() {
            for _ in 0..100 {
                let mut deck = fresh_deck();
                deck.shuffle(&mut rng);
                let stacks = [50, 300, 78, 125, 250, 151, 250, 99].map(|bb| bb * BB);
                let mut hand = deal(deck, &stacks, &fees, 0);
                while !hand.is_terminal() {
                    seen[hand.street() as usize] = true;
                    let key = rng.random::<u64>();
                    let sample = bots.action(&hand, pool, key);
                    let probabilities = bots.category_probabilities(&hand, pool);
                    let category = match sample {
                        PlayerAction::Fold => {
                            assert!(!hand.can_check());
                            0
                        }
                        PlayerAction::CheckCall => 1,
                        PlayerAction::RaiseTo(amount) => {
                            let (lo, hi) = hand.raise_bounds().unwrap();
                            assert!((lo..=hi).contains(&amount));
                            2
                        }
                    };
                    assert!(probabilities.iter().all(|prob| (0.0..=1.0).contains(prob)));
                    assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-12);
                    assert!(probabilities[category] > 0.0);
                    let mut hidden = hand.clone();
                    hidden.resample_hidden(Some(hand.to_act()), &mut rng);
                    assert_eq!(hidden.hole(hand.to_act()), hand.hole(hand.to_act()));
                    assert_eq!(hidden.board(), hand.board());
                    assert_eq!(bots.category_probabilities(&hidden, pool), probabilities);
                    assert_eq!(bots.action(&hidden, pool, key), sample);
                    hand.apply(sample);
                }
            }
        }
        assert_eq!(seen, [true; 4]);
    }

    #[test]
    fn categorical_likelihood_matches_keyed_sampling() {
        let fees = Fees::default();
        let bots = Population::new(141711, &fees);
        let mut deck = fresh_deck();
        deck.shuffle(&mut SmallRng::seed_from_u64(30581));
        let mut hand = deal(deck, &[100 * BB; 8], &fees, 0);
        while hand.street() as usize == 0 {
            hand.apply(PlayerAction::CheckCall);
        }
        for pool in 0..POOLS.len() {
            let mut counts = [0; 3];
            for key in 0..16_384 {
                counts[match bots.action(&hand, pool, key) {
                    PlayerAction::Fold => 0,
                    PlayerAction::CheckCall => 1,
                    PlayerAction::RaiseTo(_) => 2,
                }] += 1;
            }
            let probabilities = bots.category_probabilities(&hand, pool);
            assert_eq!(counts[0], 0);
            assert!(counts.iter().zip(probabilities).all(|(&count, expected)| {
                (f64::from(count) / 16_384.0 - expected).abs() < 0.02
            }));
        }
    }
}
