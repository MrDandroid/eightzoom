//! Transfer across stack vectors using public decision features rather than exact
//! deal histories. Offline fitted action values use duplicate alternative-action
//! rollouts against synthetic continuations. This is not an equilibrium solver.
use crate::cards::{fresh_deck, rank, suit};
use crate::engine::{Hand, PlayerAction, Street};
use crate::eval::eval7;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub(crate) const ACTIONS: usize = 5;
const SPECIFIC_MIN: u32 = 24;
const POOLED_MIN: u32 = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    Specific,
    Pooled,
    Fallback,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct StackPolicy {
    hands: u64,
    specific: BTreeMap<Key, Values>,
    pooled: BTreeMap<Key, Values>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
struct Key {
    street: u8,
    strength: u8,
    pressure: u8,
    live: u8,
    depth: u8,
    aggression: u8,
    position: u8,
}

#[derive(Default, Debug, Serialize, Deserialize)]
struct Values {
    // Paired alternatives share cards and continuation randomness. Every estimate
    // is normalized to the pot Hero is eligible to win after matching this bet.
    count: [u32; ACTIONS],
    sum: [f64; ACTIONS],
    sum_sq: [f64; ACTIONS],
}

impl Values {
    fn add(&mut self, outcomes: &[Option<f64>; ACTIONS]) {
        for (i, outcome) in outcomes.iter().enumerate() {
            if let Some(x) = outcome {
                self.count[i] += 1;
                self.sum[i] += x;
                self.sum_sq[i] += x * x;
            }
        }
    }

    fn best(&self, menu: &[Option<PlayerAction>; ACTIONS], min: u32) -> Option<PlayerAction> {
        let mut best = None;
        let mut best_score = f64::NEG_INFINITY;
        for (i, action) in menu.iter().enumerate() {
            let Some(action) = action else { continue };
            if self.count[i] < min {
                // Never label a decision fully learned if an available sizing
                // lacks support in this abstraction.
                return None;
            }
            let n = f64::from(self.count[i]);
            let mean = self.sum[i] / n;
            let variance = ((self.sum_sq[i] - n * mean * mean) / (n - 1.0)).max(0.0);
            let score = mean - 0.65 * (variance / n).sqrt();
            if score > best_score {
                best_score = score;
                best = Some(*action);
            }
        }
        best
    }
}

pub(crate) fn public_pot(hand: &Hand) -> u32 {
    let seat = hand.to_act();
    // Prior streets can contain side pots above this actor's total reach.
    let reachable = hand.hand_commit(seat) + hand.stack(seat);
    (0..hand.num_players())
        .map(|p| hand.hand_commit(p).min(reachable))
        .sum::<u32>()
        .max(1)
}

pub(crate) fn menu(hand: &Hand) -> [Option<PlayerAction>; ACTIONS] {
    let mut out = [None; ACTIONS];
    if !hand.can_check() {
        out[0] = Some(PlayerAction::Fold);
    }
    out[1] = Some(PlayerAction::CheckCall);
    if let Some((lo, hi)) = hand.raise_bounds() {
        let pot = public_pot(hand) + hand.to_call();
        let (a, b) = if hand.street() == Street::Preflop && hand.n_raises() == 0 {
            (4 * hand.big_blind(), 5 * hand.big_blind())
        } else {
            (hand.current_bet() + pot / 2, hand.current_bet() + pot)
        };
        let small = a.clamp(lo, hi);
        let big = b.clamp(lo, hi);
        out[2] = Some(PlayerAction::RaiseTo(small));
        if big != small {
            out[3] = Some(PlayerAction::RaiseTo(big));
        }
        // Avoid introducing a 200-BB jam into a 3.5-BB pot via pooling.
        if hi != small && hi != big && hi - hand.current_bet() <= 2 * pot {
            out[4] = Some(PlayerAction::RaiseTo(hi));
        }
    }
    out
}

// A fixed, reproducible estimate of equity against one uniformly random hand.
// It is a feature, not the distribution used by the continuation opponents.
pub(crate) fn sample_equity(hole: [u8; 2], board: &[u8], seed: u64, samples: u32) -> f64 {
    let mut pool = fresh_deck();
    let mut count = 0;
    for card in 0..52 {
        if !hole.contains(&card) && !board.contains(&card) {
            pool[count] = card;
            count += 1;
        }
    }
    let mut table = [0; 5];
    table[..board.len()].copy_from_slice(board);
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut points = 0;
    for _ in 0..samples {
        for i in 0..7 - board.len() {
            let pick = rng.random_range(i..count);
            pool.swap(i, pick);
        }
        table[board.len()..].copy_from_slice(&pool[2..7 - board.len()]);
        let a = eval7(&[
            hole[0], hole[1], table[0], table[1], table[2], table[3], table[4],
        ]);
        let b = eval7(&[
            pool[0], pool[1], table[0], table[1], table[2], table[3], table[4],
        ]);
        points += if a > b {
            2
        } else if a == b {
            1
        } else {
            0
        };
    }
    f64::from(points) / f64::from(2 * samples)
}

pub(crate) fn preflop(hole: [u8; 2]) -> f64 {
    static TABLE: OnceLock<[[f64; 13]; 13]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut table = [[0.0; 13]; 13];
        for a in 0..13 {
            for b in 0..13 {
                let canonical = [(a * 4) as u8, (b * 4 + usize::from(a >= b)) as u8];
                table[a][b] = sample_equity(canonical, &[], 17 + (a * 13 + b) as u64, 2048);
            }
        }
        table
    });
    let a = usize::from(rank(hole[0]));
    let b = usize::from(rank(hole[1]));
    if suit(hole[0]) == suit(hole[1]) {
        table[a.min(b)][a.max(b)]
    } else {
        table[a.max(b)][a.min(b)]
    }
}

fn features(hand: &Hand) -> (Key, Key) {
    let p = hand.to_act();
    let hole = hand.hole(p);
    let board = hand.board();
    let equity = if board.is_empty() {
        preflop(hole)
    } else {
        // Same visible cards give the same estimate irrespective of deal order
        // within Hero's hand, folded cards, future community cards or seat.
        let visible = hole
            .iter()
            .chain(board)
            .fold(0u64, |mask, c| mask | (1u64 << c));
        sample_equity(hole, board, visible, 64)
    };
    let call = hand.to_call().min(hand.stack(p));
    let pot = public_pot(hand) + call;
    let price = f64::from(call) / f64::from(pot);
    let max_opp = (0..hand.num_players())
        .filter(|&q| q != p && !hand.folded(q))
        .map(|q| hand.stack(q) + hand.street_commit(q))
        .max()
        .unwrap_or(0);
    let effective = (hand.stack(p) + hand.street_commit(p)).min(max_opp);
    let spr = f64::from(effective.saturating_sub(hand.current_bet())) / f64::from(pot);
    let pressure = if call == 0 {
        0
    } else if price < 0.16 {
        1
    } else if price < 0.32 {
        2
    } else {
        3
    };
    let pre = board.is_empty();
    // Preflop equity spans a relatively narrow band. Separate premium hands.
    let strength = if pre {
        [0.39, 0.43, 0.47, 0.51, 0.55, 0.59, 0.63, 0.67, 0.72, 0.79]
            .partition_point(|&x| x <= equity)
    } else {
        [0.19, 0.37, 0.54, 0.68, 0.79, 0.87, 0.94, 0.985].partition_point(|&x| x <= equity)
    } as u8;
    let seat = (p + hand.num_players() - hand.button()) % hand.num_players();
    let specific = Key {
        street: hand.street() as u8,
        strength,
        pressure,
        live: hand.live_count().min(5) as u8,
        depth: if spr < 0.5 {
            0
        } else if spr < 2.0 {
            1
        } else if spr < 6.0 {
            2
        } else {
            3
        },
        aggression: hand.n_raises().min(2),
        position: match seat {
            0 | 7 => 0,
            1..=3 => 1,
            _ => 2,
        },
    };
    let pooled = Key {
        live: if pre && hand.n_raises() == 0 {
            0
        } else if specific.live <= 2 {
            1
        } else {
            2
        },
        depth: u8::from(spr >= 2.0),
        position: 0,
        aggression: if pre {
            u8::from(hand.n_raises() > 0)
        } else {
            0
        },
        ..specific
    };
    (specific, pooled)
}

// Inexpensive continuation strength. Off-line action labels inherit the limits
// of these synthetic opponent types; independent benchmarks must use other bots.
pub(crate) fn continuation_strength(hand: &Hand) -> f64 {
    visible_strength(hand.hole(hand.to_act()), hand.board())
}

pub(crate) fn visible_strength(hole: [u8; 2], board: &[u8]) -> f64 {
    if board.is_empty() {
        return preflop(hole);
    }
    let mut ranks = [0u8; 13];
    let mut suits = [0u8; 4];
    let mut mask = 0u16;
    for &card in board.iter().chain(&hole) {
        ranks[usize::from(rank(card))] += 1;
        suits[usize::from(suit(card))] += 1;
        mask |= 1 << rank(card);
    }
    let top = board.iter().map(|&c| rank(c)).max().unwrap();
    let personal_matches = hole
        .iter()
        .map(|&c| ranks[usize::from(rank(c))])
        .max()
        .unwrap();
    let pairs = ranks.iter().filter(|&&count| count >= 2).count();
    let straight = (0..=8).any(|i| (mask >> i) & 31 == 31) || mask & 0x100f == 0x100f;
    let mut value: f64 = if personal_matches >= 4 {
        0.985
    } else if personal_matches >= 3 && pairs >= 2 {
        0.975
    } else if suits.contains(&5) || suits.iter().any(|&s| s > 5) {
        0.94
    } else if straight {
        0.89
    } else if personal_matches >= 3 {
        0.86
    } else if personal_matches >= 2 && pairs >= 2 {
        0.74
    } else if personal_matches >= 2 {
        let made_rank = hole
            .iter()
            .filter(|&&c| ranks[usize::from(rank(c))] >= 2)
            .map(|&c| rank(c))
            .max()
            .unwrap();
        if made_rank >= top {
            0.65
        } else {
            0.40 + f64::from(made_rank) * 0.012
        }
    } else {
        0.12 + f64::from(rank(hole[0]).max(rank(hole[1]))) * 0.013
    };
    if board.len() < 5 {
        if suits.contains(&4) {
            value += 0.15;
        }
        if (0..=8).any(|i| ((mask >> i) & 31).count_ones() == 4) {
            value += 0.085;
        }
    }
    value.min(0.999)
}

#[derive(Clone, Copy)]
struct Style {
    loose: f64,
    aggressive: f64,
    station: bool,
}

fn continuation(hand: &Hand, style: Style, rng: &mut SmallRng) -> PlayerAction {
    let power = continuation_strength(hand);
    let pot = public_pot(hand);
    let cost = hand.to_call().min(hand.stack(hand.to_act()));
    let price = f64::from(cost) / f64::from(pot + cost);
    let noise = rng.random_range(-0.055..0.055);
    let pre = hand.street() == Street::Preflop;
    let mut call_level = if pre {
        0.385 + 0.42 * price + 0.035 * f64::from(hand.n_raises().min(3))
    } else {
        0.24 + 0.68 * price + 0.024 * hand.live_count().min(5) as f64
    };
    if style.station {
        call_level -= if pre { 0.18 } else { 0.29 };
    }
    if cost > 0 && power + style.loose + noise < call_level {
        return PlayerAction::Fold;
    }
    let raise_level = if pre {
        0.577 + 0.054 * f64::from(hand.n_raises().min(3))
    } else {
        0.715 + 0.07 * f64::from(hand.n_raises().min(2))
    };
    let bluff = !style.station && hand.n_raises() == 0 && rng.random::<f64>() < 0.035;
    if (power + style.aggressive + noise > raise_level || bluff) && !style.station {
        let moves = menu(hand);
        let slot = if rng.random::<f64>() < 0.45 { 3 } else { 2 };
        if let Some(action) = moves[slot].or(moves[2]) {
            return action;
        }
    }
    PlayerAction::CheckCall
}

pub(crate) fn fast_continuation(hand: &Hand, seed: u64, rng: &mut SmallRng) -> PlayerAction {
    let mut style = SmallRng::seed_from_u64(seed);
    continuation(
        hand,
        Style {
            loose: style.random_range(-0.07..0.105),
            aggressive: style.random_range(-0.13..0.09),
            station: style.random_bool(0.24),
        },
        rng,
    )
}

pub(crate) fn training_opponent(hand: &Hand, style_seed: u64, rng: &mut SmallRng) -> PlayerAction {
    let mut style = SmallRng::seed_from_u64(style_seed);
    if style.random_bool(0.65) {
        let actor = hand.to_act();
        let hole = hand.hole(actor);
        let board = hand.board();
        let price = hand.to_call().min(hand.stack(actor)) as f64
            / f64::from(public_pot(hand) + hand.to_call().min(hand.stack(actor)));
        let risk = style.random_range(-0.14..0.24);
        let aggression = style.random_range(-0.08..0.30);
        let jitter = rng.random_range(-0.045..0.045);
        let power = if board.is_empty() {
            preflop(hole)
        } else {
            let equity = sample_equity(hole, board, rng.random(), 20);
            // Multiway equity depends on all hands, not just the strongest
            // opponent. The power is an approximation for this training bot.
            equity.powf(1.0 + 0.36 * (hand.live_count() - 2) as f64)
        };
        let raises = f64::from(hand.n_raises());
        let (call_level, raise_level) = if board.is_empty() {
            let position = (actor + 8 - hand.button()) % 8;
            let early = f64::from((4..=6).contains(&position));
            let premium = 0.040 * raises + 0.030 * early;
            (0.515 + premium + price * 0.35, 0.61 + premium)
        } else {
            (0.19 + price * 1.16 + 0.023 * raises, 0.62 + 0.054 * raises)
        };
        if !hand.can_check() && power + jitter < call_level + risk {
            return PlayerAction::Fold;
        }
        if power + jitter > raise_level + aggression
            || (raises == 0.0 && rng.random_bool(0.045))
        {
            let moves = menu(hand);
            let size = if rng.random_bool(0.58) { 2 } else { 3 };
            if let Some(action) = moves[size].or(moves[2]) {
                return action;
            }
        }
        return PlayerAction::CheckCall;
    }
    continuation(
        hand,
        Style {
            loose: style.random_range(-0.075..0.105),
            aggressive: style.random_range(-0.09..0.07),
            station: style.random::<f64>() < 0.25,
        },
        rng,
    )
}

impl StackPolicy {
    pub fn trained_hands(&self) -> u64 {
        self.hands
    }

    pub fn decide(&self, hand: &Hand) -> (PlayerAction, Coverage) {
        let keys = features(hand);
        let actions = menu(hand);
        if let Some(a) = self
            .specific
            .get(&keys.0)
            .and_then(|v| v.best(&actions, SPECIFIC_MIN))
        {
            return (a, Coverage::Specific);
        }
        if let Some(a) = self
            .pooled
            .get(&keys.1)
            .and_then(|v| v.best(&actions, POOLED_MIN))
        {
            return (a, Coverage::Pooled);
        }
        // A visible fallback with no statistical estimate.
        let mut rng = SmallRng::seed_from_u64(1);
        (
            continuation(
                hand,
                Style {
                    loose: 0.0,
                    aggressive: 0.0,
                    station: false,
                },
                &mut rng,
            ),
            Coverage::Fallback,
        )
    }

    pub fn train_hand(&mut self, mut hand: Hand, rng: &mut SmallRng) {
        let styles: [Style; 8] = std::array::from_fn(|_| Style {
            loose: rng.random_range(-0.045..0.085),
            aggressive: rng.random_range(-0.06..0.05),
            station: rng.random::<f64>() < 0.23,
        });
        // At most one uniformly selected observation per street per deal. Do
        // not treat multiple decisions from a repeated line as new deals.
        let mut selected: [Option<Hand>; 4] = Default::default();
        let mut seen = [0u32; 4];
        while !hand.is_terminal() {
            let s = hand.street() as usize;
            seen[s] += 1;
            if rng.random_range(0..seen[s]) == 0 {
                selected[s] = Some(hand.clone());
            }
            let a = continuation(&hand, styles[hand.to_act()], rng);
            hand.apply(a);
        }
        for node in selected.into_iter().flatten() {
            let keys = features(&node);
            let hero = node.to_act();
            let scale = f64::from(public_pot(&node) + node.to_call().min(node.stack(hero)));
            let seed: u64 = rng.random();
            let moves = menu(&node);
            let outcomes = moves.map(|action| {
                action.map(|a| {
                    if a == PlayerAction::Fold {
                        return 0.0;
                    }
                    let mut state = node.clone();
                    state.apply(a);
                    let mut local = SmallRng::seed_from_u64(seed);
                    while !state.is_terminal() {
                        let choice = continuation(&state, styles[state.to_act()], &mut local);
                        state.apply(choice);
                    }
                    (state.utilities()[hero] + i64::from(node.hand_commit(hero))) as f64 / scale
                })
            });
            self.specific.entry(keys.0).or_default().add(&outcomes);
            self.pooled.entry(keys.1).or_default().add(&outcomes);
        }
        self.hands += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{HandConfig, ZoomRules};
    use rand::seq::SliceRandom;

    fn deal(seed: u64, stacks: [u32; 8]) -> Hand {
        let mut deck = fresh_deck();
        deck.shuffle(&mut SmallRng::seed_from_u64(seed));
        Hand::new_zoom8(
            &HandConfig {
                num_players: 8,
                stack: stacks[0],
                sb: 100,
                bb: 200,
            },
            0,
            deck,
            &stacks,
            &ZoomRules::default(),
        )
    }

    #[test]
    fn unseen_is_explicit_and_open_sizes_use_original_big_blind() {
        let hand = deal(13, [22000; 8]);
        assert_eq!(StackPolicy::default().decide(&hand).1, Coverage::Fallback);
        assert_eq!(
            menu(&hand)[2..4],
            [
                Some(PlayerAction::RaiseTo(800)),
                Some(PlayerAction::RaiseTo(1000))
            ]
        );
    }

    #[test]
    fn public_features_exclude_hidden_opponents_and_runout() {
        let mut hand = deal(19, [25000; 8]);
        while hand.street() == Street::Preflop {
            hand.apply(PlayerAction::CheckCall);
        }
        let k = features(&hand);
        let actor = hand.to_act();
        hand.resample_hidden(Some(actor), &mut SmallRng::seed_from_u64(1234));
        assert_eq!(k, features(&hand));
    }

    #[test]
    fn values_require_real_counts_for_every_offered_size() {
        let hand = deal(10, [20000; 8]);
        let mut values = Values::default();
        for _ in 0..POOLED_MIN {
            values.add(&[Some(0.0), Some(0.5), Some(1.0), None, None]);
        }
        assert!(values.best(&menu(&hand), POOLED_MIN).is_none());
        for _ in 0..POOLED_MIN {
            values.add(&[None, None, None, Some(0.2), None]);
        }
        assert_eq!(
            values.best(&menu(&hand), POOLED_MIN),
            Some(PlayerAction::RaiseTo(800))
        );
    }

    #[test]
    fn one_set_of_weights_serves_an_unseen_stack_vector() {
        let first = deal(10, [20000; 8]);
        let other = deal(10, [20100, 20200, 20300, 20400, 20500, 20600, 20700, 20800]);
        let mut model = StackPolicy::default();
        let keys = features(&first);
        for _ in 0..POOLED_MIN {
            model.pooled.entry(keys.1).or_default().add(&[
                Some(0.0),
                Some(0.2),
                Some(1.0),
                Some(0.4),
                None,
            ]);
        }
        assert_eq!(
            model.decide(&other),
            (PlayerAction::RaiseTo(800), Coverage::Pooled)
        );
    }
}
