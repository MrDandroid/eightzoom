//! Independently specified synthetic policies. A policy receives only its own cards and public observations.
use std::cell::RefCell;
use zoom8_mccfr::game::{Action, State};
use zoom8_mccfr::sha_cards::{bit, category, evaluate, mask_of};

pub const SOURCES: [&str; 3] = [
    "sampled_equity_utility",
    "draw_potential_ladder",
    "initiative_pressure_mix",
];

struct Visible<'a> {
    h: [u8; 2],
    board: &'a [u8],
    live: usize,
    behind: usize,
    raises: usize,
    cost: u32,
    pot: u32,
    already: u32,
    effective: u32,
}

pub fn choose(field: usize, s: &State, menu: &[Action], u: f64) -> usize {
    let hand = s.hand();
    let p = hand.to_act();
    let first = (hand.button() + if hand.board().is_empty() { 4 } else { 1 }) % 8;
    let rank = |n: usize| (n + 8 - first) % 8;
    let other = (0..8).filter(|&n| n != p && !hand.folded(n));
    let behind = other
        .clone()
        .filter(|&n| !hand.all_in(n) && rank(n) > rank(p))
        .count();
    let largest_to = other
        .map(|n| hand.stack(n) + hand.street_commit(n))
        .max()
        .unwrap_or(0);
    let v = Visible {
        h: hand.hole(p),
        board: hand.board(),
        live: hand.live_count(),
        behind,
        raises: hand.n_raises() as usize,
        cost: hand.to_call().min(hand.stack(p)),
        pot: hand.pot(),
        already: hand.street_commit(p),
        effective: largest_to
            .saturating_sub(hand.street_commit(p))
            .min(hand.stack(p)),
    };
    let m = Menu::new(menu);
    match field {
        0 => equity_utility(&v, &m),
        1 => draw_ladder(&v, &m, u),
        2 => pressure_mix(&v, &m, u),
        _ => unreachable!("unregistered evaluation source"),
    }
}

struct Menu<'a> {
    a: &'a [Action],
    passive: usize,
    fold: usize,
}
impl<'a> Menu<'a> {
    fn new(a: &'a [Action]) -> Self {
        let passive = a
            .iter()
            .position(|x| matches!(x, Action::CheckCall))
            .expect("legal passive action");
        let fold = a
            .iter()
            .position(|x| matches!(x, Action::Fold))
            .unwrap_or(passive);
        Self { a, passive, fold }
    }
    fn raise(&self, large: bool) -> usize {
        let mut raises = self
            .a
            .iter()
            .enumerate()
            .filter(|(_, a)| matches!(a, Action::RaiseTo(_)));
        let first = raises.next();
        if large {
            raises.next().or(first).map_or(self.passive, |(i, _)| i)
        } else {
            first.map_or(self.passive, |(i, _)| i)
        }
    }
}

// SplitMix64 for an independent deterministic chance stream from visible cards. No deal seed.
fn next(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
fn sample_share(h: [u8; 2], board: &[u8], others: usize) -> f64 {
    let private = mask_of(&h);
    let public = mask_of(board);
    let mut seed =
        private.rotate_left(11) ^ public ^ (others as u64).rotate_left(43) ^ 0xefd9c59441824272;
    let mut deck = [0u8; 52];
    let mut n = 0;
    for card in 0..52u8 {
        if bit(card) & (private | public) == 0 {
            deck[n] = card;
            n += 1;
        }
    }
    let need = 5 - board.len();
    let mut score = 0.;
    for _ in 0..32 {
        for i in 0..need + 2 * others {
            let j = i + ((next(&mut seed) as u128 * (n - i) as u128) >> 64) as usize;
            deck.swap(i, j);
        }
        let mut complete = public;
        for c in &deck[..need] {
            complete |= bit(*c);
        }
        let ours = evaluate(private | complete);
        let mut ties = 1;
        let mut beaten = false;
        for k in 0..others {
            let theirs = evaluate(complete | bit(deck[need + 2 * k]) | bit(deck[need + 2 * k + 1]));
            if theirs > ours {
                beaten = true;
                break;
            }
            ties += usize::from(theirs == ours);
        }
        if !beaten {
            score += 1. / ties as f64;
        }
    }
    score / 32.
}
thread_local! {
    static OPENING:RefCell<[[f64;169];4]>=const {RefCell::new([[-1.;169];4])};
}
fn equity_utility(v: &Visible, m: &Menu) -> usize {
    // At an unopened table many seats are still to act. Forecast 1–3 continuing opponents.
    let others = if v.board.is_empty() {
        (1 + v.behind / 3).min(v.live - 1)
    } else {
        (v.live - 1).min(4)
    };
    let share = if v.board.is_empty() {
        let lo = (v.h[0] / 4).min(v.h[1] / 4) as usize;
        let hi = (v.h[0] / 4).max(v.h[1] / 4) as usize;
        let suited = v.h[0] % 4 == v.h[1] % 4;
        let key = if suited { 13 * lo + hi } else { 13 * hi + lo };
        OPENING.with(|c| {
            let mut cache = c.borrow_mut();
            let x = &mut cache[others - 1][key];
            if *x < 0. {
                *x = sample_share(
                    [(hi * 4) as u8, (lo * 4 + usize::from(!suited)) as u8],
                    &[],
                    others,
                );
            }
            *x
        })
    } else {
        sample_share(v.h, v.board, others)
    };
    let pot = f64::from(v.pot).max(1.);
    let cost = f64::from(v.cost);
    // Discount raw showdown share for unresolved betting and adverse selection after raises.
    let realization = if v.board.len() == 5 {
        1.
    } else {
        0.83 + 0.12 / (1. + v.behind as f64)
    };
    let q = share * realization * (1. - 0.06 * v.raises.min(3) as f64);
    let mut best = m.fold;
    let mut best_ev = if cost == 0. { q * pot } else { 0. };
    for (i, a) in m.a.iter().enumerate() {
        let ev = match a {
            Action::Fold => 0.,
            Action::CheckCall => q * (pot + cost) - cost,
            Action::RaiseTo(to) => {
                let paid = f64::from(to.saturating_sub(v.already).min(v.effective));
                let extra = (paid - cost).max(0.);
                let ratio = extra / (pot + cost);
                let all_fold = (ratio / (ratio + 1.7)).powi(others as i32);
                let called = q.powf(1. + 1.1 * ratio.min(5.));
                all_fold * pot + (1. - all_fold) * (called * (pot + paid + extra) - paid)
            }
        };
        if ev > best_ev || (i == m.passive && ev == best_ev) {
            best_ev = ev;
            best = i;
        }
    }
    best
}

#[derive(Clone, Copy)]
struct Texture {
    tier: u8,
    straight_outs: u8,
    flush_draw: bool,
}
fn texture(h: [u8; 2], board: &[u8]) -> Texture {
    let mut counts = [0u8; 13];
    let mut suits = [0u8; 4];
    let mut seen = 0u16;
    for &c in board {
        counts[(c / 4) as usize] += 1;
        suits[(c % 4) as usize] += 1;
        seen |= 1 << (c / 4);
    }
    let high_board = board.iter().map(|c| c / 4).max().unwrap_or(0);
    let mut all = seen;
    let mut flush_draw = false;
    for card in h {
        all |= 1 << (card / 4);
        suits[(card % 4) as usize] += 1;
    }
    if board.len() < 5 {
        flush_draw = h.iter().any(|c| suits[(c % 4) as usize] == 4);
    }
    // A straight completion must use a rank the private hand adds to the public board.
    let mut missing = 0u16;
    if board.len() < 5 {
        for run in std::iter::once((1 << 12) | 15).chain((0..9).map(|i| 31 << i)) {
            let need = run & !all;
            if need.count_ones() == 1 && run & (all & !seen) != 0 {
                missing |= need;
            }
        }
    }
    let n = if board.len() >= 3 {
        evaluate(mask_of(board) | mask_of(&h))
    } else {
        0
    };
    let cat = category(n) as u8;
    let public_only = board.len() == 5 && n == evaluate(mask_of(board));
    let pocket = h[0] / 4 == h[1] / 4;
    let private_pair = h.iter().any(|c| counts[(c / 4) as usize] > 0);
    let board_trip = counts.iter().any(|&c| c >= 3);
    let tier = if public_only {
        0
    } else if cat >= 4
        || (cat == 3 && !board_trip)
        || (cat == 2 && private_pair && h.iter().all(|c| counts[(c / 4) as usize] > 0))
    {
        3
    } else if (pocket && h[0] / 4 >= high_board) || h.iter().any(|c| c / 4 == high_board) {
        2
    } else if pocket || private_pair {
        1
    } else {
        0
    };
    Texture {
        tier,
        straight_outs: (4 * missing.count_ones()) as u8,
        flush_draw,
    }
}
fn draw_ladder(v: &Visible, m: &Menu, u: f64) -> usize {
    let ranks = [v.h[0] / 4, v.h[1] / 4];
    let hi = ranks[0].max(ranks[1]);
    let lo = ranks[0].min(ranks[1]);
    let suited = v.h[0] % 4 == v.h[1] % 4;
    if v.board.is_empty() {
        let premium = (hi == lo && hi >= 8) || (hi == 12 && lo >= 10);
        let playable = hi == lo
            || lo >= 8
            || (suited && (hi == 12 || hi - lo <= 2))
            || (v.behind <= 2 && hi >= 10 && lo >= 5);
        return if premium && (v.raises < 2 || hi == lo) {
            m.raise(false)
        } else if playable && (v.raises < 2 || premium) {
            m.passive
        } else {
            m.fold
        };
    }
    let t = texture(v.h, v.board);
    let outs = if t.flush_draw {
        9 + t.straight_outs * 3 / 4
    } else {
        t.straight_outs
    };
    let odds = v.cost as f64 / (v.pot as f64 + v.cost as f64).max(1.);
    let cards_to_come = 5 - v.board.len();
    let draw = 1. - (1. - f64::from(outs) / 46.).powi(cards_to_come as i32);
    if t.tier == 3 {
        return if u < (if v.cost > 0 { 0.58 } else { 0.77 }) {
            m.raise(true)
        } else {
            m.passive
        };
    }
    if t.tier == 2 {
        return if v.cost == 0 && u < 0.46 {
            m.raise(false)
        } else if odds < 0.42 + 0.08 * draw {
            m.passive
        } else {
            m.fold
        };
    }
    if v.cost == 0 {
        return if outs >= 8 && u < 0.33 {
            m.raise(false)
        } else {
            m.passive
        };
    }
    if odds <= draw + if t.tier == 1 { 0.21 } else { 0.025 } {
        m.passive
    } else {
        m.fold
    }
}

// Position/initiative controller: draw a role for this betting opportunity. Aggression is
// polarized by private blockers and board texture, not a made-hand expenditure limit.
fn pressure_mix(v: &Visible, m: &Menu, u: f64) -> usize {
    let late = v.behind <= 1;
    let hi = (v.h[0] / 4).max(v.h[1] / 4);
    let lo = (v.h[0] / 4).min(v.h[1] / 4);
    let suited = v.h[0] % 4 == v.h[1] % 4;
    let blocker = hi >= 11;
    if v.board.is_empty() {
        let good = lo >= 9 || (hi == lo && hi >= 6) || (hi == 12 && lo >= 7);
        let connected = (suited && (hi - lo <= 3 || blocker)) || hi == lo;
        let aggro = if v.raises == 0 {
            if good {
                0.80
            } else if late && (blocker || connected) {
                0.46
            } else if connected {
                0.18
            } else {
                0.03
            }
        } else if good {
            0.33
        } else if v.raises == 1 && late && blocker {
            0.13
        } else {
            0.015
        };
        let cont = if good {
            0.98
        } else if connected {
            if v.raises <= 1 {
                0.78
            } else {
                0.28
            }
        } else if (late || blocker) && v.raises <= 1 {
            0.48
        } else {
            0.16
        };
        return if u < aggro {
            m.raise(v.raises > 0 && good)
        } else if u < cont {
            m.passive
        } else {
            m.fold
        };
    }
    let high_board = v.board.iter().map(|c| c / 4).max().unwrap();
    let paired_hole = v.h.iter().any(|h| v.board.iter().any(|b| h / 4 == b / 4));
    let pair = paired_hole || hi == lo;
    let nut_suit =
        v.h.iter()
            .any(|c| c / 4 == 12 && v.board.iter().filter(|b| *b % 4 == c % 4).count() >= 2);
    let cat = category(evaluate(mask_of(v.board) | mask_of(&v.h))) as usize;
    let large = cat >= 3 || nut_suit;
    if v.cost == 0 {
        let probe = if late { 0.57 } else { 0.27 };
        let bias = if large {
            0.20
        } else if pair && hi >= high_board {
            0.12
        } else if blocker {
            0.06
        } else {
            0.
        };
        return if u < (probe + bias) / (1. + 0.17 * v.live.saturating_sub(2) as f64) {
            m.raise(large)
        } else {
            m.passive
        };
    }
    let price = v.cost as f64 / (v.pot as f64 + v.cost as f64);
    let raised = v.raises >= 2;
    let reattack = if cat >= 3 {
        0.54
    } else if nut_suit && !raised {
        0.24
    } else if blocker && late && !raised {
        0.11
    } else {
        0.025
    };
    let defend = if cat >= 3 {
        0.98
    } else if pair {
        0.88
    } else if nut_suit {
        0.76
    } else if late {
        0.53
    } else {
        0.35
    };
    if u < reattack {
        m.raise(large)
    } else if u < defend - price * (if large { 0.06 } else { 0.62 }) {
        m.passive
    } else {
        m.fold
    }
}

#[cfg(test)]
#[path = "test_opponents.rs"]
mod tests;
