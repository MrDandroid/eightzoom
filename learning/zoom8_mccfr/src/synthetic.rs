//! Frozen synthetic mechanisms; no model or Teacher access.
use crate::game::{Action, State};
use sha_cards::{category, evaluate, mask_of, rank_of, suit_of};

pub const PRICE_VERSION: &str = "payable-call-eligible-gross-v2";

pub fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
pub fn action_uniform(
    seed: u64,
    cluster: u64,
    field: usize,
    hero: usize,
    actor: usize,
    street: usize,
    ordinal: u64,
) -> f64 {
    // No arm identifier: paired arms receive the same random variate at matching decisions.
    let key = seed
        ^ mix(cluster)
        ^ mix(field as u64 + 100)
        ^ mix(hero as u64 + 200)
        ^ mix(actor as u64 + 300)
        ^ mix(street as u64 + 400)
        ^ mix(ordinal + 500);
    ((mix(key) >> 11) as f64) / ((1u64 << 53) as f64)
}
pub fn sample(weights: &[f32], u: f64) -> usize {
    let total: f64 = weights.iter().map(|x| x.max(0.0) as f64).sum();
    if total <= 0.0 {
        return ((u * weights.len() as f64) as usize).min(weights.len() - 1);
    }
    let mut target = u * total;
    for (i, &w) in weights.iter().enumerate() {
        target -= w.max(0.0) as f64;
        if target < 0.0 {
            return i;
        }
    }
    weights.len() - 1
}

/// The synthetic policies receive only this visible observation, never a Deal or State.
struct Observation {
    hole: [u8; 2],
    board: Vec<u8>,
    call: u32,
    pot: u32,
    committed: u32,
    street_commit: u32,
    bb: u32,
    seat: usize,
    button: usize,
    live: usize,
}
fn observation(state: &State, actor: usize) -> Observation {
    let h = state.hand();
    let call = h.to_call().min(h.stack(actor));
    let ceiling = h.hand_commit(actor) + call;
    // Before paying: folded chips count, but chips above the caller's
    // contribution after calling belong to deeper seats or are refunded.
    let pot = (0..h.num_players())
        .map(|seat| h.hand_commit(seat).min(ceiling))
        .sum();
    Observation {
        hole: h.hole(actor),
        board: h.board().to_vec(),
        call,
        pot,
        committed: h.hand_commit(actor),
        street_commit: h.street_commit(actor),
        bb: h.big_blind(),
        seat: actor,
        button: h.button(),
        live: h.live_count(),
    }
}
fn preflop_score(hole: [u8; 2]) -> f64 {
    let hi = rank_of(hole[0]).max(rank_of(hole[1])) as f64;
    let lo = rank_of(hole[0]).min(rank_of(hole[1])) as f64;
    if hi == lo {
        return 0.48 + hi / 24.0;
    }
    (0.10
        + hi / 36.0
        + lo / 60.0
        + if suit_of(hole[0]) == suit_of(hole[1]) {
            0.08
        } else {
            0.0
        }
        + if hi - lo <= 2.0 { 0.07 } else { 0.0 })
    .min(0.95)
}
fn visible_category(o: &Observation) -> usize {
    let mut cards = o.board.clone();
    cards.extend_from_slice(&o.hole);
    category(evaluate(mask_of(&cards))) as usize
}
fn passive(menu: &[Action]) -> usize {
    menu.iter()
        .position(|a| matches!(a, Action::CheckCall))
        .expect("menu lacks call")
}
pub fn fold_or_check(menu: &[Action]) -> usize {
    menu.iter()
        .position(|a| matches!(a, Action::Fold))
        .unwrap_or_else(|| passive(menu))
}

/// Three deliberately different fixed mechanisms, synthetic and uncalibrated.
fn opponent(field: usize, o: &Observation, menu: &[Action], u: f64) -> usize {
    let call = passive(menu);
    let fold = fold_or_check(menu);
    let raises: Vec<usize> = menu
        .iter()
        .enumerate()
        .filter_map(|(i, a)| matches!(a, Action::RaiseTo(_)).then_some(i))
        .collect();
    let price = o.call as f64 / (o.pot as f64 + o.call as f64).max(1.0);
    match field {
        0 => {
            // Rank/price decision tree, no random bluffing.
            let strength = if o.board.is_empty() {
                preflop_score(o.hole)
            } else {
                [0.18, 0.43, 0.62, 0.76, 0.85, 0.90, 0.96, 0.99, 1.0][visible_category(o)]
            };
            let hurdle = 0.30 + price * 0.60 + o.live.saturating_sub(2) as f64 * 0.018;
            if o.call > 0 && strength < hurdle {
                fold
            } else if strength > 0.78 && !raises.is_empty() {
                raises[0]
            } else {
                call
            }
        }
        1 => {
            // Categorical total-hand spend budget in original BB, no rank/price threshold.
            let budget_bb = if o.board.is_empty() {
                let a = rank_of(o.hole[0]);
                let b = rank_of(o.hole[1]);
                if a == b && a >= 8 {
                    200
                } else if a == b || (a >= 10 && b >= 10) {
                    24
                } else if suit_of(o.hole[0]) == suit_of(o.hole[1]) {
                    8
                } else {
                    4
                }
            } else {
                [4, 14, 40, 90, 200, 200, 200, 200, 200][visible_category(o)]
            };
            let remaining = (budget_bb * o.bb).saturating_sub(o.committed);
            if o.call > remaining {
                return fold;
            }
            // Raise only when the budget fully covers its incremental cost.
            raises
                .iter()
                .rev()
                .copied()
                .find(|&i| match menu[i] {
                    Action::RaiseTo(to) => to.saturating_sub(o.street_commit) <= remaining / 2,
                    _ => false,
                })
                .unwrap_or(call)
        }
        _ => {
            // Stochastic loose/aggressive positional style, not a calibrated human model.
            let position = ((o.seat + 8 - o.button) % 8) as f64 / 7.0;
            let base = if o.board.is_empty() {
                preflop_score(o.hole)
            } else {
                [0.24, 0.48, 0.68, 0.80, 0.88, 0.93, 0.98, 1.0, 1.0][visible_category(o)]
            };
            let fold_p = if o.call == 0 {
                0.0
            } else {
                (0.58 - base * 0.55 + price * 0.65 - position * 0.08).clamp(0.02, 0.90)
            };
            let raise_p = (0.10 + base * 0.26 + position * 0.10 - price * 0.08).clamp(0.04, 0.58);
            if u < fold_p {
                fold
            } else if u < fold_p + raise_p && !raises.is_empty() {
                raises[((u * raises.len() as f64) as usize).min(raises.len() - 1)]
            } else {
                call
            }
        }
    }
}

/// Exact frozen mechanisms shared by independent and Teacher comparisons.
pub fn opponent_index(field: usize, state: &State, menu: &[Action], u: f64) -> usize {
    assert!(field < 3);
    opponent(
        field,
        &observation(state, state.to_act().expect("live actor")),
        menu,
        u,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{abstract_actions, ActionList, BetSizing, Deal, GameConfig};

    #[test]
    fn covered_preflop_call_costs_only_the_remaining_stack() {
        let mut cfg = GameConfig::default();
        cfg.stacks[4] = 10_000;
        let mut s = State::new(&cfg);
        let opened = observation(&s, 3);
        assert_eq!((opened.call, opened.pot), (400, 700));
        s.apply(Action::RaiseTo(12_000));
        let o = observation(&s, 4);
        assert_eq!((o.call, o.pot), (10_000, 10_700));
        let before = s.contributed(4);
        s.apply(Action::CheckCall);
        assert_eq!(s.contributed(4) - before, i64::from(o.call));
    }

    #[test]
    fn intermediate_stack_can_contest_the_main_pot_and_first_side_pot() {
        let mut cfg = GameConfig::default();
        cfg.stacks[3..=6].copy_from_slice(&[10_000, 28_000, 40_000, 16_000]);
        cfg.rake_bps = 0;
        let mut s = State::new(&cfg);
        for target in [10_000, 28_000, 40_000] { s.apply(Action::RaiseTo(target)); }
        let o = observation(&s, 6);
        assert_eq!((o.call, o.pot), (16_000, 42_700));
        s.apply(Action::CheckCall);
        while !s.is_terminal() { s.apply(Action::Fold); }
        // Seat 3's stronger hand takes the main pot including the dead blinds;
        // seat 6 wins the first side pot only. Both were eligible when calling.
        let awards = s.hand().utilities_with_ranks([0, 0, 0, 4, 1, 2, 3, 0]);
        let main = awards[3] + s.contributed(3);
        let first_side = awards[6] + s.contributed(6);
        assert_eq!((main, first_side), (40_700, 18_000));
        assert_eq!(main + first_side, i64::from(o.pot + o.call));
    }

    #[test]
    fn postflop_price_matches_settlement_with_dead_blinds_and_multiple_side_pots() {
        let mut cfg = GameConfig::default();
        cfg.stacks[3..=6].copy_from_slice(&[16_000, 28_000, 40_000, 10_000]);
        // The observation uses gross pot odds, before the hand-level fee.
        cfg.rake_bps = 0;
        let mut start = State::new(&cfg);
        start.apply(Action::RaiseTo(1_000));
        for _ in 0..3 { start.apply(Action::CheckCall); }
        for _ in 0..4 { start.apply(Action::Fold); }
        for street in [crate::game::Street::Flop, crate::game::Street::Turn, crate::game::Street::River] {
            assert_eq!(start.street(), street);
            let mut s = start.clone();
            for target in [15_000, 27_000, 39_000] {
                s.apply(Action::RaiseTo(target));
            }
            assert_eq!(s.to_act(), Some(6));
            let o = observation(&s, 6);
            assert_eq!(s.hand().pot(), 85_700);
            assert_eq!((o.call, o.pot), (9_000, 31_700));
            s.apply(Action::CheckCall);
            assert!(s.is_terminal());
            assert_eq!(s.contributed(6) - 1_000, i64::from(o.call));
            // If seat 6 has the best hand, the engine awards exactly the
            // projected gross main pot. The other layers go to deeper stacks.
            let ranks = [0, 0, 0, 1, 2, 3, 4, 0];
            let net = s.hand().utilities_with_ranks(ranks);
            assert_eq!(net[6] + s.contributed(6), i64::from(o.pot + o.call));
            if street != crate::game::Street::River {
                for _ in 0..4 { start.apply(Action::CheckCall); }
            }
        }
    }

    #[test]
    fn hidden_opponent_holes_and_future_board_do_not_change_synthetic_decisions() {
        let first = Deal::random(&mut sha_cards::Rng::new(7184));
        let mut changed = first;
        changed.deck.swap(0, 17);
        changed.deck.swap(4, 38);
        let a = State::from_deal(&GameConfig::default(), &first);
        let b = State::from_deal(&GameConfig::default(), &changed);
        assert_eq!(a.to_act(), Some(3));
        assert_eq!(a.hand().hole(3), b.hand().hole(3));
        assert_ne!(a.hand().hole(0), b.hand().hole(0));
        let mut list = ActionList::new();
        abstract_actions(&a, &BetSizing::default(), &mut list);
        for field in 0..3 {
            for u in [0., 0.1, 0.3, 0.8, 0.999] {
                assert_eq!(
                    opponent_index(field, &a, list.as_slice(), u),
                    opponent_index(field, &b, list.as_slice(), u)
                );
            }
        }
    }
}
