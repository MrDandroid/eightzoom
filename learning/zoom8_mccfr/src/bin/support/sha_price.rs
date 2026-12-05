//! Diagnostic policy for unresolved decisions. Port of `mc_equity` and `fallback_action`
//! in Sharingan `arena/bench/src/bp.rs` at 6a11d9b4e44e4819ed5eacb53552118ed1374f1b.
//! Uses the training menu so both arms stay inside the same game tree.

use zoom8_mccfr::game::{Action, State};
use zoom8_mccfr::sha_cards::{self as cards, Card};

fn sampled_equity(hole: [Card; 2], board: &[Card], opponents: usize) -> f64 {
    const SAMPLES: u32 = 400;
    let board_mask = cards::mask_of(board);
    let hero_mask = cards::mask_of(&hole);
    let visible = board_mask | hero_mask;
    let mut remaining: Vec<_> = cards::cards_in(cards::FULL_DECK & !visible).collect();
    // Sharingan seeds from visible cards, independent of the actual deal and action RNGs.
    let mut rng = cards::Rng::new(visible ^ 0x9E37_79B9_7F4A_7C15);
    let board_needed = 5 - board.len();
    let draw_count = board_needed + 2 * opponents;
    let mut share = 0.;
    for _ in 0..SAMPLES {
        for k in 0..draw_count {
            let j = k + rng.below((remaining.len() - k) as u32) as usize;
            remaining.swap(k, j);
        }
        let community = board_mask | cards::mask_of(&remaining[..board_needed]);
        let hero_rank = cards::evaluate(community | hero_mask);
        let mut winners = 1;
        for pair in remaining[board_needed..draw_count].chunks_exact(2) {
            let opponent_rank = cards::evaluate(community | cards::mask_of(pair));
            if opponent_rank > hero_rank {
                winners = 0;
                break;
            }
            if opponent_rank == hero_rank {
                winners += 1;
            }
        }
        if winners > 0 {
            share += 1. / f64::from(winners);
        }
    }
    share / f64::from(SAMPLES)
}

fn action_for_equity(state: &State, menu: &[Action], equity: f64) -> usize {
    let hand = state.hand();
    let call = f64::from(hand.to_call().min(hand.stack(hand.to_act())));
    let pot_after_call = f64::from(hand.pot()) + call;
    let checking = hand.can_check();
    let fraction = if checking && equity > 0.70 {
        Some(0.75)
    } else if !checking && equity > 0.85 {
        Some(1.)
    } else {
        None
    };
    if let (Some(fraction), Some((minimum, maximum))) = (fraction, hand.raise_bounds()) {
        let target = (f64::from(hand.current_bet()) + (pot_after_call * fraction).round())
            .clamp(f64::from(minimum), f64::from(maximum)) as u32;
        // Upstream can emit any legal amount. Here choose the nearest menu raise, lesser on ties.
        if let Some((_, _, index)) = menu
            .iter()
            .enumerate()
            .filter_map(|(index, action)| match action {
                Action::RaiseTo(to) => Some((to.abs_diff(target), *to, index)),
                _ => None,
            })
            .min()
        {
            return index;
        }
    }
    let action = if checking || equity > call / pot_after_call + 0.12 {
        Action::CheckCall
    } else {
        Action::Fold
    };
    menu.iter()
        .position(|&candidate| candidate == action)
        .expect("invalid decision menu")
}

pub(crate) fn choose_with_equity(state: &State, menu: &[Action]) -> (usize, f64) {
    let actor = state
        .to_act()
        .expect("fallback requires a nonterminal state");
    let h = state.hand();
    let equity = sampled_equity(h.hole(actor), h.board(), h.live_count() - 1);
    (action_for_equity(state, menu, equity), equity)
}

#[allow(dead_code)]
pub(crate) fn choose(state: &State, menu: &[Action]) -> usize {
    choose_with_equity(state, menu).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use zoom8_mccfr::game::{abstract_actions, ActionList, BetSizing, Deal, GameConfig};

    #[test]
    fn ties_share_with_every_live_player() {
        let board = cards::parse_cards("AsKsQsJsTs").unwrap();
        let hole = [cards::card(0, 0), cards::card(2, 0)];
        for opponents in 1..=7 {
            let share = sampled_equity(hole, &board, opponents);
            assert!((share - 1. / (opponents + 1) as f64).abs() < 1e-12);
        }
    }

    #[test]
    fn legal_menu_and_price_thresholds() {
        let state = State::new(&GameConfig::default());
        let mut menu = ActionList::new();
        abstract_actions(&state, &BetSizing::formal_v5(), &mut menu);
        let m = menu.as_slice();
        let cutoff = 400. / 1100. + 0.12;
        assert_eq!(m[action_for_equity(&state, m, cutoff)], Action::Fold);
        assert_eq!(
            m[action_for_equity(&state, m, cutoff + 1e-8)],
            Action::CheckCall
        );
        assert_eq!(m[action_for_equity(&state, m, 0.85)], Action::CheckCall);
        assert_eq!(m[action_for_equity(&state, m, 0.86)], Action::RaiseTo(1500));
    }

    #[test]
    fn hidden_cards_and_runout_cannot_change_preflop_decision() {
        let config = GameConfig::default();
        let mut deal = Deal::random(&mut cards::Rng::new(11));
        let first = State::from_deal(&config, &deal);
        let mut menu = ActionList::new();
        abstract_actions(&first, &BetSizing::formal_v5(), &mut menu);
        let actor = first.to_act().unwrap();
        let seat = (actor + 1) % 8;
        deal.deck.swap(2 * seat, 16);
        deal.deck.swap(2 * seat + 1, 19);
        let second = State::from_deal(&config, &deal);
        assert_eq!(first.hand().hole(actor), second.hand().hole(actor));
        assert_ne!(first.hand().hole(seat), second.hand().hole(seat));
        assert_eq!(
            choose_with_equity(&first, menu.as_slice()),
            choose_with_equity(&second, menu.as_slice())
        );
    }
}
