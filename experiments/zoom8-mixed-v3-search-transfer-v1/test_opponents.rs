use super::*;
use zoom8_mccfr::game::{abstract_actions, ActionList, BetSizing, Deal, GameConfig};
use zoom8_mccfr::sha_cards::Rng;

#[test]
fn sampling_shares_a_tied_showdown_among_all_live_hands() {
    let board = [32, 36, 40, 44, 48]; // royal flush in one suit
    let q = sample_share([0, 1], &board, 3);
    assert!((q - 0.25_f64).abs() < 1e-12);
}

#[test]
fn open_ended_draw_uses_an_actual_private_rank() {
    let d = texture([24, 29], &[16, 21, 3]); // 6,7 on board and private 8,9
    assert!(d.straight_outs >= 8);
    let board_straight = texture([0, 5], &[20, 24, 28, 32, 36]);
    assert!(board_straight.tier < 3);
}

#[test]
fn hidden_cards_and_undealt_river_do_not_change_actions() {
    let initial = Deal::random(&mut Rng::new(22145));
    let cfg = GameConfig::default();
    for depth in [0, 1, 2, 3] {
        let mut a = State::from_deal(&cfg, &initial);
        while a.street().idx() < depth {
            a.apply(Action::CheckCall);
        }
        let hero = a.to_act().unwrap();
        let mut altered = initial;
        let other = (hero + 1) % 8;
        altered.deck.swap(2 * other, 45);
        if depth < 3 {
            altered.deck.swap(20, 44);
        }
        let mut b = State::from_deal(&cfg, &altered);
        while b.street().idx() < depth {
            b.apply(Action::CheckCall);
        }
        let mut list = ActionList::new();
        abstract_actions(&a, &BetSizing::default(), &mut list);
        for field in 0..3 {
            for ticket in [0.01, 0.29, 0.65, 0.97] {
                let i = choose(field, &a, list.as_slice(), ticket);
                assert!(i < list.len());
                assert_eq!(i, choose(field, &b, list.as_slice(), ticket));
            }
        }
    }
}
