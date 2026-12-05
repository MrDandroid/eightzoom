use super::*;
use crate::engine::PlayerAction::{CheckCall, Fold, RaiseTo};

fn step(state: &mut State, hist: HistKey, sizing: &BetSizing, action: Action) -> HistKey {
    let mut menu = ActionList::new();
    abstract_actions(state, sizing, &mut menu);
    let index = menu
        .as_slice()
        .iter()
        .position(|&a| a == action)
        .unwrap_or_else(|| panic!("{action:?} is absent from {:?}", menu.as_slice()));
    let next = advance_menu_history(FORMAT_V7, state, hist, &menu, index);
    assert_eq!(next, advance_history(FORMAT_V7, state, hist, sizing, index));
    state.apply(action);
    next
}

#[test]
fn different_flop_bettors_remain_distinct_on_turn_and_river() {
    let sizing = BetSizing::formal_v5();
    let mut left = State::new(&GameConfig::default());
    let mut h = HistKey::new();
    for action in [Fold, Fold, Fold, Fold, Fold, Fold, CheckCall, CheckCall] {
        h = step(&mut left, h, &sizing, action);
    }
    assert_eq!(left.street(), Street::Flop);
    let bet = RaiseTo(left.hand().pot() / 2);
    let mut right = left.clone();
    let mut l = step(&mut left, h, &sizing, bet);
    l = step(&mut left, l, &sizing, CheckCall);
    let mut r = step(&mut right, h, &sizing, CheckCall);
    r = step(&mut right, r, &sizing, bet);
    r = step(&mut right, r, &sizing, CheckCall);
    for street in [Street::Turn, Street::River] {
        assert_eq!((left.street(), right.street()), (street, street));
        assert_eq!(left.to_act(), right.to_act());
        assert_eq!(left.hand().pot(), right.hand().pot());
        for p in 0..8 {
            assert_eq!(left.hand().stack(p), right.hand().stack(p));
            assert_eq!(left.hand().hand_commit(p), right.hand().hand_commit(p));
        }
        assert_eq!(
            history_key_v5(&left, &l, &sizing),
            history_key_v5(&right, &r, &sizing)
        );
        assert_ne!(
            history_key_v7(&left, &l, &sizing),
            history_key_v7(&right, &r, &sizing),
            "different pre-turn betting paths must get different candidate rows"
        );
        if street == Street::Turn {
            for _ in 0..2 {
                l = step(&mut left, l, &sizing, CheckCall);
                r = step(&mut right, r, &sizing, CheckCall);
            }
        }
    }
}

#[test]
fn same_last_preflop_raiser_does_not_erase_who_opened() {
    let sizing = BetSizing::formal_v5();
    let mut cfg = GameConfig::default();
    let third_seat = (State::new(&cfg).to_act().unwrap() + 2) % cfg.players;
    cfg.stacks[third_seat] = 10_000;
    let mut left = State::new(&cfg);
    let mut right = left.clone();
    let mut l = HistKey::new();
    let mut r = HistKey::new();
    // A opens to 4 BB and B calls, or A limps and B opens to 4 BB.
    for (a, b) in [(RaiseTo(800), CheckCall), (CheckCall, RaiseTo(800))] {
        l = step(&mut left, l, &sizing, a);
        r = step(&mut right, r, &sizing, b);
    }
    // C shoves the same 50 BB. Everyone else folds and the two deep stacks call.
    for action in [
        RaiseTo(10_000),
        Fold,
        Fold,
        Fold,
        Fold,
        Fold,
        CheckCall,
        CheckCall,
    ] {
        assert_eq!(left.to_act(), right.to_act());
        l = step(&mut left, l, &sizing, action);
        r = step(&mut right, r, &sizing, action);
    }
    for street in [Street::Flop, Street::Turn, Street::River] {
        assert_eq!((left.street(), right.street()), (street, street));
        assert_eq!(left.to_act(), right.to_act());
        assert_eq!(left.hand().pot(), right.hand().pot());
        for p in 0..8 {
            assert_eq!(left.hand().stack(p), right.hand().stack(p));
            assert_eq!(left.hand().hand_commit(p), right.hand().hand_commit(p));
        }
        assert_eq!(
            history_key_v5(&left, &l, &sizing),
            history_key_v5(&right, &r, &sizing)
        );
        assert_ne!(
            history_key_v7(&left, &l, &sizing),
            history_key_v7(&right, &r, &sizing)
        );
        if street != Street::River {
            for _ in 0..2 {
                l = step(&mut left, l, &sizing, CheckCall);
                r = step(&mut right, r, &sizing, CheckCall);
            }
        }
    }
}

#[test]
fn mixed_stacks_preserve_the_meaning_of_clipped_action_slots() {
    let sizing = BetSizing::formal_v5();
    let root = GameConfig::default();
    let mut short = State::new(&GameConfig {
        stacks: [10_000; 8],
        ..root.clone()
    });
    let mut deep = State::new(&root);
    // One large raise makes the same player's call an all-in in one layout
    // and an ordinary call in the other. Both calls occupy the same menu index.
    for state in [&mut short, &mut deep] {
        let mut menu = ActionList::new();
        abstract_actions(state, &sizing, &mut menu);
        let jam = *menu.as_slice().last().unwrap();
        state.apply(jam);
    }
    let prefix = HistKey::new();
    // Both all-ins label the next player's call identically across different raw amounts.
    assert_eq!(
        advance_history(FORMAT_V7, &short, prefix, &sizing, 1),
        advance_history(FORMAT_V7, &deep, prefix, &sizing, 1)
    );
    let mut covering = GameConfig::default();
    let opener = State::new(&covering).to_act().unwrap();
    covering.stacks[opener] = 10_000;
    let mut state = State::new(&covering);
    let mut menu = ActionList::new();
    abstract_actions(&state, &sizing, &mut menu);
    assert_eq!(menu.as_slice().last(), Some(&RaiseTo(10_000)));
    state.apply(RaiseTo(10_000));
    assert!(state.hand().to_call() < state.hand().stack(state.hand().to_act()));
    assert_ne!(
        advance_history(FORMAT_V7, &short, prefix, &sizing, 1),
        advance_history(FORMAT_V7, &state, prefix, &sizing, 1)
    );
    assert_eq!(
        advance_history(FORMAT_V6, &short, prefix, &sizing, 1),
        advance_history(FORMAT_V6, &state, prefix, &sizing, 1)
    );
}

#[test]
fn private_and_future_cards_do_not_enter_the_public_history() {
    let cfg = GameConfig::default();
    let sizing = BetSizing::formal_v5();
    let mut rng = sha_cards::Rng::new(491);
    let mut left = State::from_deal(&cfg, &crate::game::Deal::random(&mut rng));
    let mut right = State::from_deal(&cfg, &crate::game::Deal::random(&mut rng));
    let mut l = HistKey::new();
    let mut r = HistKey::new();
    for action in [
        Fold, Fold, Fold, Fold, Fold, Fold, CheckCall, CheckCall, CheckCall, CheckCall, CheckCall,
        CheckCall,
    ] {
        l = step(&mut left, l, &sizing, action);
        r = step(&mut right, r, &sizing, action);
        assert_eq!(l, r);
        assert_eq!(
            history_key_v7(&left, &l, &sizing),
            history_key_v7(&right, &r, &sizing)
        );
    }
    assert_eq!(left.street(), Street::River);
}
