//! The two witnessed histories have identical turn cards, price, stacks, actor and menu.
use zoom8_mccfr::game::{
    abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State, Street,
};

#[derive(Clone, Copy)]
pub enum FlopLine {
    FirstBets,
    SecondBets,
    BothCheck,
}

pub fn menu(state: &State, sizing: &BetSizing) -> ActionList {
    let mut actions = ActionList::new();
    abstract_actions(state, sizing, &mut actions);
    actions
}

pub fn turn_decision(
    sizing: &BetSizing,
    flop: FlopLine,
    advance: impl Fn(&State, HistKey, &ActionList, usize) -> HistKey,
) -> (State, HistKey) {
    // Same mixed stack vector and full deal for both paths. Only observed actions differ.
    let game = GameConfig {
        stacks: [18000, 26000, 41000, 35000, 30000, 25000, 57000, 20000],
        ..Default::default()
    };
    let deal = Deal::random(&mut sha_cards::Rng::new(314159));
    let mut state = State::from_deal(&game, &deal);
    let mut hist = HistKey::new();
    let apply = |s: &mut State, h: &mut HistKey, action: Action| {
        let actions = menu(s, sizing);
        let index = actions
            .as_slice()
            .iter()
            .position(|&a| a == action)
            .expect("legal fixture action");
        *h = advance(s, *h, &actions, index);
        s.apply(action);
    };
    let bet = |s: &mut State, h: &mut HistKey| {
        let action = menu(s, sizing)
            .as_slice()
            .iter()
            .copied()
            .find(|a| matches!(a, Action::RaiseTo(_)))
            .unwrap();
        apply(s, h, action);
    };
    while state.street() == Street::Preflop {
        let a = if matches!(state.to_act().unwrap(), 1 | 2) {
            Action::CheckCall
        } else {
            Action::Fold
        };
        apply(&mut state, &mut hist, a);
    }
    assert_eq!(state.street(), Street::Flop);
    match flop {
        FlopLine::FirstBets => {
            bet(&mut state, &mut hist);
            apply(&mut state, &mut hist, Action::CheckCall);
        }
        FlopLine::SecondBets => {
            apply(&mut state, &mut hist, Action::CheckCall);
            bet(&mut state, &mut hist);
            apply(&mut state, &mut hist, Action::CheckCall);
        }
        FlopLine::BothCheck => {
            apply(&mut state, &mut hist, Action::CheckCall);
            apply(&mut state, &mut hist, Action::CheckCall);
        }
    }
    assert_eq!(state.street(), Street::Turn);
    apply(&mut state, &mut hist, Action::CheckCall);
    bet(&mut state, &mut hist);
    assert!(state.hand().to_call() > 0);
    (state, hist)
}
