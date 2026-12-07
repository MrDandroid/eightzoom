use std::{collections::BTreeMap, fs::File, io};
use zoom8_mccfr::{game::{abstract_actions, Action, ActionList, BetSizing, GameConfig}, mixed};
use serde_json::{json, Value};

fn main() {
    let config_path = std::env::args().nth(1).expect("frozen V7 config path");
    let cfg: Value = serde_json::from_reader(File::open(config_path).unwrap()).unwrap();
    assert_eq!(cfg["format"], mixed::FORMAT_V7);
    let game: GameConfig = serde_json::from_value(cfg["game"].clone()).unwrap();
    let sizing: BetSizing = serde_json::from_value(cfg["sizing"].clone()).unwrap();
    assert_eq!(sizing, BetSizing::formal_v5());
    let stacks = mixed::sample_stacks(11, 563851);
    assert_eq!(stacks, [53317, 57395, 55125, 53513, 55587, 55526, 58456, 52391]);
    let traces: Vec<Vec<(usize, i32)>> = serde_json::from_reader(io::stdin().lock()).unwrap();
    let mut actions_checked = 0;
    let mut roles = BTreeMap::<i32, usize>::new();
    let mut final_street_depths = BTreeMap::<u8, usize>::new();
    for trace in &traces {
        let mut state = mixed::root(&game, 11, 563851);
        for &(street, role) in trace {
            assert!(!state.is_terminal());
            assert_eq!(state.street().idx(), street);
            let mut menu = ActionList::new();
            abstract_actions(&state, &sizing, &mut menu);
            let hand = state.hand();
            let action = match role {
                0 => Action::Fold,
                -1 => Action::CheckCall,
                -2 => Action::RaiseTo(hand.raise_bounds().unwrap().1),
                1 => Action::RaiseTo(hand.raise_bounds().unwrap().0),
                pct if pct > 1 => {
                    let called = u64::from(hand.pot() + hand.to_call().min(hand.stack(hand.to_act())));
                    let value = hand.current_bet() + ((called * pct as u64 + 50) / 100) as u32;
                    assert!(value < hand.raise_bounds().unwrap().1);
                    Action::RaiseTo(value)
                }
                _ => panic!("unknown role"),
            };
            assert!(menu.as_slice().contains(&action), "{role:?} {trace:?}");
            *roles.entry(role).or_default() += 1;
            actions_checked += 1;
            state.apply(action);
        }
        assert!(!state.is_terminal());
        assert_eq!(state.street().idx(), 3);
        let mut menu = ActionList::new();
        abstract_actions(&state, &sizing, &mut menu);
        assert!(menu.as_slice().contains(&Action::Fold));
        assert!(menu.as_slice().contains(&Action::CheckCall));
        *final_street_depths.entry(state.hand().n_raises()).or_default() += 1;
    }
    assert_eq!(traces.len(), 4096);
    println!("{}", json!({"engine_checked_prefixes":traces.len(), "engine_checked_steps":actions_checked,
        "role_counts":roles, "river_final_raise_depths":final_street_depths, "root_iteration":563851,
        "source_root_stacks_ticks":stacks, "zero_invalid_steps":true}));
}
