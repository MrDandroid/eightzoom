use super::*;
#[test]
fn unhydrated_holes_fail_closed() {
    assert!(!covered(&[(0, 4096), (8192, 12288)], 4090, 10));
    assert!(covered(&[(0, 4096), (4096, 8192)], 4090, 10));
}
#[test]
fn distributions_and_menu_must_match() {
    assert!(validate_distribution(&[128, 127], 2).is_ok());
    assert!(validate_distribution(&[128, 127], 3).is_err());
    assert!(validate_distribution(&[0, 0], 2).is_err());
    assert!(validate_distribution(&[], 0).is_err());
}
#[test]
fn requests_reveal_only_actor_and_visible_board() {
    let cfg = GameConfig::new(6);
    let deal = Deal::random(&mut Rng::new(42));
    let state = State::new(&cfg);
    let row = visible_context(&state, &deal, HistKey::new(), &[], 0, 0, 0);
    assert_eq!(row["hole"], json!(deal.holes[state.to_act().unwrap()]));
    assert_eq!(row["board"], json!([]));
    for forbidden in ["holes", "deal", "seed", "future_board"] {
        assert!(row.get(forbidden).is_none());
    }
}

#[test]
fn all_four_streets_have_only_visible_actor_information() {
    let mut hand = Hand::new(9);
    let mut streets = [false; 4];
    while !hand.state.is_terminal() {
        let street = hand.state.street();
        let row = visible_context(
            &hand.state,
            &hand.deal,
            hand.hist,
            &hand.public,
            hand.id,
            hand.ply,
            0,
        );
        let seat = hand.state.to_act().unwrap();
        assert_eq!(row["hole"], json!(hand.deal.holes[seat]));
        assert_eq!(row["board"], json!(&hand.deal.board[..street.board_len()]));
        assert_eq!(
            row["board"].as_array().unwrap().len(),
            [0, 3, 4, 5][street.idx()]
        );
        for forbidden in ["holes", "deal", "seed", "future_board"] {
            assert!(row.get(forbidden).is_none());
        }
        streets[street.idx()] = true;
        let kind = if hand.state.legal().can_check {
            "check"
        } else {
            "call"
        };
        let index = row["actions"]
            .as_array()
            .unwrap()
            .iter()
            .position(|a| a["kind"] == kind)
            .unwrap();
        hand.apply(index).unwrap();
    }
    assert_eq!(streets, [true; 4]);
    let payoff = hand.state.payoffs(&hand.deal);
    assert_eq!(payoff.iter().sum::<i32>(), 0);
    assert_eq!(payoff.iter().map(|x| 10_000 + x).sum::<i32>(), 60_000);
}

#[test]
fn final_distribution_uses_upstream_normalized_law_and_concrete_actions() {
    let menu = json!([{"kind":"fold"},{"kind":"call"},{"kind":"raise","to":300}]);
    let weights = [128.0f32 / 255.0, 127.0f32 / 255.0, 0.0];
    let d = actual_distribution(&menu, &weights).unwrap();
    let sum: f64 = weights.iter().map(|&x| x as f64).sum();
    assert_eq!(d.prob(0), weights[0] as f64 / sum);
    assert_eq!(d.action(d.sample(0.0)), Action::Fold);
    assert_eq!(d.action(d.sample(0.999999)), Action::Call);
    assert!(actual_distribution(&menu, &[0.0, 0.0, 0.0]).is_err());
    assert!(actual_distribution(&menu, &[1.0]).is_err());
}
