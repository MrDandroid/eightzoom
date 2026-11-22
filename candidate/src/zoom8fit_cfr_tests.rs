use super::*;

#[test]
fn counterfactual_labels_use_current_policy_value() {
    let sigma = [0.25, 0.75, 0.0, 0.0, 0.0];
    let (mean, delta) = advantages([-1., 3., 0., 0., 0.], sigma);
    assert_eq!(mean, 2.);
    assert_eq!(&delta[..2], &[-3., 1.]);
    assert_eq!(delta.iter().zip(sigma).map(|(r, p)| r * p).sum::<f64>(), 0.);
}

#[test]
fn restricted_regret_matching_preserves_legal_mass_and_anchor() {
    let mut rng = SmallRng::seed_from_u64(10);
    let mut deck = fresh_deck();
    deck.shuffle(&mut rng);
    let hand = deal(deck, &[20000; 8], &Fees::default(), 0);
    let moves = menu(&hand);
    let sigma = distribution(moves, PlayerAction::CheckCall, &[4., 2., 0., 0., 99.]);
    assert!((sigma.iter().sum::<f64>() - 1.).abs() < 1e-9);
    assert!(sigma[1] >= ANCHOR_MASS);
    assert_eq!(sigma[4], 0.);
    let deployed = constrained_average(moves, PlayerAction::CheckCall, &[10., 1., 0., 0., 99.]);
    assert!((deployed.iter().sum::<f64>() - 1.).abs() < 1e-9);
    assert_eq!(deployed[1], ANCHOR_MASS);
    assert_eq!(deployed[4], 0.);
}

#[test]
fn proposals_require_minimum_advantage_over_the_actual_action() {
    let moves = [
        Some(PlayerAction::Fold),
        Some(PlayerAction::CheckCall),
        Some(PlayerAction::RaiseTo(500)),
        None,
        None,
    ];
    let base = PlayerAction::CheckCall;
    let self_play = [-0.2, 0.1, 0.4, 999., 999.];
    let diverse = [0.1, 0.2, 0.4, 999., 999.];
    assert_eq!(
        proposal(moves, base, [&self_play, &diverse], 0.15),
        PlayerAction::RaiseTo(500)
    );
    assert_eq!(proposal(moves, base, [&self_play, &diverse], 0.25), base);
    assert_eq!(
        proposal(
            moves,
            PlayerAction::RaiseTo(600),
            [&self_play, &diverse],
            0.
        ),
        PlayerAction::RaiseTo(600)
    );
}
