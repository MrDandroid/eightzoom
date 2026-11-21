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
