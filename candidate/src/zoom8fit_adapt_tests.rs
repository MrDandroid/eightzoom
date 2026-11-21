use super::*;

#[test]
fn opponent_model_uses_separate_evidence_and_preserves_cold_start() {
    let prior = [20, 30, 50];
    assert_eq!(
        posterior([0, 0, 0], prior, true, true).personal,
        posterior([0, 0, 0], prior, true, true).population
    );
    let loose = posterior([0, 100, 0], prior, true, true);
    let tight = posterior([100, 0, 0], prior, true, true);
    assert!(loose.personal[1] > 0.85 && tight.personal[0] > 0.85);
    assert_eq!(loose.population, tight.population);
    let restricted = posterior([1, 8, 90], [10, 20, 600], false, false);
    assert_eq!(restricted.personal, [0., 1., 0.]);
}

#[test]
fn observation_is_scoped_by_street_and_opportunity() {
    let mut hand = deal(fresh_deck(), &[20000; 8], &Fees::default(), 0);
    let mut records = Counts::default();
    let actor = hand.to_act();
    let (initial, _, _) = scope(&hand);
    records.record(&hand, PlayerAction::CheckCall);
    hand.apply(PlayerAction::RaiseTo(hand.raise_bounds().unwrap().0));
    let (facing_open, _, _) = scope(&hand);
    assert_ne!(initial, facing_open);
    assert_eq!(records.seats[actor][initial], [0, 1, 0]);
    assert_eq!(records.seats[actor][facing_open], [0, 0, 0]);
}
