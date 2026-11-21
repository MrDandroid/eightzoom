use super::*;

#[test]
fn rollout_ignores_real_hidden_cards_including_undealt_board() {
    let mut rng = SmallRng::seed_from_u64(164);
    let mut deck = fresh_deck();
    deck.shuffle(&mut rng);
    let anchor = StackPolicy::default();
    let mut hand = deal(deck, &[20000; 8], &Fees::default(), 0);
    let mut trace = league::PublicHistory::default();
    for _ in 0..4 {
        trace.record(&hand, PlayerAction::CheckCall);
        hand.apply(PlayerAction::CheckCall);
    }
    let mut hidden = hand.clone();
    hidden.resample_hidden(Some(hand.to_act()), &mut rng);
    let plan = Planner {
        anchor: &anchor,
        rounds: &[],
        samples: 12,
    };
    let base = plan.base(&hand);
    let first = plan.project(&hand, &trace, 71, base, None);
    let second = plan.project(&hidden, &trace, 71, base, None);
    assert_eq!(first, second);
    assert!(first.moves.iter().flatten().any(|&a| a != base));
    for (action, estimate) in first.moves.iter().zip(first.estimates[0]) {
        assert_eq!(
            estimate.samples,
            if action.is_some_and(|action| action != base) {
                12
            } else {
                0
            }
        );
    }
}

#[test]
fn planned_override_requires_both_continuations_to_agree() {
    let mut score = Projection::new([
        Some(PlayerAction::Fold),
        Some(PlayerAction::CheckCall),
        None,
        None,
        None,
    ]);
    for _ in 0..12 {
        score.estimates[0][0].add(0.25);
        score.estimates[1][0].add(-0.25);
    }
    assert_eq!(
        score.choose(PlayerAction::CheckCall),
        PlayerAction::CheckCall
    );
}
