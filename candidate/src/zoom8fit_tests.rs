use super::*;

#[test]
fn paired_gain_is_measured_against_the_played_action() {
    let hand = deal(fresh_deck(), &[20_000; 8], &Fees::default(), 0);
    let base = PlayerAction::CheckCall;
    let target = paired_targets(&hand, base, |mut h, action| {
        h.apply(action);
        while !h.is_terminal() {
            h.apply(PlayerAction::CheckCall);
        }
        h.utilities()[hand.to_act()]
    });
    let moves = menu(&hand);
    assert_eq!(target[1], (0.0, 0.0));
    for (i, action) in moves.iter().enumerate() {
        assert_eq!(target[i].1 > 0.0, action.is_some_and(|a| a != base));
    }
    let mut played = hand.clone();
    while !played.is_terminal() {
        played.apply(base);
    }
    let mut folded = hand.clone();
    folded.apply(PlayerAction::Fold);
    while !folded.is_terminal() {
        folded.apply(base);
    }
    let scale = (public_pot(&hand) + hand.to_call()) as f32;
    assert_eq!(
        target[0].0,
        (folded.utilities()[hand.to_act()] - played.utilities()[hand.to_act()]) as f32 / scale
    );
}

#[test]
fn promotion_requires_agreement_and_legality() {
    let moves = [
        Some(PlayerAction::Fold),
        Some(PlayerAction::CheckCall),
        None,
        None,
        None,
    ];
    assert_eq!(
        improvement(
            moves,
            &[0.5, 0.0, 9.0, 0.0, 0.0, -0.1, 0.0, 9.0, 0.0, 0.0],
            PlayerAction::CheckCall
        ),
        PlayerAction::CheckCall
    );
    assert_eq!(
        improvement(
            moves,
            &[0.5, 0.0, 9.0, 0.0, 0.0, 0.2, 0.0, 9.0, 0.0, 0.0],
            PlayerAction::CheckCall
        ),
        PlayerAction::Fold
    );
}

#[test]
fn model_features_ignore_hidden_cards() {
    let mut hand = deal(fresh_deck(), &[20_000; 8], &Fees::default(), 0);
    while hand.street() as usize == 0 {
        hand.apply(PlayerAction::CheckCall);
    }
    let mut other = hand.clone();
    other.resample_hidden(Some(hand.to_act()), &mut SmallRng::seed_from_u64(776));
    assert_eq!(
        features(&hand, PlayerAction::CheckCall),
        features(&other, PlayerAction::CheckCall)
    );
    assert_eq!(features(&hand, PlayerAction::CheckCall).len(), INPUTS);
}
