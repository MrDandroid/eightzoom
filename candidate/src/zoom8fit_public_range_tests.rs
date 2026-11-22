use super::*;
use crate::cards::{fresh_deck, parse_cards};

fn combo(cards: &str) -> [Card; 2] {
    parse_cards(cards).unwrap().try_into().unwrap()
}

fn hand() -> Hand {
    let config = crate::engine::HandConfig {
        num_players: 8,
        ..Default::default()
    };
    Hand::new_zoom8(&config, 0, fresh_deck(), &[10_000; 8], &Default::default())
}

#[test]
fn learned_public_action_uses_hypothetical_holes_and_exact_bayes_update() {
    let before = hand();
    let premium = combo("As Ah");
    let weak = combo("9c 3s");
    let raise = PlayerAction::RaiseTo(450);
    let train: Vec<_> = (0..200)
        .flat_map(|_| {
            [
                Observation::from_deal(&before, raise, premium).unwrap(),
                Observation::from_deal(&before, PlayerAction::Fold, weak).unwrap(),
            ]
        })
        .collect();
    let model = Model::fit(&train, Config::default());
    let class = action_class(&before, raise).unwrap();
    let hi = model
        .predict_action(&before, premium, None)
        .unwrap()
        .probabilities[class];
    let lo = model
        .predict_action(&before, weak, None)
        .unwrap()
        .probabilities[class];
    assert!(
        hi > 3.0 * lo,
        "strength-conditioned likelihood {hi} vs {lo}"
    );

    let observed = before.to_act();
    let mut state = before.clone();
    state.apply(raise);
    let ids = std::array::from_fn(|i| i as u64 + 100);
    let deadline = Instant::now() + std::time::Duration::from_secs(2);
    let prepared = model
        .prepare_with_trace(
            &state,
            &[(before.clone(), raise)],
            &Profiles::default(),
            &ids,
            deadline,
        )
        .unwrap();
    let posterior = prepared.weights(observed);
    let ci = |c: [Card; 2]| combo_index(c[0], c[1]);
    assert!((posterior[ci(premium)] / posterior[ci(weak)] - hi / lo).abs() < 1e-10);
    assert!((posterior.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert_eq!(prepared.trace.len(), 1);
    assert!(prepared.trace[0].total_variation > 0.0);

    let known_hero = state.hole(state.to_act());
    let mut a = SmallRng::seed_from_u64(19);
    let world = prepared.world(&state, &mut a).unwrap();
    assert_eq!(world.hole(state.to_act()), known_hero);
    let mut used = 0u64;
    for p in 0..8 {
        for c in world.hole(p) {
            let bit = 1u64 << c;
            assert_eq!(used & bit, 0);
            used |= bit;
        }
    }
}

#[test]
fn public_model_and_player_evidence_restore_and_ignore_dealt_hidden_holes() {
    let before = hand();
    let raise = PlayerAction::RaiseTo(450);
    let train = [Observation::from_deal(&before, raise, combo("As Ah")).unwrap()];
    let model = Model::fit(&train, Config::default());
    let model: Model = serde_json::from_str(&serde_json::to_string(&model).unwrap()).unwrap();
    let ids = std::array::from_fn(|i| i as u64 + 100);
    let mut profiles = Profiles::default();
    for _ in 0..1000 {
        profiles.observe(ids[before.to_act()], &before, raise);
    }
    let profiles: Profiles =
        serde_json::from_str(&serde_json::to_string(&profiles).unwrap()).unwrap();
    let deadline = Instant::now() + std::time::Duration::from_secs(2);
    let mut hidden_changed = before.clone();
    hidden_changed.resample_hidden(None, &mut SmallRng::seed_from_u64(123));
    let a = model
        .public_forecast(&before, &[], &profiles, &ids, deadline)
        .unwrap();
    let b = model
        .public_forecast(&hidden_changed, &[], &profiles, &ids, deadline)
        .unwrap();
    assert_eq!(a.probabilities, b.probabilities);
    assert_eq!(a.weights, b.weights);
    assert!(profiles.get(ids[before.to_act()]).unwrap().observations() <= PROFILE_ROW_CAP);
}

#[test]
fn sampler_conditions_the_product_of_all_posteriors() {
    let h = hand();
    let hero = h.to_act();
    let hero_hole = h.hole(hero);
    let a = [combo("Ks Kh"), combo("Qs Qh")];
    let b = [combo("Ks Jh"), combo("Ts Th")];
    let blockers = [a[0], a[1], b[0], b[1], hero_hole]
        .into_iter()
        .fold(0u64, |mask, c| mask | card_mask(c));
    let mut fill = crate::cards::fresh_deck()
        .into_iter()
        .filter(|&c| blockers & (1u64 << c) == 0);
    let cumulative = std::array::from_fn(|seat| match seat {
        0 => vec![(0.8, a[0]), (1., a[1])],
        1 => vec![(0.8, b[0]), (1., b[1])],
        seat if seat == hero => Vec::new(),
        _ => vec![(1., [fill.next().unwrap(), fill.next().unwrap()])],
    });
    let posterior = Prepared {
        hero,
        hero_hole,
        board: h.board().to_vec(),
        public_mask: card_mask(hero_hole),
        weights: std::array::from_fn(|_| Vec::new()),
        cumulative,
        world_attempts: 256,
        metrics: Metrics::default(),
        trace: Vec::new(),
    };
    let mut rng = SmallRng::seed_from_u64(63);
    let n = 10_000;
    let first = (0..n)
        .filter(|_| posterior.world(&h, &mut rng).unwrap().hole(0) == a[0])
        .count();
    // The compatible product masses are 0.16, 0.16, and 0.04.
    let frequency = first as f64 / n as f64;
    assert!((frequency - 4. / 9.).abs() < 0.02, "frequency {frequency}");
}

#[test]
fn action_likelihoods_cover_all_streets_and_mask_illegal_actions() {
    let mut h = hand();
    let mut reached = [false; 4];
    let mut rows = Vec::new();
    while !h.is_terminal() {
        let hole = h.hole(h.to_act());
        reached[h.street() as usize] = true;
        rows.push((h.clone(), hole, PlayerAction::CheckCall));
        h.apply(PlayerAction::CheckCall);
    }
    assert_eq!(reached, [true; 4]);
    let observations: Vec<_> = rows
        .iter()
        .map(|(h, hole, action)| Observation::from_deal(h, *action, *hole).unwrap())
        .collect();
    let model = Model::fit(&observations, Config::default());
    for (h, hole, action) in rows {
        let prediction = model.predict_action(&h, hole, None).unwrap();
        let p = prediction.probabilities;
        assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-12);
        assert!(p[action_class(&h, action).unwrap()] > 0.);
        assert_eq!(p[usize::from(!h.can_check())], 0.);
    }
}
