use super::*;
use std::time::Duration;

#[test]
fn legal_profile_menu_preserves_slots_and_raise_caps() {
    let profile = Profile::default();
    let mut hand = profile.deal(fresh_deck(), 0);
    let opening = profile.concrete_menu(&hand);
    assert!(opening.contains(&(OPEN_START, PlayerAction::RaiseTo(4 * profile.bb))));
    assert!(opening.contains(&(OPEN_START + 1, PlayerAction::RaiseTo(5 * profile.bb))));
    assert_eq!(
        opening
            .iter()
            .filter(|(_, a)| *a == PlayerAction::RaiseTo(4 * profile.bb))
            .count(),
        1
    );
    for _ in 0..profile.max_raises[0] {
        let (_, &(_, a)) = profile.concrete_menu(&hand).iter().enumerate()
            .find(|(_, (_, a))| matches!(a, PlayerAction::RaiseTo(to) if *to < hand.raise_bounds().unwrap().1))
            .expect("non-jam raise");
        hand.apply(a);
    }
    assert_eq!(
        profile.menu(&hand),
        vec![PlayerAction::Fold, PlayerAction::CheckCall]
    );

    let mut hand = profile.deal(fresh_deck(), 0);
    while hand.street() == Street::Preflop {
        hand.apply(PlayerAction::CheckCall);
    }
    let post = profile.concrete_menu(&hand);
    assert!(post.contains(&(MIN_RAISE, PlayerAction::RaiseTo(profile.bb))));
    for (i, fraction) in profile.postflop_fractions.iter().enumerate() {
        let size = super::fraction(u64::from(hand.pot()), *fraction) as u32;
        assert!(post.contains(&(POSTFLOP_START + i as u16, PlayerAction::RaiseTo(size))));
    }
    assert!(post.contains(&(JAM, PlayerAction::RaiseTo(hand.stack(hand.to_act())))));
    for &(id, a) in &post {
        assert_eq!(profile.action(&hand, id), a);
    }

    let mut alternative = profile.clone();
    alternative.stacks = [7777, 12345, 20000, 21000, 42000, 18100, 4567, 17000];
    alternative.sb = 5;
    alternative.bb = 10;
    alternative.validate().unwrap();
    let hand = alternative.deal(fresh_deck(), 6);
    for seat in 0..8 {
        assert_eq!(
            hand.stack(seat) + hand.hand_commit(seat),
            alternative.stacks[position(seat, 6)]
        );
    }
    assert_eq!(hand.pot(), 35);
}

#[test]
fn checkpoint_resume_and_budget_abort_preserve_exact_completed_state() {
    let profile = Profile {
        max_raises: [0; 4],
        ..Profile::default()
    };
    let limits = |traversals| TrainLimits {
        traversals,
        max_nodes: 100_000,
        deadline: None,
    };
    let mut continuous = Training::new(profile.clone(), 81, Algorithm::Linear).unwrap();
    let mut split = Training::new(profile.clone(), 81, Algorithm::Linear).unwrap();
    assert_eq!(continuous.train(limits(16)).completed, 16);
    assert_eq!(split.train(limits(8)).traversers, [1; 8]);

    let stamp = format!("{}-{}", std::process::id(), core::mix(81));
    let continuous_path = std::env::temp_dir().join(format!("blueprint-continuous-{stamp}.bin"));
    let split_path = std::env::temp_dir().join(format!("blueprint-split-{stamp}.bin"));
    let policy_path = std::env::temp_dir().join(format!("blueprint-policy-{stamp}.bin"));
    split.save(&split_path).unwrap();
    let first = fs::read(&split_path).unwrap();
    let no_nodes = split.train(TrainLimits {
        max_nodes: 0,
        ..limits(1)
    });
    assert_eq!(
        (no_nodes.completed, no_nodes.stop),
        (0, Some(core::Stop::NodeBudget))
    );
    let expired = split.train(TrainLimits {
        deadline: Some(Instant::now() - Duration::from_millis(1)),
        ..limits(1)
    });
    assert_eq!(
        (expired.completed, expired.stop),
        (0, Some(core::Stop::Deadline))
    );
    split.save(&split_path).unwrap();
    assert_eq!(fs::read(&split_path).unwrap(), first);

    let mut resumed = Training::load(&split_path, &profile).unwrap();
    assert_eq!(resumed.train(limits(8)).traversers, [1; 8]);
    continuous.save(&continuous_path).unwrap();
    resumed.save(&split_path).unwrap();
    assert_eq!(
        fs::read(&continuous_path).unwrap(),
        fs::read(&split_path).unwrap()
    );
    resumed.export(&policy_path).unwrap();
    assert!(resumed.export(&split_path).is_err());
    assert_eq!(
        fs::read(&continuous_path).unwrap(),
        fs::read(&split_path).unwrap()
    );
    let policy = Policy::load(&policy_path, &profile).unwrap();
    assert!(policy.nodes() > 0 && policy.nodes() <= resumed.nodes());
    assert_eq!(policy.completed(), 16);
    assert!(Training::load(&policy_path, &profile).is_err());
    assert!(Policy::load(&split_path, &profile).is_err());
    let first_deal = profile.root(Clock::new(81).plan(8).deal_seed);
    let p = policy
        .probabilities(&first_deal.hand, &first_deal.history)
        .unwrap();
    assert!((p.iter().map(|&(_, p)| p).sum::<f64>() - 1.).abs() < 1e-12);
    for path in [continuous_path, split_path, policy_path] {
        fs::remove_file(path).unwrap();
    }
}

#[test]
fn key_reconstructs_only_own_card_history_and_public_prefix() {
    let profile = Profile::default();
    let mut hand = profile.deal(fresh_deck(), 0);
    let mut history = History::default();
    while hand.street() < Street::River {
        history.record(&profile, &hand, PlayerAction::CheckCall);
        hand.apply(PlayerAction::CheckCall);
    }
    let seat = hand.to_act();
    let actions: Vec<_> = profile
        .concrete_menu(&hand)
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    let a = key(&hand, history, &actions);
    let hole = hand.hole(seat);
    assert_eq!(a.private as u8, preflop_bucket(hole));
    for length in 3..=5 {
        let bucket = (a.private >> ((length - 2) * 8)) as u8;
        assert_eq!(bucket, postflop_bucket(hole, &hand.board()[..length]).0);
    }
    hand.resample_hidden(Some(seat), &mut SmallRng::seed_from_u64(3));
    assert_eq!(a, key(&hand, history, &actions));
}

#[test]
fn inspection_distinguishes_single_visits_uniform_averages_and_no_average() {
    let profile = Profile::default();
    let mut training = Training::new(profile.clone(), 7, Algorithm::Linear).unwrap();
    let deal = profile.root(7);
    let mut info = key(&deal.hand, deal.history, &[0, 1]);
    info.street = 1;
    training.table.rows.insert(
        info,
        core::Row {
            actions: vec![0, 1],
            regrets: vec![6., -2.],
            strategy_sum: vec![4., 4.],
            regret_visits: 1,
            average_visits: 2,
        },
    );
    info.street = 2;
    training.table.rows.insert(
        info,
        core::Row {
            actions: vec![0, 1],
            regrets: vec![-1., 3.],
            strategy_sum: vec![0., 0.],
            regret_visits: 3,
            average_visits: 0,
        },
    );
    let report = serde_json::to_value(training.inspect()).unwrap();
    let stage = &report["coverage"]["street_diagnostics"];
    assert_eq!(stage[1]["average_visits"]["repeated_rows"], 1);
    assert_eq!(stage[1]["regret_visits"]["repeated_rows"], 0);
    assert_eq!(stage[1]["rows_with_average_and_regret"], 1);
    assert_eq!(stage[1]["uniform_multi_action_average_rows"], 1);
    assert_eq!(stage[2]["regret_visits"]["total"], 3);
    assert_eq!(stage[2]["zero_average_rows"], 1);
    assert_eq!(report["regrets"]["magnitudes"]["positive_l1"], 9.);
    assert_eq!(report["regrets"]["magnitudes"]["negative_l1"], 3.);
    assert_eq!(
        report["regrets"]["magnitudes_by_street"][2]["max_absolute"],
        3.
    );
}

#[test]
fn average_policy_drift_reports_shared_distance_and_key_changes() {
    let profile = Profile::default();
    let id = Training::new(profile.clone(), 7, Algorithm::Linear)
        .unwrap()
        .id;
    let deal = profile.root(7);
    let shared = key(&deal.hand, deal.history, &[0, 1]);
    let lost = Key {
        street: 1,
        ..shared
    };
    let new = Key {
        street: 3,
        ..shared
    };
    let row = |probabilities: [f64; 2]| PolicyRow {
        actions: vec![0, 1],
        probabilities: probabilities.to_vec(),
        visits: 1,
    };
    let left = Policy {
        id: id.clone(),
        rows: [(shared, row([0.75, 0.25])), (lost, row([0.5, 0.5]))].into(),
    };
    let mut right = Policy {
        id,
        rows: [(shared, row([0.25, 0.75])), (new, row([0.5, 0.5]))].into(),
    };
    let report = left.drift(&right).unwrap();
    assert_eq!(report["total"]["mean_tv"], 0.5);
    assert_eq!(report["total"]["max_tv"], 0.5);
    assert_eq!(report["total"]["shared"], 1);
    assert_eq!(report["by_street"]["flop"]["lost"], 1);
    assert!(report["by_street"]["flop"]["mean_tv"].is_null());
    assert_eq!(report["by_street"]["river"]["new"], 1);
    right.id.profile.stacks[0] -= 1;
    assert!(left.drift(&right).is_err());
}
