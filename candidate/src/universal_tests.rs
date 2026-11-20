use super::*;
use crate::cards::fresh_deck;
use crate::engine::PlayerAction;
use crate::universal_state::decision_key;

fn abs() -> Abstraction {
    Abstraction::new(AbsConfig {
        postflop_buckets: 4,
        equity_rollouts: 8,
        cache_cap: 10000,
        ..AbsConfig::default()
    })
}
fn hand(stacks: [u32; 8]) -> Hand {
    crate::zoom8mix::deal(fresh_deck(), &stacks, &Fees::default(), 0)
}

#[test]
fn unequal_stack_shoves_have_separate_action_domains() {
    let abs = abs();
    let mut a = [20000; 8];
    a[4] = 10000;
    let mut b = a;
    b[4] = 60000;
    let mut ha = hand(a);
    let mut hb = hand(b);
    ha.apply(PlayerAction::RaiseTo(10000));
    hb.apply(PlayerAction::RaiseTo(60000));
    let ma = abs.abstract_actions(&ha);
    let mb = abs.abstract_actions(&hb);
    assert_eq!(ma.len(), 3);
    assert_eq!(mb.len(), 2);
    assert_ne!(decision_key(&ha, &[2], &abs), decision_key(&hb, &[2], &abs));
}

#[test]
fn nearby_unseen_stacks_share_strategy_without_hidden_information() {
    let abs = abs();
    let h = hand([24000; 8]);
    let mut hidden = h.clone();
    hidden.resample_hidden(Some(4), &mut SmallRng::seed_from_u64(77));
    assert_eq!(
        decision_key(&h, &[], &abs),
        decision_key(&hidden, &[], &abs)
    );
    assert_eq!(
        decision_key(&h, &[], &abs),
        decision_key(&hand([24001; 8]), &[], &abs)
    );
    let mut cfg = UniversalConfig::default();
    cfg.abstraction = abs.cfg.clone();
    let t = UniversalTrainer::new(cfg).unwrap();
    let menu = abs.abstract_actions(&h);
    t.nodes.insert(
        decision_key(&h, &[], &t.abs),
        UniversalNode {
            actions: menu.iter().map(|a| a.token()).collect(),
            regret: vec![0.; menu.len()],
            average: vec![0., 1., 0., 0., 0., 0.]
                .into_iter()
                .take(menu.len())
                .collect(),
            visits: 1,
        },
    );
    let d = t.decide(&hand([24001; 8]), &[]).unwrap();
    assert!(d.learned);
    assert_eq!(d.probs.iter().sum::<f64>(), 1.);
}

#[test]
fn resumed_single_thread_training_matches_uninterrupted() {
    let cfg = UniversalConfig {
        abstraction: abs().cfg.clone(),
        seed: 77,
        ..UniversalConfig::default()
    };
    let a = UniversalTrainer::new(cfg.clone()).unwrap();
    a.train(24, 1, 100000).unwrap();
    let b = UniversalTrainer::new(cfg.clone()).unwrap();
    b.train(12, 1, 100000).unwrap();
    let p = std::env::temp_dir().join(format!("universal-resume-{}.nrm", std::process::id()));
    b.save(&p, FileKind::Checkpoint).unwrap();
    let c = UniversalTrainer::load(&p, Some(&cfg), true).unwrap();
    c.train(12, 1, 100000).unwrap();
    assert_eq!(a.sorted_nodes(), c.sorted_nodes());
    assert_eq!(c.iterations(), 24);
    let mut other = cfg.clone();
    other.fees.cap_bb = 4;
    assert!(UniversalTrainer::load(&p, Some(&other), true).is_err());
    c.save(&p.with_extension("policy"), FileKind::Policy)
        .unwrap();
    assert!(UniversalTrainer::load(&p.with_extension("policy"), None, true).is_err());
    std::fs::write(p.with_extension("bad"), b"NR8MIX01").unwrap();
    assert!(UniversalTrainer::load(&p.with_extension("bad"), None, false).is_err());
    for q in [&p, &p.with_extension("policy"), &p.with_extension("bad")] {
        std::fs::remove_file(q).unwrap();
    }
}

#[test]
fn resource_exhaustion_cannot_export_partial_regret_updates() {
    let t = UniversalTrainer::new(UniversalConfig {
        abstraction: abs().cfg.clone(),
        ..UniversalConfig::default()
    })
    .unwrap();
    assert!(t.train(16, 1, 1).is_err());
    assert!(t
        .save(
            &std::env::temp_dir().join("must-not-exist-universal.nrm"),
            FileKind::Policy
        )
        .is_err());
}

#[test]
fn parallel_training_respects_the_exact_node_limit() {
    for _ in 0..4 {
        let t = UniversalTrainer::new(UniversalConfig {
            abstraction: abs().cfg.clone(),
            ..UniversalConfig::default()
        })
        .unwrap();
        assert!(t.train(32, 8, 1).is_err());
        assert!(
            t.node_count() <= 1,
            "parallel allocation exceeded the advertised limit"
        );
    }
}

#[test]
fn policy_artifact_cannot_be_relabelled_a_resumable_checkpoint() {
    let t = UniversalTrainer::new(UniversalConfig::default()).unwrap();
    let p = std::env::temp_dir().join(format!("universal-kind-{}.uni", std::process::id()));
    t.save(&p, FileKind::Policy).unwrap();
    let loaded = UniversalTrainer::load(&p, None, false).unwrap();
    assert!(loaded
        .save(&p.with_extension("ckpt"), FileKind::Checkpoint)
        .is_err());
    std::fs::remove_file(&p).unwrap();
    let _ = std::fs::remove_file(p.with_extension("ckpt"));
}

#[test]
fn decisions_reject_other_fee_rules() {
    let t = UniversalTrainer::new(UniversalConfig::default()).unwrap();
    let h = crate::zoom8mix::deal(
        fresh_deck(),
        &[20000; 8],
        &Fees {
            rake_bps: 0,
            ..Fees::default()
        },
        0,
    );
    assert!(t.decide(&h, &[]).is_err());
}

#[test]
fn exact_closing_river_matches_hand_derived_counterfactual_updates() {
    use crate::cards::parse_cards;
    let t = UniversalTrainer::new(UniversalConfig {
        abstraction: abs().cfg.clone(),
        ..UniversalConfig::default()
    })
    .unwrap();
    let mut deck = fresh_deck();
    let hole = parse_cards("As Ks").unwrap();
    // Authoritative hero holes are installed first; the external board installer
    // rebuilds unknown placeholders around these cards.
    deck.swap(4, hole[0] as usize);
    let at = deck.iter().position(|&c| c == hole[1]).unwrap();
    deck.swap(5, at);
    let mut h = deal(deck, &[10000; 8], &Fees::default(), 0);
    h.install_board_prefix(&parse_cards("Qs Js Ts 2c 3d").unwrap(), &[2])
        .unwrap();
    for _ in 0..6 {
        h.apply(PlayerAction::Fold);
    }
    h.apply(PlayerAction::CheckCall);
    h.apply(PlayerAction::CheckCall);
    for _ in 0..5 {
        h.apply(PlayerAction::CheckCall);
    }
    h.apply(PlayerAction::RaiseTo(9600));
    assert_eq!(h.to_act(), 2);
    let key = decision_key(&h, &[], &t.abs);
    t.traverse(
        &h,
        &mut Vec::new(),
        2,
        1.,
        &mut SmallRng::seed_from_u64(1),
        100,
    )
    .unwrap();
    // Fold=-2BB; guaranteed win after call=95.5BB payout minus 50BB.
    assert_eq!(t.nodes.get(&key).unwrap().regret, vec![-23.75, 23.75]);
    let other = UniversalTrainer::new(t.config.clone()).unwrap();
    other
        .traverse(
            &h,
            &mut Vec::new(),
            0,
            3.,
            &mut SmallRng::seed_from_u64(1),
            100,
        )
        .unwrap();
    assert_eq!(other.nodes.get(&key).unwrap().average, vec![1.5, 1.5]);
}
