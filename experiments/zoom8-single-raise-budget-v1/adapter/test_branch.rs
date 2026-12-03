
// Independently run each recorded branch from the start and compare the complete post-fork tape.
#[test]
fn postfork_evidence_matches_complete_native_replay() {
    let early = Policy::new(true);
    let late = Policy::new(false);
    let cfg = GameConfig { cap_bb:10, ..GameConfig::default() };
    let mut verified = 0;
    let mut opponent_raises = 0;
    for cluster in 0..160 {
        let seed = 1382411;
        let field = 1;
        let deal = Deal::random(&mut Rng::new(mix(seed ^ mix(cluster))));
        for hero in 0..8 {
            let id = HandId {seed,cluster,field,hero};
            let (raw, _, treated) = hand(&id, &deal, &early, &late, Some("single_raise")).unwrap();
            if !treated {
                assert!(raw["early_lane"].is_null() && raw["late_lane"].is_null());
                continue;
            }
            for arm in ["early", "late"] {
                let mut state = State::from_deal(&cfg, &deal);
                let mut ord = [[0u64;4];8];
                let mut prev_raises = 0;
                let mut first_taken = false;
                let mut final_street = 0;
                let mut suffix = Vec::new();
                while let Some(actor) = state.to_act() {
                    let street = state.street().idx();
                    final_street = street;
                    let u = action_uniform(seed,cluster,field,hero,actor,street,ord[actor][street]);
                    ord[actor][street] += 1;
                    let mut menu = ActionList::new();
                    abstract_actions(&state, &BetSizing::default(), &mut menu);
                    let after_fork = first_taken;
                    let index = if actor != hero {
                        opponent_index(field,&state,menu.as_slice(),u)
                    } else if street == 0 {
                        let call = menu.as_slice().iter().position(|a|matches!(a,Action::CheckCall)).unwrap();
                        let raise = menu.as_slice().iter().position(|a|matches!(a,Action::RaiseTo(_))).unwrap_or(call);
                        if !first_taken && call != raise {
                            assert_eq!(prev_raises, 1);
                            first_taken = true;
                            if arm == "early" {call} else {raise}
                        } else {raise}
                    } else {(u*menu.len() as f64) as usize};
                    let action = menu.get(index);
                    let cost = state.hand().to_call();
                    let before = state.contributed(actor);
                    if matches!(action, Action::RaiseTo(_)) {
                        prev_raises += 1;
                        if street == 0 && actor != hero && after_fork {opponent_raises += 1;}
                    }
                    let repr = match action {
                        Action::Fold => "fold".to_owned(),
                        Action::CheckCall => if cost > 0 {"call"} else {"check"}.to_owned(),
                        Action::RaiseTo(amount) => format!("raise_to_{amount}"),
                    };
                    state.apply(action);
                    if street == 0 && after_fork {
                        suffix.push(json!({"seat":actor,"action":repr,"index":index,"to_call_ticks":cost,
                            "paid_ticks":state.contributed(actor)-before}));
                    }
                }
                assert!(first_taken);
                let lane = &raw[format!("{arm}_lane")];
                assert_eq!(lane["preflop_after_fork"], json!(suffix));
                assert_eq!(lane["hero_folded"], state.is_folded(hero));
                assert_eq!(lane["terminal_live"], (0..8).filter(|&s|!state.is_folded(s)).count());
                assert_eq!(lane["hero_committed_ticks"], state.contributed(hero));
                assert_eq!(lane["last_action_street"], final_street);
                assert_eq!(raw[format!("{arm}_ticks")], state.payoffs(&deal)[hero]);
                assert_eq!(raw[format!("{arm}_rake_ticks")], state.hand().rake_chips());
                verified += 1;
            }
        }
    }
    assert!(verified>0 && opponent_raises>0);
    eprintln!("1280 budget-opponent hero rotations verified: {verified} treated lanes with {opponent_raises} opponent reraises");
}
