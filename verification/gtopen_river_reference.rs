use solver::{
    BetSize, LockMode, PathStep, RunOptions, Solver, Spot, SpotConfig, Storage, TreeConfig,
};
use std::sync::{atomic::AtomicBool, Arc};

struct Fixture {
    name: &'static str,
    board: &'static str,
    hero_hole: &'static str,
    villain_range: &'static str,
    pot: f64,
    effective_stack: f64,
}

fn solve(fixture: Fixture) {
    let mut tree = TreeConfig {
        starting_pot: fixture.pot,
        effective_stack: fixture.effective_stack,
        rake_pct: 0.05,
        rake_cap: 5.0,
        ..TreeConfig::default()
    };
    tree.oop[2].bet.push(BetSize::AllIn);
    let config = SpotConfig {
        board: fixture.board.into(),
        range_oop: fixture.villain_range.into(),
        range_ip: fixture.hero_hole.into(),
        tree,
    };
    let mut solver =
        Solver::with_storage(Arc::new(Spot::new(config.clone()).unwrap()), Storage::F32);
    let root = solver.node_view(&[]).unwrap();
    let bet_index = root.actions.iter().position(|a| a.amount > 0.).unwrap();
    let mut forced = vec![0.; root.actions.len()];
    forced[bet_index] = 1.;
    solver
        .lock_node(
            &[],
            LockMode::Range { freqs: forced },
            "observed shove across declared range".into(),
        )
        .unwrap();
    let progress = solver.run(
        &RunOptions {
            max_iterations: 400,
            target_exploit_pct: 0.001,
            check_every: 20,
        },
        &AtomicBool::new(false),
        |_| {},
    );
    let view = solver
        .node_view(&[PathStep::Action { index: bet_index }])
        .unwrap();
    assert_eq!(view.player, Some(1));
    let hero = view.players[1].hands.first().unwrap();
    let values = hero.evs.as_ref().unwrap();
    let fold = view.actions.iter().position(|a| a.kind == "fold").unwrap();
    let call = view.actions.iter().position(|a| a.kind == "call").unwrap();
    let advantage = values[call].unwrap() - values[fold].unwrap();
    println!(
        "{}",
        serde_json::json!({
            "fixture":fixture.name, "config":config, "actions":view.actions, "hero":hero,
            "call_minus_fold_bb":advantage, "best_action": if advantage > 0. {"call"} else {"fold"},
            "iterations": progress.iteration, "exploitability_pct_of_root_pot": progress.exploit_pct_pot,
            "comparison": "heads-up river node; fixed opponent conditional shove range; no range inference from the eight-seat history"
        })
    );
}

fn main() {
    let cases = [
        Fixture {
            name: "R03_locked_royal",
            board: "As Ks Qs Js Ts",
            hero_hole: "8h7c",
            villain_range: "AA,KK,AK,72o,98s",
            pot: 4.5,
            effective_stack: 48.,
        },
        Fixture {
            name: "R07_value_shove",
            board: "Kh 8s 4d 2s 9c",
            hero_hole: "KcQd",
            villain_range: "AA,AK,99,88,44,22",
            pot: 64.5,
            effective_stack: 68.,
        },
        Fixture {
            name: "R07_bluff_heavy_shove",
            board: "Kh 8s 4d 2s 9c",
            hero_hole: "KcQd",
            villain_range:
                "AA:0.1,AK:0.1,99:0.1,88:0.1,44:0.1,22:0.1,AsQs,AsJs,QsJs,JsTs,Ts7s,JTo,QJo,76s",
            pot: 64.5,
            effective_stack: 68.,
        },
    ];
    for fixture in cases {
        solve(fixture);
    }
}
