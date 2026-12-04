// This lightweight harness uses only the engine's three action token shapes.
#[derive(Debug, Clone, Copy)]
enum Action { Fold, CheckCall, RaiseTo(u32) }
#[path = "interventions.rs"]
mod interventions;
use Action::*;
use interventions::decide;

#[test]
fn optional_shove_fires_only_once_and_uses_smallest_nonjam_total() {
    let mut changed = false;
    let menu = [Fold, CheckCall, RaiseTo(2400), RaiseTo(1200), RaiseTo(40000)];
    let mut play = |i| decide(1, &mut changed, 0, true, i, &menu, 40000, 800, true);
    assert_eq!(play(1), 1);
    assert_eq!(play(3), 3);
    assert_eq!(play(4), 3);
    assert_eq!(play(4), 4);
    assert!(changed);
}

#[test]
fn without_smaller_raise_or_postflop_do_not_consume_eligibility() {
    let mut changed = false;
    let menu = [Fold, CheckCall, RaiseTo(1000)];
    // A CheckCall can put the player all-in; it never triggers either raise branch.
    assert_eq!(decide(1, &mut changed, 0, true, 1, &menu, 1000, 2000, false), 1);
    assert_eq!(decide(1, &mut changed, 0, true, 2, &menu, 1000, 800, true), 2);
    let menu = [CheckCall, RaiseTo(800), RaiseTo(1000)];
    assert_eq!(decide(1, &mut changed, 1, true, 2, &menu, 1000, 0, false), 2);
    assert_eq!(decide(1, &mut changed, 0, false, 2, &menu, 1000, 0, false), 2);
    assert!(!changed);
    assert_eq!(decide(1, &mut changed, 0, true, 2, &menu, 1000, 0, false), 1);
    assert!(changed);
}

#[test]
fn passive_changes_all_and_only_unsupported_postflop_decisions() {
    let mut changed = false;
    let menu = [Fold, CheckCall, RaiseTo(2400)];
    let mut act = |street, index, price, supported|
        decide(2, &mut changed, street, true, index, &menu, 40000, price, supported);
    assert_eq!(act(0, 2, 300, false), 2);
    assert_eq!(act(1, 2, 300, true), 2);
    assert_eq!(act(1, 0, 300, false), 0);
    assert_eq!(act(2, 2, 300, false), 0);
    assert_eq!(act(3, 2, 0, false), 1);
    assert!(changed);
}
