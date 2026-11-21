//! Closing river call analysis. Scenario weights are hypotheses, not inferred
//! player ranges. The production strategy stays separate from this audit.
use crate::engine::{Hand, PlayerAction, Street};
use crate::eval::eval_hole_board;
use serde::Serialize;

const BLUFF_FRACTIONS: [f64; 3] = [0.08, 0.22, 0.40];

#[derive(Serialize)]
pub struct Analysis {
    pub possible_opponent_combos: usize,
    pub bluff_fractions: [f64; 3],
    pub call_ev_bb: Option<[f64; 3]>,
    pub min_possible_bb: f64,
    pub max_possible_bb: f64,
    pub call_cost_bb: f64,
    pub net_payout_bb: f64,
    pub tie_payout_bb: f64,
    pub candidate_action: &'static str,
    pub reason: &'static str,
}

pub fn analyze(hand: &Hand, incumbent: PlayerAction) -> Option<Analysis> {
    if !hand.is_zoom8()
        || hand.is_terminal()
        || hand.street() != Street::River
        || hand.live_count() != 2
        || hand.can_check()
        || hand.raise_bounds().is_some()
    {
        return None;
    }
    let hero = hand.to_act();
    let other = (0..hand.num_players()).find(|&p| p != hero && !hand.folded(p))?;
    if !hand.all_in(other) {
        return None;
    }
    let cost = hand.to_call().min(hand.stack(hero));
    let matched = hand.hand_commit(hero) + cost;
    if hand.hand_commit(other) != matched
        || (0..hand.num_players()).any(|p| hand.hand_commit(p) > matched)
    {
        return None;
    }
    let mut called = hand.clone();
    called.apply(PlayerAction::CheckCall);
    if !called.is_terminal() {
        return None;
    }
    let net = i64::from(called.pot()) - called.rake_chips() as i64;
    let first = (hand.button() + 1) % hand.num_players();
    let relative = |p| (p + hand.num_players() - first) % hand.num_players();
    let tie = net / 2
        + if relative(hero) < relative(other) {
            net % 2
        } else {
            0
        };
    let cost = i64::from(cost);
    let bb = f64::from(hand.big_blind());
    let board = hand.board();
    let hole = hand.hole(hero);
    let hero_rank = eval_hole_board(&hole, board);
    let available: Vec<_> = (0..52).filter(|card| !board.contains(card)).collect();
    let mut ranked = Vec::with_capacity(1081);
    for (i, &a) in available.iter().enumerate() {
        for &b in &available[i + 1..] {
            ranked.push((
                eval_hole_board(&[a, b], board),
                hole.contains(&a) || hole.contains(&b),
            ));
        }
    }
    ranked.sort_unstable_by_key(|entry| entry.0);
    let value_floor = ranked[ranked.len() - (15 * ranked.len()).div_ceil(100)].0;
    let bluff_ceiling = ranked[(30 * ranked.len()).div_ceil(100) - 1].0;
    let mut value = (0i64, 0usize);
    let mut bluff = (0i64, 0usize);
    let mut min_delta = i64::MAX;
    let mut max_delta = i64::MIN;
    let mut count = 0;
    for (rank, _) in ranked.into_iter().filter(|(_, blocked)| !blocked) {
        let delta = match hero_rank.cmp(&rank) {
            std::cmp::Ordering::Greater => net - cost,
            std::cmp::Ordering::Equal => tie - cost,
            std::cmp::Ordering::Less => -cost,
        };
        min_delta = min_delta.min(delta);
        max_delta = max_delta.max(delta);
        count += 1;
        if rank >= value_floor {
            value.0 += delta;
            value.1 += 1;
        } else if rank <= bluff_ceiling {
            bluff.0 += delta;
            bluff.1 += 1;
        }
    }
    let call_ev_bb = (value.1 > 0 && bluff.1 > 0).then(|| {
        let value_ev = value.0 as f64 / value.1 as f64 / bb;
        let bluff_ev = bluff.0 as f64 / bluff.1 as f64 / bb;
        BLUFF_FRACTIONS.map(|fraction| value_ev + fraction * (bluff_ev - value_ev))
    });
    let margin = (cost as f64 / bb * 0.02).max(1.0);
    let (candidate_action, reason) = if min_delta > 0 {
        ("call", "exact")
    } else if max_delta < 0 {
        ("fold", "exact")
    } else if call_ev_bb.is_none() {
        (call_or_fold(incumbent)?, "range_support_missing")
    } else if call_ev_bb.is_some_and(|evs| evs.iter().all(|&ev| ev > margin)) {
        ("call", "scenario_consensus")
    } else if call_ev_bb.is_some_and(|evs| evs.iter().all(|&ev| ev < -margin)) {
        ("fold", "scenario_consensus")
    } else {
        (call_or_fold(incumbent)?, "scenario_uncertainty")
    };
    Some(Analysis {
        possible_opponent_combos: count,
        bluff_fractions: BLUFF_FRACTIONS,
        call_ev_bb,
        min_possible_bb: min_delta as f64 / bb,
        max_possible_bb: max_delta as f64 / bb,
        call_cost_bb: cost as f64 / bb,
        net_payout_bb: net as f64 / bb,
        tie_payout_bb: tie as f64 / bb,
        candidate_action,
        reason,
    })
}

fn call_or_fold(action: PlayerAction) -> Option<&'static str> {
    match action {
        PlayerAction::Fold => Some("fold"),
        PlayerAction::CheckCall => Some("call"),
        PlayerAction::RaiseTo(_) => None,
    }
}
