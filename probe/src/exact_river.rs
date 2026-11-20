//! Exact overrides for heads-up river decisions that close the betting against a jam.
//! Only positions with one jointly eligible pot are covered.
use crate::engine::{Hand, PlayerAction, Street};
use crate::eval::eval_hole_board;

pub fn dominant_action(h: &Hand) -> Option<PlayerAction> {
    if h.is_terminal() || h.street() != Street::River || h.live_count() != 2 || h.can_check() {
        return None;
    }
    let hero = h.to_act();
    let other = (0..h.num_players()).find(|&p| p != hero && !h.folded(p))?;
    if !h.all_in(other) || h.raise_bounds().is_some() {
        return None;
    }
    let cost = h.to_call().min(h.stack(hero));
    let matched = h.hand_commit(hero) + cost;
    if h.hand_commit(other) != matched || (0..h.num_players()).any(|p| h.hand_commit(p) > matched) {
        return None;
    }
    let mut called = h.clone();
    called.apply(PlayerAction::CheckCall);
    if !called.is_terminal() {
        return None;
    }
    let net = i64::from(called.pot()) - called.rake_chips() as i64;
    let cost = i64::from(cost);
    // Only those two live hands can win any of the matched pot. Mirror the cash
    // engine's odd-chip allocation to the first eligible seat left of BTN.
    let order = |seat| (seat + h.num_players() - (h.button()+1)%h.num_players())%h.num_players();
    let tie_share = net/2 + if order(hero) < order(other) { net%2 } else {0};
    let hole = h.hole(hero);
    let ranks = eval_hole_board(&hole, h.board());
    let mut visible = 0u64;
    for &card in hole.iter().chain(h.board()) { visible |= 1u64 << card; }
    let mut min_delta = i64::MAX;
    let mut max_delta = i64::MIN;
    for a in 0..52u8 {
        if visible & (1u64<<a) != 0 {continue;}
        for b in (a+1)..52u8 {
            if visible & (1u64<<b) != 0 {continue;}
            let payout = match ranks.cmp(&eval_hole_board(&[a,b],h.board())) {
                std::cmp::Ordering::Greater => net,
                std::cmp::Ordering::Equal => tie_share,
                std::cmp::Ordering::Less => 0,
            };
            min_delta = min_delta.min(payout-cost);
            max_delta = max_delta.max(payout-cost);
            if min_delta <= 0 && max_delta >= 0 { return None; }
        }
    }
    if min_delta > 0 { Some(PlayerAction::CheckCall) }
    else if max_delta < 0 { Some(PlayerAction::Fold) }
    else { None }
}
