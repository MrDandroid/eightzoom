//! Public contribution ledger, independently reconciled against terminal utilities.
use crate::engine::Hand;
use serde_json::{json, Value};

pub(super) fn accounting(hand: &Hand) -> Value {
    let n = hand.num_players();
    let raw: Vec<u64> = (0..n).map(|p| u64::from(hand.hand_commit(p))).collect();
    let mut covered = raw.clone();
    let mut refunds = vec![0u64; n];
    for p in 0..n {
        let other = raw.iter().enumerate().filter(|(q, _)| *q != p).map(|(_, &c)| c).max().unwrap_or(0);
        if raw[p] > other { refunds[p] = raw[p] - other; covered[p] = other; }
    }
    let matched: u64 = covered.iter().sum();
    // No hidden-card evaluation until terminal. All live rows derive only from
    // public commitments and eligibility, including uncalled provisional chips.
    let terminal = hand.is_terminal();
    let rake = if terminal {
        hand.zoom_rules().filter(|r| !hand.board().is_empty() || r.rake_preflop)
            .map(|r| (matched * u64::from(r.rake_bps) / 10_000).min(u64::from(r.cap_bb) * u64::from(hand.big_blind())))
            .unwrap_or(0)
    } else { 0 };
    let live: Vec<usize> = (1..=n).map(|offset| (hand.button() + offset) % n).filter(|&p| !hand.folded(p)).collect();
    let highest = live.iter().map(|&p| covered[p]).max().unwrap_or(0);
    let mut boundaries: Vec<u64> = live.iter().map(|&p| covered[p]).filter(|&c| c > 0).collect();
    boundaries.sort_unstable(); boundaries.dedup();
    if live.len() == 1 { boundaries = vec![highest]; }
    if boundaries.is_empty() && matched > 0 { boundaries.push(0); }
    let orphaned: u64 = covered.iter().map(|&c| c.saturating_sub(highest)).sum();
    let mut paid = refunds.clone();
    let mut pots = Vec::new();
    let mut previous = 0;
    let mut allocated_amount = 0;
    let mut allocated_fee = 0;
    for (i, &level) in boundaries.iter().enumerate() {
        let amount = if live.len() == 1 { matched } else {
            covered.iter().map(|&c| c.min(level).saturating_sub(previous)).sum::<u64>()
                + if i + 1 == boundaries.len() { orphaned } else { 0 }
        };
        if amount == 0 { previous = level; continue; }
        let eligible: Vec<usize> = live.iter().copied().filter(|&p| raw[p] >= level).collect();
        allocated_amount += amount;
        let cumulative_fee = if matched > 0 { allocated_amount * rake / matched } else { 0 };
        let fee = cumulative_fee - allocated_fee;
        allocated_fee = cumulative_fee;
        let mut winners = Vec::new();
        let mut payouts = vec![0u64; n];
        if terminal && !eligible.is_empty() {
            if eligible.len() == 1 { winners = eligible.clone(); }
            else {
                let ranked: Vec<(usize, u32)> = eligible.iter().map(|&p| (p, crate::eval::eval_hole_board(&hand.hole(p), hand.board()))).collect();
                let best = ranked.iter().map(|(_, rank)| *rank).max().unwrap();
                winners = ranked.into_iter().filter(|(_, rank)| *rank == best).map(|(p, _)| p).collect();
            }
            for (index, &p) in winners.iter().enumerate() {
                payouts[p] = (amount - fee) / winners.len() as u64 + u64::from((index as u64) < (amount - fee) % winners.len() as u64);
                paid[p] += payouts[p];
            }
        }
        pots.push(json!({"amount_ticks":amount,"eligible":eligible,"winners":winners,"rake_ticks":fee,"payouts_ticks":payouts}));
        previous = level;
    }
    let verified = terminal.then(|| {
        let engine = hand.utilities();
        allocated_amount == matched && allocated_fee == rake && rake == hand.rake_chips()
            && (0..n).all(|p| paid[p] as i64 - raw[p] as i64 == engine[p])
    });
    json!({"gross_ticks":hand.pot(),"matched_ticks":matched,"refunds_ticks":refunds,"pots":pots,"rake_ticks":rake,"verified":verified})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cards::fresh_deck, engine::PlayerAction, zoom8mix::{deal, Fees}};
    use rand::{rngs::SmallRng, Rng, SeedableRng, seq::SliceRandom};

    #[test]
    fn independent_ledger_matches_mixed_sidepots_rake_and_voluntary_folds() {
        let mut rng = SmallRng::seed_from_u64(0xACCC20261123);
        for i in 0..1200 {
            let mut deck = fresh_deck(); deck.shuffle(&mut rng);
            let stacks = std::array::from_fn(|_| rng.random_range(10_000..=60_000));
            let fees = Fees { rake_preflop: i % 2 == 0, ..Fees::default() };
            let mut h = deal(deck, &stacks, &fees, i % 8);
            while !h.is_terminal() {
                let actor = h.to_act();
                if i % 11 == 0 && h.live_count() > 2 {
                    let other = (actor + 1) % 8;
                    if !h.folded(other) && !h.all_in(other) { h.fold_seat(other).unwrap(); }
                }
                if h.is_terminal() { break; }
                let action = match (rng.random_range(0..6), h.raise_bounds()) {
                    (0, _) if !h.can_check() => PlayerAction::Fold,
                    (1, Some((lo, hi))) => PlayerAction::RaiseTo(rng.random_range(lo..=hi)),
                    (2, Some((_, hi))) => PlayerAction::RaiseTo(hi),
                    _ => PlayerAction::CheckCall,
                };
                h.apply(action);
            }
            let a = accounting(&h);
            assert_eq!(a["verified"], true, "case {i}: {a}");
            let refunds: u64 = a["refunds_ticks"].as_array().unwrap().iter().map(|v|v.as_u64().unwrap()).sum();
            let pots: u64 = a["pots"].as_array().unwrap().iter().map(|v|v["amount_ticks"].as_u64().unwrap()).sum();
            assert_eq!(refunds + pots, u64::from(h.pot()));
        }
    }

    #[test]
    fn unmatched_raise_is_a_refund_and_never_a_raked_sidepot() {
        let mut h = deal(fresh_deck(), &[20_000;8], &Fees::default(), 0);
        h.apply(PlayerAction::RaiseTo(12_000));
        while !h.is_terminal() { h.apply(PlayerAction::Fold); }
        let a = accounting(&h);
        assert_eq!(a["refunds_ticks"][4], 11_600);
        assert_eq!(a["matched_ticks"], 1100);
        assert_eq!(a["rake_ticks"], 0);
        assert_eq!(a["verified"], true);
    }

    #[test]
    fn live_ledger_does_not_evaluate_or_disclose_hidden_cards() {
        let h = deal(fresh_deck(), &[20_000;8], &Fees::default(), 0);
        let a = accounting(&h);
        assert!(a["verified"].is_null());
        for p in a["pots"].as_array().unwrap() { assert!(p["winners"].as_array().unwrap().is_empty()); }
        assert!(!a.to_string().contains("hole"));
    }

    #[test]
    fn royal_board_splits_multiple_sidepots_and_odd_fee_ticks() {
        let mut h = deal(fresh_deck(), &[10001,15003,20005,25007,30009,35011,40013,60000], &Fees::default(), 3);
        h.install_board_prefix(&crate::cards::parse_cards("As Ks Qs Js Ts").unwrap(), &[]).unwrap();
        while !h.is_terminal() {
            if let Some((_, hi)) = h.raise_bounds() { h.apply(PlayerAction::RaiseTo(hi)); }
            else { h.apply(PlayerAction::CheckCall); }
        }
        let a=accounting(&h);
        assert_eq!(a["verified"], true);
        assert!(a["pots"].as_array().unwrap().iter().any(|p|p["winners"].as_array().unwrap().len()>1));
        assert_eq!(a["rake_ticks"],1000);
        assert!(a["refunds_ticks"].as_array().unwrap().iter().any(|v|v.as_u64().unwrap()>0));
    }
}
