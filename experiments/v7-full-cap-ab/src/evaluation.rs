//! Independent full-hand paired match. One file per frozen arm, jointly scored by deck cluster.
use rayon::prelude::*;
use serde::Serialize;
use serde_json::json;
use std::fs::OpenOptions;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use zoom8_mccfr::{
    game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State},
    mixed,
    sha_abstraction::tables::BucketTables,
    sha_cards::Rng,
    synthetic::{action_uniform, mix, opponent_index, sample},
};

const FIELDS: [&str; 3] = [
    "rank_price_tree",
    "categorical_spend_budget",
    "synthetic_stochastic_lag",
];

#[derive(Default, Serialize)]
struct FieldRow {
    ticks: [i64; 8],
    // Rows represent streets, columns base exact / new exact / shared / rejected.
    routes: [[u32; 4]; 4],
    empty: [u32; 4],
}

fn bad_data(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

fn one_field<G>(
    game: &GameConfig,
    sizing: &BetSizing,
    tables: &BucketTables,
    deal: &Deal,
    seed: u64,
    cluster: u64,
    field: usize,
    snapshot: usize,
    policy: &G,
) -> io::Result<FieldRow>
where
    G: Fn(&State, &HistKey, &ActionList, u32, usize) -> io::Result<([f32; 8], u8)> + Sync,
{
    let mut row = FieldRow::default();
    for hero in 0..game.players {
        let mut state = State::from_deal(game, deal);
        let mut hist = HistKey::new();
        let mut ordinals = [[0u64; 4]; 8];
        let mut steps = 0;
        while !state.is_terminal() {
            steps += 1;
            if steps > 4096 {
                return Err(bad_data("nonterminating hand"));
            }
            let actor = state.to_act().ok_or_else(|| bad_data("missing actor"))?;
            let street = state.street().idx();
            let ordinal = &mut ordinals[actor][street];
            let u = action_uniform(seed, cluster, field, hero, actor, street, *ordinal);
            *ordinal += 1;
            let mut menu = ActionList::new();
            abstract_actions(&state, sizing, &mut menu);
            let actions = menu.as_slice();
            if actions.is_empty() || actions.len() > 8 {
                return Err(bad_data("invalid action width"));
            }
            let index = if actor == hero {
                let hand = state.hand();
                let bucket = tables.bucket(hand.hole(actor), hand.board());
                let (values, route) = policy(&state, &hist, &menu, bucket, snapshot)?;
                let route = usize::from(route);
                if route >= 4 {
                    return Err(bad_data("unknown route"));
                }
                let weights = &values[..actions.len()];
                if weights.iter().any(|v| !v.is_finite() || *v < 0.0) {
                    return Err(bad_data("invalid policy weights"));
                }
                if route == 3 && weights.iter().any(|v| *v > 0.) {
                    return Err(bad_data("rejected query has positive strategy mass"));
                }
                row.routes[street][route] += 1;
                row.empty[street] += u32::from(weights.iter().all(|v| *v == 0.));
                sample(weights, u)
            } else {
                opponent_index(field, &state, actions, u)
            };
            let action = *actions.get(index).ok_or_else(|| bad_data("action index out of bounds"))?;
            let legal = match action {
                Action::Fold => state.hand().to_call() > 0,
                Action::CheckCall => true,
                Action::RaiseTo(n) => state.hand().raise_bounds()
                    .is_some_and(|(lo, hi)| (lo..=hi).contains(&n)),
            };
            if !legal {
                return Err(bad_data("illegal action"));
            }
            hist = mixed::advance_menu_history(mixed::FORMAT_V7, &state, hist, &menu, index);
            state.apply(action);
        }
        let pay = state.payoffs(deal);
        if pay.iter().sum::<i64>() != -(state.hand().rake_chips() as i64) {
            return Err(bad_data("settlement conservation error"));
        }
        row.ticks[hero] = pay[hero];
    }
    Ok(row)
}

pub fn run_arm_span<G>(
    game: &GameConfig,
    sizing: &BetSizing,
    tables: &BucketTables,
    arm: &str,
    seed: u64,
    first_cluster: u64,
    clusters: u64,
    threads: usize,
    out: &Path,
    policy: G,
) -> io::Result<()>
where
    G: Fn(&State, &HistKey, &ActionList, u32, usize) -> io::Result<([f32; 8], u8)> + Sync,
{
    let last_cluster = first_cluster.checked_add(clusters)
        .ok_or_else(|| bad_data("cluster range overflow"))?;
    if !matches!(arm, "reject" | "shared" | "old_reject_new_shared" | "old_shared_new_reject") || clusters == 0 || threads == 0
        || first_cluster % 4096 != 0 || clusters > 4096 || last_cluster > 16_384 {
        return Err(bad_data("invalid evaluation arguments"));
    }
    let snapshot = (first_cluster / 4096) as usize;
    game.validate().map_err(|e| bad_data(&e))?;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(io::Error::other)?;
    let mut writer = BufWriter::new(OpenOptions::new().create_new(true).write(true).open(out)?);
    writeln!(writer, "{}", json!({"type":"protocol","version":1,"arm":arm,"seed":seed,"first_cluster":first_cluster,"clusters":clusters,
        "fields":FIELDS,"ticks_per_bb":game.bb,"snapshot_index":snapshot,
        "price_version":zoom8_mccfr::synthetic::PRICE_VERSION}))?;
    for lo in (first_cluster..last_cluster).step_by(64) {
        let hi = (lo + 64).min(last_cluster);
        let batch = pool.install(|| (lo..hi).into_par_iter().map(|cluster| -> io::Result<_> {
            let deal = Deal::random(&mut Rng::new(mix(seed ^ mix(cluster))));
            let mut profile = game.clone();
            profile.stacks = mixed::sample_stacks(seed ^ 0x5354_414b_4553, cluster);
            let mut fields = Vec::with_capacity(FIELDS.len());
            for field in 0..FIELDS.len() {
                fields.push(one_field(&profile, sizing, tables, &deal, seed, cluster, field, snapshot, &policy)?);
            }
            // Fingerprint the offline deal and all starting stacks for the pairing check.
            let mut bytes = deal.deck.to_vec();
            for chips in profile.stacks {
                bytes.extend_from_slice(&chips.to_le_bytes());
            }
            let hash = ring::digest::digest(&ring::digest::SHA256, &bytes);
            let identity: String = hash.as_ref().iter().map(|b| format!("{b:02x}")).collect();
            Ok(json!({"type":"cluster","cluster":cluster,"identity":identity,"fields":fields}))
        }).collect::<Vec<_>>());
        for record in batch {
            writeln!(writer, "{}", record?)?;
        }
        writer.flush()?;
    }
    writeln!(writer, "{}", json!({"type":"end","clusters":clusters,"hands":clusters * FIELDS.len() as u64 * game.players as u64,
        "illegal":0,"settlement_errors":0}))?;
    writer.flush()?;
    writer.get_ref().sync_all()
}
