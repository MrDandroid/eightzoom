//! Read-only probe of the two preflop recording descents on one frozen V5 store.
//! It does not update regrets, existing averages, snapshots or production models.
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;
use zoom8_mccfr::game::{
    abstract_actions, ActionList, BetSizing, Deal, GameConfig, HistKey, State, Street, MAX_ACTIONS,
};
use zoom8_mccfr::mixed;
use zoom8_mccfr::sha_cards::{preflop_class, Rng};
use zoom8_mccfr::store::Store;
use zoom8_mccfr::synthetic::mix;

#[derive(Deserialize)]
struct Setup {
    format: String,
    game: GameConfig,
    sizing: BetSizing,
    seed: u64,
    schedule: Schedule,
}
#[derive(Deserialize)]
struct Schedule {
    strategy_interval: u64,
    avg_after: u64,
}

fn own_action(seed: u64, history: HistKey, weights: &[f32]) -> usize {
    Rng::new(mix(seed ^ mix(history.key()))).sample_weighted(weights)
}
fn on_original_path(previous: bool, opponent_weight: f32) -> bool {
    previous && opponent_weight > 0.
}

#[derive(Default)]
struct Evidence {
    queries: u64,
    missing: u64,
    own_samples: u64,
    own_positive_regret: u64,
    own_all_regrets_zero: u64,
    own_nonzero_without_positive: u64,
    counts_by_row: HashMap<u64, u64>,
    empty_rows_sampled: HashSet<u64>,
    empty_rows_with_positive: HashSet<u64>,
}
impl Evidence {
    fn merge(&mut self, other: Self) {
        self.queries += other.queries;
        self.missing += other.missing;
        self.own_samples += other.own_samples;
        self.own_positive_regret += other.own_positive_regret;
        self.own_all_regrets_zero += other.own_all_regrets_zero;
        self.own_nonzero_without_positive += other.own_nonzero_without_positive;
        for (row, count) in other.counts_by_row {
            *self.counts_by_row.entry(row).or_default() += count;
        }
        self.empty_rows_sampled.extend(other.empty_rows_sampled);
        self.empty_rows_with_positive
            .extend(other.empty_rows_with_positive);
    }
    fn report(&self) -> Value {
        json!({"queries":self.queries,"missing":self.missing,"own_actions_recorded":self.own_samples,
            "own_with_positive_regret":self.own_positive_regret,"own_all_regrets_zero":self.own_all_regrets_zero,
            "own_nonzero_without_positive":self.own_nonzero_without_positive,
            "distinct_own_rows":self.counts_by_row.len(),
            "most_samples_of_one_abstract_row":self.counts_by_row.values().max(),
            "raw_zero_average_rows_newly_observed":self.empty_rows_sampled.len(),
            "of_which_current_positive":self.empty_rows_with_positive.len()})
    }
}
struct Walker<'a> {
    store: &'a Store,
    sizing: &'a BetSizing,
    buckets: [u32; 8],
    player: usize,
    seed: u64,
}
impl Walker<'_> {
    fn walk(
        &self,
        st: State,
        path: HistKey,
        common: bool,
        expand_zero: bool,
        stats: &mut Evidence,
        common_counts: &mut BTreeMap<(u64, usize), u64>,
    ) {
        if st.is_terminal() || st.is_folded(self.player) || st.street() != Street::Preflop {
            return;
        }
        let actor = st.to_act().unwrap();
        let key = mixed::history_key_v5(&st, &path, self.sizing);
        stats.queries += 1;
        let mut menu = ActionList::new();
        abstract_actions(&st, self.sizing, &mut menu);
        let Some(slot) = self.store.lookup(key, self.buckets[actor]) else {
            stats.missing += 1;
            // PL needs only the opponent's legal menu, not a trained policy for that opponent.
            // A missing own row has no trained actions or writable average cells in either arm.
            if expand_zero && actor != self.player {
                for a in 0..menu.len() {
                    let mut child = st.clone();
                    child.apply(menu.get(a));
                    self.walk(child, path.pushed(a), false, true, stats, common_counts);
                }
            }
            return;
        };
        assert!(slot.with_avg && usize::from(slot.n_actions) == menu.len());
        let mut scratch = [0.; MAX_ACTIONS];
        let weights = &mut scratch[..menu.len()];
        self.store.strategy(slot, weights);
        if actor == self.player {
            let action = own_action(self.seed, path, weights);
            if common {
                *common_counts.entry((slot.offset, action)).or_default() += 1;
            }
            let regrets = self.store.regrets(slot);
            let has_positive = regrets.iter().any(|v| v.load(Relaxed) > 0);
            stats.own_samples += 1;
            *stats.counts_by_row.entry(slot.offset).or_default() += 1;
            if has_positive {
                stats.own_positive_regret += 1;
            } else if regrets.iter().all(|v| v.load(Relaxed) == 0) {
                stats.own_all_regrets_zero += 1;
            } else {
                stats.own_nonzero_without_positive += 1;
            }
            if self.store.avg(slot).iter().all(|v| v.load(Relaxed) == 0) {
                stats.empty_rows_sampled.insert(slot.offset);
                if has_positive {
                    stats.empty_rows_with_positive.insert(slot.offset);
                }
            }
            let mut child = st;
            child.apply(menu.get(action));
            self.walk(
                child,
                path.pushed(action),
                common,
                expand_zero,
                stats,
                common_counts,
            );
        } else {
            for (a, &weight) in weights.iter().enumerate() {
                if !expand_zero && weight == 0. {
                    continue;
                }
                let mut child = st.clone();
                child.apply(menu.get(a));
                self.walk(
                    child,
                    path.pushed(a),
                    on_original_path(common, weight),
                    expand_zero,
                    stats,
                    common_counts,
                );
            }
        }
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 7 {
        return Err(
            "SETUP_JSON CHECKPOINT_DIR FIRST_ABSOLUTE_ITER EVENTS DEAL_SEED OUTPUT_JSON".into(),
        );
    }
    let config: Setup = serde_json::from_reader(File::open(&args[1])?)?;
    let cp = Path::new(&args[2]);
    let marker: Value = serde_json::from_reader(File::open(cp.join("complete.json"))?)?;
    assert_eq!(config.format, mixed::FORMAT_V5);
    assert_eq!(marker["rules"], config.format);
    assert_eq!(config.game.cap_bb, 10);
    config.game.validate()?;
    assert_eq!(config.sizing, BetSizing::formal_v5());
    assert_eq!(config.schedule.strategy_interval, 10000);
    let first: u64 = args[3].parse()?;
    let events: u64 = args[4].parse()?;
    let deal_seed: u64 = args[5].parse()?;
    assert!(
        events > 0
            && first >= config.schedule.avg_after
            && first % config.schedule.strategy_interval == 0
    );
    let store = zoom8_mccfr::io::load(&cp.join("blueprint.bin"), 0, 0)?;
    let mut stats = [Evidence::default(), Evidence::default()];
    let started = Instant::now();
    for event in 0..events {
        let t = first + config.schedule.strategy_interval * event;
        let root = mixed::root(&config.game, config.seed, t);
        let paired: Vec<_> = (0..8)
            .into_par_iter()
            .map(|player| {
                let stream = mix(deal_seed ^ mix(t) ^ mix(player as u64));
                let deal = Deal::random(&mut Rng::new(stream));
                let walker = Walker {
                    store: &store,
                    sizing: &config.sizing,
                    buckets: deal.holes.map(|h| preflop_class(h[0], h[1]) as u32),
                    player,
                    seed: mix(stream ^ 0x56783519),
                };
                let mut a = Evidence::default();
                let mut b = Evidence::default();
                let mut a_common = BTreeMap::new();
                let mut b_common = BTreeMap::new();
                walker.walk(
                    root.clone(),
                    HistKey::new(),
                    true,
                    false,
                    &mut a,
                    &mut a_common,
                );
                walker.walk(
                    root.clone(),
                    HistKey::new(),
                    true,
                    true,
                    &mut b,
                    &mut b_common,
                );
                assert_eq!(
                    a_common, b_common,
                    "the all-action run must reproduce every common action count"
                );
                (a, b)
            })
            .collect();
        for (a, b) in paired {
            stats[0].merge(a);
            stats[1].merge(b);
        }
    }
    let result = json!({"format":"frozen-v5-independent-preflop-recording-probe","checkpoint":marker["checkpoint_sha256"],
        "first":first,"events":events,"contexts":events*8,"seed":deal_seed,"seconds":started.elapsed().as_secs_f64(),
        "a":stats[0].report(),"b":stats[1].report(),"common_own_counts_per_context_exact":true});
    serde_json::to_writer_pretty(File::create_new(&args[6])?, &result)?;
    println!("{result}");
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_paths_have_identical_own_action_draws_and_positive_branches_are_nested() {
        let seed = 31;
        let h = HistKey::new().pushed(3).pushed(1);
        let expected = own_action(seed, h, &[0.25, 0.0, 0.75]);
        for i in 0..12 {
            let _ = own_action(seed, h.pushed(i), &[0.1, 0.2, 0.7]);
        }
        assert_eq!(expected, own_action(seed, h, &[0.25, 0.0, 0.75]));
        assert_ne!(expected, 1);
        assert!(on_original_path(true, 0.2));
        assert!(!on_original_path(true, 0.0));
        assert!(!on_original_path(false, 1.0));
    }
}
