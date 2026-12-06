//! Read-only paired full-hand matches over a frozen V7 seed-11 checkpoint.
//! The only intervention masks postflop keys with no second training visit.
use abstraction::tables::BucketTables;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha_cards::Rng;
use std::collections::{BTreeMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::path::Path;
use zoom8_mccfr::game::{
    abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State,
};
use zoom8_mccfr::mixed;
use zoom8_mccfr::public_state::{history_key, InformationMode};
use zoom8_mccfr::synthetic::{action_uniform, mix, opponent_index, sample};

include!("support/formal_config.rs");
#[path = "support/v7_singleton_reader.rs"]
mod singleton_reader;
use singleton_reader::{Reader, RowPolicy};

const FIELDS: [&str; 3] = [
    "rank_price_tree",
    "categorical_spend_budget",
    "synthetic_stochastic_lag",
];
#[derive(Clone, Copy, PartialEq)]
enum Policy {
    Published,
    CurrentRegret,
}

impl Policy {
    fn name(self) -> &'static str {
        match self {
            Self::Published => "published",
            Self::CurrentRegret => "current-regret",
        }
    }
}

#[derive(Default, Serialize)]
struct Counts {
    decisions: [usize; 4],
    missing: [usize; 4],
    once: [usize; 4],
    repeat: [usize; 4],
    once_changed_counter: [usize; 4],
    once_nonuniform: [usize; 4],
    once_action_changed: [usize; 4],
    once_raw_nonuniform: [usize; 4],
    once_raw_action_changed: [usize; 4],
    hands_decision: [usize; 4],
    hands_once: [usize; 4],
    hands_postflop: usize,
    hands_once_postflop: usize,
}

#[derive(Default)]
struct HandFlags {
    decision: [bool; 4],
    once: [bool; 4],
}
impl Counts {
    fn finish(&mut self, flags: &HandFlags) {
        for s in 0..4 {
            self.hands_decision[s] += usize::from(flags.decision[s]);
            self.hands_once[s] += usize::from(flags.once[s]);
        }
        self.hands_postflop += usize::from(flags.decision[1..].contains(&true));
        self.hands_once_postflop += usize::from(flags.once[1..].contains(&true));
    }
}

fn current_weights(regret: &[i32; 8], n: usize) -> [f32; 8] {
    let mut out = regret.map(|v| v.max(0) as f32);
    let sum: f32 = out[..n].iter().sum();
    if sum > 0. {
        for v in &mut out[..n] {
            *v /= sum;
        }
    }
    out
}

// A native empty export invokes the same uniform fallback as an absent key.
fn choose(weights: &[f32], u: f64) -> usize {
    if weights.iter().all(|w| *w == 0.) {
        (u * weights.len() as f64) as usize
    } else {
        sample(weights, u)
    }
}
fn nonuniform(w: &[f32]) -> bool {
    w.iter().any(|&v| v != w[0])
}

struct Query<'a> {
    policy: Policy,
    masked: bool,
    street: usize,
    n: usize,
    u: f64,
    row: Option<&'a RowPolicy>,
}
fn hero_decision(q: Query<'_>, c: &mut Counts, hand: &mut HandFlags) -> usize {
    let Query {
        policy,
        masked,
        street: s,
        n,
        u,
        row,
    } = q;
    hand.decision[s] = true;
    c.decisions[s] += 1;
    let fallback = (u * n as f64) as usize;
    let Some(row) = row else {
        c.missing[s] += 1;
        return fallback;
    };
    let current = current_weights(&row.regret, n);
    let w = match policy {
        Policy::Published => &row.weights[..n],
        Policy::CurrentRegret => &current[..n],
    };
    let selected = choose(w, u);
    if !row.once {
        c.repeat[s] += 1;
        return selected;
    }
    c.once[s] += 1;
    hand.once[s] = true;
    c.once_changed_counter[s] += usize::from(row.changed);
    c.once_nonuniform[s] += usize::from(nonuniform(w));
    c.once_action_changed[s] += usize::from(selected != fallback);
    c.once_raw_nonuniform[s] += usize::from(nonuniform(&current[..n]));
    c.once_raw_action_changed[s] += usize::from(choose(&current[..n], u) != fallback);
    if masked && s > 0 {
        fallback
    } else {
        selected
    }
}

#[derive(Default)]
struct ArmResult {
    ticks: [i64; 8],
    rake: [u64; 8],
    counts: Counts,
    singleton_keys: [HashSet<u64>; 4],
}

struct Match<'a> {
    config: &'a Config,
    tables: &'a BucketTables,
    reader: &'a Reader,
    seed: u64,
    policy: Policy,
}
impl Match<'_> {
    fn run(
        &self,
        field: usize,
        cluster: u64,
        deal: &Deal,
        game: &GameConfig,
        masked: bool,
    ) -> io::Result<ArmResult> {
        let mut out = ArmResult::default();
        for hero in 0..8 {
            let mut state = State::from_deal(game, deal);
            let mut hist = HistKey::new();
            let mut ordinals = [[0; 4]; 8];
            let mut flags = HandFlags::default();
            let mut steps = 0;
            while !state.is_terminal() {
                steps += 1;
                if steps > 4096 {
                    return Err(io::Error::other("excessively long hand"));
                }
                let actor = state.to_act().ok_or_else(|| io::Error::other("no actor"))?;
                let s = state.street().idx();
                let ordinal = &mut ordinals[actor][s];
                let u = action_uniform(self.seed, cluster, field, hero, actor, s, *ordinal);
                *ordinal += 1;
                let mut menu = ActionList::new();
                abstract_actions(&state, &self.config.sizing, &mut menu);
                let items = menu.as_slice();
                if items.is_empty() || items.len() > 8 {
                    return Err(io::Error::other("invalid V7 menu length"));
                }
                let i = if actor == hero {
                    let h = state.hand();
                    let bucket = self.tables.bucket(h.hole(hero), h.board());
                    let row = self.reader.lookup(
                        self.config.key(&state, &hist),
                        bucket,
                        s,
                        items.len(),
                    )?;
                    if !masked && s > 0 {
                        if let Some(r) = row.as_ref().filter(|r| r.once) {
                            out.singleton_keys[s].insert(r.offset);
                        }
                    }
                    hero_decision(
                        Query {
                            policy: self.policy,
                            masked,
                            street: s,
                            n: items.len(),
                            u,
                            row: row.as_ref(),
                        },
                        &mut out.counts,
                        &mut flags,
                    )
                } else {
                    opponent_index(field, &state, items, u)
                };
                let action = items
                    .get(i)
                    .copied()
                    .ok_or_else(|| io::Error::other("invalid selected action index"))?;
                let legal = match action {
                    Action::Fold => state.hand().to_call() > 0,
                    Action::CheckCall => true,
                    Action::RaiseTo(to) => state
                        .hand()
                        .raise_bounds()
                        .is_some_and(|(lo, hi)| (lo..=hi).contains(&to)),
                };
                if !legal {
                    return Err(io::Error::other("illegal selected action"));
                }
                hist = mixed::advance_menu_history(&self.config.format, &state, hist, &menu, i);
                state.apply(action);
            }
            let pay = state.payoffs(deal);
            let rake = state.hand().rake_chips();
            if pay.iter().sum::<i64>() != -(rake as i64) {
                return Err(io::Error::other("settlement conservation error"));
            }
            out.counts.finish(&flags);
            out.ticks[hero] = pay[hero];
            out.rake[hero] = rake;
        }
        Ok(out)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if !(args.len() == 7 || args.len() == 8) {
        return Err("usage: v7_singleton_match CONFIG COMPACT_STATE BUCKETS CLUSTERS DECK_SEED OUTPUT_JSONL [published|current-regret]".into());
    }
    let config: Config = serde_json::from_reader(File::open(&args[1])?)?;
    if config.format != mixed::FORMAT_V7 {
        return Err("requires V7".into());
    }
    config.check_inputs(Path::new(&args[3]))?;
    let state_manifest: Value =
        serde_json::from_reader(File::open(Path::new(&args[2]).join("state.json"))?)?;
    if state_manifest["source_marker"]["config_sha256"] != file_hash(Path::new(&args[1]))? {
        return Err("checkpoint and config SHA differ".into());
    }
    let reader = Reader::open(Path::new(&args[2]))?;
    let tables = BucketTables::load(Path::new(&args[3]))?;
    let clusters = args[4].parse::<u64>()?;
    if clusters == 0 {
        return Err("requires a positive cluster count".into());
    }
    let seed = args[5].parse()?;
    let policy = match args.get(7).map(String::as_str).unwrap_or("published") {
        "published" => Policy::Published,
        "current-regret" => Policy::CurrentRegret,
        _ => return Err("invalid policy".into()),
    };
    let mut out = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&args[6])?,
    );
    let job = Match {
        config: &config,
        tables: &tables,
        reader: &reader,
        seed,
        policy,
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build()?;
    let mut total: [[HashSet<u64>; 4]; 3] = Default::default();
    writeln!(
        out,
        "{}",
        json!({"type":"protocol","deck_seed":seed,"clusters":clusters,"fields":FIELDS,
        "mode":policy.name(),"threads":4,"model_seed":state_manifest["source_marker"]["seed"],
        "iteration":state_manifest["source_marker"]["iteration"],"snapshot_count":state_manifest["source_marker"]["snapshot_count"],
        "arms":["unchanged","mask_postflop_singletons"],"chance":"shared exact deck, stacks and action uniforms, eight hero seats",
        "unit":"one deal cluster shared across arms and all three sources","training_iterations":0,"bb_ticks":200})
    )?;
    for lo in (0..clusters).step_by(128) {
        let hi = (lo + 128).min(clusters);
        let batch = pool.install(|| {
            (lo..hi)
                .into_par_iter()
                .map(|cluster| -> io::Result<_> {
                    let deal = Deal::random(&mut Rng::new(mix(seed ^ mix(cluster))));
                    let game = config.game_for_cluster(seed, cluster);
                    let mut rows = Vec::with_capacity(3);
                    for field in 0..3 {
                        let full = job.run(field, cluster, &deal, &game, false)?;
                        let masked = job.run(field, cluster, &deal, &game, true)?;
                        rows.push((field, full, masked));
                    }
                    Ok((cluster, rows))
                })
                .collect::<Vec<_>>()
        });
        for entry in batch {
            let (cluster, rows) = entry?;
            for (field, full, masked) in rows {
                writeln!(
                    out,
                    "{}",
                    json!({"type":"cluster","field":FIELDS[field],"cluster":cluster,
                    "full_ticks":full.ticks,"masked_ticks":masked.ticks,"full_rake_ticks":full.rake,"masked_rake_ticks":masked.rake,
                    "full":full.counts,"masked":masked.counts})
                )?;
                for (s, keys) in full.singleton_keys.into_iter().enumerate() {
                    total[field][s].extend(keys);
                }
            }
        }
        out.flush()?;
        if hi % 2048 == 0 || hi == clusters {
            eprintln!("completed {hi}/{clusters} clusters");
        }
    }
    for (field, sets) in total.iter().enumerate() {
        writeln!(
            out,
            "{}",
            json!({"type":"distinct","field":FIELDS[field],"distinct_singletons_by_street":sets.each_ref().map(HashSet::len)})
        )?;
    }
    let all = std::array::from_fn::<_, 4, _>(|s| {
        total
            .iter()
            .flat_map(|t| t[s].iter())
            .collect::<HashSet<_>>()
            .len()
    });
    writeln!(
        out,
        "{}",
        json!({"type":"summary","distinct_singletons_by_street":all,"illegal_actions":0,"settlement_errors":0,
                              "hands_per_arm":clusters*24,"training_iterations":0})
    )?;
    out.flush()?;
    out.get_ref().sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn masking_only_changes_singleton_postflop_policy_with_evidence() {
        let once = RowPolicy {
            once: true,
            changed: true,
            offset: 17,
            regret: [0, 5, 0, 0, 0, 0, 0, 0],
            weights: [0.; 8],
        };
        let repeat = RowPolicy {
            once: false,
            ..once
        };
        let action = |policy, masked, street, row: &RowPolicy| {
            let mut counts = Counts::default();
            let i = hero_decision(
                Query {
                    policy,
                    masked,
                    street,
                    n: 2,
                    u: 0.2,
                    row: Some(row),
                },
                &mut counts,
                &mut HandFlags::default(),
            );
            (i, counts)
        };
        assert_eq!(action(Policy::CurrentRegret, false, 1, &once).0, 1);
        let (i, c) = action(Policy::CurrentRegret, true, 1, &once);
        assert_eq!((i, c.once[1], c.once_action_changed[1]), (0, 1, 1));
        assert_eq!(action(Policy::CurrentRegret, true, 0, &once).0, 1);
        assert_eq!(action(Policy::CurrentRegret, true, 1, &repeat).0, 1);
        assert_eq!(action(Policy::Published, false, 1, &once).0, 0);
        assert_eq!(action(Policy::Published, true, 1, &once).0, 0);
    }
    #[test]
    fn current_policy_clips_negative_regrets() {
        let w = current_weights(&[-5, 0, 1, 3, 0, 0, 0, 0], 4);
        assert_eq!(&w[..4], &[0., 0., 0.25, 0.75]);
        assert_eq!(choose(&w[..4], 0.24), 2);
        assert_eq!(choose(&[0.; 4], 0.24), 0);
    }
    #[test]
    fn distinct_hands_can_span_multiple_streets_and_visits() {
        let mut c = Counts::default();
        c.finish(&HandFlags {
            decision: [true, true, true, false],
            once: [false, true, true, false],
        });
        c.finish(&HandFlags {
            decision: [true, false, false, false],
            once: [true, false, false, false],
        });
        assert_eq!((c.hands_postflop, c.hands_once_postflop), (1, 1));
        assert_eq!(c.hands_once, [1, 1, 1, 0]);
    }
}
