//! Paired frozen Teacher / MCCFR evaluation. No training or policy changes.
use super::*;
use serde_json::{json, Value};
use std::io::{BufWriter, Write};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Duration;
use zoom8_mccfr::game::{self as native, ActionList, BetSizing, Deal, GameConfig, HistKey, State};
use zoom8_mccfr::sha_abstraction::tables::BucketTables;
use zoom8_mccfr::sha_cards::Rng as DeckRng;
use zoom8_mccfr::synthetic::{action_uniform, fold_or_check, mix, opponent_index, sample};
use zoom8_mccfr::{checkpoint_io as model_io, store::Store};

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long, required = true, num_args = 1.., value_delimiter = ',')]
    models: Vec<PathBuf>,
    #[arg(long)]
    config: PathBuf,
    #[arg(long)]
    buckets: PathBuf,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 12, value_parser = clap::value_parser!(u32).range(2..=100000))]
    clusters: u32,
    #[arg(long, default_value_t = 6060707)]
    seed: u64,
    #[arg(long, default_value_t = 1200, value_parser = clap::value_parser!(u32).range(80..=20000))]
    prior_hands: u32,
    #[arg(long, default_value_t = 600, value_parser = clap::value_parser!(u64).range(1..=7200))]
    max_seconds: u64,
}

const PRIOR_DOMAIN: u64 = 0x710d_3a8f_4bc9_1206;
const PRIOR_ACTION_DOMAIN: u64 = 0xa5e4_920c_7723_14fd;
const PRIOR_SEED: u64 = 0x94c3_0f76_a12b_e805;
const FIELD_NAMES: [&str; 3] = [
    "rank_price_tree",
    "categorical_spend_budget",
    "synthetic_stochastic_lag",
];

#[derive(Deserialize)]
struct Config {
    game: GameConfig,
    sizing: BetSizing,
}
struct Model {
    path: PathBuf,
    digest: String,
    store: Store,
}
#[derive(Default, Clone, Serialize)]
struct Counters {
    decisions: [u64; 4],
    matched: [u64; 4],
    missing: [u64; 4],
    shape_mismatch: [u64; 4],
    empty_weights: [u64; 4],
    teacher_gate: [u64; 4],
    teacher_planned: [u64; 4],
    teacher_draws: u64,
    teacher_off_menu: [u64; 4],
    parity_checks: u64,
}
impl Counters {
    fn delta(&self, old: &Self) -> Value {
        let d = |a: [u64; 4], b: [u64; 4]| std::array::from_fn::<_, 4, _>(|i| a[i] - b[i]);
        json!({"decisions":d(self.decisions,old.decisions),"matched":d(self.matched,old.matched),"missing":d(self.missing,old.missing),"shape_mismatch":d(self.shape_mismatch,old.shape_mismatch),"empty_weights":d(self.empty_weights,old.empty_weights),"teacher_gate":d(self.teacher_gate,old.teacher_gate),"teacher_planned":d(self.teacher_planned,old.teacher_planned),"teacher_draws":self.teacher_draws-old.teacher_draws,"teacher_off_menu":d(self.teacher_off_menu,old.teacher_off_menu),"parity_checks":self.parity_checks-old.parity_checks})
    }
}
#[derive(Default)]
struct Stats {
    counts: Counters,
    latency: Vec<u64>,
    latency_count: u64,
    latency_max: u64,
    queries: BTreeMap<(usize, u64, u32, usize, usize), u64>,
}
impl Stats {
    fn record_latency(&mut self, ns: u64) {
        self.latency_count += 1;
        self.latency_max = self.latency_max.max(ns);
        if self.latency.len() < 100_000 {
            self.latency.push(ns);
        } else {
            let k = mix(self.latency_count) % self.latency_count;
            if k < 100_000 {
                self.latency[k as usize] = ns;
            }
        }
    }
    fn report(&mut self) -> Value {
        self.latency.sort_unstable();
        let q = |p: f64| {
            self.latency
                .get(((self.latency.len().saturating_sub(1)) as f64 * p) as usize)
                .copied()
        };
        json!({"counts":self.counts,"latency_ns":{"count":self.latency_count,"p50":q(0.5),"p95":q(0.95),"p99":q(0.99),"max":self.latency_max,"sample_count":self.latency.len(),"sampling":"deterministic reservoir"}})
    }
}
fn candidate_action(action: native::Action) -> PlayerAction {
    match action {
        native::Action::Fold => PlayerAction::Fold,
        native::Action::CheckCall => PlayerAction::CheckCall,
        native::Action::RaiseTo(to) => PlayerAction::RaiseTo(to),
    }
}
fn native_action(action: PlayerAction) -> native::Action {
    match action {
        PlayerAction::Fold => native::Action::Fold,
        PlayerAction::CheckCall => native::Action::CheckCall,
        PlayerAction::RaiseTo(to) => native::Action::RaiseTo(to),
    }
}
fn file_hash(path: &Path) -> Result<String, String> {
    use std::io::Read;
    let mut input = fs::File::open(path).map_err(|e| e.to_string())?;
    let mut ctx = ring::digest::Context::new(&SHA256);
    let mut buffer = [0; 1 << 16];
    loop {
        let n = input.read(&mut buffer).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        ctx.update(&buffer[..n]);
    }
    Ok(hex(ctx.finish().as_ref()))
}
fn row(out: &mut BufWriter<fs::File>, value: Value) -> Result<(), String> {
    serde_json::to_writer(&mut *out, &value).map_err(|e| e.to_string())?;
    out.write_all(b"\n").map_err(|e| e.to_string())
}

/// Priors contain only public observations of disjoint synthetic hands.
fn frozen_priors(config: &Config, hands: u32) -> Result<[opponents::Profile; 3], String> {
    let mut counts: [opponents::Counts; 3] = Default::default();
    for field in 0..3 {
        for index in 0..hands {
            let deck_seed = mix(PRIOR_SEED ^ PRIOR_DOMAIN ^ mix(field as u64) ^ mix(index as u64));
            let deal = Deal::random(&mut DeckRng::new(deck_seed));
            let mut state = State::from_deal(&config.game, &deal);
            let mut hand = deal_hand(&deal);
            let mut turns = 0;
            while !state.is_terminal() {
                if turns >= 4096 {
                    return Err("prior hand exceeded action bound".into());
                }
                let mut list = ActionList::new();
                native::abstract_actions(&state, &config.sizing, &mut list);
                let u = ((mix(deck_seed ^ PRIOR_ACTION_DOMAIN ^ mix(turns)) >> 11) as f64)
                    / ((1u64 << 53) as f64);
                let action = list.get(opponent_index(field, &state, list.as_slice(), u));
                let a = candidate_action(action);
                counts[field].record(&hand, a);
                state.apply(action);
                hand.apply(a);
                assert_equivalent(&hand, &state);
                turns += 1;
            }
        }
    }
    Ok(std::array::from_fn(|field| {
        let mut population = opponents::Counts::default();
        for other in 0..3 {
            if other != field {
                population.merge(&counts[other]);
            }
        }
        opponents::Profile {
            own: counts[field].clone(),
            population,
        }
    }))
}

struct Evaluation<'a> {
    teacher: &'a Teacher<'a>,
    student: &'a model::Model,
    adaptive: adaptive::Config,
    config: Config,
    tables: BucketTables,
    models: Vec<Model>,
    priors: [opponents::Profile; 3],
    seed: u64,
}
struct HandResult {
    payoff: i64,
    rake: u64,
    reached: u8,
    actions: usize,
}
impl Evaluation<'_> {
    fn hand(
        &self,
        deal: &Deal,
        field: usize,
        cluster: u64,
        hero: usize,
        arm: usize,
        stats: &mut Stats,
    ) -> Result<HandResult, String> {
        let mut state = State::from_deal(&self.config.game, deal);
        let mut hand = deal_hand(deal);
        let mut hist = HistKey::new();
        let mut public = league::PublicHistory::default();
        let mut teacher_ordinals = Ordinals::default();
        let mut ordinals = [[0u64; 4]; 8];
        let policy_key =
            mix(self.seed ^ mix(cluster) ^ mix(field as u64 + 100) ^ mix(hero as u64 + 200));
        let mut actions = 0;
        let mut reached = 0;
        while !state.is_terminal() {
            if actions >= 4096 {
                return Err("evaluation hand exceeded action bound".into());
            }
            assert_equivalent(&hand, &state);
            stats.counts.parity_checks += 1;
            let actor = state.to_act().ok_or("live state without actor")?;
            let street = state.street().idx();
            let key = decision_seed(&hand, &mut teacher_ordinals, policy_key);
            let u = action_uniform(
                self.seed,
                cluster,
                field,
                hero,
                actor,
                street,
                ordinals[actor][street],
            );
            ordinals[actor][street] += 1;
            let mut list = ActionList::new();
            native::abstract_actions(&state, &self.config.sizing, &mut list);
            let menu = list.as_slice();
            let start = Instant::now();
            let action = if actor != hero {
                menu[opponent_index(field, &state, menu, u)]
            } else {
                reached |= 1 << street;
                stats.counts.decisions[street] += 1;
                let action = match arm {
                    0 => {
                        // Invoke the original Teacher; preserve its actual raise sizes.
                        let decision = adaptive::decide(
                            adaptive::Policy::Teacher,
                            self.teacher,
                            self.student,
                            &self.adaptive,
                            0,
                            &hand,
                            &public,
                            &[],
                            &self.priors[field],
                            key,
                        );
                        stats.counts.teacher_gate[street] +=
                            u64::from(decision.reason != "teacher-profile-gate");
                        stats.counts.teacher_planned[street] += u64::from(decision.samples > 0);
                        stats.counts.teacher_draws += u64::from(decision.samples);
                        let native = native_action(decision.action);
                        stats.counts.teacher_off_menu[street] += u64::from(!menu.contains(&native));
                        native
                    }
                    1 => menu[fold_or_check(menu)],
                    2 => menu[((u * menu.len() as f64) as usize).min(menu.len() - 1)],
                    _ => {
                        let store = &self.models[arm - 3].store;
                        let bucket = self.tables.bucket(hand.hole(hero), hand.board());
                        *stats
                            .queries
                            .entry((field, hist.key(), bucket, street, menu.len()))
                            .or_default() += 1;
                        let index = match store.lookup(hist.key(), bucket) {
                            Some(slot) if slot.n_actions as usize == menu.len() => {
                                stats.counts.matched[street] += 1;
                                if store.regrets(slot).iter().all(|v| v.load(Relaxed) <= 0) {
                                    stats.counts.empty_weights[street] += 1;
                                }
                                let mut weights = [0.; native::MAX_ACTIONS];
                                store.strategy(slot, &mut weights[..menu.len()]);
                                sample(&weights[..menu.len()], u)
                            }
                            slot => {
                                if slot.is_none() {
                                    stats.counts.missing[street] += 1;
                                } else {
                                    stats.counts.shape_mismatch[street] += 1;
                                }
                                ((u * menu.len() as f64) as usize).min(menu.len() - 1)
                            }
                        };
                        menu[index]
                    }
                };
                stats.record_latency(start.elapsed().as_nanos().min(u64::MAX as u128) as u64);
                action
            };
            let concrete = candidate_action(action);
            if !adaptive::legal(&hand, concrete) {
                return Err(format!("illegal action {concrete:?}, field {field}, cluster {cluster}, hero {hero}, arm {arm}"));
            }
            if arm >= 3 {
                let index = menu
                    .iter()
                    .position(|&a| a == action)
                    .ok_or("MCCFR trajectory left native menu")?;
                hist = hist.pushed(index);
            }
            public.record(&hand, concrete);
            hand.apply(concrete);
            state.apply(action);
            actions += 1;
        }
        assert_equivalent(&hand, &state);
        stats.counts.parity_checks += 1;
        let payoff = hand.utilities();
        if payoff != state.payoffs(deal)
            || payoff.iter().sum::<i64>() != -(hand.rake_chips() as i64)
        {
            return Err("candidate/native settlement or conservation mismatch".into());
        }
        Ok(HandResult {
            payoff: payoff[hero],
            rake: hand.rake_chips(),
            reached,
            actions,
        })
    }
}

pub(super) fn run(teacher: &Teacher<'_>, args: Args) -> Result<(), String> {
    if *teacher.fees != Fees::default()
        || hex(&teacher.anchor_hash) != crate::zoom8mix::INCUMBENT_SHA256
        || hex(&teacher.champion_hash) != league::CHAMPION_SHA256
    {
        return Err("MCCFR evaluation requires pinned anchor/champion and default fees".into());
    }
    let config_bytes = fs::read(&args.config).map_err(|e| e.to_string())?;
    let config: Config = serde_json::from_slice(&config_bytes).map_err(|e| e.to_string())?;
    config.game.validate()?;
    if config.game != GameConfig::default() {
        return Err(
            "requires eight 40000-tick stacks, SB100/BB200/straddle400 and default rake".into(),
        );
    }
    let student_path = Path::new("models/zoom8-fast-v1-r3.nrf");
    let (student, student_hash) = model::Model::load(teacher, student_path)?;
    let tables = BucketTables::load(&args.buckets).map_err(|e| e.to_string())?;
    let bucket_hashes: BTreeMap<_, _> = ["meta.txt", "flop.u16", "turn.u16", "river.u16"]
        .into_iter()
        .map(|name| Ok((name, file_hash(&args.buckets.join(name))?)))
        .collect::<Result<_, String>>()?;
    let full_config: Value = serde_json::from_slice(&config_bytes).map_err(|e| e.to_string())?;
    if let Some(expected) = full_config.get("bucket_hashes") {
        if serde_json::to_value(&bucket_hashes).map_err(|e| e.to_string())? != *expected {
            return Err("bucket artifacts differ from training config".into());
        }
    }
    let file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args.output)
        .map_err(|e| e.to_string())?;
    let mut out = BufWriter::new(file);
    let started = Instant::now();
    let deadline = started + Duration::from_secs(args.max_seconds);
    let mut models = Vec::new();
    for path in &args.models {
        eprintln!("loading frozen MCCFR export {}", path.display());
        models.push(Model {
            path: path.clone(),
            digest: file_hash(path)?,
            store: model_io::load(path, 0, 0).map_err(|e| e.to_string())?,
        });
    }
    let priors = frozen_priors(&config, args.prior_hands)?;
    let prior_json = serde_json::to_value(&priors).map_err(|e| e.to_string())?;
    let prior_hash = hex(&hash(
        &serde_json::to_vec(&prior_json).map_err(|e| e.to_string())?,
    ));
    let mut names = vec![
        "teacher".to_string(),
        "fold_free_check".into(),
        "uniform".into(),
    ];
    names.extend(models.iter().map(|m| m.path.to_string_lossy().into_owned()));
    row(
        &mut out,
        json!({"type":"protocol","version":"zoom8-mccfr-teacher-paired-v1","opponent_price":zoom8_mccfr::synthetic::PRICE_VERSION,"deck_seed":args.seed,"clusters_per_field":args.clusters,"fields":FIELD_NAMES,"hero_rotations":8,"button":7,"configuration":full_config,"config_sha256":hex(&hash(&config_bytes)),"bucket_hashes":bucket_hashes,"original_bb_ticks":200,"arms":names,"models":models.iter().map(|m|json!({"path":m.path,"sha256":m.digest})).collect::<Vec<_>>(),"anchor_sha256":hex(&teacher.anchor_hash),"champion_sha256":hex(&teacher.champion_hash),"student_sha256":hex(&student_hash),"teacher_samples":teacher.planner.samples,"teacher_policy":"unmodified adaptive::Policy::Teacher, native gate and native sizes; no deadline","prior":{"hands_per_field":args.prior_hands,"seed":PRIOR_SEED,"deck_domain":PRIOR_DOMAIN,"action_domain":PRIOR_ACTION_DOMAIN,"sha256":prior_hash,"profiles":prior_json,"scope":"frozen public observations of disjoint 200BB synthetic warmup; own field counts and pooled other-field counts; no padding or known hidden ranges"},"menu_scope":"synthetic opponents and MCCFR constrained to training menu; Teacher own action sizes preserved","missing_policy":"uniform legal native menu, never Teacher","probability_source":"frozen PLBP4 export from regret slots; average/current provenance must be joined to export ledger","pairing":"same full deck and keyed action variates across arms; eight hero rotations","ci_unit":"full-deal cluster shared across all fields and eight hero rotations; rotations and fields not independent"}),
    )?;
    out.flush().map_err(|e| e.to_string())?;
    let eval = Evaluation {
        teacher,
        student: &student,
        adaptive: adaptive::Config::default(),
        config,
        tables,
        models,
        priors,
        seed: args.seed,
    };
    let arms = names.len();
    let mut stats: Vec<_> = (0..arms).map(|_| Stats::default()).collect();
    let mut completed = [0u64; 3];
    let mut sums = vec![vec![0.; arms]; 3];
    let mut cross = vec![vec![vec![0.; arms]; arms]; 3];
    let mut pooled_n = 0u64;
    let mut pooled_sums = vec![0.; arms];
    let mut pooled_cross = vec![vec![0.; arms]; arms];
    'outer: for cluster in 0..u64::from(args.clusters) {
        let mut pooled = vec![0.; arms];
        for field in 0..3 {
            let before: Vec<_> = stats.iter().map(|s| s.counts.clone()).collect();
            if Instant::now() >= deadline {
                break 'outer;
            }
            let deal = Deal::random(&mut DeckRng::new(mix(args.seed ^ mix(cluster))));
            let mut returns = vec![[0i64; 8]; arms];
            let mut rakes = vec![[0u64; 8]; arms];
            let mut reached = vec![[0u8; 8]; arms];
            let mut steps = vec![[0usize; 8]; arms];
            for hero in 0..8 {
                let first = (cluster as usize + hero) % arms;
                for offset in 0..arms {
                    let arm = (first + offset) % arms;
                    let r = eval.hand(&deal, field, cluster, hero, arm, &mut stats[arm])?;
                    returns[arm][hero] = r.payoff;
                    rakes[arm][hero] = r.rake;
                    reached[arm][hero] = r.reached;
                    steps[arm][hero] = r.actions;
                }
            }
            let cluster_values: Vec<_> = returns
                .iter()
                .map(|v| v.iter().sum::<i64>() as f64 / (8. * 200.))
                .collect();
            for a in 0..arms {
                sums[field][a] += cluster_values[a];
                pooled[a] += cluster_values[a] / 3.;
                for b in 0..arms {
                    cross[field][a][b] += cluster_values[a] * cluster_values[b];
                }
            }
            completed[field] += 1;
            row(
                &mut out,
                json!({"type":"cluster","field":FIELD_NAMES[field],"field_id":field,"cluster":cluster,"deck_seed":mix(args.seed^mix(cluster)),"returns_ticks_by_arm":returns,"rake_ticks_by_arm":rakes,"hero_reached_street_mask_by_arm":reached,"decisions_per_hand_by_arm":steps,"cluster_mean_bb_by_arm":cluster_values,"diagnostic_delta_by_arm":stats.iter().zip(&before).map(|(s,b)|s.counts.delta(b)).collect::<Vec<_>>(),"teacher_counts_cumulative":stats[0].counts,"illegal_count":0,"conservation_failures":0,"state_parity_failures":0}),
            )?;
            out.flush().map_err(|e| e.to_string())?;
        }
        pooled_n += 1;
        for a in 0..arms {
            pooled_sums[a] += pooled[a];
            for b in 0..arms {
                pooled_cross[a][b] += pooled[a] * pooled[b];
            }
        }
    }
    for (arm, stat) in stats.iter_mut().enumerate() {
        for (&(field, history, bucket, street, n_actions), &count) in &stat.queries {
            row(
                &mut out,
                json!({"type":"source_query","arm":names[arm],"field":FIELD_NAMES[field],"field_id":field,"history":history,"bucket":bucket,"street":street,"n_actions":n_actions,"count":count}),
            )?;
        }
        row(
            &mut out,
            json!({"type":"arm_summary","arm":names[arm],"diagnostics":stat.report()}),
        )?;
    }
    for field in 0..3 {
        let n = completed[field] as f64;
        let cov: Vec<Vec<_>> = (0..arms)
            .map(|a| {
                (0..arms)
                    .map(|b| {
                        if n > 1. {
                            Some(
                                (cross[field][a][b] - sums[field][a] * sums[field][b] / n)
                                    / (n - 1.),
                            )
                        } else {
                            None
                        }
                    })
                    .collect()
            })
            .collect();
        row(
            &mut out,
            json!({"type":"field_summary","field":FIELD_NAMES[field],"complete_clusters":completed[field],"cluster_mean_bb_sum_by_arm":sums[field],"cluster_covariance_bb2":cov,"covariance_unit":"paired cluster mean over eight hero rotations","formal_inference":"not performed"}),
        )?;
    }
    let pn = pooled_n as f64;
    let pooled_cov: Vec<Vec<_>> = (0..arms)
        .map(|a| {
            (0..arms)
                .map(|b| {
                    if pn > 1. {
                        Some(
                            (pooled_cross[a][b] - pooled_sums[a] * pooled_sums[b] / pn) / (pn - 1.),
                        )
                    } else {
                        None
                    }
                })
                .collect()
        })
        .collect();
    row(
        &mut out,
        json!({"type":"pooled_summary","complete_joint_clusters":pooled_n,"cluster_mean_bb_sum_by_arm":pooled_sums,"cluster_covariance_bb2":pooled_cov,"covariance_unit":"paired deck mean over all three fields and eight hero rotations; includes cross-field covariance","formal_inference":"not performed"}),
    )?;
    for m in &eval.models {
        if file_hash(&m.path)? != m.digest {
            return Err("frozen export changed during evaluation".into());
        }
    }
    row(
        &mut out,
        json!({"type":"complete","complete_clusters_by_field":completed,"planned_clusters_per_field":args.clusters,"deadline_reached":completed.iter().any(|&n|n < u64::from(args.clusters)),"elapsed_seconds":started.elapsed().as_secs_f64(),"teacher_planned_by_street":stats[0].counts.teacher_planned,"illegal_count":0,"conservation_failures":0,"state_parity_failures":0}),
    )?;
    out.flush().map_err(|e| e.to_string())?;
    out.get_ref().sync_all().map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unprojected_raise_preserves_native_numeric_state() {
        let deal = Deal::random(&mut DeckRng::new(12));
        let mut native = State::from_deal(&GameConfig::default(), &deal);
        let mut candidate = deal_hand(&deal);
        let action = native::Action::RaiseTo(901);
        native.apply(action);
        candidate.apply(candidate_action(action));
        assert_eq!(candidate.current_bet(), 901);
        assert_equivalent(&candidate, &native);
    }

    #[test]
    fn cross_crate_trajectories_and_external_ranks_agree() {
        let mut rng = DeckRng::new(0x14839);
        for _ in 0..40 {
            let deal = Deal::random(&mut rng);
            let mut state = State::from_deal(&GameConfig::default(), &deal);
            let mut hand = deal_hand(&deal);
            for step in 0..200 {
                assert_equivalent(&hand, &state);
                if state.is_terminal() {
                    break;
                }
                let action = if step % 3 == 0 {
                    state
                        .hand()
                        .raise_bounds()
                        .map_or(native::Action::CheckCall, |(lo, hi)| {
                            native::Action::RaiseTo(lo + rng.below(hi - lo + 1))
                        })
                } else {
                    native::Action::CheckCall
                };
                state.apply(action);
                hand.apply(candidate_action(action));
            }
            assert!(state.is_terminal());
            assert_eq!(state.payoffs(&deal), hand.utilities());
            assert_eq!(
                hand.utilities().iter().sum::<i64>(),
                -(hand.rake_chips() as i64)
            );
        }
    }
}

fn deal_hand(deal: &Deal) -> Hand {
    crate::zoom8mix::deal(deal.deck, &[40_000; 8], &Fees::default(), 7)
}
fn assert_equivalent(hand: &Hand, state: &State) {
    let other = state.hand();
    assert_eq!(hand.is_terminal(), other.is_terminal());
    assert_eq!(hand.button(), other.button());
    assert_eq!(hand.street() as usize, other.street() as usize);
    assert_eq!(hand.pot(), other.pot());
    assert_eq!(hand.current_bet(), other.current_bet());
    assert_eq!(hand.n_raises(), other.n_raises());
    assert_eq!(hand.board(), other.board());
    if !hand.is_terminal() {
        assert_eq!(hand.to_act(), other.to_act());
        assert_eq!(hand.raise_bounds(), other.raise_bounds());
        assert_eq!(hand.raise_rights_mask(), other.raise_rights_mask());
    }
    for p in 0..8 {
        assert_eq!(hand.stack(p), other.stack(p));
        assert_eq!(hand.hole(p), other.hole(p));
        assert_eq!(hand.street_commit(p), other.street_commit(p));
        assert_eq!(hand.hand_commit(p), other.hand_commit(p));
        assert_eq!(hand.folded(p), other.folded(p));
        assert_eq!(hand.all_in(p), other.all_in(p));
    }
}
