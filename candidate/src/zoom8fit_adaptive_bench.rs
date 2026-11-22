//! Paired cash-game evaluation on frozen independent behavioral markets.
use super::*;
use serde_json::{json, Value};

pub(super) const FINAL_DOMAIN: u64 = 0x72c5_baf9_56e8_130d;
const CALIBRATION_DOMAIN: u64 = 0xeb63_057a_9c21_df84;
const MARKET_DOMAIN: u64 = 0x3e17_1a80_d592_e76b;
const DEAL_DOMAIN: u64 = 0xc594_8f1d_20ba_673e;
const CLUSTER_DEALS: u32 = 6;
const MARKETS: usize = 3;
const SEATS: usize = 8;
const ARMS: [Policy; 5] = [
    Policy::V1,
    Policy::Student,
    Policy::Teacher,
    Policy::TeacherHigh,
    Policy::Adaptive,
];
const NAMES: [&str; ARMS.len()] = ["v1", "student", "teacher", "teacher_high", "adaptive"];
const TEACHER: usize = 2;
const STATUS_NAMES: [&str; 5] = [
    "baseline",
    "supported",
    "model_sensitive",
    "low_confidence",
    "exact",
];
const POSITIONS: [&str; SEATS] = ["BTN", "SB", "BB", "UTG", "UTG+1", "LJ", "HJ", "CO"];

fn lineups(split: Split) -> Vec<(&'static str, [u32; SEATS])> {
    let equal = [50, 75, 100, 150, 200, 250, 300]
        .into_iter()
        .zip(["50BB", "75BB", "100BB", "150BB", "200BB", "250BB", "300BB"])
        .map(|(bb, name)| (name, [bb * BB; SEATS]));
    equal
        .chain(
            ["mixed-1", "mixed-2", "mixed-3", "mixed-4"]
                .into_iter()
                .zip(crate::universal_eval::profiles(split)),
        )
        .collect()
}

#[derive(Default)]
struct Decisions {
    timing: Vec<u64>,
    timed_out: u64,
    samples: u64,
    model_samples: [u64; 3],
    reliability: [u64; STATUS_NAMES.len()],
}

impl Decisions {
    fn add(&mut self, decision: &Decision) {
        self.timing
            .push((decision.elapsed_us * 1000.).round() as u64);
        self.timed_out += u64::from(decision.timed_out);
        self.samples += u64::from(decision.samples);
        for (total, n) in self.model_samples.iter_mut().zip(decision.model_samples) {
            *total += u64::from(n);
        }
        let status = match decision.reliability {
            Status::Baseline => 0,
            Status::Supported => 1,
            Status::ModelSensitive => 2,
            Status::LowConfidence => 3,
            Status::Exact => 4,
        };
        self.reliability[status] += 1;
    }

    fn merge(&mut self, other: Self) {
        self.timing.extend(other.timing);
        self.timed_out += other.timed_out;
        self.samples += other.samples;
        for (total, n) in self.model_samples.iter_mut().zip(other.model_samples) {
            *total += n;
        }
        for (total, n) in self.reliability.iter_mut().zip(other.reliability) {
            *total += n;
        }
    }

    fn report(&self, timing: Vec<u64>, budget_ms: u64) -> Value {
        let n = timing.len() as u64;
        let over_budget = timing
            .iter()
            .filter(|&&ns| ns > budget_ms.saturating_mul(1_000_000))
            .count();
        let latency = Latency(timing).finish();
        let reliability: BTreeMap<_, _> = STATUS_NAMES.into_iter().zip(self.reliability).collect();
        json!({
            "decisions": n,
            "latency": latency,
            "timeouts": self.timed_out,
            "timeout_rate": (n > 0).then(|| self.timed_out as f64 / n as f64),
            "over_nominal_tier_budget": over_budget,
            "over_nominal_tier_budget_rate": (n > 0).then(|| over_budget as f64 / n as f64),
            "samples": self.samples,
            "model_samples": self.model_samples,
            "model_sensitive": reliability["model_sensitive"],
            "reliability": reliability,
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Matched {
    hands: u64,
    utility: [i64; ARMS.len()],
}

impl Matched {
    fn add(&mut self, utility: [i64; ARMS.len()]) {
        self.hands += 1;
        self.merge_values(utility);
    }

    fn merge(&mut self, other: Self) {
        self.hands += other.hands;
        self.merge_values(other.utility);
    }

    fn merge_values(&mut self, utility: [i64; ARMS.len()]) {
        for (sum, value) in self.utility.iter_mut().zip(utility) {
            *sum += value;
        }
    }
}

#[derive(Default)]
struct Cluster {
    all: Matched,
    street: [Matched; 4],
    position: [Matched; SEATS],
}

struct Stratum {
    lineup: usize,
    pool: usize,
    market: usize,
    clusters: Vec<Cluster>,
}

#[derive(Default)]
struct Session {
    cluster: Cluster,
    decisions: [[Decisions; 4]; ARMS.len()],
    outcomes: Vec<[i64; ARMS.len()]>,
}

struct Game<'a> {
    teacher: &'a Teacher<'a>,
    student: &'a model::Model,
    config: &'a Config,
    tier: usize,
    population: &'a audit_behavior::Population,
    prior: &'a opponents::Profile,
    pool: usize,
    stacks: [u32; SEATS],
}

impl Game<'_> {
    fn play(
        &self,
        mut hand: Hand,
        hero: usize,
        arm: usize,
        seed: u64,
        profile: &mut opponents::Profile,
        decisions: &mut [Decisions; 4],
    ) -> Result<(i64, u8), String> {
        let mut history = league::PublicHistory::default();
        let mut full = Vec::with_capacity(32);
        let mut ordinals = Ordinals::default();
        let mut recorded = opponents::Counts::default();
        let mut reached = 0;
        while !hand.is_terminal() {
            let actor = hand.to_act();
            let key = decision_seed(&hand, &mut ordinals, seed);
            let street = hand.street() as usize;
            let action = if actor == hero {
                reached |= 1 << street;
                let decision = decide(
                    ARMS[arm],
                    self.teacher,
                    self.student,
                    self.config,
                    self.tier,
                    &hand,
                    &history,
                    &full,
                    profile,
                    key,
                );
                decisions[street].add(&decision);
                decision.action
            } else {
                self.population.action(&hand, self.pool, key)
            };
            if (action == PlayerAction::Fold && hand.can_check())
                || matches!(action, PlayerAction::RaiseTo(amount) if !hand.raise_bounds().is_some_and(|(lo, hi)| (lo..=hi).contains(&amount)))
            {
                let actor_policy = if actor == hero {
                    NAMES[arm]
                } else {
                    audit_behavior::POOLS[self.pool]
                };
                return Err(format!("illegal {actor_policy} action {action:?} on {:?}, hand seed {seed:016x}, hero seat {hero}", hand.street()));
            }
            if actor != hero {
                recorded.record(&hand, action);
            }
            history.record(&hand, action);
            full.push(beliefs::record(&hand, action));
            hand.apply(action);
        }
        let utility = hand.utilities();
        if utility.iter().sum::<i64>() != -(hand.rake_chips() as i64) {
            return Err(format!(
                "cash settlement failed conservation, hand seed {seed:016x}"
            ));
        }
        profile.own.merge(&recorded);
        Ok((utility[hero], reached))
    }

    fn session(&self, key: u64, index: u32) -> Result<Session, String> {
        let mut session = Session::default();
        let mut profiles: [[opponents::Profile; ARMS.len()]; SEATS] =
            std::array::from_fn(|_| std::array::from_fn(|_| self.prior.clone()));
        for deck in 0..CLUSTER_DEALS {
            let deck_index = u64::from(index) * u64::from(CLUSTER_DEALS) + u64::from(deck);
            let deck_seed = scramble(key ^ deck_index);
            let hand = initial(deck_seed, self.stacks, self.teacher.fees);
            let seed = league::policy_seed(deck_seed);
            for (hero, arm_profiles) in profiles.iter_mut().enumerate() {
                let mut outcomes = [0; ARMS.len()];
                let mut street = 0;
                // Alternate the execution order to avoid a fixed measurement position.
                let first = (deck_index as usize + hero) % ARMS.len();
                for i in 0..ARMS.len() {
                    let arm = (first + i) % ARMS.len();
                    let (utility, reached) = self.play(
                        hand.clone(),
                        hero,
                        arm,
                        seed,
                        &mut arm_profiles[arm],
                        &mut session.decisions[arm],
                    )?;
                    outcomes[arm] = utility;
                    if arm == TEACHER {
                        street = reached;
                    }
                }
                session.outcomes.push(outcomes);
                session.cluster.all.add(outcomes);
                session.cluster.position[hero].add(outcomes);
                for (i, matched) in session.cluster.street.iter_mut().enumerate() {
                    if street & (1 << i) != 0 {
                        matched.add(outcomes);
                    }
                }
            }
        }
        Ok(session)
    }
}

fn difference(sample: &Matched, left: usize, right: usize) -> f64 {
    (sample.utility[left] - sample.utility[right]) as f64
}

fn measures(strata: impl Iterator<Item = impl AsRef<[Matched]>>) -> Value {
    let strata: Vec<_> = strata.collect();
    let mut total = Matched::default();
    let mut clusters = 0;
    let mut nonempty = 0;
    for stratum in &strata {
        for &cluster in stratum.as_ref() {
            total.merge(cluster);
            clusters += 1;
            nonempty += usize::from(cluster.hands > 0);
        }
    }
    if total.hands == 0 {
        return json!({"paired_terminal_hands": 0, "independent_clusters": clusters, "nonempty_clusters": 0});
    }
    let n = total.hands as f64;
    let bb100 = 100. / f64::from(BB);
    let values: BTreeMap<_, _> = NAMES
        .into_iter()
        .zip(total.utility.map(|u| (u as f64 / n) * bb100))
        .collect();
    let mut intervals = BTreeMap::new();
    for left in 1..ARMS.len() {
        for right in 0..left {
            let mean = difference(&total, left, right) / n;
            // Residuals allow reached-hand counts to vary. Center within each fixed stratum.
            let mut variance = 0.;
            for stratum in &strata {
                let clusters = stratum.as_ref();
                let mut sum = 0.;
                let mut squared = 0.;
                for cluster in clusters {
                    let residual = difference(cluster, left, right) - mean * cluster.hands as f64;
                    sum += residual;
                    squared += residual * residual;
                }
                let k = clusters.len() as f64;
                variance += (squared - sum * sum / k).max(0.) * k / (k - 1.);
            }
            let half = (nonempty >= 2).then(|| 1.96 * bb100 * variance.sqrt() / n);
            let mean = mean * bb100;
            intervals.insert(format!("{}_minus_{}", NAMES[left], NAMES[right]), json!({
                "mean": mean, "lower95": half.map(|h| mean - h), "upper95": half.map(|h| mean + h),
            }));
        }
    }
    json!({"bb100": values, "paired_bb100": intervals, "paired_terminal_hands": total.hands,
        "independent_clusters": clusters, "nonempty_clusters": nonempty})
}

fn groups<'a>(
    strata: impl Iterator<Item = &'a Stratum>,
    select: impl Fn(&Cluster) -> Matched,
) -> Value {
    measures(strata.map(|stratum| stratum.clusters.iter().map(&select).collect::<Vec<_>>()))
}

fn terminal_risk(mut values: Vec<i64>) -> Value {
    values.sort_unstable();
    let tail = values.len().div_ceil(10);
    let bb = f64::from(BB);
    json!({
        "terminal_hands": values.len(),
        "tail_hands": tail,
        "worst_hand_bb": values[0] as f64 / bb,
        "cvar10_bb": values[..tail].iter().sum::<i64>() as f64 / (tail as f64 * bb),
    })
}

pub(super) fn run(
    teacher: &Teacher<'_>,
    student: &model::Model,
    config: &Config,
    tier: usize,
    split: Split,
    deals: u32,
) -> Result<Value, String> {
    let block = CLUSTER_DEALS * MARKETS as u32;
    if deals < 2 * block || deals % block != 0 {
        return Err(format!(
            "deals must be divisible by {block} with at least two clusters per market"
        ));
    }
    let budget_ms = *config
        .budgets_ms
        .get(tier)
        .ok_or("unknown adaptive budget tier")?;
    let domain = match split {
        Split::Calibration => CALIBRATION_DOMAIN,
        Split::Final => FINAL_DOMAIN,
    };
    let start = Instant::now();
    let seeds: [u64; MARKETS] =
        std::array::from_fn(|i| scramble(domain ^ MARKET_DOMAIN ^ i as u64));
    let populations = seeds.map(|seed| audit_behavior::Population::new(seed, teacher.fees));
    let pools = audit_behavior::POOLS;
    let lineups = lineups(split);
    let mut strata = Vec::new();
    let mut decisions: [[Decisions; 4]; ARMS.len()] = Default::default();
    let mut tails: [Vec<i64>; ARMS.len()] = Default::default();
    for (lineup, &(depth, stacks)) in lineups.iter().enumerate() {
        for (pool, name) in pools.iter().enumerate() {
            let key = domain ^ DEAL_DOMAIN ^ ((lineup as u64) << 48) ^ ((pool as u64) << 40);
            let priors = populations
                .each_ref()
                .map(|population| population.profile(pool));
            let sessions: Vec<_> = (0..deals / CLUSTER_DEALS)
                .into_par_iter()
                .map(|index| {
                    let market = index as usize % MARKETS;
                    Game {
                        teacher,
                        student,
                        config,
                        tier,
                        population: &populations[market],
                        prior: &priors[market],
                        pool,
                        stacks,
                    }
                    .session(key, index)
                    .map(|session| (market, session))
                })
                .collect::<Result<_, _>>()?;
            let mut markets: [Vec<Cluster>; MARKETS] = Default::default();
            for (market, session) in sessions {
                markets[market].push(session.cluster);
                for values in session.outcomes {
                    for (tail, value) in tails.iter_mut().zip(values) {
                        tail.push(value);
                    }
                }
                for (total, stats) in decisions.iter_mut().zip(session.decisions) {
                    for (street, stats) in total.iter_mut().zip(stats) {
                        street.merge(stats);
                    }
                }
            }
            for (market, clusters) in markets.into_iter().enumerate() {
                strata.push(Stratum {
                    lineup,
                    pool,
                    market,
                    clusters,
                });
            }
            eprintln!(
                "Adaptive {split:?} tier {tier}, {depth}, {name}, {:.1}s",
                start.elapsed().as_secs_f64()
            );
        }
    }
    let by_pool: BTreeMap<_, _> = pools
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            (
                name,
                groups(strata.iter().filter(|s| s.pool == i), |c| c.all),
            )
        })
        .collect();
    let by_depth: BTreeMap<_, _> = lineups
        .iter()
        .enumerate()
        .map(|(i, (name, _))| {
            (
                *name,
                groups(strata.iter().filter(|s| s.lineup == i), |c| c.all),
            )
        })
        .collect();
    let by_market: Vec<_> = seeds.into_iter().enumerate().map(|(i, seed)| {
        json!({"seed": seed, "results": groups(strata.iter().filter(|s| s.market == i), |c| c.all)})
    }).collect();
    let by_position: Vec<_> = (0..SEATS)
        .map(|i| groups(strata.iter(), |c| c.position[i]))
        .collect();
    let by_street: BTreeMap<_, _> = STREET_NAMES
        .into_iter()
        .enumerate()
        .map(|(i, name)| (name, groups(strata.iter(), |c| c.street[i])))
        .collect();
    let policy_decisions: BTreeMap<_, _> = NAMES
        .into_iter()
        .zip(decisions.into_iter().map(|streets| {
            let mut all = Decisions::default();
            let mut by_street = BTreeMap::new();
            for (street, stats) in STREET_NAMES.into_iter().zip(streets) {
                by_street.insert(street, stats.report(stats.timing.clone(), budget_ms));
                all.merge(stats);
            }
            let timing = std::mem::take(&mut all.timing);
            json!({"overall": all.report(timing, budget_ms), "by_street": by_street})
        }))
        .collect();
    let risk: BTreeMap<_, _> = NAMES.into_iter().zip(tails.map(terminal_risk)).collect();
    let inputs = json!({
        "split": split,
        "tier": tier,
        "budget_ms": budget_ms,
        "budgets_ms": config.budgets_ms,
        "deck_domain": format!("{domain:016x}"),
        "market_seed_domain": format!("{MARKET_DOMAIN:016x}"),
        "deal_seed_domain": format!("{DEAL_DOMAIN:016x}"),
        "market_seeds": seeds,
        "pool_order": pools,
        "stack_profiles_btn_first_chips": lineups,
        "deals_per_cell": deals,
        "cluster_deals": CLUSTER_DEALS,
        "hero_seat_order": POSITIONS,
        "arm_order": NAMES,
        "fees": teacher.fees,
        "anchor_sha256": hex(&teacher.anchor_hash),
        "teacher_sha256": hex(&teacher.champion_hash),
        "student_dataset_sha256": hex(&student.dataset),
        "opponent_source_sha256": hex(&hash(include_bytes!("zoom8fit_audit_behavior.rs"))),
        "benchmark_source_sha256": hex(&hash(include_bytes!("zoom8fit_adaptive_bench.rs"))),
    });
    let input_hash = hash(&serde_json::to_vec(&inputs).map_err(|err| err.to_string())?);
    let decks = u64::from(deals) * lineups.len() as u64 * pools.len() as u64;
    let paired_deck_clusters: Vec<_> = strata.iter().map(|s|json!({
        "lineup":s.lineup,"pool":s.pool,"market":s.market,
        "net_ticks_by_arm":s.clusters.iter().map(|cluster|cluster.all.utility).collect::<Vec<_>>()
    })).collect();
    Ok(json!({
        "format": "zoom8-adaptive-paired-matches-v1",
        "inputs": inputs,
        "inputs_sha256": hex(&input_hash),
        "deck_count": decks,
        "main_hand_replays": decks * SEATS as u64 * ARMS.len() as u64,
        "illegal_actions": 0,
        "settlement_conservation_failures": 0,
        "overall": groups(strata.iter(), |c| c.all),
        "excluding_loose_passive":groups(strata.iter().filter(|s|pools[s.pool]!="loose-passive"),|c|c.all),
        "paired_deck_clusters":paired_deck_clusters,
        "by_pool": by_pool,
        "by_depth": by_depth,
        "by_market": by_market,
        "position_order": POSITIONS,
        "by_position_btn_first": by_position,
        "by_street_conditional": by_street,
        "street_scope": "Terminal utility in matched hands where the reference Teacher had a decision on that street. Descriptive reach-conditioned cohorts, not isolated effects of changing a street policy.",
        "paired_interval_method": "95% normal cluster intervals stratified by stack profile, opponent pool and market. Each cluster includes six consecutive decks, all eight hero rotations and all five arms. Profiles evolve independently by arm and hero within each cluster.",
        "timing_scope": "Hero decision wall time from the shared policy dispatcher under the parallel benchmark workload. Over-budget counts use the nominal tier limit for all arms, including the higher-budget reference.",
        "timing_worker_threads": rayon::current_num_threads(),
        "terminal_risk": risk,
        "policy_decisions": policy_decisions,
        "market_parameters": populations.iter().map(|p| p.parameters()).collect::<Vec<_>>(),
        "elapsed_seconds": start.elapsed().as_secs_f64(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reach_conditioned_intervals_keep_paired_utilities_and_cluster_sizes() {
        let two_hands = Matched {
            hands: 2,
            utility: [200, 200, 200, 200, 220],
        };
        let one_hand = Matched {
            hands: 1,
            utility: [300, 300, 300, 300, 310],
        };
        let no_hands = Matched::default();
        let report = measures([[two_hands, one_hand], [no_hands, no_hands]].into_iter());
        assert_eq!(report["paired_terminal_hands"], 3);
        assert_eq!(report["independent_clusters"], 4);
        assert_eq!(report["nonempty_clusters"], 2);
        assert_eq!(
            report["paired_bb100"]["adaptive_minus_teacher"],
            json!({
                "mean": 5.0, "lower95": 5.0, "upper95": 5.0,
            })
        );
    }

    #[test]
    fn tail_stats_anchor_to_original_big_blinds() {
        let values = vec![0, -300, -100, 100, 20, 40, 60, -60, -80, 0, 800];
        let report = terminal_risk(values);
        assert_eq!(report["terminal_hands"], 11);
        assert_eq!(report["tail_hands"], 2);
        assert_eq!(report["worst_hand_bb"], -1.5);
        assert_eq!(report["cvar10_bb"], -1.0);
    }
}
