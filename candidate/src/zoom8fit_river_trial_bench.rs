//! Paired eight-seat cash games branching from a common Teacher river prefix.
use super::super::*;
use super::{choose, choose_factor, eligible, independent, Arm, TrialDecision};
use adaptive::beliefs;
use serde_json::{json, Value};
use std::time::Duration;

const SCAN_DOMAIN: u64 = 0xf571_63bd_f040_38c9;
const DEV_DOMAIN: u64 = 0xab32_7936_0d59_247b;
const FINAL_DOMAIN: u64 = 0xcf81_05e7_6842_bd9a;
const FACTOR_DOMAIN: u64 = 0xedf3_055b_6a1c_a82e;
const PROMOTION_DOMAIN: u64 = 0x39cc_12fa_3834_44db;
const MARKET_DOMAIN: u64 = 0x9959_5a6c_3e02_143d;
const DEAL_DOMAIN: u64 = 0x035b_76b4_d94a_c842;
const CLUSTER_DEALS: u32 = 6;
const SEATS: usize = 8;
const ARMS: [Arm; 4] = [Arm::Teacher, Arm::Adaptive, Arm::Deep, Arm::Cfr];
const LABELS: [&str; ARMS.len()] = ["A", "B", "C", "D"];
type Contrast = (&'static str, [f64; ARMS.len()]);
const CONTRASTS: [Contrast; 3] = [
    ("D-A", [-1., 0., 0., 1.]),
    ("D-C", [0., 0., -1., 1.]),
    ("C-B", [0., -1., 1., 0.]),
];
const FACTOR_CONTRASTS: [Contrast; 8] = [
    ("B-A_range_with_self_play", [-1., 1., 0., 0.]),
    ("C-A_response_with_original_range", [-1., 0., 1., 0.]),
    ("D-C_range_with_independent_response", [0., 0., -1., 1.]),
    ("D-B_response_with_independent_range", [0., -1., 0., 1.]),
    ("range_main_effect", [-0.5, 0.5, -0.5, 0.5]),
    ("response_main_effect", [-0.5, -0.5, 0.5, 0.5]),
    ("range_response_interaction", [1., -1., -1., 1.]),
    ("D-A_both", [-1., 0., 0., 1.]),
];

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub(super) enum Phase {
    Scan,
    Dev,
    Factor,
    PromotionPilot,
    PromotionFinal,
    Final,
}

impl Phase {
    pub(super) fn domain(self) -> u64 {
        match self {
            Self::Scan => SCAN_DOMAIN,
            Self::Dev | Self::PromotionPilot => DEV_DOMAIN,
            Self::Factor => FACTOR_DOMAIN,
            Self::PromotionFinal => PROMOTION_DOMAIN,
            Self::Final => FINAL_DOMAIN,
        }
    }

    fn arm_count(self) -> usize {
        match self {
            Self::Scan => 1,
            _ => ARMS.len(),
        }
    }

    pub(super) fn requires_calibration(self) -> bool {
        matches!(
            self,
            Self::Factor | Self::PromotionPilot | Self::PromotionFinal
        )
    }

    pub(super) fn is_blind(self) -> bool {
        matches!(self, Self::Final | Self::PromotionFinal)
    }
}

fn lineups(phase: Phase) -> Vec<(&'static str, [u32; SEATS])> {
    let split = match phase {
        Phase::Scan | Phase::Dev | Phase::PromotionPilot => Split::Calibration,
        _ => Split::Final,
    };
    [50, 75, 100, 150, 200, 250, 300]
        .into_iter()
        .zip(["50BB", "75BB", "100BB", "150BB", "200BB", "250BB", "300BB"])
        .map(|(bb, name)| (name, [bb * BB; SEATS]))
        .chain(
            ["mixed-1", "mixed-2", "mixed-3", "mixed-4"]
                .into_iter()
                .zip(crate::universal_eval::profiles(split)),
        )
        .collect()
}

#[derive(Clone, Default)]
struct Matched {
    hands: u64,
    utility: [i64; ARMS.len()],
}

impl Matched {
    fn add(&mut self, utility: [i64; ARMS.len()]) {
        self.hands += 1;
        for (sum, u) in self.utility.iter_mut().zip(utility) {
            *sum += u;
        }
    }

    fn difference(&self, left: usize, right: usize) -> f64 {
        (self.utility[left] - self.utility[right]) as f64
    }
}

#[derive(Default)]
struct Timing {
    latency: Latency,
    fallbacks: BTreeMap<&'static str, u64>,
    empty_ranges: u64,
    uniform_ranges: u64,
    iterations: u64,
}

impl Timing {
    fn record(&mut self, decision: &TrialDecision) {
        self.latency
            .add((decision.elapsed_us * 1000.).round() as u64);
        if let Some(reason) = decision.fallback {
            *self.fallbacks.entry(reason).or_default() += 1;
        }
        self.empty_ranges += u64::from(decision.empty_ranges);
        self.uniform_ranges += u64::from(decision.uniform_ranges);
        self.iterations += decision.iterations;
    }

    fn merge(&mut self, other: Self) {
        self.latency.0.extend(other.latency.0);
        for (reason, n) in other.fallbacks {
            *self.fallbacks.entry(reason).or_default() += n;
        }
        self.empty_ranges += other.empty_ranges;
        self.uniform_ranges += other.uniform_ranges;
        self.iterations += other.iterations;
    }

    fn report(self) -> Value {
        let n = self.latency.0.len();
        let fallbacks = self.fallbacks.values().sum::<u64>();
        let over_1000ms = self
            .latency
            .0
            .iter()
            .filter(|&&ns| ns > 1_000_000_000)
            .count();
        json!({
            "eligible_decisions": n,
            "latency": self.latency.finish(),
            "over_1000ms": over_1000ms,
            "fallbacks": fallbacks,
            "fallback_rate": (n > 0).then(|| fallbacks as f64 / n as f64),
            "fallback_reasons": self.fallbacks,
            "empty_ranges": self.empty_ranges,
            "uniform_ranges": self.uniform_ranges,
            "iterations": self.iterations,
        })
    }
}

#[derive(Default)]
struct Cluster {
    all: Matched,
    triggered: Matched,
}

struct Stratum {
    lineup: usize,
    pool: usize,
    clusters: Vec<Cluster>,
}

#[derive(Default)]
struct Played {
    cluster: Cluster,
    timing: [Timing; ARMS.len()],
    outcomes: Vec<[i64; ARMS.len()]>,
    opening: OpeningActions,
}

type ActionPair = (&'static str, &'static str);

#[derive(Default)]
struct OpeningActions(BTreeMap<ActionPair, Matched>);

impl OpeningActions {
    fn observe(
        &mut self,
        hand: &Hand,
        first: [PlayerAction; ARMS.len()],
        values: [i64; ARMS.len()],
    ) {
        let label = |action| match action {
            PlayerAction::Fold => "fold",
            PlayerAction::CheckCall if hand.can_check() => "check",
            PlayerAction::CheckCall => "call",
            PlayerAction::RaiseTo(amount)
                if hand.raise_bounds().is_some_and(|(_, hi)| amount == hi) =>
            {
                "all-in"
            }
            PlayerAction::RaiseTo(amount)
                if amount - hand.current_bet() <= (hand.pot() + hand.to_call()) / 2 =>
            {
                "at-most-half-pot"
            }
            PlayerAction::RaiseTo(_) => "over-half-pot",
        };
        self.0
            .entry((label(first[2]), label(first[3])))
            .or_default()
            .add(values);
    }

    fn merge(&mut self, other: Self) {
        for (pair, incoming) in other.0 {
            let total = self.0.entry(pair).or_default();
            total.hands += incoming.hands;
            for (sum, u) in total.utility.iter_mut().zip(incoming.utility) {
                *sum += u;
            }
        }
    }

    fn report(&self, hands: u64) -> Vec<Value> {
        self.0
            .iter()
            .map(|(&(deep, cfr), outcomes)| {
                let delta = outcomes.difference(3, 2) / f64::from(BB);
                json!({
                    "deep_first_action": deep,
                    "cfr_first_action": cfr,
                    "hands": outcomes.hands,
                    "conditional_D_minus_C_net_bb_per_hand": delta / outcomes.hands as f64,
                    "contribution_to_all_hands_D_minus_C_bb100": delta * 100. / hands as f64,
                })
            })
            .collect()
    }
}

#[derive(Clone)]
struct Replay {
    hand: Hand,
    history: league::PublicHistory,
    full: beliefs::History,
    ordinals: Ordinals,
    path: Vec<(Hand, PlayerAction)>,
}

impl Replay {
    fn new(hand: Hand) -> Self {
        Self {
            hand,
            history: league::PublicHistory::default(),
            full: Vec::with_capacity(32),
            ordinals: Ordinals::default(),
            path: Vec::new(),
        }
    }

    fn settle(&self, hero: usize, deck_seed: u64) -> Result<i64, String> {
        let utility = self.hand.utilities();
        if utility.iter().sum::<i64>() != -(self.hand.rake_chips() as i64) {
            return Err(format!(
                "cash settlement failed conservation, deck {deck_seed:016x}, hero {hero}"
            ));
        }
        Ok(utility[hero])
    }
}

struct Game<'a> {
    teacher: &'a Teacher<'a>,
    student: &'a model::Model,
    config: &'a adaptive::Config,
    population: &'a audit_behavior::Population,
    profile: &'a opponents::Profile,
    pool: usize,
    stacks: [u32; SEATS],
    phase: Phase,
    calibration: Option<&'a independent::Calibration>,
}

impl Game<'_> {
    fn step(
        &self,
        replay: &mut Replay,
        hero: usize,
        arm: usize,
        seed: u64,
        timing: Option<&mut Timing>,
    ) -> Result<PlayerAction, String> {
        let key = decision_seed(&replay.hand, &mut replay.ordinals, seed);
        let action = if replay.hand.to_act() == hero {
            let triggered = eligible(&replay.hand);
            let policy = if triggered { ARMS[arm] } else { Arm::Teacher };
            let calibration = self
                .calibration
                .filter(|_| triggered && (matches!(self.phase, Phase::Factor) || arm == 3));
            let decision = match calibration {
                Some(calibration) => choose_factor(
                    calibration,
                    arm % 2 == 1,
                    arm >= 2,
                    self.teacher,
                    self.student,
                    self.config,
                    &replay.hand,
                    &replay.history,
                    &replay.full,
                    &replay.path,
                    self.profile,
                    key,
                ),
                None => choose(
                    policy,
                    self.teacher,
                    self.student,
                    self.config,
                    &replay.hand,
                    &replay.history,
                    &replay.full,
                    self.profile,
                    key,
                ),
            };
            if let Some(timing) = timing.filter(|_| triggered) {
                timing.record(&decision);
            }
            decision.action
        } else {
            self.population.action(&replay.hand, self.pool, key)
        };
        if !adaptive::legal(&replay.hand, action) {
            return Err(format!(
                "illegal action {action:?} in arm {} on {:?}, policy seed {seed:016x}, hero {hero}, actor {}",
                LABELS[arm], replay.hand.street(), replay.hand.to_act(),
            ));
        }
        replay.history.record(&replay.hand, action);
        replay.full.push(beliefs::record(&replay.hand, action));
        if self.calibration.is_some() {
            replay.path.push((replay.hand.clone(), action));
        }
        replay.hand.apply(action);
        Ok(action)
    }

    fn cluster(
        &self,
        lineup: usize,
        index: u32,
        deadline: Instant,
    ) -> Result<Option<Played>, String> {
        let mut played = Played::default();
        let arms = self.phase.arm_count();
        let key = self.phase.domain()
            ^ DEAL_DOMAIN
            ^ ((lineup as u64) << 48)
            ^ ((self.pool as u64) << 40);
        for deck in 0..CLUSTER_DEALS {
            let deck_index = u64::from(index) * u64::from(CLUSTER_DEALS) + u64::from(deck);
            let deck_seed = scramble(key ^ deck_index);
            let seed = league::policy_seed(deck_seed);
            let hand = initial(deck_seed, self.stacks, self.teacher.fees);
            for hero in 0..SEATS {
                if Instant::now() >= deadline {
                    return Ok(None);
                }
                let mut common = Replay::new(hand.clone());
                while !common.hand.is_terminal() {
                    if common.hand.to_act() == hero && eligible(&common.hand) {
                        break;
                    }
                    self.step(&mut common, hero, 0, seed, None)?;
                }
                let values = if common.hand.is_terminal() {
                    [common.settle(hero, deck_seed)?; ARMS.len()]
                } else {
                    let mut values = [0; ARMS.len()];
                    let mut first_actions = [PlayerAction::CheckCall; ARMS.len()];
                    // Alternate execution order across rotations and decks.
                    let first = (deck_index as usize + hero) % arms;
                    for i in 0..arms {
                        let arm = (first + i) % arms;
                        let mut branch = common.clone();
                        first_actions[arm] =
                            self.step(&mut branch, hero, arm, seed, Some(&mut played.timing[arm]))?;
                        while !branch.hand.is_terminal() {
                            self.step(&mut branch, hero, arm, seed, Some(&mut played.timing[arm]))?;
                        }
                        values[arm] = branch.settle(hero, deck_seed)?;
                    }
                    played.cluster.triggered.add(values);
                    if matches!(self.phase, Phase::Dev) {
                        played.opening.observe(&common.hand, first_actions, values);
                    }
                    values
                };
                played.cluster.all.add(values);
                played.outcomes.push(values);
            }
        }
        Ok(Some(played))
    }
}

fn summary(strata: &[&Stratum], triggered: bool, arms: usize, factorial: bool) -> Value {
    let mut all_hands = 0;
    let mut hands = 0;
    let mut trigger_hands = 0;
    let mut clusters = 0;
    let mut nonempty = 0;
    let mut utility = [0; ARMS.len()];
    for stratum in strata {
        for cluster in &stratum.clusters {
            all_hands += cluster.all.hands;
            trigger_hands += cluster.triggered.hands;
            let sample = if triggered {
                &cluster.triggered
            } else {
                &cluster.all
            };
            hands += sample.hands;
            clusters += 1;
            nonempty += usize::from(sample.hands > 0);
            for (sum, &u) in utility.iter_mut().zip(&sample.utility) {
                *sum += u;
            }
        }
    }
    let factor = 100. / f64::from(BB);
    let n = hands as f64;
    let bb100: BTreeMap<_, _> = LABELS
        .into_iter()
        .zip(utility)
        .take(arms)
        .map(|(label, u)| (label, (hands > 0).then(|| factor * u as f64 / n)))
        .collect();
    let mut intervals = BTreeMap::new();
    if arms == ARMS.len() && hands > 0 {
        let contrasts: &[Contrast] = if factorial {
            &FACTOR_CONTRASTS
        } else {
            &CONTRASTS
        };
        for &(label, coefficients) in contrasts {
            let contrast = |values: &[i64; ARMS.len()]| {
                values
                    .iter()
                    .zip(coefficients)
                    .map(|(&u, c)| u as f64 * c)
                    .sum::<f64>()
            };
            let mean = contrast(&utility) / n;
            let mut variance = 0.;
            let mut estimable = nonempty >= 2;
            for stratum in strata {
                let k = stratum.clusters.len() as f64;
                if k <= 1. {
                    estimable = false;
                    continue;
                }
                let mut sum = 0.;
                let mut sq = 0.;
                for cluster in &stratum.clusters {
                    let sample = if triggered {
                        &cluster.triggered
                    } else {
                        &cluster.all
                    };
                    let residual = contrast(&sample.utility) - mean * sample.hands as f64;
                    sum += residual;
                    sq += residual * residual;
                }
                variance += (sq - sum * sum / k).max(0.) * k / (k - 1.);
            }
            let center = mean * factor;
            let half = estimable.then(|| 1.96 * factor * variance.sqrt() / n);
            intervals.insert(
                label,
                json!({
                    "mean": center,
                    "lower95": half.map(|h| center - h),
                    "upper95": half.map(|h| center + h),
                }),
            );
        }
    }
    json!({
        "paired_terminal_hands": hands,
        "trigger_hands": trigger_hands,
        "trigger_rate": (all_hands > 0).then(|| trigger_hands as f64 / all_hands as f64),
        "independent_clusters": clusters,
        "nonempty_clusters": nonempty,
        "bb100": bb100,
        "paired_bb100": intervals,
    })
}

fn tail_risk(mut values: Vec<i64>) -> Value {
    values.sort_unstable();
    let n = values.len().div_ceil(10);
    let cvar = (n > 0).then(|| values[..n].iter().sum::<i64>() as f64 / (n as f64 * f64::from(BB)));
    json!({
        "terminal_hands": values.len(),
        "tail_hands": n,
        "worst_hand_bb": values.first().map(|&u| u as f64 / f64::from(BB)),
        "cvar10_bb": cvar,
        "absolute_cvar10_bb": cvar.map(f64::abs),
    })
}

fn sample_variance(strata: &[Stratum]) -> Option<f64> {
    let (mut n, mut mean, mut m2) = (0_u64, 0., 0.);
    let factor = 100. / f64::from(BB);
    for cluster in strata.iter().flat_map(|s| &s.clusters) {
        let x = cluster.all.difference(3, 0) * factor / cluster.all.hands as f64;
        n += 1;
        let diff = x - mean;
        mean += diff / n as f64;
        m2 += diff * (x - mean);
    }
    (n >= 2).then(|| m2 / (n - 1) as f64)
}

pub(super) fn run(
    teacher: &Teacher<'_>,
    student: &model::Model,
    config: &adaptive::Config,
    deals: u32,
    phase: Phase,
    budget_minutes: u64,
) -> Result<Value, String> {
    if deals < CLUSTER_DEALS || deals % CLUSTER_DEALS != 0 {
        return Err(format!(
            "deals per cell must be a positive multiple of {CLUSTER_DEALS}"
        ));
    }
    let started = Instant::now();
    let deadline = started
        .checked_add(Duration::from_secs(budget_minutes.saturating_mul(60)))
        .ok_or("invalid river trial deadline")?;
    let cpu_before = cpu_us();
    let domain = phase.domain();
    let calibration = phase
        .requires_calibration()
        .then(|| independent::Calibration::fit(teacher));
    let market_seed = scramble(domain ^ MARKET_DOMAIN);
    let population = audit_behavior::Population::new(market_seed, teacher.fees);
    let pools = audit_behavior::POOLS;
    let profiles: [_; audit_behavior::POOLS.len()] =
        std::array::from_fn(|pool| population.profile(pool));
    let lineups = lineups(phase);
    let mut strata: Vec<_> = (0..lineups.len())
        .flat_map(|lineup| {
            (0..pools.len()).map(move |pool| Stratum {
                lineup,
                pool,
                clusters: Vec::new(),
            })
        })
        .collect();
    let cells = strata.len();
    let planned = deals / CLUSTER_DEALS;
    let mut decisions: [Timing; ARMS.len()] = Default::default();
    let mut tails: [Vec<i64>; ARMS.len()] = Default::default();
    let mut opening: [OpeningActions; audit_behavior::POOLS.len()] = Default::default();
    let mut completed = 0_u64;
    let mut next_log = Duration::ZERO;
    for index in 0..planned {
        if Instant::now() >= deadline {
            break;
        }
        let results = strata
            .par_iter()
            .map(|stratum| {
                let pool = stratum.pool;
                Game {
                    teacher,
                    student,
                    config,
                    population: &population,
                    profile: &profiles[pool],
                    pool,
                    stacks: lineups[stratum.lineup].1,
                    phase,
                    calibration: calibration.as_ref(),
                }
                .cluster(stratum.lineup, index, deadline)
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (stratum, result) in strata.iter_mut().zip(results) {
            if let Some(played) = result {
                stratum.clusters.push(played.cluster);
                completed += 1;
                for (total, timing) in decisions.iter_mut().zip(played.timing) {
                    total.merge(timing);
                }
                opening[stratum.pool].merge(played.opening);
                for values in played.outcomes {
                    for (tail, value) in tails.iter_mut().zip(values).take(phase.arm_count()) {
                        tail.push(value);
                    }
                }
            }
        }
        let elapsed = started.elapsed();
        if elapsed >= next_log {
            eprintln!(
                "River {phase:?}: {completed}/{} clusters in {:.1}s",
                u64::from(planned) * cells as u64,
                elapsed.as_secs_f64()
            );
            next_log = elapsed + Duration::from_secs(30);
        }
    }
    let eval_seconds = started.elapsed().as_secs_f64();
    let all: Vec<_> = strata.iter().collect();
    let excluding: Vec<_> = strata
        .iter()
        .filter(|s| pools[s.pool] != "loose-aggressive")
        .collect();
    let arms = phase.arm_count();
    let factor = matches!(phase, Phase::Factor);
    let overall = summary(&all, false, arms, factor);
    let triggered = summary(&all, true, arms, factor);
    let by_pool: BTreeMap<_, _> = pools
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            (
                name,
                summary(
                    &strata.iter().filter(|s| s.pool == i).collect::<Vec<_>>(),
                    false,
                    arms,
                    factor,
                ),
            )
        })
        .collect();
    let by_depth: BTreeMap<_, _> = lineups
        .iter()
        .enumerate()
        .map(|(i, (name, _))| {
            (
                *name,
                summary(
                    &strata.iter().filter(|s| s.lineup == i).collect::<Vec<_>>(),
                    false,
                    arms,
                    factor,
                ),
            )
        })
        .collect();
    let paired_deck_clusters: Vec<_> = strata.iter().map(|s| json!({
        "lineup": lineups[s.lineup].0,
        "pool": pools[s.pool],
        "all_net_chips_by_arm": s.clusters.iter().map(|c| &c.all.utility[..arms]).collect::<Vec<_>>(),
        "trigger_net_chips_by_arm": s.clusters.iter().map(|c| &c.triggered.utility[..arms]).collect::<Vec<_>>(),
        "trigger_hands": s.clusters.iter().map(|c| c.triggered.hands).collect::<Vec<_>>(),
    })).collect();
    let timing: BTreeMap<_, _> = LABELS
        .into_iter()
        .zip(decisions)
        .take(arms)
        .map(|(label, stats)| (label, stats.report()))
        .collect();
    let risk: BTreeMap<_, _> = LABELS
        .into_iter()
        .zip(tails)
        .take(arms)
        .map(|(label, values)| (label, tail_risk(values)))
        .collect();
    let planned_clusters = u64::from(planned) * cells as u64;
    let deck_count = completed * u64::from(CLUSTER_DEALS);
    let hands = deck_count * SEATS as u64;
    let opening_by_pool: BTreeMap<_, _> = pools
        .iter()
        .enumerate()
        .map(|(pool, &name)| {
            let hands = strata
                .iter()
                .filter(|s| s.pool == pool)
                .flat_map(|s| &s.clusters)
                .map(|c| c.all.hands)
                .sum();
            (name, opening[pool].report(hands))
        })
        .collect();
    let trigger_hands = overall["trigger_hands"].as_u64().unwrap_or(0);
    let inputs = json!({
        "phase": match phase {
            Phase::PromotionPilot => "promotion-pilot".into(),
            Phase::PromotionFinal => "promotion-final".into(),
            _ => format!("{phase:?}").to_lowercase(),
        },
        "deck_domain": format!("{domain:016x}"),
        "deal_seed_domain": format!("{DEAL_DOMAIN:016x}"),
        "market_seed_domain": format!("{MARKET_DOMAIN:016x}"),
        "market_seed": format!("{market_seed:016x}"),
        "deals_per_cell": deals,
        "cluster_deals": CLUSTER_DEALS,
        "runtime_budget_minutes": budget_minutes,
        "pool_order": pools,
        "stack_profiles_btn_first_chips": lineups,
        "hero_seat_order": ["BTN", "SB", "BB", "UTG", "UTG+1", "LJ", "HJ", "CO"],
        "arm_order": &LABELS[..arms],
        "fees": teacher.fees,
        "adaptive_config": config,
        "anchor_sha256": hex(&teacher.anchor_hash),
        "teacher_sha256": hex(&teacher.champion_hash),
        "student_dataset_sha256": hex(&student.dataset),
        "opponent_source_sha256": hex(&hash(include_bytes!("zoom8fit_audit_behavior.rs"))),
        "benchmark_source_sha256": hex(&hash(include_bytes!("zoom8fit_river_trial_bench.rs"))),
    });
    let input_hash = hash(&serde_json::to_vec(&inputs).map_err(|err| err.to_string())?);
    Ok(json!({
        "format": "zoom8-hu-river-paired-v1",
        "inputs": inputs,
        "inputs_sha256": hex(&input_hash),
        "completed": completed == planned_clusters,
        "planned_clusters": planned_clusters,
        "completed_clusters": completed,
        "deck_count": deck_count,
        "hero_hands": hands,
        "trigger_hands": trigger_hands,
        "trigger_rate": (hands > 0).then(|| trigger_hands as f64 / hands as f64),
        "illegal_actions": 0,
        "settlement_conservation_failures": 0,
        "overall": overall,
        "triggered_hands": triggered,
        "excluding_loose_aggressive": summary(&excluding, false, arms, factor),
        "by_pool": by_pool,
        "by_depth": by_depth,
        "paired_deck_clusters": paired_deck_clusters,
        "terminal_risk": risk,
        "timing": timing,
        "historical_first_action_D_vs_C_by_pool": opening_by_pool,
        "factor_calibration": calibration.as_ref().map(independent::Calibration::report),
        "factor_arm_definitions": factor.then_some([
            "original ranges + endogenous CFR+ opponent", "independent synthetic ranges + endogenous CFR+ opponent",
            "original ranges + fixed independent synthetic opponent", "independent synthetic ranges + fixed independent synthetic opponent",
        ]),
        "promotion_candidate": matches!(phase, Phase::PromotionPilot | Phase::PromotionFinal)
            .then_some("D uses both independent synthetic components; A is Teacher and C is the frozen forced-deep arm"),
        "throughput": {
            "wall_seconds": eval_seconds,
            "windows_process_cpu_seconds": cpu_before.zip(cpu_us()).map(|(before, after)| after.saturating_sub(before) as f64 / 1e6),
            "peak_process_memory_bytes": peak_memory(),
            "measured_decks_per_second": deck_count as f64 / eval_seconds,
            "measured_hero_hands_per_second": hands as f64 / eval_seconds,
            "measured_clusters_per_second": completed as f64 / eval_seconds,
            "cluster_D-A_bb100_sample_variance": (arms == ARMS.len()).then(|| sample_variance(&strata)).flatten(),
        },
        "paired_interval_method": "95% normal intervals with cluster residuals centered within stack profile and opponent pool. Each cluster contains six decks, all eight Hero rotations and every arm.",
        "matching": "The four arms share a frozen Teacher prefix through the first eligible Hero turn, the same public-history-only opponent profile from disjoint warmups, and opponent randomness keyed by deck, street, seat and action ordinal. Each arm continues from that state. Later eligible Hero decisions run that arm again. Trigger frequency counts a hand once.",
        "timing_scope": "Wall latency for each eligible Hero decision, measured during the paired Windows run when run on Windows. Non-trigger decisions use the common Teacher.",
    }))
}
