//! Matched whole-hand cash benchmarks for the public-history range candidate.
use super::*;
use adaptive::beliefs;
use serde_json::{json, Value};
use std::time::Duration;

const SOURCES: [&str; 5] = [
    "audit_behavior",
    "rank_price_tree",
    "categorical_budget",
    "new_parameterized_players",
    "unseen_parameter_combinations",
];
struct Population {
    frozen: Option<range_data::Population>,
    players: [[quality::PlayerParameters; 8]; 6],
}
impl Population {
    fn new(source: usize, seed: u64, fees: &Fees) -> Self {
        let mut players = std::array::from_fn(|style| {
            std::array::from_fn(|i| {
                quality::PlayerParameters::generate(
                    seed ^ if source == 4 { 0xace8_582d } else { 0 },
                    i as u64,
                    if style >= 4 {
                        [
                            "tight_aggressive",
                            "loose_aggressive",
                            "loose_passive",
                            "tight_passive",
                            "mixed",
                        ][(i + style) % 5]
                    } else {
                        [
                            "tight_aggressive",
                            "loose_aggressive",
                            "loose_passive",
                            "tight_passive",
                        ][style]
                    },
                )
            })
        });
        if source == 4 {
            for row in &mut players {
                for p in row {
                    // Novel independent combinations: anti-correlate sizing/price and aggression/bluff.
                    p.price_sensitivity = 2.05 - p.price_sensitivity.min(1.8);
                    p.bluff = (0.27 - p.bluff).clamp(0.015, 0.27);
                    p.size_preference = (1.15 - p.size_preference).clamp(0.3, 0.95);
                }
            }
        }
        Self {
            frozen: (source < 3).then(|| range_data::Population::new(source, seed, fees)),
            players,
        }
    }
    fn action(&self, h: &Hand, style: usize, key: u64) -> PlayerAction {
        if let Some(p) = &self.frozen {
            p.action(h, style, key)
        } else {
            let p = self.players[style][h.to_act()].clone();
            quality::npc(h, &p, key)
        }
    }
    fn profile(&self, style: usize) -> opponents::Profile {
        self.frozen
            .as_ref()
            .map(|p| p.profile(style))
            .unwrap_or(opponents::Profile {
                own: Default::default(),
                population: Default::default(),
            })
    }
}

/// Frozen Teacher continuation reproduced without changing original planner code.
fn frozen_endpoint(
    teacher: &Teacher<'_>,
    mut h: Hand,
    hero: usize,
    first: PlayerAction,
    key: u64,
    model: usize,
) -> i64 {
    h.apply(first);
    let mut ordinals = Ordinals::default();
    while !h.is_terminal() {
        let actor = h.to_act();
        let dk = decision_seed(&h, &mut ordinals, key);
        let style = scramble(key ^ (actor as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let a = if actor == hero {
            teacher.planner.base(&h)
        } else if model == 0 || style % 3 == 0 {
            crate::zoom8policy::fast_continuation(&h, style, &mut SmallRng::seed_from_u64(dk))
        } else {
            teacher.planner.base(&h)
        };
        h.apply(a);
    }
    h.utilities()[hero]
}
fn teacher_posterior(
    teacher: &Teacher<'_>,
    model: &public_range::Model,
    h: &Hand,
    path: &[(Hand, PlayerAction)],
    profiles: &public_range::Profiles,
    ids: &[u64; 8],
    profile: &opponents::Profile,
    key: u64,
) -> PosteriorDecision {
    let started = Instant::now();
    let base = teacher.planner.base(h);
    let mut d = PosteriorDecision {
        action: base,
        elapsed_us: 0.,
        samples: 0,
        fallback: None,
        metrics: None,
        attempted: false,
    };
    if teacher.gate(h, profile, base) {
        d.attempted = true;
        if let Some(posterior) = model.prepare(
            h,
            path,
            profiles,
            ids,
            started + Duration::from_millis(3000),
        ) {
            d.metrics = Some(posterior.metrics.clone());
            let moves = menu(h);
            let mut projection = planning::Projection {
                moves,
                estimates: Default::default(),
            };
            let mut rng = SmallRng::seed_from_u64(scramble(key ^ 0x66a4_efbc_80a5_e384));
            let norm = f64::from(public_pot(h) + h.to_call().min(h.stack(h.to_act())));
            for i in 0..teacher.planner.samples {
                let Some(world) = posterior.world(h, &mut rng) else {
                    d.fallback = Some("posterior_world_unavailable");
                    break;
                };
                let sample_key = scramble(key ^ u64::from(i));
                for m in 0..2 {
                    let reference =
                        frozen_endpoint(teacher, world.clone(), h.to_act(), base, sample_key, m);
                    for (slot, a) in moves.iter().enumerate() {
                        if let Some(a) = *a {
                            if a != base {
                                let payoff = frozen_endpoint(
                                    teacher,
                                    world.clone(),
                                    h.to_act(),
                                    a,
                                    sample_key,
                                    m,
                                );
                                projection.estimates[m][slot]
                                    .add_weighted((payoff - reference) as f64 / norm, 1.);
                            }
                        }
                    }
                }
                d.samples += 1;
            }
            if d.samples == teacher.planner.samples {
                d.action = projection.choose(base);
            }
        } else {
            d.fallback = Some("posterior_prepare_timeout");
        }
    }
    d.elapsed_us = started.elapsed().as_secs_f64() * 1e6;
    d
}
struct PosteriorDecision {
    action: PlayerAction,
    elapsed_us: f64,
    samples: u32,
    fallback: Option<&'static str>,
    metrics: Option<public_range::Metrics>,
    attempted: bool,
}

const SEATS: usize = 8;
const CLUSTER_DEALS: u32 = 1;
const WARMUP_DEALS: u32 = 16;
const DEAL_DOMAIN: u64 = 0x7841_6cab_8259_3ae7;
const POPULATION_DOMAIN: u64 = 0xba87_122b_ad03_e6f3;
const WARMUP_DOMAIN: u64 = 0x931a_1bdf_1e0b_eba8;
const ID_DOMAIN: u64 = 0x858b_7639_db06_f721;
const ARMS: [&str; 4] = ["A", "B", "C", "D"];
const STREETS: [&str; 4] = ["preflop", "flop", "turn", "river"];
const COHORTS: [&str; 2] = ["seen", "cold"];
const CONTRASTS: [(&str, usize); 3] = [("C-A", 0), ("C-B", 1), ("C-D", 3)];

#[derive(Clone, Copy, Default)]
struct Matched {
    hands: u64,
    net: [i64; ARMS.len()],
}

impl Matched {
    fn add(&mut self, net: [i64; ARMS.len()]) {
        self.hands += 1;
        self.add_net(net);
    }

    fn merge(&mut self, other: Self) {
        self.hands += other.hands;
        self.add_net(other.net);
    }

    fn add_net(&mut self, net: [i64; ARMS.len()]) {
        for (sum, utility) in self.net.iter_mut().zip(net) {
            *sum += utility;
        }
    }

    fn delta(self, base: usize) -> f64 {
        (self.net[2] - self.net[base]) as f64
    }
}

#[derive(Default)]
struct Timing {
    latency: Latency,
    samples: u64,
    fallbacks: BTreeMap<String, u64>,
    model_sensitive: u64,
    low_confidence: u64,
    attempted: u64,
    used: u64,
    deep: u64,
    empty_ranges: u64,
    uniform_ranges: u64,
    cold_ranges: u64,
    low_confidence_ranges: u64,
    compared: u64,
    changed: u64,
}

impl Timing {
    fn add(&mut self, elapsed_us: f64, samples: u64, fallback: Option<&str>) {
        self.latency.add((elapsed_us * 1000.).round() as u64);
        self.samples += samples;
        if let Some(reason) = fallback {
            *self.fallbacks.entry(reason.to_string()).or_default() += 1;
        }
    }

    fn merge(&mut self, other: Self) {
        self.latency.0.extend(other.latency.0);
        self.samples += other.samples;
        self.model_sensitive += other.model_sensitive;
        self.low_confidence += other.low_confidence;
        for (reason, count) in other.fallbacks {
            *self.fallbacks.entry(reason.to_string()).or_default() += count;
        }
        self.compared += other.compared;
        self.changed += other.changed;
        self.attempted += other.attempted;
        self.used += other.used;
        self.deep += other.deep;
        self.empty_ranges += other.empty_ranges;
        self.uniform_ranges += other.uniform_ranges;
        self.cold_ranges += other.cold_ranges;
        self.low_confidence_ranges += other.low_confidence_ranges;
    }

    fn report(&self) -> Value {
        let n = self.latency.0.len();
        let fallbacks = self.fallbacks.values().sum::<u64>();
        json!({
            "decisions": n,
            "model_sensitive":self.model_sensitive,"model_sensitive_rate":(n>0).then(||self.model_sensitive as f64/n as f64),
            "low_confidence":self.low_confidence,"low_confidence_rate":(n>0).then(||self.low_confidence as f64/n as f64),
            "teacher_same_state_comparisons": self.compared,
            "changed_from_teacher": self.changed,
            "action_change_rate": (self.compared>0).then(||self.changed as f64/self.compared as f64),
            "latency": Latency(self.latency.0.clone()).finish(),
            "samples": self.samples,
            "fallbacks": fallbacks,
            "fallback_rate": (n > 0).then(|| fallbacks as f64 / n as f64),
            "fallback_reasons": self.fallbacks,
            "range_attempted": self.attempted,
            "range_used": self.used,
            "deep_river_decisions": self.deep,
            "empty_ranges": self.empty_ranges,
            "uniform_ranges": self.uniform_ranges,
            "cold_ranges": self.cold_ranges,
            "low_confidence_ranges": self.low_confidence_ranges,
        })
    }
}

#[derive(Default)]
struct Cluster {
    index: u32,
    all: Matched,
    streets: [Matched; 4],
    range_attempted: Matched,
    range_used: Matched,
    ranges_on_first_deck: [u64; 3],
    deep: u64,
}

impl Cluster {
    fn cohort(&self) -> usize {
        (self.index % 2) as usize
    }
}

struct Stratum {
    source: usize,
    style: usize,
    lineup: usize,
    clusters: Vec<Cluster>,
    raw: Vec<Value>,
}

#[derive(Default)]
struct Played {
    cluster: Cluster,
    timing: [[Timing; 4]; ARMS.len()],
    outcomes: Vec<[i64; ARMS.len()]>,
}

struct Replay {
    hand: Hand,
    history: league::PublicHistory,
    full: beliefs::History,
    path: Vec<(Hand, PlayerAction)>,
    ordinals: Ordinals,
}

impl Replay {
    fn new(hand: Hand) -> Self {
        Self {
            hand,
            history: league::PublicHistory::default(),
            full: Vec::with_capacity(24),
            path: Vec::new(),
            ordinals: Ordinals::default(),
        }
    }
}

struct Prior {
    legacy: [opponents::Profile; 2],
    seen: public_range::Profiles,
    ids: [u64; SEATS],
}

impl Prior {
    fn build(
        population: &Population,
        source: usize,
        style: usize,
        domain: u64,
        fees: &Fees,
    ) -> Result<Self, String> {
        let key = domain ^ WARMUP_DOMAIN ^ cell_key(source, style, 0);
        let ids = std::array::from_fn(|seat| scramble(key ^ ID_DOMAIN ^ seat as u64));
        let mut seen = public_range::Profiles::default();
        for index in 0..WARMUP_DEALS {
            let deck_seed = scramble(key ^ u64::from(index));
            let mut stack_rng = SmallRng::seed_from_u64(league::policy_seed(deck_seed));
            let mut hand = initial(deck_seed, random_stacks(&mut stack_rng), fees);
            let mut ordinals = Ordinals::default();
            while !hand.is_terminal() {
                let action =
                    population.action(&hand, style, decision_seed(&hand, &mut ordinals, deck_seed));
                if !adaptive::legal(&hand, action) {
                    return Err(format!(
                        "illegal warmup action {action:?}, seed {deck_seed:016x}"
                    ));
                }
                seen.observe(ids[hand.to_act()], &hand, action);
                hand.apply(action);
            }
        }
        let warm_legacy = population.profile(style);
        let mut cold_legacy = warm_legacy.clone();
        cold_legacy.own = opponents::Counts::default();
        Ok(Self {
            legacy: [warm_legacy, cold_legacy],
            seen,
            ids,
        })
    }
}

fn cell_key(source: usize, style: usize, lineup: usize) -> u64 {
    ((source as u64) << 56) ^ ((style as u64) << 48) ^ ((lineup as u64) << 40)
}

#[derive(Default)]
struct HandResult {
    net: i64,
    streets: u8,
    range_attempted: bool,
    range_used: bool,
    deep: bool,
}

struct Game<'a> {
    engine: &'a quality::Engine,
    teacher: &'a Teacher<'a>,
    student: &'a model::Model,
    config: &'a adaptive::Config,
    model: &'a public_range::Model,
    population: &'a Population,
    prior: &'a Prior,
    stacks: [u32; SEATS],
    style: usize,
    deadline: Instant,
}

impl Game<'_> {
    fn hand(
        &self,
        hand: Hand,
        hero: usize,
        arm: usize,
        seed: u64,
        ids: &[u64; SEATS],
        legacy: &mut opponents::Profile,
        profiles: &mut public_range::Profiles,
        timing: &mut [Timing; 4],
    ) -> Result<Option<HandResult>, String> {
        let mut replay = Replay::new(hand);
        let mut result = HandResult::default();
        let mut observed = opponents::Counts::default();
        let mut qprofiles = quality::Profiles::default();
        let players = std::array::from_fn(|seat| {
            quality::PlayerParameters::generate(0x9218_ef31, ids[seat], "mixed")
        });
        while !replay.hand.is_terminal() {
            let hand = &replay.hand;
            let actor = hand.to_act();
            let key = decision_seed(hand, &mut replay.ordinals, seed);
            let street = hand.street() as usize;
            let action = if actor != hero {
                self.population.action(hand, self.style, key)
            } else {
                if Instant::now() >= self.deadline {
                    return Ok(None);
                }
                result.streets |= 1 << street;
                let stats = &mut timing[street];
                match arm {
                    1 => {
                        let d = teacher_posterior(
                            self.teacher,
                            self.model,
                            hand,
                            &replay.path,
                            profiles,
                            ids,
                            legacy,
                            key,
                        );
                        stats.add(d.elapsed_us, u64::from(d.samples), d.fallback);
                        stats.attempted += u64::from(d.attempted);
                        if let Some(m) = d.metrics {
                            stats.used += 1;
                            stats.empty_ranges += m.empty as u64;
                            stats.uniform_ranges += m.uniform as u64;
                            stats.cold_ranges += m.cold as u64;
                            stats.low_confidence_ranges += m.low_confidence as u64;
                        }

                        d.action
                    }
                    2 => {
                        let start = Instant::now();
                        let base = adaptive::decide(
                            adaptive::Policy::Teacher,
                            self.teacher,
                            self.student,
                            self.config,
                            3,
                            hand,
                            &replay.history,
                            &replay.full,
                            legacy,
                            key,
                        );
                        let mut qconfig = quality::Config::default();
                        qconfig.max_ms = qconfig
                            .max_ms
                            .saturating_sub(start.elapsed().as_millis() as u64)
                            .max(1);
                        let d = self.engine.decide_with_baseline(
                            hand,
                            &replay.path,
                            &qprofiles,
                            ids,
                            &players,
                            key,
                            &qconfig,
                            base.action,
                        );
                        let elapsed = start.elapsed().as_secs_f64() * 1e6;
                        let fallback = d
                            .diagnostics
                            .get("fallback")
                            .and_then(Value::as_bool)
                            .unwrap_or(false);
                        stats.add(
                            elapsed,
                            d.diagnostics
                                .get("samples")
                                .and_then(Value::as_u64)
                                .unwrap_or(0),
                            if fallback {
                                d.diagnostics["fallback_reason"]
                                    .as_str()
                                    .or(Some("unreported"))
                            } else {
                                None
                            },
                        );
                        stats.attempted += 1;
                        result.range_attempted = true;
                        if let Some(m) = d.diagnostics.get("range_metrics").filter(|v| !v.is_null())
                        {
                            stats.used += 1;
                            result.range_used = true;
                            stats.empty_ranges += m["empty"].as_u64().unwrap_or(0);
                            stats.uniform_ranges += m["uniform"].as_u64().unwrap_or(0);
                            stats.cold_ranges += m["cold"].as_u64().unwrap_or(0);
                            stats.low_confidence_ranges +=
                                m["low_confidence"].as_u64().unwrap_or(0);
                        }
                        stats.model_sensitive +=
                            u64::from(d.diagnostics["model_sensitive"].as_bool().unwrap_or(false));
                        stats.low_confidence +=
                            u64::from(d.diagnostics["low_confidence"].as_bool().unwrap_or(false));
                        stats.compared += 1;
                        stats.changed +=
                            u64::from(format!("{:?}", d.action) != format!("{:?}", base.action));
                        d.action
                    }
                    _ => {
                        let policy = if arm == 3 {
                            adaptive::Policy::Student
                        } else {
                            adaptive::Policy::Teacher
                        };
                        let d = adaptive::decide(
                            policy,
                            self.teacher,
                            self.student,
                            self.config,
                            3,
                            hand,
                            &replay.history,
                            &replay.full,
                            legacy,
                            key,
                        );
                        stats.add(
                            d.elapsed_us,
                            u64::from(d.samples),
                            d.timed_out.then_some(d.reason),
                        );
                        d.action
                    }
                }
            };
            if !adaptive::legal(hand, action) {
                return Err(format!("illegal action {action:?}, arm {}, seed {seed:016x}, hero {hero}, actor {actor}", ARMS[arm]));
            }
            if actor != hero {
                observed.record(hand, action);
            }
            replay.history.record(hand, action);
            replay.full.push(beliefs::record(hand, action));
            if actor != hero {
                qprofiles.observe(ids[actor], hand, action);
            }
            if arm == 1 || arm == 2 {
                replay.path.push((hand.clone(), action));
            }
            replay.hand.apply(action);
        }
        let net = replay.hand.utilities();
        if net.iter().sum::<i64>() != -(replay.hand.rake_chips() as i64) {
            return Err(format!(
                "cash settlement failed conservation, seed {seed:016x}, hero {hero}"
            ));
        }
        legacy.own.merge(&observed);
        if arm == 1 {
            for (hand, action) in replay.path {
                let actor = hand.to_act();
                if actor != hero {
                    profiles.observe(ids[actor], &hand, action);
                }
            }
        }
        result.net = net[hero];
        Ok(Some(result))
    }

    fn cluster(&self, key: u64, index: u32) -> Result<Option<Played>, String> {
        let mut played = Played::default();
        played.cluster.index = index;
        let cohort = played.cluster.cohort();
        let mut legacy: [[opponents::Profile; ARMS.len()]; SEATS] =
            std::array::from_fn(|_| std::array::from_fn(|_| self.prior.legacy[cohort].clone()));
        let mut profiles: [public_range::Profiles; SEATS] = std::array::from_fn(|_| {
            if cohort == 0 {
                self.prior.seen.clone()
            } else {
                public_range::Profiles::default()
            }
        });
        let ids: [[u64; SEATS]; SEATS] = std::array::from_fn(|hero| {
            if cohort == 0 {
                self.prior.ids
            } else {
                std::array::from_fn(|seat| {
                    scramble(
                        key ^ ID_DOMAIN
                            ^ (u64::from(index) << 8)
                            ^ (hero as u64) << 4
                            ^ seat as u64,
                    )
                })
            }
        });
        for deal in 0..CLUSTER_DEALS {
            let deck_index = u64::from(index) * u64::from(CLUSTER_DEALS) + u64::from(deal);
            let deck_seed = scramble(key ^ deck_index);
            let seed = league::policy_seed(deck_seed);
            let hand = initial(deck_seed, self.stacks, self.teacher.fees);
            for hero in 0..SEATS {
                if Instant::now() >= self.deadline {
                    return Ok(None);
                }
                let mut result: [HandResult; ARMS.len()] = Default::default();
                let first = (deck_index as usize + hero) % ARMS.len();
                for offset in 0..ARMS.len() {
                    let arm = (first + offset) % ARMS.len();
                    let Some(outcome) = self.hand(
                        hand.clone(),
                        hero,
                        arm,
                        seed,
                        &ids[hero],
                        &mut legacy[hero][arm],
                        &mut profiles[hero],
                        &mut played.timing[arm],
                    )?
                    else {
                        return Ok(None);
                    };
                    result[arm] = outcome;
                }
                let net = std::array::from_fn(|arm| result[arm].net);
                played.outcomes.push(net);
                played.cluster.all.add(net);
                for (street, totals) in played.cluster.streets.iter_mut().enumerate() {
                    if result[0].streets & (1 << street) != 0 {
                        totals.add(net);
                    }
                }
                if result[2].range_attempted {
                    played.cluster.range_attempted.add(net);
                }
                if result[2].range_used {
                    played.cluster.range_used.add(net);
                }
                if deal == 0 {
                    played.cluster.ranges_on_first_deck[0] += 1;
                    played.cluster.ranges_on_first_deck[1] += u64::from(result[2].range_attempted);
                    played.cluster.ranges_on_first_deck[2] += u64::from(result[2].range_used);
                }
                played.cluster.deep += u64::from(result[3].deep);
            }
        }
        Ok(Some(played))
    }
}

fn measures(
    strata: &[Stratum],
    cells: impl Fn(&Stratum) -> bool,
    include: impl Fn(&Cluster) -> bool,
    select: impl Fn(&Cluster) -> Matched,
) -> Value {
    let groups: Vec<_> = strata
        .iter()
        .filter(|s| cells(s))
        .map(|s| {
            s.clusters
                .iter()
                .filter(|c| include(c))
                .map(&select)
                .collect::<Vec<_>>()
        })
        .collect();
    let mut total = Matched::default();
    let mut nonempty = 0;
    for &sample in groups.iter().flatten() {
        total.merge(sample);
        nonempty += usize::from(sample.hands > 0);
    }
    let n = total.hands as f64;
    let factor = 100. / f64::from(BB);
    let bb100: BTreeMap<_, _> = ARMS
        .into_iter()
        .zip(total.net)
        .map(|(arm, u)| (arm, (n > 0.).then(|| u as f64 * factor / n)))
        .collect();
    let estimable = n > 0. && nonempty >= 2 && groups.iter().all(|g| g.len() >= 2);
    let paired: BTreeMap<_, _> = CONTRASTS.into_iter().map(|(label, base)| {
        let mean = total.delta(base) / n;
        let half = estimable.then(|| {
            let variance = groups.iter().map(|group| {
                let k = group.len() as f64;
                let sum = group.iter().map(|&g| g.delta(base) - mean * g.hands as f64).sum::<f64>();
                let sq = group.iter().map(|&g| (g.delta(base) - mean * g.hands as f64).powi(2)).sum::<f64>();
                (sq - sum * sum / k).max(0.) * k / (k - 1.)
            }).sum::<f64>();
            1.96 * variance.sqrt() * factor / n
        });
        let effect = mean * factor;
        (label, json!({"mean": (n > 0.).then_some(effect), "lower95": half.map(|h| effect - h), "upper95": half.map(|h| effect + h)}))
    }).collect();
    json!({"paired_terminal_hands": total.hands, "independent_clusters": groups.iter().map(Vec::len).sum::<usize>(), "nonempty_clusters": nonempty, "bb100": bb100, "paired_bb100": paired})
}

fn lineups() -> Vec<(&'static str, [u32; SEATS])> {
    vec![
        ("50BB", [50 * BB; 8]),
        ("150BB", [150 * BB; 8]),
        ("300BB", [300 * BB; 8]),
        ("mixed-1", crate::universal_eval::profiles(Split::Final)[0]),
    ]
}

fn risk(mut net: Vec<i64>) -> Value {
    net.sort_unstable();
    let n = net.len().div_ceil(10);
    let bb = f64::from(BB);
    json!({
        "terminal_hands": net.len(), "tail_hands": n,
        "worst_hand_bb": net.first().map(|&u| u as f64 / bb),
        "cvar10_bb": (n > 0).then(|| net[..n].iter().sum::<i64>() as f64 / (bb * n as f64))
    })
}

pub(super) fn run(
    teacher: &Teacher<'_>,
    student: &model::Model,
    config: &adaptive::Config,
    model: &public_range::Model,
    deals_per_cell: u32,
    domain: u64,
    cap_seconds: u64,
) -> Result<Value, String> {
    if deals_per_cell < 2 * CLUSTER_DEALS || deals_per_cell % (2 * CLUSTER_DEALS) != 0 {
        return Err(format!(
            "deals per cell must be a positive multiple of {} to balance the seen/cold cohorts",
            2 * CLUSTER_DEALS
        ));
    }
    let started = Instant::now();
    let deadline = started
        .checked_add(Duration::from_secs(cap_seconds))
        .ok_or("invalid benchmark deadline")?;
    let cpu_before = cpu_us();
    let lineups = lineups();
    let sources = SOURCES;
    let styles = range_data::STYLES;
    let engine = quality::Engine::new(teacher.fees);
    let populations: [_; SOURCES.len()] = std::array::from_fn(|source| {
        Population::new(
            source,
            scramble(domain ^ POPULATION_DOMAIN ^ (source as u64)),
            teacher.fees,
        )
    });
    let mut priors = Vec::new();
    let mut strata = Vec::new();
    for (source, population) in populations.iter().enumerate() {
        for style in 0..styles.len() {
            priors.push(Prior::build(
                population,
                source,
                style,
                domain,
                teacher.fees,
            )?);
            for lineup in 0..lineups.len() {
                strata.push(Stratum {
                    source,
                    style,
                    lineup,
                    clusters: Vec::new(),
                    raw: Vec::new(),
                });
            }
        }
    }
    strata.shuffle(&mut SmallRng::seed_from_u64(domain ^ 0x9124_1958));
    let mut decisions: [[Timing; 4]; ARMS.len()] = Default::default();
    let mut tails: [Vec<i64>; ARMS.len()] = Default::default();
    let mut completed = 0_u64;
    let planned = deals_per_cell / CLUSTER_DEALS;
    let planned_clusters = u64::from(planned) * strata.len() as u64;
    let mut next_log = Duration::ZERO;
    for index in 0..planned {
        if Instant::now() >= deadline {
            break;
        }
        let results = strata
            .par_iter()
            .map(|row| {
                Game {
                    engine: &engine,
                    teacher,
                    student,
                    config,
                    model,
                    population: &populations[row.source],
                    prior: &priors[row.source * styles.len() + row.style],
                    stacks: lineups[row.lineup].1,
                    style: row.style,
                    deadline,
                }
                .cluster(
                    domain ^ DEAL_DOMAIN ^ cell_key(row.source, row.style, row.lineup),
                    index,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (row, played) in strata.iter_mut().zip(results) {
            let Some(played) = played else {
                continue;
            };
            row.raw.push(json!({"cluster_index":played.cluster.index,"deck_seed":format!("{:016x}",scramble(domain ^ DEAL_DOMAIN ^ cell_key(row.source,row.style,row.lineup) ^ u64::from(played.cluster.index))),"net_chips_by_rotation_arm":played.outcomes,"cluster_net_chips_by_arm":played.cluster.all.net}));
            row.clusters.push(played.cluster);
            completed += 1;
            for (arm, other) in decisions.iter_mut().zip(played.timing) {
                for (street, part) in arm.iter_mut().zip(other) {
                    street.merge(part);
                }
            }
            for net in played.outcomes {
                for (tail, value) in tails.iter_mut().zip(net) {
                    tail.push(value);
                }
            }
        }
        let elapsed = started.elapsed();
        if elapsed >= next_log {
            eprintln!(
                "Public range: {completed}/{planned_clusters} clusters in {:.1}s",
                elapsed.as_secs_f64()
            );
            next_log = elapsed + Duration::from_secs(20);
        }
    }
    let wall = started.elapsed().as_secs_f64();
    let overall = measures(&strata, |_| true, |_| true, |c| c.all);
    let attempted = measures(&strata, |_| true, |_| true, |c| c.range_attempted);
    let used = measures(&strata, |_| true, |_| true, |c| c.range_used);
    let deep = strata
        .iter()
        .flat_map(|s| &s.clusters)
        .map(|c| c.deep)
        .sum::<u64>();
    let by_source: BTreeMap<_, _> = sources
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            (
                name,
                measures(&strata, |s| s.source == i, |_| true, |c| c.all),
            )
        })
        .collect();
    let by_style: BTreeMap<_, _> = styles
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            (
                name,
                measures(&strata, |s| s.style == i, |_| true, |c| c.all),
            )
        })
        .collect();
    let by_depth: BTreeMap<_, _> = lineups
        .iter()
        .enumerate()
        .map(|(i, (name, _))| {
            (
                *name,
                measures(&strata, |s| s.lineup == i, |_| true, |c| c.all),
            )
        })
        .collect();
    let by_street: BTreeMap<_, _> = STREETS
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            (
                name,
                measures(&strata, |_| true, |_| true, |c| c.streets[i]),
            )
        })
        .collect();
    let by_cohort: BTreeMap<_, _> = COHORTS
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            (
                name,
                measures(&strata, |_| true, |c| c.cohort() == i, |c| c.all),
            )
        })
        .collect();
    let cohort_first_hands: BTreeMap<_, _> = COHORTS.into_iter().enumerate().map(|(i, name)| {
        let mut totals = [0; 3];
        for cluster in strata.iter().flat_map(|s| &s.clusters).filter(|c| c.cohort() == i) {
            for (sum, v) in totals.iter_mut().zip(cluster.ranges_on_first_deck) { *sum += v; }
        }
        (name, json!({"hero_hands": totals[0], "range_attempted_hands": totals[1], "range_used_hands": totals[2]}))
    }).collect();
    let paired_deck_clusters: Vec<_> = strata.iter().flat_map(|row| {
        COHORTS.into_iter().enumerate().map(|(cohort, name)| {
            let matches: Vec<_> = row.clusters.iter().filter(|c| c.cohort() == cohort).collect();
            json!({
                "source": sources[row.source], "style": styles[row.style], "lineup": lineups[row.lineup].0,
                "cohort": name, "cluster_indices": matches.iter().map(|c| c.index).collect::<Vec<_>>(),
                "all_net_chips_by_arm": matches.iter().map(|c| c.all.net).collect::<Vec<_>>(),
                "range_attempted_hands": matches.iter().map(|c| c.range_attempted.hands).collect::<Vec<_>>(),
                "range_used_hands": matches.iter().map(|c| c.range_used.hands).collect::<Vec<_>>(),
            })
        }).collect::<Vec<_>>()
    }).collect();
    let timing: BTreeMap<_, _> = ARMS
        .into_iter()
        .zip(decisions)
        .map(|(name, streets)| {
            let mut combined = Timing::default();
            let mut by_street = BTreeMap::new();
            for (street, stats) in STREETS.into_iter().zip(streets) {
                by_street.insert(street, stats.report());
                combined.merge(stats);
            }
            let mut report = combined.report();
            report["by_street"] = json!(by_street);
            (name, report)
        })
        .collect();
    let terminal_risk: BTreeMap<_, _> = ARMS.into_iter().zip(tails.map(risk)).collect();
    let hero_hands = completed * u64::from(CLUSTER_DEALS) * SEATS as u64;
    let inputs = json!({
        "deck_domain": format!("{domain:016x}"),
        "deal_seed_domain": format!("{DEAL_DOMAIN:016x}"),
        "population_seed_domain": format!("{POPULATION_DOMAIN:016x}"),
        "warmup_seed_domain": format!("{WARMUP_DOMAIN:016x}"),
        "player_identity_domain": format!("{ID_DOMAIN:016x}"),
        "known_player_warmup_deals_per_source_style": WARMUP_DEALS,
        "deals_per_cell": deals_per_cell,
        "cluster_deals": CLUSTER_DEALS,
        "wall_cap_seconds": cap_seconds,
        "stack_profiles_btn_first_chips": lineups,
        "source_order": sources,
        "style_order": styles,
        "cohort_order": COHORTS,
        "hero_seat_order": ["BTN", "SB", "BB", "UTG", "UTG+1", "LJ", "HJ", "CO"],
        "arm_order": ARMS,
        "fees": teacher.fees,
        "adaptive_config": config,
        "anchor_sha256": hex(&teacher.anchor_hash),
        "teacher_sha256": hex(&teacher.champion_hash),
        "student_dataset_sha256": hex(&student.dataset),
        "benchmark_source_sha256": hex(&hash(include_bytes!("zoom8fit_quality_bench.rs"))),
    });
    let inputs_sha256 = hex(&hash(
        &serde_json::to_vec(&inputs).map_err(|e| e.to_string())?,
    ));
    Ok(json!({
        "format": "zoom8-practice-quality-matched-dev-v2-instrumented",
        "inputs": inputs,
        "inputs_sha256": inputs_sha256,
        "completed": completed == planned_clusters,
        "completed_clusters": completed,
        "planned_clusters": planned_clusters,
        "deck_count": completed * u64::from(CLUSTER_DEALS),
        "hero_hands": hero_hands,
        "range_attempted_hands": attempted["paired_terminal_hands"],
        "range_used_hands": used["paired_terminal_hands"],
        "deep_river_hands": deep,
        "settlement_conservation_failures": 0,
        "illegal_actions": 0,
        "overall": overall,
        "range_attempted": attempted,
        "range_used": used,
        "by_source": by_source,
        "by_style": by_style,
        "by_depth": by_depth,
        "by_street_conditional": by_street,
        "by_cohort": by_cohort,
        "cohort_first_hands": cohort_first_hands,
        "paired_deck_clusters": paired_deck_clusters,
        "raw_terminal_outcomes":strata.iter().map(|s|json!({"source":sources[s.source],"style":styles[s.style],"depth":lineups[s.lineup].0,"clusters":s.raw})).collect::<Vec<_>>(),
        "unseen_scope":"Source 4 uses independently seeded player identities and combinations of configured styles; synthetic heldout combinations, not real-human validation. Source3/source4 are candidate NPC stress tests and are not independent policy references.",
        "timing": timing,
        "terminal_risk": terminal_risk,
        "throughput": {
            "wall_seconds": wall,
            "measured_clusters_per_second": completed as f64 / wall,
            "measured_hero_hands_per_second": hero_hands as f64 / wall,
            "windows_process_cpu_seconds": cpu_before.zip(cpu_us()).map(|(before, after)| after.saturating_sub(before) as f64 / 1e6),
            "peak_process_memory_bytes": peak_memory(),
        },
        "arms": ["A frozen Teacher", "B frozen Teacher gate/menu/continuation/draw budget with public-history posterior", "C practice-quality-v1 candidate", "D frozen Student B"],
        "classification": "INCONCLUSIVE: development experiment; formal gates not tested",
        "matching": "The arms share starting chips, shuffled decks, seat rotations, initial public profiles and opponent randomness keyed by deck, street, seat and action ordinal. Distinct play can change later states. Past public opponent actions update each branch's profile only after completion, within each one-deck session, with eight independent seat-rotation histories.",
        "cohorts": "Seen uses disjoint public-action warmups. Cold starts with fresh player identities and no individual action evidence, retaining the pooled population prior. Both cohorts accumulate observed opponent actions within each session.",
        "street_conditioning": "Complete terminal hands grouped by whether arm A reached a Hero decision on the indicated street.",
        "paired_interval_method": "Two-sided 95% cluster-normal intervals stratified by source, opponent style and stacks; one deck and all eight Hero rotations per cluster. At least two clusters per selected stratum are needed to estimate intervals.",
    }))
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value = "models/zoom8-public-range-v1.json")]
    range_model: PathBuf,
    #[arg(long, default_value_t = 12)]
    deals_per_cell: u32,
    #[arg(long, default_value_t = 600)]
    seconds: u64,
    #[arg(long, default_value_t = 0x6941_0397_2403_bade)]
    domain: u64,
}
pub(super) fn entry(teacher: &Teacher<'_>, args: Args) -> Result<(), String> {
    use std::io::Write;
    if args.output.exists() {
        return Err("output exists; never overwrite raw development records".into());
    }
    if args.seconds > 1800 {
        return Err("development budget cannot exceed 1800 seconds".into());
    }
    let (student, _) = model::Model::load(teacher, Path::new("models/zoom8-fast-v1-r3.nrf"))?;
    let config = adaptive::Config::read(Some(Path::new("models/adaptive-v1.json")))?;
    let model: public_range::Model =
        serde_json::from_slice(&fs::read(&args.range_model).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    let report = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn_scoped(scope, || {
                rayon::ThreadPoolBuilder::new()
                    .stack_size(16 * 1024 * 1024)
                    .build()
                    .map_err(|e| e.to_string())?
                    .install(|| {
                        run(
                            teacher,
                            &student,
                            &config,
                            &model,
                            args.deals_per_cell,
                            args.domain,
                            args.seconds,
                        )
                    })
            })
            .map_err(|e| e.to_string())?
            .join()
            .map_err(|_| "quality evaluation worker panicked".to_string())?
    })?;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args.output)
        .map_err(|e| e.to_string())?;
    file.write_all(&serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fees_and_fullhand_conservation_independent_random_paths() {
        let fees = Fees::default();
        assert_eq!(fees.rake_bps, 500);
        assert_eq!(fees.cap_bb, 5);
        assert!(!fees.rake_preflop);
        for seed in 0..128u64 {
            let mut h = initial(
                scramble(seed ^ 0x92118),
                [50, 75, 100, 150, 200, 250, 300, 125].map(|n| n * BB),
                &fees,
            );
            let mut i = 0u64;
            while !h.is_terminal() {
                let actions = quality::menu(&h);
                let action = actions[(scramble(seed ^ i) as usize) % actions.len()];
                assert!(adaptive::legal(&h, action));
                h.apply(action);
                i += 1;
                assert!(i < 1000);
            }
            assert_eq!(h.utilities().iter().sum::<i64>(), -(h.rake_chips() as i64));
            assert!(h.rake_chips() <= u64::from(5 * BB));
        }
    }
}
