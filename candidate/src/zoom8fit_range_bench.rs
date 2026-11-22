//! Matched whole-hand cash benchmarks for the public-history range candidate.
use super::*;
use adaptive::beliefs;
use serde_json::{json, Value};
use std::time::Duration;

const SEATS: usize = 8;
const CLUSTER_DEALS: u32 = 6;
const WARMUP_DEALS: u32 = 64;
const DEAL_DOMAIN: u64 = 0x25fb_615b_97df_3b36;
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
    fallbacks: BTreeMap<&'static str, u64>,
    attempted: u64,
    used: u64,
    deep: u64,
    empty_ranges: u64,
    uniform_ranges: u64,
    cold_ranges: u64,
    low_confidence_ranges: u64,
}

impl Timing {
    fn add(&mut self, elapsed_us: f64, samples: u64, fallback: Option<&'static str>) {
        self.latency.add((elapsed_us * 1000.).round() as u64);
        self.samples += samples;
        if let Some(reason) = fallback {
            *self.fallbacks.entry(reason).or_default() += 1;
        }
    }

    fn merge(&mut self, other: Self) {
        self.latency.0.extend(other.latency.0);
        self.samples += other.samples;
        for (reason, count) in other.fallbacks {
            *self.fallbacks.entry(reason).or_default() += count;
        }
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
        population: &range_data::Population,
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
    teacher: &'a Teacher<'a>,
    student: &'a model::Model,
    config: &'a adaptive::Config,
    model: &'a public_range::Model,
    population: &'a range_data::Population,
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
                    2 => {
                        let d = range::choose_candidate(
                            self.teacher,
                            self.student,
                            self.config,
                            self.model,
                            hand,
                            &replay.history,
                            &replay.full,
                            &replay.path,
                            profiles,
                            ids,
                            legacy,
                            key,
                        );
                        stats.add(d.elapsed_us, u64::from(d.samples), d.fallback);
                        stats.attempted += u64::from(d.range_attempted);
                        stats.used += u64::from(d.range_used);
                        stats.empty_ranges += u64::from(d.empty_ranges);
                        stats.uniform_ranges += u64::from(d.uniform_ranges);
                        stats.cold_ranges += u64::from(d.cold_ranges);
                        stats.low_confidence_ranges += u64::from(d.low_confidence_ranges);
                        result.range_attempted |= d.range_attempted;
                        result.range_used |= d.range_used;
                        d.action
                    }
                    3 if river_trial::eligible(hand) => {
                        let d = river_trial::choose(
                            river_trial::Arm::Deep,
                            self.teacher,
                            self.student,
                            self.config,
                            hand,
                            &replay.history,
                            &replay.full,
                            legacy,
                            key,
                        );
                        stats.add(d.elapsed_us, d.iterations, d.fallback);
                        stats.deep += 1;
                        stats.empty_ranges += u64::from(d.empty_ranges);
                        stats.uniform_ranges += u64::from(d.uniform_ranges);
                        result.deep = true;
                        d.action
                    }
                    _ => {
                        let policy = if arm == 1 {
                            adaptive::Policy::Adaptive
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
            if arm == 2 {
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
        if arm == 2 {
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
    [50, 75, 100, 150, 200, 250, 300]
        .into_iter()
        .zip(["50BB", "75BB", "100BB", "150BB", "200BB", "250BB", "300BB"])
        .map(|(bb, name)| (name, [bb * BB; SEATS]))
        .chain(
            ["mixed-1", "mixed-2", "mixed-3", "mixed-4"]
                .into_iter()
                .zip(crate::universal_eval::profiles(Split::Final)),
        )
        .collect()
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
    let sources = range_data::SOURCES;
    let styles = range_data::STYLES;
    let populations: [_; range_data::SOURCES.len()] = std::array::from_fn(|source| {
        range_data::Population::new(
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
                });
            }
        }
    }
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
        "benchmark_source_sha256": hex(&hash(include_bytes!("zoom8fit_range_bench.rs"))),
    });
    let inputs_sha256 = hex(&hash(
        &serde_json::to_vec(&inputs).map_err(|e| e.to_string())?,
    ));
    Ok(json!({
        "format": "zoom8-public-range-matched-v1",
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
        "timing": timing,
        "terminal_risk": terminal_risk,
        "throughput": {
            "wall_seconds": wall,
            "measured_clusters_per_second": completed as f64 / wall,
            "measured_hero_hands_per_second": hero_hands as f64 / wall,
            "windows_process_cpu_seconds": cpu_before.zip(cpu_us()).map(|(before, after)| after.saturating_sub(before) as f64 / 1e6),
            "peak_process_memory_bytes": peak_memory(),
        },
        "arms": ["frozen Teacher", "frozen Adaptive Maximum on all streets", "Public History Range Candidate with Adaptive Maximum scheduling on all streets", "frozen forced-deep at qualifying heads-up river decisions and Teacher elsewhere"],
        "matching": "The arms share starting chips, shuffled decks, seat rotations, initial public profiles and opponent randomness keyed by deck, street, seat and action ordinal. Distinct play can change later states. Past public opponent actions update each branch's profile only after completion, within each six-deck session, with eight independent seat-rotation histories.",
        "cohorts": "Seen uses disjoint public-action warmups. Cold starts with fresh player identities and no individual action evidence, retaining the pooled population prior. Both cohorts accumulate observed opponent actions within each session.",
        "street_conditioning": "Complete terminal hands grouped by whether arm A reached a Hero decision on the indicated street.",
        "paired_interval_method": "Two-sided 95% cluster-normal intervals stratified by source, opponent style and stacks; six decks and all eight Hero rotations per cluster. At least two clusters per selected stratum are needed to estimate intervals.",
    }))
}
