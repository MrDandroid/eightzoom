//! Five matched Adaptive diagnostics for the heads-up river branch.
use super::*;
use adaptive::{beliefs, RiverInput};
use river_trial::Arm;
use serde_json::{json, Value};

const PILOT_DOMAIN: u64 = 0xab32_7936_0d59_247b;
const FRESH_DOMAIN: u64 = 0x8b66_1354_d5a9_291c;
const MARKET_DOMAIN: u64 = 0x9959_5a6c_3e02_143d;
const DEAL_DOMAIN: u64 = 0x035b_76b4_d94a_c842;
const CLUSTER_DEALS: u32 = 6;
const SEATS: usize = 8;
const NAMES: [&str; 5] = ["original", "forced", "posterior", "menu", "combined"];
const CONTRASTS: [(&str, [i64; NAMES.len()]); 5] = [
    ("forced_minus_original", [-1, 1, 0, 0, 0]),
    ("posterior_minus_original", [-1, 0, 1, 0, 0]),
    ("menu_minus_original", [-1, 0, 0, 1, 0]),
    ("combined_minus_original", [-1, 0, 0, 0, 1]),
    ("interaction_residual", [2, -1, -1, -1, 1]),
];

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum Sample {
    Pilot,
    Fresh,
}

impl Sample {
    fn design(self) -> (u64, u32) {
        match self {
            Self::Pilot => (PILOT_DOMAIN, 24),
            Self::Fresh => (FRESH_DOMAIN, 96),
        }
    }
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long, default_value = "models/zoom8-fast-v1-r3.nrf")]
    load: PathBuf,
    #[arg(long, default_value = "models/adaptive-v1.json")]
    config: PathBuf,
    #[arg(long, value_enum)]
    sample: Sample,
    #[arg(long)]
    output: PathBuf,
}

#[derive(Clone)]
struct Replay {
    hand: Hand,
    history: league::PublicHistory,
    full: beliefs::History,
    ordinals: Ordinals,
}

impl Replay {
    fn new(hand: Hand) -> Self {
        Self {
            hand,
            history: league::PublicHistory::default(),
            full: Vec::with_capacity(32),
            ordinals: Ordinals::default(),
        }
    }

    fn is_trigger(&self, hero: usize) -> bool {
        self.hand.to_act() == hero && river_trial::eligible(&self.hand)
    }
}

#[derive(Default)]
struct DecisionStats {
    latency: Latency,
    draws: u64,
    full_draw_decisions: u64,
    fallback: BTreeMap<&'static str, u64>,
}

impl DecisionStats {
    fn record(&mut self, elapsed_us: f64, draws: u64, fallback: Option<&'static str>) {
        self.latency.add((elapsed_us * 1000.).round() as u64);
        self.draws += draws;
        self.full_draw_decisions += u64::from(draws == 4096);
        if let Some(reason) = fallback {
            *self.fallback.entry(reason).or_default() += 1;
        }
    }

    fn merge(&mut self, other: Self) {
        self.latency.0.extend(other.latency.0);
        self.draws += other.draws;
        self.full_draw_decisions += other.full_draw_decisions;
        for (reason, count) in other.fallback {
            *self.fallback.entry(reason).or_default() += count;
        }
    }
}

#[derive(Clone, Copy)]
struct Terminal {
    triggered: bool,
    net: [i64; NAMES.len()],
}

#[derive(Default)]
struct Cluster {
    terminals: Vec<Terminal>,
    choices: [DecisionStats; NAMES.len()],
}

struct Game<'a> {
    teacher: &'a Teacher<'a>,
    student: &'a model::Model,
    config: &'a adaptive::Config,
    population: &'a audit_behavior::Population,
    profile: &'a opponents::Profile,
    pool: usize,
}

impl Game<'_> {
    fn apply(
        &self,
        replay: &mut Replay,
        hero: usize,
        arm: usize,
        seed: u64,
        stats: Option<&mut DecisionStats>,
    ) -> Result<(), String> {
        let hand = &replay.hand;
        let key = decision_seed(hand, &mut replay.ordinals, seed);
        let action = if hand.to_act() != hero {
            self.population.action(hand, self.pool, key)
        } else if let Some(stats) = stats.filter(|_| replay.is_trigger(hero)) {
            if arm == 0 || arm == 4 {
                let policy = if arm == 0 { Arm::Adaptive } else { Arm::Deep };
                let decision = river_trial::choose(
                    policy,
                    self.teacher,
                    self.student,
                    self.config,
                    hand,
                    &replay.history,
                    &replay.full,
                    self.profile,
                    key,
                );
                stats.record(decision.elapsed_us, decision.iterations, decision.fallback);
                decision.action
            } else {
                let raise_limit = hand.n_raises().saturating_add(2);
                let compact = |state: &Hand| river_trial::menu(state, raise_limit);
                let input = match arm {
                    1 => RiverInput::ForcedSchedule,
                    2 => RiverInput::SharedPosterior,
                    3 => RiverInput::CompactMenu(&compact),
                    _ => unreachable!(),
                };
                let decision = adaptive::decide_with_river_input(
                    adaptive::Policy::Adaptive,
                    self.teacher,
                    self.student,
                    self.config,
                    3,
                    hand,
                    &replay.history,
                    &replay.full,
                    self.profile,
                    key,
                    input,
                );
                let fallback = (decision.timed_out
                    || decision.reason == "shared-river-posterior-unavailable")
                    .then_some(decision.reason);
                stats.record(decision.elapsed_us, u64::from(decision.samples), fallback);
                decision.action
            }
        } else {
            adaptive::decide(
                adaptive::Policy::Teacher,
                self.teacher,
                self.student,
                self.config,
                3,
                hand,
                &replay.history,
                &replay.full,
                self.profile,
                key,
            )
            .action
        };
        if !adaptive::legal(hand, action) {
            return Err(format!(
                "illegal {action:?}, arm {}, seed {seed:016x}, hero {hero}, actor {}",
                NAMES[arm],
                hand.to_act()
            ));
        }
        replay.history.record(hand, action);
        replay.full.push(beliefs::record(hand, action));
        replay.hand.apply(action);
        Ok(())
    }

    fn cluster(
        &self,
        domain: u64,
        lineup: usize,
        stacks: [u32; SEATS],
        index: u32,
    ) -> Result<Cluster, String> {
        let key = domain ^ DEAL_DOMAIN ^ ((lineup as u64) << 48) ^ ((self.pool as u64) << 40);
        let mut result = Cluster::default();
        for d in 0..CLUSTER_DEALS {
            let deck_index = u64::from(index) * u64::from(CLUSTER_DEALS) + u64::from(d);
            let deck_seed = scramble(key ^ deck_index);
            let seed = league::policy_seed(deck_seed);
            let hand = initial(deck_seed, stacks, self.teacher.fees);
            for hero in 0..SEATS {
                let mut common = Replay::new(hand.clone());
                while !common.hand.is_terminal() && !common.is_trigger(hero) {
                    self.apply(&mut common, hero, 0, seed, None)?;
                }
                let triggered = !common.hand.is_terminal();
                let net = if triggered {
                    let first = (deck_index as usize + hero) % NAMES.len();
                    let mut net = [0; NAMES.len()];
                    for offset in 0..NAMES.len() {
                        let arm = (first + offset) % NAMES.len();
                        let mut branch = common.clone();
                        while !branch.hand.is_terminal() {
                            self.apply(
                                &mut branch,
                                hero,
                                arm,
                                seed,
                                Some(&mut result.choices[arm]),
                            )?;
                        }
                        net[arm] = utility(&branch.hand, hero, deck_seed)?;
                    }
                    net
                } else {
                    [utility(&common.hand, hero, deck_seed)?; NAMES.len()]
                };
                result.terminals.push(Terminal { triggered, net });
            }
        }
        Ok(result)
    }
}

fn utility(hand: &Hand, hero: usize, seed: u64) -> Result<i64, String> {
    let ticks = hand.utilities();
    if ticks.iter().sum::<i64>() != -(hand.rake_chips() as i64) {
        return Err(format!(
            "settlement conservation failed, seed {seed:016x}, hero {hero}"
        ));
    }
    Ok(ticks[hero])
}

#[derive(Default, Serialize)]
struct ClusterSum {
    hands: u64,
    net_chips: [i64; NAMES.len()],
}

impl ClusterSum {
    fn add(&mut self, terminal: &Terminal) {
        self.hands += 1;
        for (total, delta) in self.net_chips.iter_mut().zip(terminal.net) {
            *total += delta;
        }
    }

    fn contrast(&self, weights: [i64; NAMES.len()]) -> f64 {
        self.net_chips
            .iter()
            .zip(weights)
            .map(|(x, w)| x * w)
            .sum::<i64>() as f64
    }
}

#[derive(Default, Serialize)]
struct ClusterRecord {
    all: ClusterSum,
    triggered: ClusterSum,
}

#[derive(Serialize)]
struct Cell {
    pool: &'static str,
    lineup: &'static str,
    clusters: Vec<ClusterRecord>,
}

fn paired(cells: &[&Cell], select: impl Fn(&ClusterRecord) -> &ClusterSum) -> Value {
    let clusters = || {
        cells
            .iter()
            .flat_map(|cell| cell.clusters.iter().map(&select))
    };
    let hands = clusters().map(|cluster| cluster.hands).sum::<u64>();
    let bb100_factor = 100. / f64::from(BB) / hands as f64;
    let arm_bb100: BTreeMap<_, _> = NAMES
        .into_iter()
        .enumerate()
        .map(|(arm, name)| {
            let chips = clusters()
                .map(|cluster| cluster.net_chips[arm])
                .sum::<i64>();
            (name, (hands > 0).then(|| chips as f64 * bb100_factor))
        })
        .collect();
    let intervals: BTreeMap<_, _> = CONTRASTS
        .into_iter()
        .map(|(name, weights)| {
            let mean = clusters()
                .map(|cluster| cluster.contrast(weights))
                .sum::<f64>()
                / hands as f64;
            let mut var = 0.;
            for cell in cells {
                let k = cell.clusters.len() as f64;
                let residuals = cell.clusters.iter().map(|record| {
                    let cluster = select(record);
                    cluster.contrast(weights) - mean * cluster.hands as f64
                });
                let sum = residuals.clone().sum::<f64>();
                let squares = residuals.map(|x| x * x).sum::<f64>();
                var += (squares - sum * sum / k).max(0.) * k / (k - 1.);
            }
            let half = 1.96 * var.sqrt() * bb100_factor;
            let estimate = mean * 100. / f64::from(BB);
            (
                name,
                json!({
                    "mean": (hands > 0).then_some(estimate),
                    "lower95": (hands > 0).then(|| estimate - half),
                    "upper95": (hands > 0).then(|| estimate + half),
                }),
            )
        })
        .collect();
    json!({"hands": hands, "independent_clusters": clusters().count(), "bb100": arm_bb100, "paired_bb100": intervals})
}

pub(super) fn run(teacher: &Teacher<'_>, args: Args) -> Result<(), String> {
    let started = Instant::now();
    let (student, student_hash) = model::Model::load(teacher, &args.load)?;
    let config = adaptive::Config::read(Some(&args.config))?;
    if config.budgets_ms[3] != 3000 || config.adaptive_draws[3] != 4096 {
        return Err(
            "attribution requires the frozen Maximum tier of 3000 ms and 4096 draws".into(),
        );
    }
    let (domain, deals) = args.sample.design();
    let market_seed = scramble(domain ^ MARKET_DOMAIN);
    let population = audit_behavior::Population::new(market_seed, teacher.fees);
    let pools = audit_behavior::POOLS;
    let profiles: [_; audit_behavior::POOLS.len()] =
        std::array::from_fn(|pool| population.profile(pool));
    let lineups: Vec<_> = [50, 75, 100, 150, 200, 250, 300]
        .into_iter()
        .zip(["50BB", "75BB", "100BB", "150BB", "200BB", "250BB", "300BB"])
        .map(|(bb, label)| (label, [bb * BB; SEATS]))
        .chain(
            ["mixed-1", "mixed-2", "mixed-3", "mixed-4"]
                .into_iter()
                .zip(crate::universal_eval::profiles(Split::Calibration)),
        )
        .collect();
    let mut cells = Vec::new();
    let mut stats: [DecisionStats; NAMES.len()] = Default::default();
    let mut tails: [Vec<i64>; NAMES.len()] = Default::default();
    let mut wins_losses: [[u64; 3]; NAMES.len()] = Default::default();
    for (lineup, &(depth, stacks)) in lineups.iter().enumerate() {
        for (pool, &name) in pools.iter().enumerate() {
            let game = Game {
                teacher,
                student: &student,
                config: &config,
                population: &population,
                profile: &profiles[pool],
                pool,
            };
            let played = (0..deals / CLUSTER_DEALS)
                .into_par_iter()
                .map(|index| game.cluster(domain, lineup, stacks, index))
                .collect::<Result<Vec<_>, _>>()?;
            let mut clusters = Vec::new();
            for cluster in played {
                let mut record = ClusterRecord::default();
                for terminal in &cluster.terminals {
                    record.all.add(terminal);
                    if terminal.triggered {
                        record.triggered.add(terminal);
                    }
                    for (arm, arm_tail) in tails.iter_mut().enumerate() {
                        arm_tail.push(terminal.net[arm]);
                        let outcome = match terminal.net[arm].cmp(&terminal.net[0]) {
                            std::cmp::Ordering::Greater => 0,
                            std::cmp::Ordering::Equal => 1,
                            std::cmp::Ordering::Less => 2,
                        };
                        wins_losses[arm][outcome] += 1;
                    }
                }
                clusters.push(record);
                for (all, part) in stats.iter_mut().zip(cluster.choices) {
                    all.merge(part);
                }
            }
            cells.push(Cell {
                pool: name,
                lineup: depth,
                clusters,
            });
        }
        eprintln!(
            "Attribution {:?}: {depth} in {:.1}s",
            args.sample,
            started.elapsed().as_secs_f64()
        );
    }
    let arms: BTreeMap<_, _> = NAMES.into_iter().zip(stats).zip(tails).zip(wins_losses).map(|(((arm, stat), mut utilities), outcomes)| {
        utilities.sort_unstable();
        let tail_n = utilities.len().div_ceil(10);
        (arm, json!({
            "draws": stat.draws,
            "decisions_at_4096_cap": stat.full_draw_decisions,
            "fallback_reasons": stat.fallback,
            "eligible_latency": stat.latency.finish(),
            "paired_wins_ties_losses_vs_original": outcomes,
            "worst_hand_bb": utilities[0] as f64 / f64::from(BB),
            "cvar10_bb": utilities[..tail_n].iter().sum::<i64>() as f64 / (tail_n as f64 * f64::from(BB)),
        }))
    }).collect();
    let all: Vec<_> = cells.iter().collect();
    let mixed: Vec<_> = cells
        .iter()
        .filter(|cell| cell.lineup.starts_with("mixed-"))
        .collect();
    let by_pool: BTreeMap<_, _> = pools
        .into_iter()
        .map(|name| {
            let subset: Vec<_> = cells.iter().filter(|cell| cell.pool == name).collect();
            (name, paired(&subset, |c| &c.all))
        })
        .collect();
    let report = json!({
        "format": "zoom8-adaptive-river-attribution-v1",
        "sample": format!("{:?}", args.sample).to_lowercase(),
        "deck_domain": format!("{domain:016x}"),
        "market_seed": format!("{market_seed:016x}"),
        "market_seed_domain": format!("{MARKET_DOMAIN:016x}"),
        "deal_seed_domain": format!("{DEAL_DOMAIN:016x}"),
        "deals_per_cell": deals,
        "cluster_deals": CLUSTER_DEALS,
        "arm_order": NAMES,
        "arm_design": [
            "Released Adaptive Maximum scheduling, range weighting, and candidate menu.",
            "Force analysis to the Maximum draw cap and use the final repeated support check. Preserve original ranges, actions, continuations, and costs.",
            "Retain the original scheduler, menu, continuations, and costs. At analyzed decisions, draw from the paired public opponent range conditioned on Hero blockers, using the same sampled cards for all three continuation models.",
            "Retain the original analysis gate, posterior, and stopping rules. At analyzed decisions, project the Student comparison action and simulated continuation actions onto the same half-pot, pot, and jam menu and additional two-raise cap as Combined.",
            "Replay the registered Part 1 C endpoint, combining forced analysis, the paired public range, and the compact menu. Require stable support at the final two checkpoints, reserve 100 ms, and return the precomputed Teacher action on timeout or invalid range."
        ],
        "lineups_btn_first_chips": lineups,
        "fees": teacher.fees,
        "config": config,
        "teacher_sha256": hex(&teacher.champion_hash),
        "anchor_sha256": hex(&teacher.anchor_hash),
        "student_sha256": hex(&student_hash),
        "student_dataset_sha256": hex(&student.dataset),
        "adaptive_source_sha256": hex(&hash(include_bytes!("zoom8fit_adaptive.rs"))),
        "opponent_source_sha256": hex(&hash(include_bytes!("zoom8fit_audit_behavior.rs"))),
        "attribution_source_sha256": hex(&hash(include_bytes!("zoom8fit_attribution.rs"))),
        "wall_seconds": started.elapsed().as_secs_f64(),
        "illegal_actions": 0,
        "settlement_conservation_failures": 0,
        "overall": paired(&all, |c| &c.all),
        "triggered": paired(&all, |c| &c.triggered),
        "mixed_stacks": paired(&mixed, |c| &c.all),
        "by_pool": by_pool,
        "decision_and_risk_metrics": arms,
        "paired_deck_clusters": cells,
        "paired_interval_method": "95% normal paired cluster intervals, stratified by depth and opponent pool. Six decks and all eight rotations per cluster.",
        "interaction_residual": "Combined gain minus the sum of the three single-input gains. It includes interactions between inputs and any effect of retaining the historical Combined endpoint and its deadline/fallback behavior. The ordinary exact river jam resolver cannot trigger in these raise-available states. The five-arm design does not separate individual higher-order interactions.",
    });
    let mut bytes = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    fs::write(&args.output, bytes).map_err(|e| e.to_string())?;
    println!("Wrote {}", args.output.display());
    Ok(())
}
