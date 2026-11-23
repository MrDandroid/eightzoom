//! Independent paired full-terminal evaluation of pure neural average policies.
//! Frozen baseline implementations are called without alteration.
use super::*;
use crate::blueprint::{History, Policy, Profile};
use serde_json::{json, Value};
use std::io::Write;
use std::time::Duration;

const SEATS: usize = 8;
const CLUSTER_DEALS: u32 = 6;
const DEV_DOMAIN: u64 = 0x6197_b3a8_062f_ce51;
const FINAL_DOMAIN: u64 = 0xac47_091e_6db2_83f5;
const DEAL_DOMAIN: u64 = 0x3a6c_c3e4_d159_8b27;
const POPULATION_DOMAIN: u64 = 0x950e_b62a_7f43_1cd8;
const RANDOM_POLICY_DOMAIN: u64 = 0xf7c1_d7ad_dea9_c930;
const POSITIONS: [&str; SEATS] = ["BTN", "SB", "BB", "UTG", "UTG+1", "LJ", "HJ", "CO"];
const STREETS: [&str; 4] = ["preflop", "flop", "turn", "river"];
const STRENGTH: [&str; 4] = ["[0,.25)", "[.25,.50)", "[.50,.75)", "[.75,1]"];
const HAND_CLASSES: [&str; 4] = ["pairs", "broadway", "suited_other", "offsuit_other"];
const BASELINE_NAMES: [&str; 4] = ["random_legal", "teacher", "student_b", "blueprint_v1"];
const SOURCES: [&str; 6] = [
    "audit_recipes",
    "rank_price_tree",
    "categorical_budget",
    "newparams_practice_npc",
    "unseen_history_regime",
    "frozen_teacher_pool",
];
const TRAIN_DOMAIN: u64 = 0x7e2a_641d_b905_f3c8;

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
enum Phase {
    Dev,
    Final,
}

impl Phase {
    fn design(self) -> (u64, u32) {
        match self {
            Self::Dev => (DEV_DOMAIN, 24),
            Self::Final => (FINAL_DOMAIN, 192),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
enum Ablation {
    #[default]
    None,
    Cards,
    History,
    CardsPostflop,
    HistoryPostflop,
}
impl Ablation {
    fn mask(self, o: &mut crate::neural_multiway::Observation) {
        if matches!(self,Self::CardsPostflop|Self::HistoryPostflop) && o.global[0]>0.5 { return; }
        match self {
            Self::None => (),
            Self::Cards | Self::CardsPostflop => o.cards.fill(0.),
            Self::History | Self::HistoryPostflop => {
                o.history.clear();
                o.global[19] = 0.;
            }
        }
    }
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long, required = true, num_args = 1.., value_delimiter = ',')]
    models: Vec<PathBuf>,
    #[arg(long, default_value = "models/blueprint-v1/seed0-10000.policy")]
    blueprint: PathBuf,
    /// Optional historical neural average policies used as opponent lineups.
    #[arg(long, num_args = 1.., value_delimiter = ',')]
    pool_models: Vec<PathBuf>,
    /// Write the final design and artifact hashes without playing any final games.
    #[arg(long)]
    freeze_only: bool,
    /// Required for final examination: exact previously frozen inputs JSON.
    #[arg(long)]
    freeze: Option<PathBuf>,
    /// Predeclared feasibility/risk criteria, chosen using development power only.
    #[arg(long)]
    criteria: Option<PathBuf>,
    /// Diagnostic only: greedy learned Q head, never the average-policy final arm.
    #[arg(long)]
    best_response: bool,
    /// Development attribution: same weights, masks, and policy random keys.
    #[arg(long, value_enum, default_value = "none")]
    ablation: Ablation,
    /// Development-only held-out visible observations; never used as training labels.
    #[arg(long)]
    probes_output: Option<PathBuf>,
    #[arg(long, default_value_t = 2048, value_parser = clap::value_parser!(u32).range(1..=8192))]
    probe_limit: u32,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, value_enum, default_value = "dev")]
    phase: Phase,
    /// Override the phase deal count for a separate diagnostic.
    #[arg(long, value_parser = clap::value_parser!(u32).range(12..=100_000))]
    deals: Option<u32>,
    /// Off-profile depths are diagnostics using the same 100BB checkpoints.
    #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(50..=300))]
    stack_bb: u32,
    /// Project synthetic opponent raises to the blueprint menu for a development diagnostic.
    #[arg(long)]
    on_menu_opponents: bool,
    #[arg(long, default_value_t = 600, value_parser = clap::value_parser!(u64).range(1..=259200))]
    max_seconds: u64,
}

/// Strict evaluator adapter: only exported neural average inference, never a frozen policy.
struct NeuralPolicy {
    inner: crate::neural_multiway::Checkpoint,
    seed: u64,
    stage: u64,
    br: bool,
    ablation: Ablation,
}
impl NeuralPolicy {
    fn load(path: &Path) -> Result<Self, String> {
        let raw: Value = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        let seed = raw["metadata"]["seed"]
            .as_u64()
            .ok_or("neural checkpoint requires metadata.seed")?;
        let stage = raw["metadata"]["stage"]
            .as_u64()
            .ok_or("neural checkpoint requires metadata.stage")?;
        let inner = crate::neural_multiway::Checkpoint::load(path)?;
        if inner.profile != Profile::default() {
            return Err("neural policy must match frozen 100BB profile".into());
        }
        Ok(Self {
            inner,
            seed,
            stage,
            br: false,
            ablation: Ablation::None,
        })
    }
    fn seed(&self) -> u64 {
        self.seed
    }
    fn completed(&self) -> u64 {
        self.stage
    }
    fn choose(
        &self,
        hand: &Hand,
        history: &[crate::neural_multiway::Event],
        seed: u64,
    ) -> Result<PlayerAction, String> {
        let menu = crate::neural_multiway::menu(&self.inner.profile, hand);
        let mut observation = crate::neural_multiway::observe(&self.inner.profile, hand, history);
        self.ablation.mask(&mut observation);
        let logits = if self.br {
            self.inner.q.forward(&observation)
        } else {
            self.inner.avg.forward(&observation)
        };
        if logits.len() != crate::neural_multiway::ACTIONS
            || logits.iter().any(|v| !v.is_finite())
            || menu.is_empty()
        {
            return Err("neural inference emitted invalid logits or empty legal menu".into());
        }
        let probs = crate::neural_multiway::probabilities(&logits, &menu, self.br, 0.);
        if probs.iter().any(|x| !x.1.is_finite() || x.1 < 0.)
            || (probs.iter().map(|x| x.1).sum::<f32>() - 1.).abs() > 1e-4
        {
            return Err("invalid neural probability normalization".into());
        }
        let mut rng = SmallRng::seed_from_u64(scramble(seed ^ RANDOM_POLICY_DOMAIN));
        let mut ticket = rng.random::<f32>();
        for (id, p) in &probs {
            ticket -= p;
            if ticket <= 0. {
                return menu
                    .iter()
                    .find(|x| x.0 == *id)
                    .map(|x| x.1)
                    .ok_or("illegal neural action id".into());
            }
        }
        // Floating point cumulative rounding chooses the final legal NN category.
        Ok(menu
            .iter()
            .find(|x| x.0 == probs.last().unwrap().0)
            .unwrap()
            .1)
    }
}

struct Checkpoint {
    policy: NeuralPolicy,
    path: PathBuf,
    digest: String,
    name: String,
}

fn describe(hand: &Hand) -> (usize, usize, usize) {
    let street = hand.street() as usize;
    let position = (hand.to_act() + hand.num_players() - hand.button()) % hand.num_players();
    let strength = crate::zoom8policy::continuation_strength(hand);
    let interval = [0.25, 0.5, 0.75]
        .iter()
        .filter(|&&cut| strength >= cut)
        .count();
    (street, position, interval)
}

fn hole_group(hand: &Hand, hero: usize) -> usize {
    let [a, b] = hand.hole(hero);
    let [ra, rb] = [rank(a), rank(b)];
    if ra == rb {
        0
    } else if ra.max(rb) >= 10 && ra.min(rb) >= 8 {
        1
    } else if suit(a) == suit(b) {
        2
    } else {
        3
    }
}

#[derive(Clone, Copy, Default)]
struct Coverage {
    learned: u64,
    unseen: u64,
}

impl Coverage {
    fn record(&mut self, found: bool) {
        self.learned += u64::from(found);
        self.unseen += u64::from(!found);
    }

    fn merge(&mut self, other: Self) {
        self.learned += other.learned;
        self.unseen += other.unseen;
    }

    fn report(self) -> Value {
        let decisions = self.learned + self.unseen;
        json!({
            "decisions": decisions,
            "learned": self.learned,
            "unseen": self.unseen,
            "learned_fraction": (decisions > 0).then(|| self.learned as f64 / decisions as f64),
        })
    }
}

#[derive(Default)]
struct DecisionStats {
    latency: Latency,
    coverage: Coverage,
    streets: [Coverage; 4],
    positions: [Coverage; SEATS],
    strength: [[Coverage; STRENGTH.len()]; STREETS.len()],
    opponent_projection: [u64; 3],
}

impl DecisionStats {
    fn record(&mut self, hand: &Hand, elapsed_ns: u64, found: Option<bool>) {
        self.latency.add(elapsed_ns);
        if let Some(found) = found {
            let (street, position, strength) = describe(hand);
            self.coverage.record(found);
            self.streets[street].record(found);
            self.positions[position].record(found);
            self.strength[street][strength].record(found);
        }
    }

    fn merge(&mut self, other: Self) {
        self.latency.0.extend(other.latency.0);
        self.coverage.merge(other.coverage);
        for (total, part) in self.streets.iter_mut().zip(other.streets) {
            total.merge(part);
        }
        for (total, part) in self.positions.iter_mut().zip(other.positions) {
            total.merge(part);
        }
        for (street, parts) in self.strength.iter_mut().zip(other.strength) {
            for (total, part) in street.iter_mut().zip(parts) {
                total.merge(part);
            }
        }
        for (total, part) in self
            .opponent_projection
            .iter_mut()
            .zip(other.opponent_projection)
        {
            *total += part;
        }
    }

    fn report(self, is_blueprint: bool, stack_bb: u32, on_menu_opponents: bool) -> Value {
        let coverage = is_blueprint.then(|| {
            let by_street: BTreeMap<_, _> = STREETS
                .into_iter()
                .zip(self.streets.map(Coverage::report))
                .collect();
            let by_position: BTreeMap<_, _> = POSITIONS
                .into_iter()
                .zip(self.positions.map(Coverage::report))
                .collect();
            let by_strength_and_street: BTreeMap<_, _> = STREETS
                .into_iter()
                .zip(self.strength)
                .map(|(street, values)| {
                    let counts: BTreeMap<_, _> = STRENGTH
                        .into_iter()
                        .zip(values.map(Coverage::report))
                        .collect();
                    (street, counts)
                })
                .collect();
            json!({
                "overall": self.coverage.report(),
                "by_street": by_street,
                "by_position": by_position,
                "by_strength_and_street": by_strength_and_street,
                "starting_depth_bb": stack_bb,
            })
        });
        let projection = on_menu_opponents.then(|| {
            json!({
                "raise_proposals": self.opponent_projection[0],
                "raises_changed_to_another_size": self.opponent_projection[1],
                "raises_changed_to_check_call": self.opponent_projection[2],
            })
        });
        json!({"latency": self.latency.finish(), "coverage": coverage, "opponent_projection": projection})
    }
}

#[derive(Serialize)]
struct Values {
    hands: u64,
    #[serde(rename = "net_ticks_by_arm")]
    utility: Vec<i64>,
}

impl Values {
    fn new(arms: usize) -> Self {
        Self {
            hands: 0,
            utility: vec![0; arms],
        }
    }

    fn add(&mut self, net: &[i64]) {
        self.hands += 1;
        for (sum, &payoff) in self.utility.iter_mut().zip(net) {
            *sum += payoff;
        }
    }

    fn agrees_with_partition(&self, parts: &[Self]) -> bool {
        self.hands == parts.iter().map(|part| part.hands).sum::<u64>()
            && self.utility.iter().enumerate().all(|(arm, &amount)| {
                amount == parts.iter().map(|part| part.utility[arm]).sum::<i64>()
            })
    }
}

struct Cluster {
    index: u32,
    all: Values,
    street: [Values; 4],
    position: [Values; SEATS],
    hole: [Values; HAND_CLASSES.len()],
}

#[derive(Serialize)]
struct Outcome {
    cluster_index: u32,
    deck_index: u64,
    #[serde(rename = "net_ticks_by_arm")]
    net: Vec<i64>,
    position: usize,
    teacher_streets: u8,
}

struct Played {
    totals: Cluster,
    stats: Vec<DecisionStats>,
    outcomes: Vec<Outcome>,
}

struct Stratum {
    source: usize,
    style: usize,
    clusters: Vec<Cluster>,
    outcomes: Vec<Outcome>,
}

struct ProbeRecorder {
    writer: std::io::BufWriter<fs::File>,
    count: u32,
    limit: u32,
    quota: u32,
    cells: BTreeMap<(usize, usize, usize, bool), u32>,
    seen: std::collections::BTreeSet<String>,
}
impl ProbeRecorder {
    fn capture(
        &mut self,
        source: usize,
        style: usize,
        arm: &str,
        hand: &Hand,
        history: &[crate::neural_multiway::Event],
        profile: &Profile,
        ablation: Ablation,
    ) -> Result<(), String> {
        let cell = (source, style, hand.street() as usize, hand.to_call() > 0);
        if self.count >= self.limit || self.cells.get(&cell).copied().unwrap_or(0) >= self.quota {
            return Ok(());
        }
        let observation = crate::neural_multiway::observe(profile, hand, history);
        let digest = hex(&hash(
            &serde_json::to_vec(&observation).map_err(|e| e.to_string())?,
        ));
        let identity = format!("{source}:{style}:{digest}");
        if !self.seen.insert(identity) {
            return Ok(());
        }
        let row = json!({"format":"zoom8-neural-heldout-observation-v1","purpose":"diagnostic_only_no_targets_no_training","source_index":source,"style":range_data::STYLES[style],"arm":arm,"ablation":ablation,"street":STREETS[hand.street() as usize],"position":POSITIONS[(hand.to_act()+8-hand.button())%8],"facing_bet":hand.to_call()>0,"history_events":history.len(),"observation_sha256":digest,"observation":observation,"legal_action_ids":crate::neural_multiway::menu(profile,hand).iter().map(|x|x.0).collect::<Vec<_>>()});
        serde_json::to_writer(&mut self.writer, &row).map_err(|e| e.to_string())?;
        self.writer.write_all(b"\n").map_err(|e| e.to_string())?;
        self.count += 1;
        *self.cells.entry(cell).or_default() += 1;
        Ok(())
    }
}

struct Game<'a> {
    probes: Option<&'a std::sync::Mutex<ProbeRecorder>>,
    teacher: &'a Teacher<'a>,
    student: &'a model::Model,
    adaptive: &'a adaptive::Config,
    checkpoints: &'a [Checkpoint],
    pools: &'a [Checkpoint],
    blueprint: &'a Policy,
    source: usize,
    population_seed: u64,
    held_populations: &'a [range_data::Population],
    profile: &'a Profile,
    population: &'a range_data::Population,
    prior: &'a opponents::Profile,
    style: usize,
    stacks: [u32; SEATS],
    deadline: Instant,
    on_menu_opponents: bool,
}

fn project_raise(menu: &[PlayerAction], target: u32) -> PlayerAction {
    menu.iter()
        .filter_map(|&action| match action {
            PlayerAction::RaiseTo(amount) => Some(amount),
            _ => None,
        })
        .min_by_key(|&amount| amount.abs_diff(target))
        .map_or(PlayerAction::CheckCall, PlayerAction::RaiseTo)
}

impl Game<'_> {
    fn hand(
        &self,
        mut hand: Hand,
        hero: usize,
        arm: usize,
        seed: u64,
        stats: &mut DecisionStats,
    ) -> Result<Option<(i64, u8)>, String> {
        let mut history = History::default();
        let mut public = league::PublicHistory::default();
        let mut trace = Vec::new();
        let mut ordinals = Ordinals::default();
        let mut reached = 0;
        while !hand.is_terminal() {
            let actor = hand.to_act();
            let key = decision_seed(&hand, &mut ordinals, seed);
            let action = if actor != hero {
                let proposed = match self.source {
                    3 => quality::npc(
                        &hand,
                        &quality::PlayerParameters::generate(
                            self.population_seed,
                            actor as u64,
                            range_data::STYLES[self.style],
                        ),
                        key,
                    ),
                    4 => {
                        let regime =
                            (actor + hand.street() as usize + usize::from(hand.n_raises() > 0)) % 4;
                        if regime == 3 {
                            quality::npc(
                                &hand,
                                &quality::PlayerParameters::generate(
                                    self.population_seed,
                                    actor as u64,
                                    range_data::STYLES[(self.style + 2) % 6],
                                ),
                                key,
                            )
                        } else {
                            self.held_populations[regime].action(
                                &hand,
                                (self.style + actor) % 6,
                                key,
                            )
                        }
                    }
                    5 => {
                        adaptive::decide(
                            adaptive::Policy::Teacher,
                            self.teacher,
                            self.student,
                            self.adaptive,
                            0,
                            &hand,
                            &public,
                            &[],
                            self.prior,
                            key,
                        )
                        .action
                    }
                    s if s >= SOURCES.len() => self.pools[s - SOURCES.len()]
                        .policy
                        .choose(&hand, &trace, key)?,
                    _ => self.population.action(&hand, self.style, key),
                };
                match proposed {
                    PlayerAction::RaiseTo(amount) if self.on_menu_opponents => {
                        if !adaptive::legal(&hand, proposed) {
                            return Err(format!("illegal opponent proposal {proposed:?}, seed {seed:016x}, arm {arm}, Hero seat {hero}, actor {actor}"));
                        }
                        let actual = project_raise(&self.profile.menu(&hand), amount);
                        stats.opponent_projection[0] += 1;
                        match actual {
                            PlayerAction::CheckCall => stats.opponent_projection[2] += 1,
                            _ if proposed != actual => stats.opponent_projection[1] += 1,
                            _ => (),
                        }
                        actual
                    }
                    _ => proposed,
                }
            } else {
                if Instant::now() >= self.deadline {
                    return Ok(None);
                }
                reached |= 1 << hand.street() as usize;
                let start = Instant::now();
                let random = || {
                    let menu = self.profile.menu(&hand);
                    let mut rng = SmallRng::seed_from_u64(scramble(key ^ RANDOM_POLICY_DOMAIN));
                    menu[rng.random_range(0..menu.len())]
                };
                let (action, learned) = match arm {
                    0 => (random(), None),
                    1 | 2 => {
                        let policy = if arm == 1 {
                            adaptive::Policy::Teacher
                        } else {
                            adaptive::Policy::Student
                        };
                        let decision = adaptive::decide(
                            policy,
                            self.teacher,
                            self.student,
                            self.adaptive,
                            0,
                            &hand,
                            &public,
                            &[],
                            self.prior,
                            key,
                        );
                        (decision.action, None)
                    }
                    3 => match self.blueprint.choose(&hand, &history, key) {
                        Some(action) => (action, Some(true)),
                        None => (random(), Some(false)),
                    },
                    _ => (
                        self.checkpoints[arm - BASELINE_NAMES.len()]
                            .policy
                            .choose(&hand, &trace, key)?,
                        Some(true),
                    ),
                };
                stats.record(&hand, elapsed_ns(start), learned);
                if arm >= BASELINE_NAMES.len() {
                    if let Some(probes) = self.probes {
                        probes
                            .lock()
                            .map_err(|_| "probe recorder lock poisoned")?
                            .capture(
                                self.source,
                                self.style,
                                &self.checkpoints[arm - BASELINE_NAMES.len()].name,
                                &hand,
                                &trace,
                                self.profile,
                                self.checkpoints[arm - BASELINE_NAMES.len()].policy.ablation,
                            )?;
                    }
                }
                action
            };
            if !adaptive::legal(&hand, action) {
                return Err(format!("illegal {action:?}, seed {seed:016x}, arm {arm}, Hero seat {hero}, actor {actor}"));
            }
            public.record(&hand, action);
            history.record(self.profile, &hand, action);
            crate::neural_multiway::record(&mut trace, &hand, action)?;
            hand.apply(action);
        }
        let utility = hand.utilities();
        if utility.iter().sum::<i64>() != -(hand.rake_chips() as i64) {
            return Err(format!("cash settlement failed conservation, seed {seed:016x}, arm {arm}, Hero seat {hero}"));
        }
        Ok(Some((utility[hero], reached)))
    }

    fn cluster(&self, key: u64, index: u32) -> Result<Option<Played>, String> {
        let arms = BASELINE_NAMES.len() + self.checkpoints.len();
        let mut totals = Cluster {
            index,
            all: Values::new(arms),
            street: std::array::from_fn(|_| Values::new(arms)),
            position: std::array::from_fn(|_| Values::new(arms)),
            hole: std::array::from_fn(|_| Values::new(arms)),
        };
        let mut stats = (0..arms)
            .map(|_| DecisionStats::default())
            .collect::<Vec<_>>();
        let mut outcomes = Vec::with_capacity(CLUSTER_DEALS as usize * SEATS);
        for deck in 0..CLUSTER_DEALS {
            let deck_index = u64::from(index) * u64::from(CLUSTER_DEALS) + u64::from(deck);
            let deck_seed = scramble(key ^ deck_index);
            let seed = league::policy_seed(deck_seed);
            let hand = initial(deck_seed, self.stacks, self.teacher.fees);
            for hero in 0..SEATS {
                if Instant::now() >= self.deadline {
                    return Ok(None);
                }
                let mut net = vec![0; arms];
                let mut teacher_streets = 0;
                let first = (deck_index as usize + hero) % arms;
                for offset in 0..arms {
                    let arm = (first + offset) % arms;
                    let Some((utility, reached)) =
                        self.hand(hand.clone(), hero, arm, seed, &mut stats[arm])?
                    else {
                        return Ok(None);
                    };
                    net[arm] = utility;
                    if arm == 1 {
                        teacher_streets = reached;
                    }
                }
                totals.all.add(&net);
                totals.position[(hero + SEATS - hand.button()) % SEATS].add(&net);
                totals.hole[hole_group(&hand, hero)].add(&net);
                for (street, values) in totals.street.iter_mut().enumerate() {
                    if teacher_streets & (1 << street) != 0 {
                        values.add(&net);
                    }
                }
                outcomes.push(Outcome {
                    cluster_index: index,
                    deck_index,
                    net,
                    position: (hero + SEATS - hand.button()) % SEATS,
                    teacher_streets,
                });
            }
        }
        if !totals.all.agrees_with_partition(&totals.position)
            || !totals.all.agrees_with_partition(&totals.hole)
        {
            return Err(format!(
                "cash return partition failed conservation in cluster {index}, key {key:016x}"
            ));
        }
        Ok(Some(Played {
            totals,
            stats,
            outcomes,
        }))
    }
}

fn summary(strata: &[&Stratum], names: &[String], select: impl Fn(&Cluster) -> &Values) -> Value {
    let groups: Vec<_> = strata
        .iter()
        .map(|row| row.clusters.iter().map(&select).collect::<Vec<_>>())
        .collect();
    let mut utility = vec![0i64; names.len()];
    let mut hands = 0;
    let mut clusters = 0;
    let mut nonempty = 0;
    for row in groups.iter().flatten() {
        hands += row.hands;
        clusters += 1;
        nonempty += usize::from(row.hands > 0);
        for (total, &net) in utility.iter_mut().zip(&row.utility) {
            *total += net;
        }
    }
    let n = hands as f64;
    let factor = 100. / f64::from(BB);
    let scores: BTreeMap<_, _> = names
        .iter()
        .zip(&utility)
        .map(|(name, &net)| (name, (hands > 0).then(|| net as f64 / n * factor)))
        .collect();
    let estimable = nonempty >= 2 && groups.iter().all(|g| g.len() >= 2);
    let mut contrasts = BTreeMap::new();
    for left in 1..names.len() {
        for right in 0..left {
            let mean = (utility[left] - utility[right]) as f64 / n;
            let half = estimable.then(|| {
                let var = groups
                    .iter()
                    .map(|group| {
                        let k = group.len() as f64;
                        let (sum, sq) = group.iter().fold((0., 0.), |(sum, sq), row| {
                            let r = (row.utility[left] - row.utility[right]) as f64
                                - mean * row.hands as f64;
                            (sum + r, sq + r * r)
                        });
                        (sq - sum * sum / k).max(0.) * k / (k - 1.)
                    })
                    .sum::<f64>();
                1.96 * factor * var.sqrt() / n
            });
            let value = mean * factor;
            contrasts.insert(
                format!("{}_minus_{}", names[left], names[right]),
                json!({
                     "mean": (hands > 0).then_some(value),
                     "lower95": half.map(|h| value - h),
                     "upper95": half.map(|h| value + h),
                }),
            );
        }
    }
    json!({"paired_terminal_hands": hands, "independent_clusters": clusters, "nonempty_clusters": nonempty, "bb100": scores, "paired_bb100": contrasts})
}

fn risk(mut values: Vec<i64>) -> Value {
    values.sort_unstable();
    let count = values.len().div_ceil(10);
    let bb = f64::from(BB);
    json!({
        "terminal_hands": values.len(), "tail_hands": count,
        "cvar10_bb": (count > 0).then(|| values[..count].iter().sum::<i64>() as f64 / (count as f64 * bb)),
        "worst10_bb": (count > 0).then(|| values[..count].iter().sum::<i64>() as f64 / (count as f64 * bb)),
        "worst_hand_bb": values.first().map(|&x| x as f64 / bb),
    })
}

pub(super) fn run(teacher: &Teacher<'_>, args: Args) -> Result<(), String> {
    let (domain, default_deals) = args.phase.design();
    let deals = args.deals.unwrap_or(default_deals);
    let diagnostic_only = args.ablation != Ablation::None
        || args.probes_output.is_some()
        || args.best_response
        || args.on_menu_opponents
        || args.stack_bb != 100
        || (matches!(args.phase, Phase::Dev) && deals != default_deals);
    if deals < 2 * CLUSTER_DEALS || deals % CLUSTER_DEALS != 0 {
        return Err(format!(
            "deals per cell must be a multiple of {CLUSTER_DEALS} with at least two clusters"
        ));
    }
    if matches!(args.phase, Phase::Final) && (args.stack_bb != 100 || deals > 768) {
        return Err("final requires 100BB and at most the preregistered 768 decks per cell; its exact count is bound by the freeze".into());
    }
    if matches!(args.phase, Phase::Final) && args.on_menu_opponents {
        return Err("on-menu opponents are a development diagnostic".into());
    }
    if matches!(args.phase, Phase::Final) && args.best_response {
        return Err(
            "final exam requires exported average policy, not best-response diagnostic".into(),
        );
    }
    if matches!(args.phase, Phase::Final)
        && (args.ablation != Ablation::None || args.probes_output.is_some())
    {
        return Err(
            "ablations and observation probes are development diagnostics, forbidden in final"
                .into(),
        );
    }
    if args
        .probes_output
        .as_ref()
        .is_some_and(|path| path == &args.output || path.exists())
    {
        return Err("probe output must be a new file distinct from report output".into());
    }
    if args.output.exists() {
        return Err(format!("output already exists: {}", args.output.display()));
    }
    if *teacher.fees != Fees::default() {
        return Err(
            "blueprint evaluation requires the frozen 5% capped 5BB, no-flop-no-drop rules".into(),
        );
    }
    let expected = Profile::default();
    let blueprint = Policy::load(&args.blueprint, &expected)?;
    let blueprint_hash = hex(&hash(
        &fs::read(&args.blueprint).map_err(|e| e.to_string())?,
    ));
    let profile_sha256 = hex(&hash(
        &serde_json::to_vec(&expected).map_err(|e| e.to_string())?,
    ));
    let student_path = Path::new("models/zoom8-fast-v1-r3.nrf");
    let (student, student_hash) = model::Model::load(teacher, student_path)?;
    let adaptive = adaptive::Config::default();
    let mut checkpoints = args
        .models
        .into_iter()
        .map(|path| -> Result<Checkpoint, String> {
            let mut policy = NeuralPolicy::load(&path)?;
            policy.br = args.best_response;
            policy.ablation = args.ablation;
            let digest = hex(&hash(&fs::read(&path).map_err(|e| e.to_string())?));
            let name = format!(
                "{}{}_seed{}",
                if args.best_response { "nnbr_" } else { "nn_" },
                policy.completed(),
                policy.seed()
            );
            Ok(Checkpoint {
                policy,
                path,
                digest,
                name,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    checkpoints.sort_by_key(|c| (c.policy.completed(), c.policy.seed()));
    if checkpoints.windows(2).any(|c| c[0].name == c[1].name) {
        return Err("duplicate neural checkpoint seed and completed stage".into());
    }
    let names: Vec<_> = BASELINE_NAMES
        .map(str::to_owned)
        .into_iter()
        .chain(checkpoints.iter().map(|c| c.name.clone()))
        .collect();
    let pools = args
        .pool_models
        .iter()
        .map(|path| -> Result<Checkpoint, String> {
            let policy = NeuralPolicy::load(path)?;
            Ok(Checkpoint {
                name: format!("historical_nn_{}_seed{}", policy.completed(), policy.seed()),
                digest: hex(&hash(&fs::read(path).map_err(|e| e.to_string())?)),
                path: path.clone(),
                policy,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let arms = names.len();
    let started = Instant::now();
    let deadline = started
        .checked_add(Duration::from_secs(args.max_seconds))
        .ok_or("invalid evaluation deadline")?;
    let cpu_before = cpu_us();
    let sources: Vec<String> = SOURCES
        .into_iter()
        .map(str::to_owned)
        .chain(pools.iter().map(|p| p.name.clone()))
        .collect();
    let styles = range_data::STYLES;
    let stacks = [args.stack_bb * BB; SEATS];
    let seeds: Vec<u64> = (0..sources.len())
        .map(|s| scramble(domain ^ POPULATION_DOMAIN ^ s as u64))
        .collect();
    let criteria: Option<Value> = args
        .criteria
        .as_ref()
        .map(|path| -> Result<Value, String> {
            let value: Value = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            for name in ["max_cvar10_drop_bb", "max_source_loss_bb100"] {
                if value[name]
                    .as_f64()
                    .filter(|x| x.is_finite() && *x >= 0.)
                    .is_none()
                {
                    return Err(format!("invalid predeclared risk criterion {name}"));
                }
            }
            if value["development_report_sha256"]
                .as_str()
                .filter(|x| x.len() == 64)
                .is_none()
            {
                return Err("criteria require development_report_sha256".into());
            }
            Ok(value)
        })
        .transpose()?;
    let mut inputs = json!({
        "criteria": criteria,
        "network": if args.best_response {"best_response_diagnostic"} else {"average"},
        "phase": format!("{:?}", args.phase).to_lowercase(),
        "deck_domain": format!("{domain:016x}"),
        "deal_seed_domain": format!("{DEAL_DOMAIN:016x}"),
        "population_seed_domain": format!("{POPULATION_DOMAIN:016x}"),
        "population_seeds": seeds.iter().map(|s| format!("{s:016x}")).collect::<Vec<_>>(),
        "on_menu_opponents": args.on_menu_opponents,
        "deals_per_cell": deals,
        "cluster_deals": CLUSTER_DEALS,
        "stack_bb": args.stack_bb,
        "stacks_btn_first_ticks": stacks,
        "arm_order": names,
        "seat_order": POSITIONS,
        "hand_class_order": HAND_CLASSES,
        "source_order": sources,
        "style_order": styles,
        "fees": teacher.fees,
        "blueprint_profile": expected,
        "blueprint_v1_sha256": blueprint_hash,
        "training_seed_domain": format!("{TRAIN_DOMAIN:016x}"),
        "newparams_mechanism": "Frozen practice-quality NPC mechanism with independently generated parameters; shared generic rank/price utilities and response tree remain disclosed. This pressure-test source is not a strategy oracle and is excluded from the mandatory original-three-source evidence subset. Pure neural selfplay training never calls any evaluation population.",
        "historical_pools": pools.iter().map(|c| json!({"arm": c.name,"path":c.path,"sha256":c.digest})).collect::<Vec<_>>(),
        "blueprint_profile_sha256": profile_sha256,
        "student_sha256": hex(&student_hash),
        "teacher_sha256": hex(&teacher.champion_hash),
        "anchor_sha256": hex(&teacher.anchor_hash),
        "opponent_source_sha256": hex(&hash(include_bytes!("zoom8fit_range_data.rs"))),
        "newparams_npc_source_sha256": hex(&hash(include_bytes!("zoom8fit_quality.rs"))),
        "neural_inference_source_sha256": hex(&hash(include_bytes!("neural_multiway.rs"))),
        "benchmark_source_sha256": hex(&hash(include_bytes!("zoom8fit_neural_eval.rs"))),
        "cap_seconds": args.max_seconds,
        "checkpoints": checkpoints.iter().map(|c| json!({
            "arm": c.name, "path": c.path, "sha256": c.digest,
            "seed": c.policy.seed(), "stage_collected_decision_transitions": c.policy.completed(),
        })).collect::<Vec<_>>(),
    });
    inputs["ablation"] = json!(args.ablation);
    inputs["probe_configuration"] =
        json!({"enabled":args.probes_output.is_some(),"limit":args.probe_limit});
    inputs["executable_sha256"] = json!(hex(&hash(
        &fs::read(std::env::current_exe().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?
    )));
    inputs["engine_source_sha256"] = json!(hex(&hash(include_bytes!("engine.rs"))));
    let inputs_sha256 = hex(&hash(
        &serde_json::to_vec(&inputs).map_err(|e| e.to_string())?,
    ));
    if args.freeze_only {
        if !matches!(args.phase, Phase::Final) || diagnostic_only || criteria.is_none() {
            return Err(
                "freeze-only requires standard final design and development-derived criteria"
                    .into(),
            );
        }
        write_new(
            &args.output,
            &json!({"format":"zoom8-neural-final-freeze-v1", "inputs":inputs, "inputs_sha256":inputs_sha256, "final_games_played":0}),
        )?;
        return Ok(());
    }
    if matches!(args.phase, Phase::Final) {
        let path = args.freeze.as_ref().ok_or("final requires a preexisting --freeze; create --freeze-only before examining final results")?;
        let frozen: Value = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        if frozen["inputs_sha256"] != inputs_sha256
            || frozen["inputs"] != inputs
            || criteria.is_none()
        {
            return Err("final inputs differ from frozen protocol/artifact hashes/criteria".into());
        }
    }
    let probes = args
        .probes_output
        .as_ref()
        .map(|path| -> Result<_, String> {
            Ok(std::sync::Mutex::new(ProbeRecorder {
                writer: std::io::BufWriter::new(
                    fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(path)
                        .map_err(|e| e.to_string())?,
                ),
                count: 0,
                limit: args.probe_limit,
                quota: args
                    .probe_limit
                    .div_ceil((sources.len() * styles.len() * 4 * 2) as u32),
                cells: BTreeMap::new(),
                seen: std::collections::BTreeSet::new(),
            }))
        })
        .transpose()?;
    let populations: Vec<_> = (0..sources.len())
        .map(|s| {
            range_data::Population::new(
                if s < 3 {
                    s
                } else if s == 3 {
                    1
                } else {
                    0
                },
                seeds[s],
                teacher.fees,
            )
        })
        .collect();
    let held_populations: Vec<_> = (0..3)
        .map(|s| {
            range_data::Population::new(
                s,
                scramble(domain ^ 0x86d9_1234_78ba_f0e1 ^ s as u64),
                teacher.fees,
            )
        })
        .collect();
    let priors: Vec<Vec<_>> = populations
        .iter()
        .map(|p| (0..styles.len()).map(|s| p.profile(s)).collect())
        .collect();
    let mut strata: Vec<_> = (0..sources.len())
        .flat_map(|source| {
            (0..styles.len()).map(move |style| Stratum {
                source,
                style,
                clusters: Vec::new(),
                outcomes: Vec::new(),
            })
        })
        .collect();
    let mut stats: Vec<_> = (0..arms).map(|_| DecisionStats::default()).collect();
    let mut tails: Vec<Vec<i64>> = vec![Vec::new(); arms];
    let planned = deals / CLUSTER_DEALS;
    let planned_clusters = u64::from(planned) * strata.len() as u64;
    let mut completed = 0;
    let mut next_log = Duration::ZERO;
    for idx in 0..planned {
        if Instant::now() >= deadline {
            break;
        }
        let results = strata
            .par_iter()
            .map(|row| {
                Game {
                    probes: probes.as_ref(),
                    teacher,
                    student: &student,
                    adaptive: &adaptive,
                    checkpoints: &checkpoints,
                    pools: &pools,
                    blueprint: &blueprint,
                    source: row.source,
                    population_seed: seeds[row.source],
                    held_populations: &held_populations,
                    profile: &expected,
                    population: &populations[row.source],
                    prior: &priors[row.source][row.style],
                    style: row.style,
                    stacks,
                    deadline,
                    on_menu_opponents: args.on_menu_opponents,
                }
                .cluster(
                    domain ^ DEAL_DOMAIN ^ ((row.source as u64) << 48) ^ ((row.style as u64) << 40),
                    idx,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (row, result) in strata.iter_mut().zip(results) {
            let Some(result) = result else {
                continue;
            };
            row.clusters.push(result.totals);
            completed += 1;
            for (total, part) in stats.iter_mut().zip(result.stats) {
                total.merge(part);
            }
            for outcome in result.outcomes {
                for (tail, &value) in tails.iter_mut().zip(&outcome.net) {
                    tail.push(value);
                }
                row.outcomes.push(outcome);
            }
        }
        let elapsed = started.elapsed();
        if elapsed >= next_log {
            eprintln!(
                "Neural {:?}: {completed}/{planned_clusters} clusters in {:.1}s",
                args.phase,
                elapsed.as_secs_f64()
            );
            next_log = elapsed + Duration::from_secs(20);
        }
    }
    let probe_summary = if let Some(probes) = &probes {
        let mut recorder = probes.lock().map_err(|_| "probe recorder lock poisoned")?;
        recorder.writer.flush().map_err(|e| e.to_string())?;
        json!({"path":args.probes_output,"count":recorder.count,"limit":recorder.limit,"per_source_style_street_facing_quota":recorder.quota,"coverage":recorder.cells.iter().map(|(&(source,style,street,facing),&count)|json!({"source":sources[source],"style":styles[style],"street":STREETS[street],"facing_bet":facing,"count":count})).collect::<Vec<_>>(),"sha256":hex(&hash(&fs::read(args.probes_output.as_ref().unwrap()).map_err(|e|e.to_string())?)),"selection":"Bounded deduplicated observations from completed or deadline-interrupted development trajectories; quota balances source/style/street/facing. Parallel arrival order can vary; probes do not alter policy random keys. Not used to train."})
    } else {
        Value::Null
    };
    let wall = started.elapsed().as_secs_f64();
    let all: Vec<_> = strata.iter().collect();
    let overall = summary(&all, &names, |c| &c.all);
    let original_sources: Vec<_> = strata.iter().filter(|row| row.source < 3).collect();
    let original_three = summary(&original_sources, &names, |c| &c.all);
    let completed_standard_design = !diagnostic_only && completed == planned_clusters;
    let stage_progression: Vec<_> = checkpoints
        .iter()
        .enumerate()
        .filter_map(|(i, checkpoint)| {
            let previous = checkpoints[..i]
                .iter()
                .rfind(|c| c.policy.seed() == checkpoint.policy.seed())?;
            let key = format!("{}_minus_{}", checkpoint.name, previous.name);
            let interval = &overall["paired_bb100"][key];
            Some(json!({
                "previous": previous.name,
                "checkpoint": checkpoint.name,
                "incremental_bb100": interval,
                "lower95_above_zero": interval["lower95"].as_f64().filter(|_| completed_standard_design).map(|v| v > 0.),
            }))
        })
        .collect();
    let by_source: BTreeMap<_, _> = sources
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let rows: Vec<_> = strata.iter().filter(|r| r.source == i).collect();
            (name.clone(), summary(&rows, &names, |c| &c.all))
        })
        .collect();
    let by_style: BTreeMap<_, _> = styles
        .iter()
        .enumerate()
        .map(|(i, &name)| {
            let rows: Vec<_> = strata.iter().filter(|r| r.style == i).collect();
            (name, summary(&rows, &names, |c| &c.all))
        })
        .collect();
    let by_street: BTreeMap<_, _> = STREETS
        .into_iter()
        .enumerate()
        .map(|(street, name)| (name, summary(&all, &names, |c| &c.street[street])))
        .collect();
    let by_position: BTreeMap<_, _> = POSITIONS
        .into_iter()
        .enumerate()
        .map(|(position, name)| (name, summary(&all, &names, |c| &c.position[position])))
        .collect();
    let by_hand_class: BTreeMap<_, _> = HAND_CLASSES
        .into_iter()
        .enumerate()
        .map(|(class, name)| (name, summary(&all, &names, |c| &c.hole[class])))
        .collect();
    let policies: BTreeMap<_, _> = names.iter().zip(stats).zip(tails.iter()).enumerate().map(|(i, ((name, stats), payoff))| {
        let query_count = stats.latency.0.len();
        (name, json!({"query_count":query_count,"teacher_fallbacks":(i>=BASELINE_NAMES.len()).then_some(0),"random_fallbacks":(i>=BASELINE_NAMES.len()).then_some(0),"decision": stats.report(i >= 3, args.stack_bb, args.on_menu_opponents), "terminal_risk": risk(payoff.clone())}))
    }).collect();
    let cluster_rows: Vec<_> = strata.iter().map(|row| json!({
        "source": sources[row.source], "style": styles[row.style],
        "cluster_indices": row.clusters.iter().map(|c| c.index).collect::<Vec<_>>(),
        "terminal_outcomes": row.outcomes,
        "all_net_ticks_by_arm": row.clusters.iter().map(|c| &c.all.utility).collect::<Vec<_>>(),
        "by_position": row.clusters.iter().map(|c| &c.position).collect::<Vec<_>>(),
        "by_hand_class": row.clusters.iter().map(|c| &c.hole).collect::<Vec<_>>(),
    })).collect();
    let hero_hands = completed * u64::from(CLUSTER_DEALS) * SEATS as u64;
    let report = json!({
        "format": "zoom8-neural-independent-evaluation-v1",
        "diagnostic_only": diagnostic_only,
        "ablation": args.ablation,
        "observation_probes":probe_summary,
        "generalization_attribution":"Coverage and nonuniform network outputs alone do not establish useful strategic generalization. Same-checkpoint none/cards/history development runs use identical deck/population/policy keys and arm order; match raw source/style/cluster/deck/position rows to estimate full-terminal paired ablation effects. Cards masks only the visible card channel; history removes sequence tokens and history-length scalar while retaining current public state and legal menu.",
        "inputs": inputs,
        "inputs_sha256": inputs_sha256,
        "completed": completed == planned_clusters,
        "completed_clusters": completed,
        "planned_clusters": planned_clusters,
        "hero_hands": hero_hands,
        "decks": completed * u64::from(CLUSTER_DEALS),
        "illegal_actions": 0,
        "settlement_conservation_failures": 0,
        "overall": overall,
        "mandatory_original_three_sources": original_three,
        "formal_acceptance": acceptance(&overall, &original_three, &names, &checkpoints, &tails, &by_source, &criteria, completed_standard_design && matches!(args.phase, Phase::Final)),
        "same_seed_stage_progression": stage_progression,
        "by_source": by_source,
        "terminal_risk_by_source": sources.iter().enumerate().map(|(source,name)| (name.clone(),risk_rows(&strata,&names,|r,_|r.source==source))).collect::<BTreeMap<_,_>>(),
        "terminal_risk_by_style": styles.iter().enumerate().map(|(style,name)| (*name,risk_rows(&strata,&names,|r,_|r.style==style))).collect::<BTreeMap<_,_>>(),
        "terminal_risk_by_position": POSITIONS.iter().enumerate().map(|(position,name)| (*name,risk_rows(&strata,&names,|_,o|o.position==position))).collect::<BTreeMap<_,_>>(),
        "terminal_risk_by_street_teacher_reached": STREETS.iter().enumerate().map(|(street,name)| (*name,risk_rows(&strata,&names,|_,o|o.teacher_streets & (1<<street)!=0))).collect::<BTreeMap<_,_>>(),
        "by_style": by_style,
        "by_position": by_position,
        "by_hand_class": by_hand_class,
        "hand_class_definition": "Matched whole-hand classes from the initial Hero cards, in order: pocket pairs; unpaired hands with high card Q or higher and low card T or higher; other suited hands; other offsuit hands.",
        "by_street_teacher_reached": by_street,
        "policies": policies,
        "paired_deck_clusters": cluster_rows,
        "throughput": {
            "wall_seconds": wall,
            "windows_process_cpu_seconds": cpu_before.zip(cpu_us()).map(|(before, after)| after.saturating_sub(before) as f64 / 1e6),
            "peak_process_memory_bytes": peak_memory(),
            "measured_clusters_per_second": completed as f64 / wall,
            "measured_hero_hands_per_second": hero_hands as f64 / wall,
        },
        "coverage_definition": "Neural arms always run exported average-network inference with legal masking. Inference errors abort; no Teacher or random fallback. Frozen Blueprint V1 alone retains its documented missing-row uniform-menu fallback. Strength bands use own-card heuristic only for reporting.",
        "neural_teacher_fallbacks": 0,
        "neural_random_fallbacks": 0,
        "off_menu": if args.on_menu_opponents {
            "Development diagnostic. All arms keep the same random keys and project each opponent raise to the nearest available concrete blueprint raise, using check/call if none exists. The engine settles the projected action."
        } else {
            "The engine applies observed bets at their actual amounts. Blueprint history maps outside raises to the nearest available abstract raise or records the out-of-tree marker when no abstract raise is available."
        },
        "scope": "Independent synthetic cash-game opponents, regular frozen Teacher opponent pool, and explicitly supplied historical neural pools. Each cluster has six shuffled decks and all eight paired Hero rotations. Every arm settles full terminal utility under identical fees.",
        "intervals": "Two-sided 95% normal intervals use paired cluster residuals stratified by source and opponent style. Street cohorts contain terminal payoffs for hands whose Teacher reached that street.",
    });
    write_new(&args.output, &report)?;
    println!("Wrote {}", args.output.display());
    Ok(())
}

fn write_new(path: &Path, report: &Value) -> Result<(), String> {
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    serde_json::to_writer_pretty(&mut output, &report).map_err(|e| e.to_string())?;
    output.write_all(b"\n").map_err(|e| e.to_string())?;
    Ok(())
}

/// Feasibility criteria are declared using development data, never tuned to final.
fn acceptance(
    overall: &Value,
    independent: &Value,
    names: &[String],
    models: &[Checkpoint],
    tails: &[Vec<i64>],
    by_source: &BTreeMap<String, Value>,
    criteria: &Option<Value>,
    eligible: bool,
) -> Value {
    let rows: Vec<_> = models.iter().enumerate().map(|(i,c)| {
        let arm = i + BASELINE_NAMES.len();
        let previous = models[..i].iter().rposition(|p| p.policy.seed() == c.policy.seed());
        let lcb = |v:&Value,right:usize| v["paired_bb100"][format!("{}_minus_{}", names[arm], names[right])]["lower95"].as_f64();
        let positive_random = lcb(overall,0).map(|x| x > 0.);
        let independent_random = lcb(independent,0).map(|x| x > 0.);
        let historical = previous.and_then(|j| lcb(overall,j+BASELINE_NAMES.len())).map(|x| x > 0.);
        let cvar = risk(tails[arm].clone())["cvar10_bb"].as_f64();
        let previous_cvar = previous.and_then(|j| risk(tails[j+BASELINE_NAMES.len()].clone())["cvar10_bb"].as_f64());
        let risk_ok = criteria.as_ref().and_then(|v|v["max_cvar10_drop_bb"].as_f64()).zip(cvar.zip(previous_cvar)).map(|(limit,(now,old))|now-old >= -limit);
        let source_limit = criteria.as_ref().and_then(|v|v["max_source_loss_bb100"].as_f64());
        let source_gate = previous.zip(source_limit).map(|(j,limit)| by_source.values().all(|v| lcb(v,j+BASELINE_NAMES.len()).map(|x|x >= -limit)==Some(true)));
        json!({"arm":c.name,"source_noninferiority":source_gate,"positive_vs_random":positive_random,"positive_vs_random_original_three":independent_random,"positive_vs_prior_same_seed_stage":historical,"cvar_noninferiority":risk_ok,"feasibility_pass":eligible.then_some(positive_random==Some(true)&&independent_random==Some(true)&&historical==Some(true)&&risk_ok==Some(true)&&source_gate==Some(true))})
    }).collect();
    let passing_seeds: std::collections::BTreeSet<_> = models
        .iter()
        .zip(&rows)
        .enumerate()
        .filter(|(i, (m, r))| {
            r["feasibility_pass"] == true
                && !models[i + 1..]
                    .iter()
                    .any(|later| later.policy.seed() == m.policy.seed())
        })
        .map(|(_, (m, _))| m.policy.seed())
        .collect();
    json!({"eligible_final":eligible,"repeatability_pass":eligible.then_some(passing_seeds.len()>=2),"passing_training_seeds":passing_seeds,"per_checkpoint":rows,"repeatability_requires":"At least two independent training seeds must satisfy every checkpoint gate. Teacher/Student/Blueprint differences remain descriptive; no +3BB/100 practical-policy claim is implied."})
}

fn risk_rows(
    strata: &[Stratum],
    names: &[String],
    select: impl Fn(&Stratum, &Outcome) -> bool,
) -> Value {
    let mut tails = vec![Vec::new(); names.len()];
    for row in strata {
        for outcome in &row.outcomes {
            if select(row, outcome) {
                for (tail, &value) in tails.iter_mut().zip(&outcome.net) {
                    tail.push(value);
                }
            }
        }
    }
    json!(names
        .iter()
        .zip(tails)
        .map(|(name, payoffs)| (name.clone(), risk(payoffs)))
        .collect::<BTreeMap<_, _>>())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cluster(index: u32, net: [i64; 2]) -> Cluster {
        let mut all = Values::new(2);
        all.add(&net);
        Cluster {
            index,
            all,
            street: std::array::from_fn(|_| Values::new(2)),
            position: std::array::from_fn(|_| Values::new(2)),
            hole: std::array::from_fn(|_| Values::new(2)),
        }
    }
    #[test]
    fn diagnostic_masks_remove_only_declared_channels() {
        let profile = Profile::default();
        let hand = profile.deal(fresh_deck(), 0);
        let original = crate::neural_multiway::observe(&profile, &hand, &[]);
        let mut cards = original.clone();
        Ablation::Cards.mask(&mut cards);
        assert!(cards.cards.iter().all(|&x| x == 0.));
        assert_eq!(cards.global, original.global);
        assert_eq!(cards.seats, original.seats);
        let mut history = original.clone();
        history.history = vec![vec![1.; 20]];
        history.global[19] = 1.;
        let legal = history.global[20..].to_vec();
        Ablation::History.mask(&mut history);
        assert!(history.history.is_empty());
        assert_eq!(history.global[19], 0.);
        assert_eq!(history.cards, original.cards);
        assert_eq!(&history.global[20..], legal.as_slice());
        let mut normal = original.clone();
        Ablation::None.mask(&mut normal);
        assert_eq!(normal, original);
    }

    #[test]
    fn postflop_ablation_preserves_preflop_decisions_and_masks_later_inputs() {
        let mut original=crate::neural_multiway::Observation {
            cards:vec![1.;208],seats:vec![1.;176],global:vec![0.;46],history:vec![vec![1.;20]],
        };
        original.global[0]=1.;original.global[19]=1.;original.global[20]=1.;
        for ablation in [Ablation::CardsPostflop,Ablation::HistoryPostflop] {
            let mut preflop=original.clone();ablation.mask(&mut preflop);assert_eq!(preflop,original);
        }
        original.global[0]=0.;original.global[1]=1.;
        let mut cards=original.clone();Ablation::CardsPostflop.mask(&mut cards);
        assert!(cards.cards.iter().all(|x|*x==0.));assert_eq!(cards.global,original.global);
        let mut history=original.clone();Ablation::HistoryPostflop.mask(&mut history);
        assert!(history.history.is_empty());assert_eq!(history.global[19],0.);
        assert_eq!(&history.global[20..],&original.global[20..]);assert_eq!(history.cards,original.cards);
    }

    #[test]
    fn clustered_paired_interval_keeps_matching_and_bb_units() {
        let a = Stratum {
            source: 0,
            style: 0,
            clusters: vec![cluster(0, [100, 300]), cluster(1, [-400, -200])],
            outcomes: vec![],
        };
        let b = Stratum {
            source: 1,
            style: 0,
            clusters: vec![cluster(0, [900, 1100]), cluster(1, [-1200, -1000])],
            outcomes: vec![],
        };
        let result = summary(&[&a, &b], &["random".into(), "nn".into()], |c| &c.all);
        let pair = &result["paired_bb100"]["nn_minus_random"];
        assert_eq!(pair["mean"], 100.);
        assert_eq!(pair["lower95"], 100.);
        assert_eq!(pair["upper95"], 100.);
        assert_eq!(result["independent_clusters"], 4);
    }
    #[test]
    fn insufficient_clusters_cannot_create_pass_interval() {
        let a = Stratum {
            source: 0,
            style: 0,
            clusters: vec![cluster(0, [0, 200])],
            outcomes: vec![],
        };
        let result = summary(&[&a], &["random".into(), "nn".into()], |c| &c.all);
        assert!(result["paired_bb100"]["nn_minus_random"]["lower95"].is_null());
    }
    #[test]
    fn terminal_risk_bottom_tenth_is_in_bb() {
        let mut outcomes = vec![200; 20];
        outcomes[0] = -20000;
        outcomes[1] = -10000;
        let r = risk(outcomes);
        assert_eq!(r["tail_hands"], 2);
        assert_eq!(r["cvar10_bb"], -75.);
        assert_eq!(r["worst_hand_bb"], -100.);
        assert!(risk(vec![])["cvar10_bb"].is_null());
    }
    #[test]
    fn domains_do_not_reuse_blueprint_or_training_exam_seeds() {
        assert_ne!(DEV_DOMAIN, FINAL_DOMAIN);
        assert_ne!(TRAIN_DOMAIN, FINAL_DOMAIN);
        assert_ne!(TRAIN_DOMAIN, DEV_DOMAIN);
        assert_ne!(DEV_DOMAIN, 0x2250_a739_841c_ef0d);
        assert_ne!(FINAL_DOMAIN, 0xd3c1_6e40_791b_5a22);
    }
}
