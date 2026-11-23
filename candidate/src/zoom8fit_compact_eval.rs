//! Compact pilot raw-regret snapshots and whole-hand timestamp mixtures.
//! Fresh evaluation namespaces are independent of the earlier blueprint experiment.
use super::*;
use crate::blueprint::{History, Profile};
use crate::blueprint::compact::{Policy, select_timestamp, validate_snapshot_identities};
use serde_json::{json, Value};
use std::io::Write;
use std::time::Duration;

const SEATS: usize = 8;
const CLUSTER_DEALS: u32 = 6;
const DEV_DOMAIN: u64 = 0x8ca4_217e_9d33_b2f4;
const FINAL_DOMAIN: u64 = 0xd659_19e8_331c_8501;
const DEAL_DOMAIN: u64 = 0x2f44_5be3_0778_2fe1;
const POPULATION_DOMAIN: u64 = 0xbbf8_e9a0_8ae8_a647;
const RANDOM_POLICY_DOMAIN: u64 = 0xf7c1_d7ad_dea9_c930;
const POSITIONS: [&str; SEATS] = ["BTN", "SB", "BB", "UTG", "UTG+1", "LJ", "HJ", "CO"];
const STREETS: [&str; 4] = ["preflop", "flop", "turn", "river"];
const STRENGTH: [&str; 4] = ["[0,.25)", "[.25,.50)", "[.50,.75)", "[.75,1]"];
const HAND_CLASSES: [&str; 4] = ["pairs", "broadway", "suited_other", "offsuit_other"];
const BASELINE_NAMES: [&str; 3] = ["random_legal", "teacher", "constant_fold"];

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

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long, required = true, num_args = 1.., value_delimiter = ',')]
    models: Vec<PathBuf>,
    #[arg(long)]
    include_mixtures: bool,
    /// Frozen power-selected formal deal count and authorized model hashes.
    #[arg(long)]
    final_plan: Option<PathBuf>,
    #[arg(long)]
    output: PathBuf,
    #[arg(long, value_enum, default_value = "dev")]
    phase: Phase,
    /// Formal counts must match the frozen power plan; dev overrides are diagnostics.
    #[arg(long, value_parser = clap::value_parser!(u32).range(12..=100_000))]
    deals: Option<u32>,
    /// Off-profile depths are diagnostics using the same 100BB checkpoints.
    #[arg(long, default_value_t = 100, value_parser = clap::value_parser!(u32).range(50..=300))]
    stack_bb: u32,
    /// Project synthetic opponent raises to the blueprint menu for a development diagnostic.
    #[arg(long)]
    on_menu_opponents: bool,
    #[arg(long, default_value_t = 600, value_parser = clap::value_parser!(u64).range(1..=7200))]
    max_seconds: u64,
}

struct Checkpoint {
    policy: Policy,
    members: Vec<usize>,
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
    snapshot_selection_counts: BTreeMap<String,u64>,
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
        for (name,count) in other.snapshot_selection_counts { *self.snapshot_selection_counts.entry(name).or_default()+=count; }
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
        json!({"latency": self.latency.finish(), "coverage": coverage, "opponent_projection": projection,"snapshot_selection_counts":self.snapshot_selection_counts})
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

fn record_mask_cohorts<const N:usize>(rows:&mut [Values;N],mask:u16,net:&[i64]) {
    for (index,row) in rows.iter_mut().enumerate() {
        if mask & (1u16 << index)!=0 { row.add(net); }
    }
}

struct Cluster {
    index: u32,
    all: Values,
    street: [Values; 4],
    live: [Values; 9],
    teacher_live_masks: Vec<u16>,
    teacher_street_masks: Vec<u8>,
    position: [Values; SEATS],
    hole: [Values; HAND_CLASSES.len()],
    terminal_outcomes: Vec<Vec<i64>>,
}

struct Played {
    totals: Cluster,
    stats: Vec<DecisionStats>,
    outcomes: Vec<Vec<i64>>,
}

struct Stratum {
    source: usize,
    style: usize,
    clusters: Vec<Cluster>,
}

struct Game<'a> {
    teacher: &'a Teacher<'a>,
    student: &'a model::Model,
    adaptive: &'a adaptive::Config,
    checkpoints: &'a [Checkpoint],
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
    ) -> Result<Option<(i64, u8, u16)>, String> {
        // Select a snapshot exactly once per seat and whole hand.
        let selected = if arm >= BASELINE_NAMES.len() {
            let checkpoint=&self.checkpoints[arm-BASELINE_NAMES.len()];
            if checkpoint.members.is_empty() { Some(arm-BASELINE_NAMES.len()) } else {
                let stages:Vec<_>=checkpoint.members.iter().map(|&i|self.checkpoints[i].policy.completed()).collect();
                Some(checkpoint.members[select_timestamp(&stages, scramble(seed ^ hero as u64 ^ 0x58bf769a))?])
            }
        } else {None};
        if let Some(index)=selected { *stats.snapshot_selection_counts.entry(self.checkpoints[index].name.clone()).or_default()+=1; }
        let mut history = History::default();
        let mut public = league::PublicHistory::default();
        let mut ordinals = Ordinals::default();
        let mut reached = 0;
        let mut reached_live=0u16;
        while !hand.is_terminal() {
            let actor = hand.to_act();
            let key = decision_seed(&hand, &mut ordinals, seed);
            let action = if actor != hero {
                let proposed = self.population.action(&hand, self.style, key);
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
                if !hand.board().is_empty() {
                    let live=(0..SEATS).filter(|&seat|!hand.folded(seat)).count();
                    reached_live |= 1u16 << live;
                }
                let start = Instant::now();
                let random = || {
                    let menu = self.profile.menu(&hand);
                    let mut rng = SmallRng::seed_from_u64(scramble(key ^ RANDOM_POLICY_DOMAIN));
                    menu[rng.random_range(0..menu.len())]
                };
                let (action, learned) = match arm {
                    0 => (random(), None),
                    2 => (if hand.can_check() { PlayerAction::CheckCall } else { PlayerAction::Fold }, None),
                    1 => {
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
                    _ => match self.checkpoints[selected.expect("snapshot selected at hand start")]
                        .policy
                        .choose(&hand, &history, key)
                    {
                        Some(action) => (action, Some(true)),
                        None => (random(), Some(false)),
                    },
                };
                stats.record(&hand, elapsed_ns(start), learned);
                action
            };
            if !adaptive::legal(&hand, action) {
                return Err(format!("illegal {action:?}, seed {seed:016x}, arm {arm}, Hero seat {hero}, actor {actor}"));
            }
            match arm {
                1 | 2 => public.record(&hand, action),
                0 => (),
                _ => history.record(self.profile, &hand, action),
            }
            hand.apply(action);
        }
        let utility = hand.utilities();
        if utility.iter().sum::<i64>() != -(hand.rake_chips() as i64) {
            return Err(format!("cash settlement failed conservation, seed {seed:016x}, arm {arm}, Hero seat {hero}"));
        }
        Ok(Some((utility[hero], reached, reached_live)))
    }

    fn cluster(&self, key: u64, index: u32) -> Result<Option<Played>, String> {
        let arms = BASELINE_NAMES.len() + self.checkpoints.len();
        let mut totals = Cluster {
            index,
            all: Values::new(arms),
            street: std::array::from_fn(|_| Values::new(arms)),
            live: std::array::from_fn(|_| Values::new(arms)),
            teacher_live_masks:Vec::new(),
            teacher_street_masks:Vec::new(),
            position: std::array::from_fn(|_| Values::new(arms)),
            hole: std::array::from_fn(|_| Values::new(arms)),
            terminal_outcomes:Vec::new(),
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
                let mut teacher_live=0;
                let first = (deck_index as usize + hero) % arms;
                for offset in 0..arms {
                    let arm = (first + offset) % arms;
                    let Some((utility, reached, reached_live)) =
                        self.hand(hand.clone(), hero, arm, seed, &mut stats[arm])?
                    else {
                        return Ok(None);
                    };
                    net[arm] = utility;
                    if arm == 1 {
                        teacher_streets = reached;
                        teacher_live = reached_live;
                    }
                }
                totals.all.add(&net);
                totals.position[(hero + SEATS - hand.button()) % SEATS].add(&net);
                totals.hole[hole_group(&hand, hero)].add(&net);
                record_mask_cohorts(&mut totals.street,u16::from(teacher_streets),&net);
                record_mask_cohorts(&mut totals.live,teacher_live,&net);
                totals.teacher_live_masks.push(teacher_live);
                totals.teacher_street_masks.push(teacher_streets);
                outcomes.push(net);
            }
        }
        if !totals.all.agrees_with_partition(&totals.position)
            || !totals.all.agrees_with_partition(&totals.hole)
        {
            return Err(format!(
                "cash return partition failed conservation in cluster {index}, key {key:016x}"
            ));
        }
        totals.terminal_outcomes=outcomes.clone();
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
        "worst_hand_bb": values.first().map(|&x| x as f64 / bb),
    })
}

fn validate_final_plan(is_final:bool,deals:u32,stack_bb:u32,plan:Option<&Value>)->Result<(),String> {
    if !is_final{return Ok(());}
    let plan=plan.ok_or("formal evaluation requires --final-plan")?;
    if plan["status"]!="FROZEN" || plan["deals_per_cell"].as_u64()!=Some(u64::from(deals)) || stack_bb!=100 || !(12..=3996).contains(&deals) || deals%CLUSTER_DEALS!=0 {
        return Err("formal evaluation requires the matching FROZEN power-selected deal count (12..3996, multiple of six) and 100BB".into());
    }
    let models=plan["models"].as_array().ok_or("formal plan requires nonempty models list")?;
    if models.is_empty() || models.iter().any(|m|m["path"].as_str().is_none() || m["sha256"].as_str().is_none_or(|s|s.len()!=64 || !s.bytes().all(|c|c.is_ascii_hexdigit()))) {
        return Err("formal plan requires nonempty models with paths and SHA256 hashes".into());
    }
    Ok(())
}
fn validate_final_model_hashes<'a>(plan:&Value,digests:impl IntoIterator<Item=&'a str>)->Result<(),String>{
    let models=plan["models"].as_array().ok_or("formal plan missing models")?;
    for digest in digests {
        if !models.iter().any(|m|m["sha256"].as_str()==Some(digest)) {
            return Err(format!("runtime model SHA256 is not authorized by frozen final plan: {digest}"));
        }
    }
    Ok(())
}

pub(super) fn run(teacher: &Teacher<'_>, args: Args) -> Result<(), String> {
    let (domain, default_deals) = args.phase.design();
    let final_plan_bytes=args.final_plan.as_ref().map(fs::read).transpose().map_err(|e|e.to_string())?;
    let final_plan:Option<Value>=final_plan_bytes.as_ref().map(|bytes|serde_json::from_slice(bytes)).transpose().map_err(|e|e.to_string())?;
    let final_plan_sha256=final_plan_bytes.as_ref().map(|bytes|hex(&hash(bytes)));
    let deals = args.deals.unwrap_or(default_deals);
    let diagnostic_only = args.on_menu_opponents || args.stack_bb != 100 || (matches!(args.phase,Phase::Dev) && deals != default_deals);
    if deals < 2 * CLUSTER_DEALS || deals % CLUSTER_DEALS != 0 {
        return Err(format!(
            "deals per cell must be a multiple of {CLUSTER_DEALS} with at least two clusters"
        ));
    }
    validate_final_plan(matches!(args.phase,Phase::Final),deals,args.stack_bb,final_plan.as_ref())?;
    if matches!(args.phase, Phase::Final) && args.on_menu_opponents {
        return Err("on-menu opponents are a development diagnostic".into());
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
            let policy = Policy::load(&path, &expected)?;
            let digest = hex(&hash(&fs::read(&path).map_err(|e| e.to_string())?));
            let name = format!("compact_{:?}_{}_seed{}", policy.arm, policy.completed(), policy.seed());
            Ok(Checkpoint {
                policy,
                members:Vec::new(),
                path,
                digest,
                name,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    checkpoints.sort_by_key(|c| (c.policy.completed(), c.policy.seed()));
    validate_snapshot_identities(checkpoints.iter().map(|c|(c.policy.arm,c.policy.seed(),c.policy.completed())))?;
    if matches!(args.phase,Phase::Final) {
        validate_final_model_hashes(final_plan.as_ref().expect("validated formal plan"),checkpoints.iter().map(|c|c.digest.as_str()))?;
    }
    if args.include_mixtures {
        let count=checkpoints.len();
        for endpoint in 0..count {
            let policy=Policy::load(&checkpoints[endpoint].path,&expected)?;
            let members:Vec<_>=(0..count).filter(|&i|checkpoints[i].policy.arm==policy.arm && checkpoints[i].policy.seed()==policy.seed() && checkpoints[i].policy.completed()<=policy.completed()).collect();
            if members.iter().any(|&i|checkpoints[i].policy.completed()==0){return Err("zero timestamp in mixture".into());}
            checkpoints.push(Checkpoint{path:checkpoints[endpoint].path.clone(),digest:checkpoints[endpoint].digest.clone(),name:format!("compact_{:?}_mixture_{}_seed{}",policy.arm,policy.completed(),policy.seed()),policy,members});
        }
    }
    let names: Vec<_> = BASELINE_NAMES
        .map(str::to_owned)
        .into_iter()
        .chain(checkpoints.iter().map(|c| c.name.clone()))
        .collect();
    let arms = names.len();
    let started = Instant::now();
    let deadline = started
        .checked_add(Duration::from_secs(args.max_seconds))
        .ok_or("invalid evaluation deadline")?;
    let cpu_before = cpu_us();
    let sources = range_data::SOURCES;
    let styles = range_data::STYLES;
    let seeds: [u64; range_data::SOURCES.len()] =
        std::array::from_fn(|s| scramble(domain ^ POPULATION_DOMAIN ^ s as u64));
    let populations: [_; range_data::SOURCES.len()] =
        std::array::from_fn(|s| range_data::Population::new(s, seeds[s], teacher.fees));
    let priors: Vec<Vec<_>> = populations
        .iter()
        .map(|p| (0..styles.len()).map(|s| p.profile(s)).collect())
        .collect();
    let stacks = [args.stack_bb * BB; SEATS];
    let mut strata: Vec<_> = (0..sources.len())
        .flat_map(|source| {
            (0..styles.len()).map(move |style| Stratum {
                source,
                style,
                clusters: Vec::new(),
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
                    teacher,
                    student: &student,
                    adaptive: &adaptive,
                    checkpoints: &checkpoints,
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
                for (tail, value) in tails.iter_mut().zip(outcome) {
                    tail.push(value);
                }
            }
        }
        let elapsed = started.elapsed();
        if elapsed >= next_log {
            eprintln!(
                "Blueprint {:?}: {completed}/{planned_clusters} clusters in {:.1}s",
                args.phase,
                elapsed.as_secs_f64()
            );
            next_log = elapsed + Duration::from_secs(20);
        }
    }
    let wall = started.elapsed().as_secs_f64();
    let all: Vec<_> = strata.iter().collect();
    let overall = summary(&all, &names, |c| &c.all);
    let completed_standard_design = !diagnostic_only && completed == planned_clusters;
    let stage_progression: Vec<_> = checkpoints
        .iter()
        .enumerate()
        .filter_map(|(i, checkpoint)| {
            let previous = checkpoints[..i]
                .iter()
                .rfind(|c| c.policy.seed() == checkpoint.policy.seed() && c.policy.arm==checkpoint.policy.arm && c.members.is_empty()==checkpoint.members.is_empty())?;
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
    let inputs = json!({
        "phase": format!("{:?}", args.phase).to_lowercase(),
        "final_plan_sha256":final_plan_sha256,
        "final_plan_path":args.final_plan,
        "deck_domain": format!("{domain:016x}"),
        "deal_seed_domain": format!("{DEAL_DOMAIN:016x}"),
        "population_seed_domain": format!("{POPULATION_DOMAIN:016x}"),
        "population_seeds": seeds.map(|s| format!("{s:016x}")),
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
        "blueprint_profile_sha256": profile_sha256,
        "student_sha256": hex(&student_hash),
        "teacher_sha256": hex(&teacher.champion_hash),
        "anchor_sha256": hex(&teacher.anchor_hash),
        "opponent_source_sha256": hex(&hash(include_bytes!("zoom8fit_range_data.rs"))),
        "benchmark_source_sha256": hex(&hash(include_bytes!("zoom8fit_compact_eval.rs"))),
        "cap_seconds": args.max_seconds,
        "checkpoints": checkpoints.iter().map(|c| json!({
            "arm": c.name, "path": c.path, "sha256": c.digest,
            "seed": c.policy.seed(), "iterations": c.policy.completed(), "information_sets": c.policy.nodes(), "abstraction_arm":c.policy.arm, "mixture_members":c.members.iter().map(|&i|json!({"name":checkpoints[i].name,"timestamp_weight":checkpoints[i].policy.completed(),"normalized_weight":checkpoints[i].policy.completed() as f64 / c.members.iter().map(|&j|checkpoints[j].policy.completed() as f64).sum::<f64>()})).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
    });
    let inputs_sha256 = hex(&hash(
        &serde_json::to_vec(&inputs).map_err(|e| e.to_string())?,
    ));
    let by_source: BTreeMap<_, _> = sources
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let rows: Vec<_> = strata.iter().filter(|r| r.source == i).collect();
            (*name, summary(&rows, &names, |c| &c.all))
        })
        .collect();
    let by_style: BTreeMap<_, _> = styles
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let rows: Vec<_> = strata.iter().filter(|r| r.style == i).collect();
            (*name, summary(&rows, &names, |c| &c.all))
        })
        .collect();
    let by_street: BTreeMap<_, _> = STREETS
        .into_iter()
        .enumerate()
        .map(|(street, name)| (name, summary(&all, &names, |c| &c.street[street])))
        .collect();
    let by_live: BTreeMap<_, _> = (2..=SEATS)
        .map(|live|(live.to_string(),summary(&all,&names,|c|&c.live[live])))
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
    let policies: BTreeMap<_, _> = names.iter().zip(stats).zip(tails).enumerate().map(|(i, ((name, stats), payoff))| {
        (name, json!({"decision": stats.report(i >= BASELINE_NAMES.len(), args.stack_bb, args.on_menu_opponents), "terminal_risk": risk(payoff)}))
    }).collect();
    let cluster_rows: Vec<_> = strata.iter().map(|row| json!({
        "source": sources[row.source], "style": styles[row.style],
        "cluster_indices": row.clusters.iter().map(|c| c.index).collect::<Vec<_>>(),
        "all_net_ticks_by_arm": row.clusters.iter().map(|c| &c.all.utility).collect::<Vec<_>>(),
        "by_position": row.clusters.iter().map(|c| &c.position).collect::<Vec<_>>(),
        "by_hand_class": row.clusters.iter().map(|c| &c.hole).collect::<Vec<_>>(),
        "terminal_outcomes":row.clusters.iter().map(|c| &c.terminal_outcomes).collect::<Vec<_>>(),
        "teacher_live_masks":row.clusters.iter().map(|c| &c.teacher_live_masks).collect::<Vec<_>>(),
        "teacher_street_masks":row.clusters.iter().map(|c| &c.teacher_street_masks).collect::<Vec<_>>(),
        "case_order":"six decks, each with hero seats 0..7; raw chip ticks aligned inputs.arm_order",
    })).collect();
    let hero_hands = completed * u64::from(CLUSTER_DEALS) * SEATS as u64;
    let report = json!({
        "format": "zoom8-compact-independent-evaluation-v1",
        "diagnostic_only": diagnostic_only,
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
        "same_seed_stage_progression": stage_progression,
        "by_source": by_source,
        "by_style": by_style,
        "by_position": by_position,
        "by_hand_class": by_hand_class,
        "hand_class_definition": "Matched whole-hand classes from the initial Hero cards, in order: pocket pairs; unpaired hands with high card Q or higher and low card T or higher; other suited hands; other offsuit hands.",
        "by_street_teacher_reached": by_street,
        "by_live_teacher_reached":by_live,
        "teacher_cohort_definition":"Whole-hand terminal payoff cohorts use the same frozen Teacher labels across all arms. Live bit n means Hero faced a postflop decision with n nonfolded players in the Teacher trajectory; street bit n means Hero acted on engine street n (0 preflop through 3 river). Each case contributes once per set bit. Cohorts overlap and are diagnostic associations, not causal effects or disjoint return partitions. Raw case masks align with terminal_outcomes.",
        "policies": policies,
        "paired_deck_clusters": cluster_rows,
        "throughput": {
            "wall_seconds": wall,
            "windows_process_cpu_seconds": cpu_before.zip(cpu_us()).map(|(before, after)| after.saturating_sub(before) as f64 / 1e6),
            "peak_process_memory_bytes": peak_memory(),
            "measured_clusters_per_second": completed as f64 / wall,
            "measured_hero_hands_per_second": hero_hands as f64 / wall,
        },
        "coverage_definition": "A learned decision found a raw normalized-regret strategy row. A missing row uses uniform sampling from the same finite legal menu as the random control. Strength bands use the existing shown-card heuristic only for coverage reporting.",
        "off_menu": if args.on_menu_opponents {
            "Development diagnostic. All arms keep the same random keys and project each opponent raise to the nearest available concrete blueprint raise, using check/call if none exists. The engine settles the projected action."
        } else {
            "The engine applies observed bets at their actual amounts. Blueprint history maps outside raises to the nearest available abstract raise or records the out-of-tree marker when no abstract raise is available."
        },
        "scope": "Independent synthetic cash-game opponents. Each cluster has six shuffled decks and all eight paired Hero rotations. The Teacher control uses a frozen opponent prior. Compact does raw normalized-regret lookup with no search or Teacher fallback.",
        "intervals": "Two-sided 95% normal intervals use paired cluster residuals stratified by source and opponent style. Street cohorts contain terminal payoffs for hands whose Teacher reached that street.",
    });
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args.output)
        .map_err(|e| e.to_string())?;
    serde_json::to_writer_pretty(&mut output, &report).map_err(|e| e.to_string())?;
    output.write_all(b"\n").map_err(|e| e.to_string())?;
    println!("Wrote {}", args.output.display());
    Ok(())
}

#[cfg(test)]
mod compact_cohort_tests {
    use super::*;
    #[test]
    fn formal_deal_count_requires_matching_frozen_power_plan(){
        let digest="a".repeat(64);
        let plan=json!({"status":"FROZEN","deals_per_cell":384,"models":[{"path":"a.bin","sha256":digest}]});
        assert!(validate_final_plan(true,384,100,Some(&plan)).is_ok());
        assert!(validate_final_plan(true,192,100,Some(&plan)).is_err());
        assert!(validate_final_plan(true,384,100,None).is_err());
        assert!(validate_final_plan(true,384,100,Some(&json!({"status":"INCONCLUSIVE","deals_per_cell":384}))).is_err());
        assert!(validate_final_plan(true,384,50,Some(&plan)).is_err());
        assert!(validate_final_plan(true,384,100,Some(&json!({"status":"FROZEN","deals_per_cell":384,"models":[]}))).is_err());
        assert!(validate_final_model_hashes(&plan,[digest.as_str()]).is_ok());
        let changed="b".repeat(64);
        assert!(validate_final_model_hashes(&plan,[changed.as_str()]).is_err());
        assert!(validate_final_plan(false,24,100,None).is_ok());
    }
    #[test]
    fn teacher_masks_add_whole_hand_returns_once_per_overlapping_cohort() {
        let mut live:[Values;9]=std::array::from_fn(|_|Values::new(3));
        record_mask_cohorts(&mut live,(1<<2)|(1<<4),&[200,-100,0]);
        record_mask_cohorts(&mut live,1<<4,&[-50,100,200]);
        assert_eq!(live[2].hands,1);
        assert_eq!(live[2].utility,vec![200,-100,0]);
        assert_eq!(live[4].hands,2);
        assert_eq!(live[4].utility,vec![150,0,200]);
        assert_eq!(live[3].hands,0);
        // The same Teacher label applies to every arm's terminal payoff.
        assert_eq!(live[4].utility.len(),3);
        // Overlapping labels are cohorts, not a partition of total return.
        assert_eq!(live.iter().map(|x|x.hands).sum::<u64>(),3);
    }
}
