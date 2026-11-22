//! Deadline-aware decision experiments over frozen v1, Teacher and Student B.
use super::*;
use planning::{Difference, ProjectionAudit, RolloutEstimate};
use std::time::Duration;

pub(super) const TIERS: [&str; 4] = ["Fast", "Standard", "Deep", "Maximum"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub(super) enum ProbeAxis {
    #[default]
    Full,
    LegacyRange,
    LegacyResponse,
    FixedHeroContinuation,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Config {
    pub(super) version: u32,
    pub(super) budgets_ms: [u64; 4],
    pub(super) adaptive_draws: [u32; 4],
    pub(super) teacher_draws: [u32; 4],
    pub(super) minimum_draws: u32,
    pub(super) min_openers: u32,
    pub(super) decision_z: f64,
    pub(super) min_gain_bb: f64,
    pub(super) gain_pot_fraction: f64,
    pub(super) new_commitment_cost: f64,
    #[serde(skip)]
    pub(super) capture_curves: bool,
    #[serde(skip)]
    pub(super) force_analysis: bool,
    #[serde(skip)]
    pub(super) probe_axis: ProbeAxis,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            version: 1,
            budgets_ms: [20, 300, 1000, 3000],
            adaptive_draws: [48, 192, 640, 4096],
            teacher_draws: [64, 128, 256, 512],
            minimum_draws: 16,
            min_openers: 36,
            decision_z: 2.4,
            min_gain_bb: 0.20,
            gain_pot_fraction: 0.025,
            new_commitment_cost: 0.055,
            capture_curves: false,
            force_analysis: false,
            probe_axis: ProbeAxis::Full,
        }
    }
}

impl Config {
    pub(super) fn read(path: Option<&Path>) -> Result<Self, String> {
        let config: Self = match path {
            Some(path) => serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?,
            None => Self::default(),
        };
        let ascending = |a: [u32; 4]| {
            a.iter().all(|&k| (8..=8192).contains(&k)) && a.windows(2).all(|p| p[0] < p[1])
        };
        if config.version != 1
            || !config.budgets_ms.iter().all(|k| (1..=8000).contains(k))
            || !config.budgets_ms.windows(2).all(|w| w[0] < w[1])
            || !ascending(config.adaptive_draws)
            || !ascending(config.teacher_draws)
            || !(8..=config.adaptive_draws[0]).contains(&config.minimum_draws)
            || !(1..=1000).contains(&config.min_openers)
            || !(1.64..=5.).contains(&config.decision_z)
            || !(0.0..=50.).contains(&config.min_gain_bb)
            || !(0.0..=0.75).contains(&config.gain_pot_fraction)
            || !(0.0..=1.).contains(&config.new_commitment_cost)
        {
            return Err("invalid Adaptive V1 schema, budget, sample or confidence setting".into());
        }
        Ok(config)
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub(super) enum Policy {
    V1,
    Student,
    Teacher,
    TeacherHigh,
    Adaptive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub(super) enum Status {
    Baseline,
    Supported,
    ModelSensitive,
    LowConfidence,
    Exact,
}

#[derive(Serialize)]
pub(super) struct Decision {
    pub(super) action: PlayerAction,
    pub(super) elapsed_us: f64,
    pub(super) samples: u32,
    pub(super) model_samples: [u32; 3],
    pub(super) reliability: Status,
    pub(super) timed_out: bool,
    pub(super) checkpoints: Vec<serde_json::Value>,
    pub(super) reason: &'static str,
    pub(super) v1: PlayerAction,
    pub(super) student: PlayerAction,
    pub(super) teacher: PlayerAction,
    pub(super) profile_minimum: u32,
    pub(super) behind_to_act: usize,
}

fn recorded(
    start: Instant,
    action: PlayerAction,
    reliability: Status,
    reason: &'static str,
) -> Decision {
    Decision {
        action,
        elapsed_us: start.elapsed().as_secs_f64() * 1e6,
        samples: 0,
        model_samples: [0; 3],
        reliability,
        timed_out: false,
        checkpoints: Vec::new(),
        reason,
        v1: action,
        student: action,
        teacher: action,
        profile_minimum: 0,
        behind_to_act: 0,
    }
}

pub(super) fn legal(hand: &Hand, action: PlayerAction) -> bool {
    match action {
        PlayerAction::Fold => !hand.can_check(),
        PlayerAction::CheckCall => true,
        PlayerAction::RaiseTo(v) => hand
            .raise_bounds()
            .is_some_and(|(lo, hi)| (lo..=hi).contains(&v)),
    }
}

fn choose_teacher(
    teacher: &Teacher<'_>,
    hand: &Hand,
    history: &league::PublicHistory,
    base: PlayerAction,
    key: u64,
    limit: u32,
    deadline: Option<Instant>,
    curves: bool,
    start: Instant,
) -> Decision {
    let planner = planning::Planner {
        samples: limit,
        ..teacher.planner
    };
    let mut audit = ProjectionAudit::default();
    let projection = if let Some(deadline) = deadline {
        planner.project_until(hand, history, key, base, &mut audit, deadline)
    } else {
        planner.project_audit(hand, history, key, base, &mut audit)
    };
    let picked = projection.choose(base);
    let timeout = deadline.is_some_and(|d| Instant::now() >= d) && audit.complete_draws < limit;
    let mut result = recorded(
        start,
        picked,
        if timeout {
            Status::LowConfidence
        } else {
            Status::Baseline
        },
        "frozen-teacher-models",
    );
    result.samples = audit.complete_draws;
    result.model_samples = [audit.complete_draws, audit.complete_draws, 0];
    result.timed_out = timeout;
    result.v1 = base;
    result.teacher = picked;
    if curves {
        let scale = f64::from(data::eligible_chips(hand)) / f64::from(BB);
        let alternatives: Vec<_>=projection.moves.iter().enumerate().filter_map(|(i,&a)|a.map(|a| {
            serde_json::json!({"action":a,"delta_to_v1_bb":projection.estimates.map(|m|m[i].statistics(scale)),
                "absolute_q_bb":audit.absolute.map(|m|m[i].statistics(1.))})
        })).collect();
        result.checkpoints.push(
            serde_json::json!({"elapsed_us":result.elapsed_us,"samples":result.samples,
            "selected":picked,"actions":alternatives,"models":["scripted","mixed-v1"]}),
        );
    }
    result
}

fn endpoint(
    teacher: &Teacher<'_>,
    beliefs: &beliefs::Beliefs,
    mut hand: Hand,
    hero: usize,
    action: PlayerAction,
    key: u64,
    scenario: usize,
    deadline: Instant,
    axis: ProbeAxis,
    constrain: Option<&dyn Fn(&Hand, PlayerAction) -> PlayerAction>,
) -> Option<i64> {
    if Instant::now() >= deadline {
        return None;
    }
    hand.apply(action);
    let mut ordinals = Ordinals::default();
    // Model 2 varies future hero behavior as well as its opponent/range hypothesis.
    while !hand.is_terminal() {
        if Instant::now() >= deadline {
            return None;
        }
        let rng_key = decision_seed(&hand, &mut ordinals, key);
        let play = if hand.to_act() == hero {
            if scenario == 2 && axis != ProbeAxis::FixedHeroContinuation {
                teacher.planner.anchor.decide(&hand).0
            } else {
                teacher.planner.base(&hand)
            }
        } else if axis == ProbeAxis::LegacyResponse {
            let style = scramble(key ^ (hand.to_act() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            if scenario == 0 || style % 3 == 0 {
                crate::zoom8policy::fast_continuation(
                    &hand,
                    style,
                    &mut SmallRng::seed_from_u64(rng_key),
                )
            } else {
                teacher.planner.base(&hand)
            }
        } else {
            beliefs.action(&hand, scenario, rng_key)
        };
        let play = constrain.map_or(play, |size| size(&hand, play));
        hand.apply(play);
    }
    Some(hand.utilities()[hero])
}

struct Resolution {
    support: Option<usize>,
    model_sensitive: bool,
    no_gain: bool,
    promising: bool,
    values: [[Option<RolloutEstimate>; sizing::SIZES]; 3],
    ordering: [Vec<usize>; 3],
}

fn resolve(
    deltas: &[[Difference; sizing::SIZES]; 3],
    available: [Option<PlayerAction>; sizing::SIZES],
    baseline: usize,
    costs: [f64; sizing::SIZES],
    config: &Config,
) -> Resolution {
    let values = deltas.map(|scenario| scenario.map(|d| d.statistics(1.)));
    let ordering = values.map(|table| {
        let mut slots: Vec<_> = (0..sizing::SIZES)
            .filter(|&i| available[i].is_some() && (table[i].is_some() || i == baseline))
            .collect();
        slots.sort_by(|&a, &b| {
            table[b]
                .map_or(0., |v| v.mean_bb)
                .total_cmp(&table[a].map_or(0., |v| v.mean_bb))
        });
        slots
    });
    let mut support = None;
    let mut best = 0.;
    let mut model_sensitive = false;
    let mut no_gain = true;
    let mut promising = false;
    for slot in (0..sizing::SIZES).filter(|&i| i != baseline && available[i].is_some()) {
        let bounds = values.map(|v| {
            v[slot]
                .filter(|x| x.effective_samples >= f64::from(config.minimum_draws))
                .map(|x| {
                    let radius =
                        config.decision_z * (x.variance_bb2 / (x.effective_samples - 1.)).sqrt();
                    (x.mean_bb - radius, x.mean_bb + radius)
                })
        });
        promising |= values.iter().all(|v| {
            v[slot].is_some_and(|x| x.effective_samples >= 8. && x.mean_bb > costs[slot] * 0.5)
        });
        if !bounds
            .iter()
            .any(|b| b.is_some_and(|(_, hi)| hi <= costs[slot]))
        {
            no_gain = false;
        }
        let lower = bounds
            .map(|b| b.map_or(f64::NEG_INFINITY, |(lo, _)| lo))
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        if lower - costs[slot] > best {
            best = lower - costs[slot];
            support = Some(slot);
        }
        let plausible_gain = bounds
            .iter()
            .any(|b| b.is_some_and(|(lo, _)| lo > costs[slot]));
        let plausible_loss = bounds.iter().any(|b| b.is_some_and(|(_, hi)| hi < 0.));
        model_sensitive |= plausible_gain && plausible_loss;
    }
    let prefers = |scenario: usize, better: usize, worse: usize| {
        let interval = |slot: usize| {
            values[scenario][slot]
                .filter(|s: &RolloutEstimate| {
                    s.effective_samples >= f64::from(config.minimum_draws)
                })
                .map(|s| {
                    let width =
                        config.decision_z * (s.variance_bb2 / (s.effective_samples - 1.)).sqrt();
                    (s.mean_bb - width, s.mean_bb + width)
                })
        };
        interval(better)
            .zip(interval(worse))
            .is_some_and(|((lo, _), (_, hi))| lo > hi)
    };
    for m in 0..3 {
        for n in m + 1..3 {
            if let (Some(&a), Some(&b)) = (ordering[m].first(), ordering[n].first()) {
                model_sensitive |= a != b && prefers(m, a, b) && prefers(n, b, a);
            }
        }
    }
    Resolution {
        support,
        model_sensitive,
        no_gain,
        promising,
        values,
        ordering,
    }
}

fn one_draw(
    teacher: &Teacher<'_>,
    beliefs: &beliefs::Beliefs,
    hand: &Hand,
    history: &[beliefs::Event],
    actions: [Option<PlayerAction>; sizing::SIZES],
    rng: &mut SmallRng,
    key: u64,
    deadline: Instant,
    legacy: &league::PublicHistory,
    axis: ProbeAxis,
    posterior: Option<&RiverPosterior>,
    constrain: Option<&dyn Fn(&Hand, PlayerAction) -> PlayerAction>,
    learned: Option<&public_range::Prepared>,
) -> Option<([f64; 3], [[i64; sizing::SIZES]; 3])> {
    if Instant::now() >= deadline {
        return None;
    }
    let hero = hand.to_act();
    let (world, weights) = match (learned, posterior) {
        (Some(posterior), _) => (posterior.world(hand, rng)?, [1.; 3]),
        (_, Some(posterior)) => (posterior.world(hand, rng), [1.; 3]),
        _ => {
            let mut world = hand.clone();
            world.resample_hidden(Some(hero), rng);
            let weights = if axis == ProbeAxis::LegacyRange {
                [planning::range_weight(&world, legacy); 3]
            } else {
                beliefs.weights(&world, history)
            };
            (world, weights)
        }
    };
    let mut payoff = [[0i64; sizing::SIZES]; 3];
    for m in 0..3 {
        for (i, &action) in actions.iter().enumerate() {
            if let Some(a) = action {
                payoff[m][i] = endpoint(
                    teacher,
                    beliefs,
                    world.clone(),
                    hero,
                    a,
                    key,
                    m,
                    deadline,
                    axis,
                    constrain,
                )?;
            }
        }
    }
    Some((weights, payoff))
}

fn project_to_menu(action: PlayerAction, menu: &[PlayerAction]) -> PlayerAction {
    if menu.contains(&action) {
        return action;
    }
    if let PlayerAction::RaiseTo(target) = action {
        if let Some(nearest) = menu
            .iter()
            .filter_map(|&size| match size {
                PlayerAction::RaiseTo(amount) => Some((amount.abs_diff(target), size)),
                _ => None,
            })
            .min_by_key(|&(distance, _)| distance)
        {
            return nearest.1;
        }
    }
    PlayerAction::CheckCall
}

struct RiverPosterior {
    hero: usize,
    opponent: usize,
    hole: [u8; 2],
    cumulative: Vec<(f64, [u8; 2])>,
    total: f64,
}

impl RiverPosterior {
    fn new(hand: &Hand, opponent_range: &[f64]) -> Option<Self> {
        let hero = hand.to_act();
        let hole = hand.hole(hero);
        let opponent = (0..8).find(|&p| p != hero && !hand.folded(p))?;
        let mut total = 0.;
        let cumulative = crate::search::all_combos()
            .into_iter()
            .zip(opponent_range)
            .filter(|(cards, weight)| **weight > 0. && cards.iter().all(|c| !hole.contains(c)))
            .map(|(cards, weight)| {
                total += weight;
                (total, cards)
            })
            .collect();
        (total > 0.).then_some(Self {
            hero,
            opponent,
            hole,
            cumulative,
            total,
        })
    }

    fn world(&self, hand: &Hand, rng: &mut SmallRng) -> Hand {
        let ticket = rng.random::<f64>() * self.total;
        let index = self
            .cumulative
            .partition_point(|&(weight, _)| weight <= ticket)
            .min(self.cumulative.len() - 1);
        let mut known = [None; 8];
        known[self.hero] = Some(self.hole);
        known[self.opponent] = Some(self.cumulative[index].1);
        let mut world = hand.clone();
        world.resample_hidden_with(&known, rng);
        world
    }
}

/// Forced Adaptive rollout under the same public posterior and tree menu as the CFR arm.
pub(super) fn matched_river(
    teacher: &Teacher<'_>,
    student: &model::Model,
    config: &Config,
    hand: &Hand,
    history: &league::PublicHistory,
    profile: &opponents::Profile,
    beliefs: &beliefs::Beliefs,
    opponent_range: &[f64],
    menu: &impl Fn(&Hand) -> Vec<PlayerAction>,
    key: u64,
    deadline: Instant,
) -> (Option<PlayerAction>, u32) {
    let Some(posterior) = RiverPosterior::new(hand, opponent_range) else {
        return (None, 0);
    };
    let hero = posterior.hero;
    let opponent = posterior.opponent;
    let base = teacher.planner.base(hand);
    let recommendation = student.choose(model::Student::B, teacher, hand, history, profile, base);
    let root_menu = menu(hand);
    let fast = project_to_menu(recommendation.action, &root_menu);
    let actions = std::array::from_fn(|slot| root_menu.get(slot).copied());
    let baseline = root_menu.iter().position(|&a| a == fast).unwrap();
    let pot = f64::from(data::eligible_chips(hand)) / f64::from(BB);
    let minimum = profile
        .opening_evidence(opponent)
        .0
        .into_iter()
        .sum::<u32>();
    let costs = sizing::incremental_exposure(hand, actions, fast).map(|exposure| {
        let uncertainty = if minimum < config.min_openers {
            0.025
        } else {
            0.
        };
        config.min_gain_bb
            + (config.gain_pot_fraction + uncertainty) * pot
            + config.new_commitment_cost * f64::from(exposure) * pot
    });
    let mut delta = [[Difference::default(); sizing::SIZES]; 3];
    let mut rng = SmallRng::seed_from_u64(scramble(key ^ 0x888e_5065_2d10_d32a));
    let constrain = |state: &Hand, action| project_to_menu(action, &menu(state));
    let mut last_support = None;
    let mut stable = false;
    let maximum = config.adaptive_draws[3];
    for i in 0..maximum {
        if Instant::now() >= deadline {
            return (None, i);
        }
        let world = posterior.world(hand, &mut rng);
        let sample_key = scramble(key ^ 0xdb78_1368_e852_c21d ^ u64::from(i));
        for (scenario, estimates) in delta.iter_mut().enumerate() {
            let settle = |action| {
                endpoint(
                    teacher,
                    beliefs,
                    world.clone(),
                    hero,
                    action,
                    sample_key,
                    scenario,
                    deadline,
                    ProbeAxis::Full,
                    Some(&constrain),
                )
            };
            let Some(reference) = settle(fast) else {
                return (None, i);
            };
            for (slot, &action) in root_menu.iter().enumerate() {
                if slot != baseline {
                    let Some(payoff) = settle(action) else {
                        return (None, i);
                    };
                    estimates[slot].add_weighted((payoff - reference) as f64 / f64::from(BB), 1.);
                }
            }
        }
        let n = i + 1;
        if n >= 8 && (n.is_power_of_two() || n == maximum || n % 128 == 0) {
            let current = resolve(&delta, actions, baseline, costs, config);
            stable = current.support.is_some() && current.support == last_support;
            last_support = current.support;
        }
    }
    (
        Some(
            last_support
                .filter(|_| stable)
                .map_or(fast, |slot| root_menu[slot]),
        ),
        maximum,
    )
}

#[derive(Clone, Copy, Default)]
pub(super) enum RiverInput<'a> {
    #[default]
    Original,
    ForcedSchedule,
    SharedPosterior,
    CompactMenu(&'a dyn Fn(&Hand) -> Vec<PlayerAction>),
    Learned(&'a dyn Fn(&Hand, Instant) -> Option<public_range::Prepared>),
}

pub(super) fn decide(
    policy: Policy,
    teacher: &Teacher<'_>,
    student: &model::Model,
    config: &Config,
    tier: usize,
    hand: &Hand,
    history: &league::PublicHistory,
    full: &[beliefs::Event],
    profile: &opponents::Profile,
    key: u64,
) -> Decision {
    decide_with_river_input(
        policy,
        teacher,
        student,
        config,
        tier,
        hand,
        history,
        full,
        profile,
        key,
        RiverInput::Original,
    )
}

pub(super) fn decide_with_river_input(
    policy: Policy,
    teacher: &Teacher<'_>,
    student: &model::Model,
    config: &Config,
    tier: usize,
    hand: &Hand,
    history: &league::PublicHistory,
    full: &[beliefs::Event],
    profile: &opponents::Profile,
    key: u64,
    input: RiverInput<'_>,
) -> Decision {
    let started = Instant::now();
    let deadline = started + Duration::from_millis(config.budgets_ms[tier]);
    let base = teacher.planner.base(hand);
    if matches!(policy, Policy::V1) {
        return recorded(started, base, Status::Baseline, "v1");
    }
    if matches!(policy, Policy::Teacher | Policy::TeacherHigh) {
        if !teacher.gate(hand, profile, base) {
            return recorded(started, base, Status::Baseline, "teacher-profile-gate");
        }
        let high = matches!(policy, Policy::TeacherHigh);
        return choose_teacher(
            teacher,
            hand,
            history,
            base,
            key,
            if high {
                config.teacher_draws[tier]
            } else {
                teacher.planner.samples
            },
            high.then_some(deadline),
            config.capture_curves,
            started,
        );
    }
    let recommendation = student.choose(model::Student::B, teacher, hand, history, profile, base);
    let mut fast = if legal(hand, recommendation.action) {
        recommendation.action
    } else {
        base
    };
    if matches!(policy, Policy::Student) {
        return recorded(started, fast, Status::Baseline, "frozen-student");
    }
    if let Some(exact) = crate::exact_river::dominant_action(hand) {
        return recorded(
            started,
            exact,
            Status::Exact,
            "range-independent-settlement",
        );
    }
    let teacher_result = teacher.gate(hand, profile, base).then(|| {
        choose_teacher(
            teacher,
            hand,
            history,
            base,
            key,
            teacher.planner.samples,
            Some(deadline),
            config.capture_curves,
            started,
        )
    });
    let slow = teacher_result.as_ref().map_or(base, |p| p.action);
    let mut result = recorded(started, fast, Status::Baseline, "low-complexity-fallback");
    result.v1 = base;
    result.student = fast;
    result.teacher = slow;
    let hero = hand.to_act();
    let active = hand.live_count();
    result.behind_to_act = (0..8)
        .filter(|&s| {
            s != hero
                && !hand.folded(s)
                && !hand.all_in(s)
                && history.moves[hand.street() as usize][s].is_none()
        })
        .count();
    result.profile_minimum = (0..8)
        .filter(|&s| s != hero && !hand.folded(s))
        .map(|s| profile.opening_evidence(s).0.into_iter().sum::<u32>())
        .min()
        .unwrap_or(0);
    let pot = f64::from(data::eligible_chips(hand)) / f64::from(BB);
    let call = f64::from(hand.to_call().min(hand.stack(hero))) / f64::from(BB);
    let all_in = (0..8).any(|s| s != hero && !hand.folded(s) && hand.all_in(s));
    let covered = recommendation.confidence.is_some();
    let street = hand.street() as usize;
    let forced_schedule = matches!(input, RiverInput::ForcedSchedule);
    let force_analysis = config.force_analysis || forced_schedule;
    let worthwhile = force_analysis
        || fast != slow
        || hand.n_raises() >= 1 && call >= 3.
        || all_in && call > 0.
        || street > 0 && (pot >= 14. && call > 0. || pot >= 20.)
        || !covered && active <= 3 && street > 0 && call >= 2.;
    let severe =
        fast != slow || call >= 8. || (street >= 2 && pot >= 20.) || (all_in && call >= 3.);
    let evidence_floor = if severe {
        [32, 64, 160, 352][tier]
    } else {
        config.minimum_draws * 2
    };
    if !worthwhile {
        result.elapsed_us = start_time_us(started);
        return result;
    }
    let actions = match input {
        RiverInput::CompactMenu(menu) => {
            let menu = menu(hand);
            fast = project_to_menu(fast, &menu);
            result.action = fast;
            std::array::from_fn(|i| menu.get(i).copied())
        }
        _ => sizing::menu_wide(hand),
    };
    let Some(baseline) = actions.iter().position(|&a| a == Some(fast)) else {
        result.elapsed_us = start_time_us(started);
        return result;
    };
    if actions.iter().flatten().count() < 2 {
        result.elapsed_us = start_time_us(started);
        return result;
    }
    let beliefs = beliefs::Beliefs::new(hand, profile);
    let learned = if let RiverInput::Learned(prepare) = input {
        let Some(posterior) = prepare(hand, deadline) else {
            result.timed_out = Instant::now() >= deadline;
            result.reason = "public-range-unavailable";
            result.elapsed_us = start_time_us(started);
            return result;
        };
        Some(posterior)
    } else {
        None
    };
    let posterior = if matches!(input, RiverInput::SharedPosterior) {
        let posterior = beliefs
            .paired_ranges(hand, full, deadline)
            .and_then(|pair| RiverPosterior::new(hand, &pair.weights[1]));
        let Some(posterior) = posterior else {
            result.timed_out = Instant::now() >= deadline;
            result.reason = "shared-river-posterior-unavailable";
            result.elapsed_us = start_time_us(started);
            return result;
        };
        Some(posterior)
    } else {
        None
    };
    let constrain = |state: &Hand, action| match input {
        RiverInput::CompactMenu(menu) => project_to_menu(action, &menu(state)),
        _ => action,
    };
    let constrain: Option<&dyn Fn(&Hand, PlayerAction) -> PlayerAction> =
        matches!(input, RiverInput::CompactMenu(_)).then_some(&constrain);
    let costs = sizing::incremental_exposure(hand, actions, fast).map(|exposure| {
        config.min_gain_bb
            + (config.gain_pot_fraction
                + if result.profile_minimum < config.min_openers {
                    0.025
                } else {
                    0.
                })
                * pot
            + config.new_commitment_cost * f64::from(exposure) * pot
    });
    let mut delta = [[Difference::default(); sizing::SIZES]; 3];
    let mut rng = SmallRng::seed_from_u64(scramble(key ^ 0x888e_5065_2d10_d32a));
    let mut last_support = None;
    let mut repeated = 0;
    for i in 0..config.adaptive_draws[tier] {
        let sample_key = scramble(key ^ 0xdb78_1368_e852_c21d ^ u64::from(i));
        let Some((weights, points)) = one_draw(
            teacher,
            &beliefs,
            hand,
            full,
            actions,
            &mut rng,
            sample_key,
            deadline,
            history,
            config.probe_axis,
            posterior.as_ref(),
            constrain,
            learned.as_ref(),
        ) else {
            result.timed_out = true;
            break;
        };
        for m in 0..3 {
            for slot in 0..sizing::SIZES {
                if actions[slot].is_some() {
                    delta[m][slot].add_weighted(
                        (points[m][slot] - points[m][baseline]) as f64 / f64::from(BB),
                        weights[m],
                    );
                }
            }
        }
        result.samples += 1;
        let n = result.samples;
        if n >= 8 && (n.is_power_of_two() || n == config.adaptive_draws[tier] || n % 128 == 0) {
            let current = resolve(&delta, actions, baseline, costs, config);
            if config.capture_curves {
                let used = start_time_us(started);
                result.checkpoints.push(serde_json::json!({"elapsed_us":used,"samples":n,"actions":actions,
                    "paired_delta_to_student_bb":current.values,"rankings":current.ordering,"model_sensitive":current.model_sensitive,
                    "supported":current.support.map(|i|actions[i]),"models":beliefs::MODELS}));
            }
            repeated = if current.support == last_support {
                repeated + 1
            } else {
                1
            };
            last_support = current.support;
            if let Some(slot) = current.support {
                if repeated >= 2 {
                    result.action = actions[slot].unwrap();
                    result.reliability = if current.model_sensitive {
                        Status::ModelSensitive
                    } else {
                        Status::Supported
                    };
                    result.reason = if current.model_sensitive {
                        "model-sensitive-order-with-robust-gain-over-student"
                    } else {
                        "repeatable-paired-improvement-across-models"
                    };
                    if !force_analysis {
                        break;
                    }
                }
            } else if current.model_sensitive && n >= config.minimum_draws * 2 {
                result.reason = "plausible-models-support-opposite-actions";
                result.reliability = Status::ModelSensitive;
                result.action = fast;
                if !force_analysis {
                    break;
                }
            } else if current.no_gain && n >= config.minimum_draws * 2 && !force_analysis {
                result.reason = "alternatives-lack-a-supported-advantage";
                result.reliability = Status::Supported;
                break;
            } else if !current.promising && n >= evidence_floor && !force_analysis {
                result.reason = "early-estimates-do-not-support-spending-more-budget";
                result.reliability = Status::LowConfidence;
                break;
            }
        }
    }
    let remaining = resolve(&delta, actions, baseline, costs, config);
    if forced_schedule {
        result.action = if result.timed_out {
            slow
        } else {
            last_support
                .filter(|_| repeated >= 2)
                .and_then(|slot| actions[slot])
                .unwrap_or(fast)
        };
        result.reason = if result.timed_out {
            "forced-schedule-timeout"
        } else {
            "forced-schedule-complete"
        };
    } else if result.reliability == Status::Baseline
        || (config.force_analysis && remaining.support.is_none())
    {
        result.reliability = if remaining.model_sensitive {
            Status::ModelSensitive
        } else {
            Status::LowConfidence
        };
        result.reason = if remaining.model_sensitive {
            "plausible-models-support-opposite-actions"
        } else if result.timed_out {
            "budget-expired-without-repeatable-improvement"
        } else {
            "sample-limit-without-repeatable-improvement"
        };
        // Any nonconverged alternative remains advice only. Preserve the legal fallback.
        result.action = fast;
    }
    if !legal(hand, result.action) {
        result.action = if legal(hand, base) {
            base
        } else {
            PlayerAction::CheckCall
        };
        result.reliability = Status::LowConfidence;
        result.reason = "engine-legality-fallback";
    }
    result.model_samples = [result.samples; 3];
    result.elapsed_us = start_time_us(started);
    result
}

fn start_time_us(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1e6
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long, default_value = "models/zoom8-fast-v1-r3.nrf")]
    load: PathBuf,
    #[arg(long)]
    config: Option<PathBuf>,
    #[command(subcommand)]
    operation: Operation,
}

#[derive(Subcommand)]
enum Operation {
    Config,
    Profile {
        #[arg(long,default_value_t=160,value_parser=clap::value_parser!(u32).range(16..=3000))]
        hands: u32,
    },
    Bench {
        #[arg(long,value_parser=clap::value_parser!(u8).range(0..=3))]
        tier: u8,
        #[arg(long, value_enum, default_value = "calibration")]
        split: Split,
        #[arg(long, default_value_t = 72)]
        deals: u32,
    },
    Diagnose {
        #[arg(long, default_value = "experiments/fixtures/adaptive-v1-49.jsonl")]
        cases: PathBuf,
    },
    Decide {
        #[arg(long)]
        state: PathBuf,
        #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u8).range(0..=3))]
        tier: u8,
    },
    Play {
        #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u8).range(0..=3))]
        tier: u8,
        #[arg(long,default_value_t=16,value_parser=clap::value_parser!(u64).range(1..=100000))]
        hands: u64,
        #[arg(long,value_parser=clap::value_parser!(u8).range(0..=7))]
        hero: Option<u8>,
        #[arg(long,default_value_t=1,value_parser=clap::value_parser!(u8).range(0..=6))]
        pool: u8,
        #[arg(long, default_value_t = 961873)]
        seed: u64,
        #[arg(long)]
        trace: bool,
    },
}

pub(super) fn run(teacher: &Teacher<'_>, args: Args) -> Result<(), String> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("adaptive-v1".into())
            .stack_size(16 * 1024 * 1024)
            .spawn_scoped(scope, || entry(teacher, args))
            .map_err(|e| e.to_string())?
            .join()
            .map_err(|_| "adaptive worker panicked".to_string())?
    })
}

fn entry(teacher: &Teacher<'_>, args: Args) -> Result<(), String> {
    let config = Config::read(args.config.as_deref())?;
    if matches!(args.operation, Operation::Config) {
        println!(
            "{}",
            serde_json::to_string_pretty(&config).map_err(|e| e.to_string())?
        );
        return Ok(());
    }
    let (student, sha) = model::Model::load(teacher, &args.load)?;
    std::hint::black_box(
        teacher
            .planner
            .base(&initial(919331, [100 * BB; 8], teacher.fees)),
    );
    let mut report = match args.operation {
        Operation::Config => unreachable!(),
        Operation::Bench { tier, split, deals } => rayon::ThreadPoolBuilder::new()
            .stack_size(16 * 1024 * 1024)
            .build()
            .map_err(|err| err.to_string())?
            .install(|| bench::run(teacher, &student, &config, tier as usize, split, deals))?,
        Operation::Diagnose { cases } => {
            audit_states::adaptive_diag::run(teacher, &student, &config, &cases)?
        }
        Operation::Profile { hands } => local::profile(teacher, &student, &config, hands)?,
        Operation::Decide { state, tier } => {
            local::external(teacher, &student, &config, &state, tier as usize)?
        }
        Operation::Play {
            tier,
            hands,
            hero,
            pool,
            seed,
            trace,
        } => {
            return local::play(
                teacher,
                &student,
                &config,
                tier as usize,
                hands,
                hero,
                pool as usize,
                seed,
                trace,
            )
        }
    };
    report["student_artifact_sha256"] = hex(&sha).into();
    report["game_fees"] = serde_json::to_value(teacher.fees).map_err(|e| e.to_string())?;
    report["adaptive_config"] = serde_json::to_value(config).map_err(|e| e.to_string())?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[path = "zoom8fit_adaptive_beliefs.rs"]
pub(super) mod beliefs;
#[path = "zoom8fit_adaptive_bench.rs"]
mod bench;
#[path = "zoom8fit_adaptive_local.rs"]
mod local;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_reversal_stays_model_sensitive_even_with_many_draws() {
        let mut estimates = [[Difference::default(); sizing::SIZES]; 3];
        let mut moves = [None; sizing::SIZES];
        moves[0] = Some(PlayerAction::Fold);
        moves[1] = Some(PlayerAction::CheckCall);
        for _ in 0..64 {
            for (m, value) in [3., -4., 1.].into_iter().enumerate() {
                estimates[m][1].add_weighted(value, 1.);
            }
        }
        let r = resolve(
            &estimates,
            moves,
            0,
            [0.5; sizing::SIZES],
            &Config::default(),
        );
        assert_eq!(r.support, None);
        assert!(r.model_sensitive);
    }

    #[test]
    fn agreeing_models_still_need_effective_samples_and_edge() {
        let mut estimates = [[Difference::default(); sizing::SIZES]; 3];
        let mut moves = [None; sizing::SIZES];
        moves[0] = Some(PlayerAction::Fold);
        moves[1] = Some(PlayerAction::CheckCall);
        let config = Config::default();
        for n in 0..24 {
            for m in &mut estimates {
                m[1].add_weighted(2., 1.);
            }
            let r = resolve(&estimates, moves, 0, [1.5; sizing::SIZES], &config);
            assert_eq!(
                r.support,
                if n + 1 >= config.minimum_draws {
                    Some(1)
                } else {
                    None
                }
            );
        }
        assert_eq!(
            resolve(&estimates, moves, 0, [3.; sizing::SIZES], &config).support,
            None
        );
    }
}
