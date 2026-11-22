//! Isolated experiment. The practice launcher continues to use frozen Teacher.
use super::*;
use crate::engine::Street;
use std::io::Write;
use std::time::Duration;

#[path = "zoom8fit_river_trial_bench.rs"]
mod bench;

#[path = "zoom8fit_river_independent.rs"]
mod independent;

const DECISION_LIMIT_MS: u64 = 3000;
const RETURN_RESERVE_MS: u64 = 100;
const CFR_ITERATIONS: usize = 96;
const CFR_MIN_ITERATIONS: usize = 32;
const CFR_MAX_NODES: usize = 128;

#[derive(Clone, Copy, Debug)]
pub(super) enum Arm {
    Teacher,
    Adaptive,
    Deep,
    Cfr,
}

pub(super) struct TrialDecision {
    pub action: PlayerAction,
    pub elapsed_us: f64,
    pub fallback: Option<&'static str>,
    pub empty_ranges: u32,
    pub uniform_ranges: u32,
    pub iterations: u64,
}

pub(super) fn eligible(hand: &Hand) -> bool {
    !hand.is_terminal()
        && hand.street() == Street::River
        && hand.live_count() == 2
        && (0..hand.num_players()).all(|p| hand.folded(p) || !hand.all_in(p) && hand.stack(p) > 0)
        && hand.raise_bounds().is_some()
}

pub(super) fn menu(hand: &Hand, raise_limit: u8) -> Vec<PlayerAction> {
    let mut actions = Vec::with_capacity(5);
    if !hand.can_check() {
        actions.push(PlayerAction::Fold);
    }
    actions.push(PlayerAction::CheckCall);
    if let Some((lo, hi)) = hand
        .raise_bounds()
        .filter(|_| hand.n_raises() < raise_limit)
    {
        let pot = hand.pot() + hand.to_call();
        for target in [hand.current_bet() + pot / 2, hand.current_bet() + pot, hi] {
            let action = PlayerAction::RaiseTo(target.clamp(lo, hi));
            if !actions.contains(&action) {
                actions.push(action);
            }
        }
    }
    actions
}

pub(super) fn choose(
    arm: Arm,
    teacher: &Teacher<'_>,
    student: &model::Model,
    config: &adaptive::Config,
    hand: &Hand,
    history: &league::PublicHistory,
    full: &[adaptive::beliefs::Event],
    profile: &opponents::Profile,
    key: u64,
) -> TrialDecision {
    let start = Instant::now();
    let decide = |policy| {
        adaptive::decide(
            policy, teacher, student, config, 3, hand, history, full, profile, key,
        )
    };
    let mut result = TrialDecision {
        action: PlayerAction::CheckCall,
        elapsed_us: 0.,
        fallback: None,
        empty_ranges: 0,
        uniform_ranges: 0,
        iterations: 0,
    };
    match arm {
        Arm::Teacher => result.action = decide(adaptive::Policy::Teacher).action,
        Arm::Adaptive => {
            let ordinary = decide(adaptive::Policy::Adaptive);
            result.action = ordinary.action;
            result.iterations = u64::from(ordinary.samples);
            result.fallback = ordinary.timed_out.then_some("adaptive-timeout");
        }
        Arm::Deep | Arm::Cfr => {
            result.action = decide(adaptive::Policy::Teacher).action;
            let deadline = start + Duration::from_millis(DECISION_LIMIT_MS - RETURN_RESERVE_MS);
            let beliefs = adaptive::beliefs::Beliefs::new(hand, profile);
            if let Some(pair) = beliefs.paired_ranges(hand, full, deadline) {
                result.empty_ranges =
                    pair.evidence_events.iter().filter(|&&n| n == 0).count() as u32;
                result.uniform_ranges =
                    pair.uniform.iter().filter(|&&uniform| uniform).count() as u32;
                let ranges = [&pair.weights[0][..], &pair.weights[1][..]];
                let raise_limit = hand.n_raises().saturating_add(2);
                let common_menu = |state: &Hand| menu(state, raise_limit);
                let action = match arm {
                    Arm::Deep => {
                        let (action, draws) = adaptive::matched_river(
                            teacher,
                            student,
                            config,
                            hand,
                            history,
                            profile,
                            &beliefs,
                            ranges[1],
                            &common_menu,
                            key,
                            deadline,
                        );
                        result.iterations = u64::from(draws);
                        action.ok_or("deep-timeout-or-empty-support")
                    }
                    Arm::Cfr => {
                        let (action, iterations) =
                            solve_cfr(hand, ranges, &common_menu, key, deadline, None);
                        result.iterations = iterations;
                        action
                    }
                    _ => unreachable!(),
                };
                match action {
                    Ok(action) if Instant::now() < deadline && adaptive::legal(hand, action) => {
                        result.action = action;
                    }
                    Ok(_) => result.fallback = Some("late-or-illegal-candidate"),
                    Err(reason) => result.fallback = Some(reason),
                }
            } else {
                result.fallback = Some("range-deadline-or-invalid");
            }
        }
    }
    result.elapsed_us = start.elapsed().as_secs_f64() * 1e6;
    result
}

type Response<'a> = &'a dyn Fn(&Hand, [u8; 2], &[PlayerAction]) -> Vec<f64>;

fn solve_cfr(
    hand: &Hand,
    ranges: [&[f64]; 2],
    menu: &impl Fn(&Hand) -> Vec<PlayerAction>,
    key: u64,
    deadline: Instant,
    response: Option<Response<'_>>,
) -> (Result<PlayerAction, &'static str>, u64) {
    use crate::river::RiverSolver;
    let solver = match response {
        Some(response) => RiverSolver::build_zoom_with_response(
            hand,
            ranges,
            menu,
            CFR_MAX_NODES,
            deadline,
            Some(response),
        ),
        None => RiverSolver::build_zoom(hand, ranges, menu, CFR_MAX_NODES, deadline),
    };
    let Some(mut solver) = solver else {
        return (Err("cfr-tree-or-deadline"), 0);
    };
    let iterations = solver.solve_until(CFR_ITERATIONS, deadline) as u64;
    if iterations < CFR_MIN_ITERATIONS as u64 {
        return (Err("cfr-incomplete"), iterations);
    }
    // The actual Hero cards enter the CFR strategy only at this lookup.
    let action = solver
        .root_concrete_strategy(hand.hole(hand.to_act()))
        .and_then(|(actions, probabilities)| {
            let mut rng = SmallRng::seed_from_u64(scramble(key ^ 0x9e1b_6c54_d772_c817));
            let mut draw = rng.random::<f64>();
            actions
                .into_iter()
                .zip(probabilities)
                .find_map(|(action, probability)| {
                    draw -= probability;
                    (draw < 0.).then_some(action)
                })
        })
        .ok_or("cfr-missing-strategy");
    (action, iterations)
}

fn choose_factor(
    calibration: &independent::Calibration,
    use_new_range: bool,
    use_new_response: bool,
    teacher: &Teacher<'_>,
    student: &model::Model,
    config: &adaptive::Config,
    hand: &Hand,
    history: &league::PublicHistory,
    full: &[adaptive::beliefs::Event],
    path: &[(Hand, PlayerAction)],
    profile: &opponents::Profile,
    key: u64,
) -> TrialDecision {
    if !use_new_range && !use_new_response {
        return choose(
            Arm::Cfr,
            teacher,
            student,
            config,
            hand,
            history,
            full,
            profile,
            key,
        );
    }
    let start = Instant::now();
    let mut result = choose(
        Arm::Teacher,
        teacher,
        student,
        config,
        hand,
        history,
        full,
        profile,
        key,
    );
    let deadline = start + Duration::from_millis(DECISION_LIMIT_MS - RETURN_RESERVE_MS);
    let ranges = if use_new_range {
        calibration.paired_ranges(hand, path, deadline)
    } else {
        adaptive::beliefs::Beliefs::new(hand, profile)
            .paired_ranges(hand, full, deadline)
            .map(|pair| {
                result.empty_ranges =
                    pair.evidence_events.iter().filter(|&&n| n == 0).count() as u32;
                result.uniform_ranges =
                    pair.uniform.iter().filter(|&&uniform| uniform).count() as u32;
                pair.weights
            })
    };
    if let Some(ranges) = ranges {
        let raise_limit = hand.n_raises().saturating_add(2);
        let menu = |state: &Hand| menu(state, raise_limit);
        let response =
            |state: &Hand, hole, legal: &[PlayerAction]| calibration.response(state, hole, legal);
        let response = use_new_response.then_some(&response as Response<'_>);
        let (action, iterations) = solve_cfr(
            hand,
            [&ranges[0], &ranges[1]],
            &menu,
            key,
            deadline,
            response,
        );
        result.iterations = iterations;
        match action {
            Ok(action) if Instant::now() < deadline && adaptive::legal(hand, action) => {
                result.action = action;
            }
            Ok(_) => result.fallback = Some("late-or-illegal-candidate"),
            Err(reason) => result.fallback = Some(reason),
        }
    } else {
        result.fallback = Some("range-deadline-or-invalid");
    }
    result.elapsed_us = start.elapsed().as_secs_f64() * 1e6;
    result
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long, default_value = "models/zoom8-fast-v1-r3.nrf")]
    load: PathBuf,
    #[arg(long, default_value = "models/adaptive-v1.json")]
    config: PathBuf,
    #[arg(long, value_enum)]
    phase: bench::Phase,
    #[arg(long, value_parser = clap::value_parser!(u32).range(6..=1_000_000))]
    deals: u32,
    #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u64).range(1..=1440))]
    budget_minutes: u64,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    freeze: Option<PathBuf>,
    #[arg(long)]
    correctness: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Freeze {
    authorized: bool,
    deals_per_cell: u32,
    final_budget_minutes: u64,
    executable_sha256: String,
    config_sha256: String,
    student_sha256: String,
    anchor_sha256: String,
    teacher_sha256: String,
    frozen_deck_domain: String,
}

pub(super) fn run(teacher: &Teacher<'_>, args: Args) -> Result<(), String> {
    let (student, student_hash) = model::Model::load(teacher, &args.load)?;
    let config = adaptive::Config::read(Some(&args.config))?;
    let executable_hash = digest_file(&std::env::current_exe().map_err(|e| e.to_string())?)?;
    let config_hash = digest_file(&args.config)?;
    let student_hash = hex(&student_hash);
    if config.budgets_ms[3] != DECISION_LIMIT_MS {
        return Err("the registered shared decision budget is 3000 ms".into());
    }
    let correctness_hash = if args.phase.requires_calibration() {
        if matches!(args.phase, bench::Phase::Factor)
            && (args.deals != 48 || args.budget_minutes != 8)
        {
            return Err("the frozen factor design uses 48 deals per cell and 8 minutes".into());
        }
        if matches!(args.phase, bench::Phase::PromotionPilot)
            && (args.deals != 24 || args.budget_minutes != 6)
        {
            return Err("the frozen promotion pilot uses 24 deals per cell and 6 minutes".into());
        }
        let path = args
            .correctness
            .as_ref()
            .ok_or("factor phase requires --correctness")?;
        let raw = fs::read(path).map_err(|e| e.to_string())?;
        let correctness: serde_json::Value =
            serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        if correctness["format"] != "zoom8-independent-river-matrix-v1"
            || correctness["status"] != "PASS"
            || correctness["tolerances"]["deployed_iterations"] != CFR_ITERATIONS
            || correctness["tolerances"]["deployed_nashconv_pots"] != 0.02
        {
            return Err("the independent reference gate must pass before the factor test".into());
        }
        Some(hex(&hash(&raw)))
    } else {
        None
    };
    let deck_domain = format!("{:016x}", args.phase.domain());
    let freeze_hash = if args.phase.is_blind() {
        let path = args
            .freeze
            .as_ref()
            .ok_or("final phase requires --freeze")?;
        let raw = fs::read(path).map_err(|e| e.to_string())?;
        let freeze: Freeze = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        if !freeze.authorized
            || freeze.deals_per_cell != args.deals
            || freeze.final_budget_minutes != args.budget_minutes
            || freeze.config_sha256 != config_hash
            || freeze.student_sha256 != student_hash
            || freeze.anchor_sha256 != hex(&teacher.anchor_hash)
            || freeze.teacher_sha256 != hex(&teacher.champion_hash)
            || freeze.frozen_deck_domain != deck_domain
            || freeze.executable_sha256 != executable_hash
        {
            return Err("the frozen plan does not authorize this final run or executable".into());
        }
        Some(hex(&hash(&raw)))
    } else {
        None
    };
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args.output)
        .map_err(|e| format!("cannot create {}: {e}", args.output.display()))?;
    if freeze_hash.is_some() {
        reserve_blind(&deck_domain)?;
    }
    let mut report = bench::run(
        teacher,
        &student,
        &config,
        args.deals,
        args.phase,
        args.budget_minutes,
    )?;
    report["strategy"] = serde_json::json!({
        "range_and_action_alignment": "C/D share public ranges and capped half-pot, pot and jam",
        "additional_raise_cap": 2,
        "cfr_max_iterations": CFR_ITERATIONS,
        "cfr_min_iterations": CFR_MIN_ITERATIONS,
        "decision_limit_ms": DECISION_LIMIT_MS,
        "return_reserve_ms": RETURN_RESERVE_MS,
    });
    report["artifacts"] = serde_json::json!({
        "executable_sha256": executable_hash,
        "config_sha256": config_hash,
        "student_sha256": student_hash,
        "freeze_sha256": freeze_hash,
        "correctness_sha256": correctness_hash,
    });
    let mut bytes = serde_json::to_vec_pretty(&report).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    output.write_all(&bytes).map_err(|e| e.to_string())?;
    println!("Wrote {}", args.output.display());
    Ok(())
}

fn digest_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    Ok(hex(&hash(&bytes)))
}

fn reserve_blind(deck_domain: &str) -> Result<(), String> {
    let local =
        std::env::var_os("LOCALAPPDATA").ok_or("LOCALAPPDATA is required for the blind lock")?;
    let folder = PathBuf::from(local).join("eightzoom").join("river-trial");
    fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(folder.join(format!("{deck_domain}.blind-started")))
        .map_err(|e| format!("cannot reserve the single final run: {e}"))?;
    Ok(())
}
