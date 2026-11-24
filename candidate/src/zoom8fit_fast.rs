//! Distillation and validation of the released profile-driven planner.
use super::*;
use std::collections::BTreeMap;
use std::time::Instant;

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long, default_value = "models/zoom8-fit-v1.nrf")]
    champion: PathBuf,
    #[command(subcommand)]
    mode: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// Compare or run the bounded real-time Adaptive Decision Engine.
    Adaptive(adaptive::Args),
    /// Compare heads-up river policies on paired full-table deals.
    RiverTrial(river_trial::Args),
    /// Attribute changes in the Adaptive river policy on matched deals.
    Attribution(attribution::Args),
    /// Train, score and independently evaluate public-history ranges.
    PublicRange(range::Args),
    QualityBench(quality_bench::Args),
    NeuralEval(neural_eval::Args),
    /// Export a diagnostic snapshot from an explicitly supplied legal trajectory.
    ActionOracle(action_oracle::Args),
    /// Independently evaluate eight-seat self-play average strategies.
    BlueprintEval(blueprint_eval::Args),
    /// Paired native Teacher comparison with frozen eight-seat Sharingan exports.
    MccfrEval(mccfr_eval::Args),
    CompactEval(compact_eval::Args),
    /// Analyze the released policies against independent rule and behavior references.
    Audit {
        #[command(subcommand)]
        operation: AuditMode,
    },
    Profile {
        #[arg(long, default_value_t = 600, value_parser = clap::value_parser!(u32).range(24..=20000))]
        hands: u32,
        #[arg(long, default_value_t = 44951)]
        seed: u64,
        #[arg(long)]
        load: Option<PathBuf>,
    },
    Collect {
        #[arg(long)]
        save: PathBuf,
        #[arg(long, default_value_t = 20000, value_parser = clap::value_parser!(u32).range(100..=200000))]
        positions: u32,
        #[arg(long)]
        seed: u64,
        #[arg(long, requires = "behavior")]
        parent_dataset: Option<PathBuf>,
        #[arg(long, requires = "parent_dataset")]
        behavior: Option<PathBuf>,
        /// Reproduce the original experimental streams and check dataset overlap.
        #[arg(long)]
        legacy_session_stream: bool,
        /// Label new eligible preflop states with more paired rollouts per continuation.
        #[arg(long, requires = "parent_dataset", conflicts_with = "legacy_session_stream", value_parser = clap::value_parser!(u32).range(64..=512))]
        preflop_label_samples: Option<u32>,
    },
    Export {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long, default_value_t = 5)]
        limit: usize,
    },
    Train {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        save: PathBuf,
        #[arg(long, default_value_t = 918113)]
        seed: u64,
        #[arg(long, default_value_t = 24, value_parser = clap::value_parser!(u32).range(1..=200))]
        epochs: u32,
        #[arg(long, default_value_t = 0.12)]
        a_margin: f32,
        #[arg(long, default_value_t = 0.10)]
        b_margin: f32,
        /// Replace only Student B's preflop network using the high-sample appendix.
        #[arg(long)]
        refine_preflop: Option<PathBuf>,
    },
    Compare {
        #[arg(long)]
        load: PathBuf,
        #[arg(long, value_enum, default_value = "calibration")]
        split: Split,
        #[arg(long, default_value_t = 600, value_parser = clap::value_parser!(u32).range(24..=100000))]
        deals: u32,
        #[arg(long)]
        performance: Option<PathBuf>,
        /// Evaluate a frozen candidate on the separate replication holdout.
        #[arg(long)]
        replication: bool,
    },
    Diagnose {
        #[arg(long, default_value_t = 160, value_parser = clap::value_parser!(u32).range(10..=2000))]
        per_street: u32,
        #[arg(long, default_value_t = 551851)]
        seed: u64,
    },
    Play {
        #[arg(long)]
        load: PathBuf,
        #[arg(long, value_enum)]
        student: model::Student,
        #[arg(long, default_value_t = 32, value_parser = clap::value_parser!(u64).range(1..=1000000))]
        hands: u64,
        #[arg(long, default_value_t = 44952)]
        seed: u64,
        #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u8).range(0..=5))]
        pool: u8,
        #[arg(long, value_parser = clap::value_parser!(u8).range(0..=7))]
        seat: Option<u8>,
        #[arg(long, value_delimiter = ',', value_parser = parse_stack)]
        stacks_bb: Option<Vec<u32>>,
        #[arg(long)]
        trace: bool,
        #[arg(long)]
        explain: bool,
    },
}

#[derive(Subcommand)]
enum AuditMode {
    /// Fit an offline value correction over the expanded, engine-legal size menu.
    Widen {
        #[arg(long)]
        load: PathBuf,
        #[arg(long)]
        save: PathBuf,
        #[arg(long, default_value_t = 56000, value_parser = clap::value_parser!(u32).range(128..=200000))]
        positions: u32,
        #[arg(long, default_value_t = 128, value_parser = clap::value_parser!(u32).range(64..=1024))]
        samples: u32,
        #[arg(long, default_value_t = 48, value_parser = clap::value_parser!(u32).range(1..=120))]
        epochs: u32,
        #[arg(long, default_value_t = 868291)]
        seed: u64,
        #[arg(long, default_value_t = 0.22)]
        margin: f32,
        #[arg(long, default_value_t = 0.08)]
        exposure_cost: f32,
    },
    Math {
        #[arg(long, default_value_t = 1874631)]
        seed: u64,
        #[arg(long, default_value_t = 2400, value_parser = clap::value_parser!(u32).range(8..=100000))]
        cases: u32,
    },
    States {
        #[arg(long)]
        load: PathBuf,
        #[arg(long)]
        candidate: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "calibration")]
        split: Split,
        #[arg(long, default_value_t = 800, value_parser = clap::value_parser!(u32).range(40..=20000))]
        positions: u32,
        #[arg(long, default_value_t = 192, value_parser = clap::value_parser!(u32).range(64..=1024))]
        samples: u32,
        #[arg(long)]
        details: Option<PathBuf>,
    },
    Collect {
        #[arg(long)]
        load: PathBuf,
        #[arg(long)]
        save: PathBuf,
        #[arg(long, default_value_t = 16000, value_parser = clap::value_parser!(u32).range(100..=100000))]
        positions: u32,
        #[arg(long, default_value_t = 96, value_parser = clap::value_parser!(u32).range(64..=512))]
        samples: u32,
    },
    Refit {
        #[arg(long)]
        load: PathBuf,
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long)]
        prior_dataset: PathBuf,
        #[arg(long)]
        save: PathBuf,
        #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u32).range(1..=100))]
        epochs: u32,
        #[arg(long, default_value_t = 661091)]
        seed: u64,
    },
    Compare {
        #[arg(long)]
        load: PathBuf,
        #[arg(long)]
        candidate: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "calibration")]
        split: Split,
        #[arg(long, default_value_t = 360, value_parser = clap::value_parser!(u32).range(72..=100000))]
        deals: u32,
        #[arg(long)]
        performance: Option<PathBuf>,
    },
}

struct Teacher<'a> {
    planner: planning::Planner<'a>,
    anchor_hash: [u8; 32],
    champion_hash: [u8; 32],
    fees: &'a Fees,
}

impl Teacher<'_> {
    fn gate(&self, hand: &Hand, profile: &opponents::Profile, base: PlayerAction) -> bool {
        profile.prefer_lookahead(hand) && self.planner.accepts(hand, base)
    }
}

#[cfg(windows)]
fn cpu_us() -> Option<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    impl FileTime {
        fn ticks(self) -> u64 {
            (u64::from(self.high) << 32) | u64::from(self.low)
        }
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(
            handle: isize,
            c: *mut FileTime,
            e: *mut FileTime,
            k: *mut FileTime,
            u: *mut FileTime,
        ) -> i32;
    }
    let [mut c, mut e, mut k, mut u] = std::array::from_fn(|_| FileTime::default());
    let ok = unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
    (ok != 0).then(|| (k.ticks() + u.ticks()) / 10)
}

#[cfg(windows)]
fn peak_memory() -> Option<usize> {
    #[repr(C)]
    struct Counters {
        size: u32,
        faults: u32,
        values: [usize; 8],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(handle: isize, counters: *mut Counters, size: u32) -> i32;
    }
    let mut counters = Counters {
        size: std::mem::size_of::<Counters>() as u32,
        faults: 0,
        values: [0; 8],
    };
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.size) };
    (ok != 0).then_some(counters.values[0])
}

#[cfg(not(windows))]
fn cpu_us() -> Option<u64> {
    None
}

#[cfg(not(windows))]
fn peak_memory() -> Option<usize> {
    None
}

fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

#[derive(Default)]
struct Latency(Vec<u64>);

#[derive(Serialize)]
struct Distribution {
    n: usize,
    p50_us: f64,
    p90_us: f64,
    p95_us: f64,
    p99_us: f64,
    max_us: f64,
    total_us: f64,
}

impl Latency {
    fn add(&mut self, value: u64) {
        self.0.push(value);
    }
    fn finish(mut self) -> Distribution {
        self.0.sort_unstable();
        let n = self.0.len();
        let at = |percentile: usize| {
            let idx = (n * percentile).div_ceil(100).saturating_sub(1);
            self.0.get(idx).copied().unwrap_or(0) as f64 / 1000.0
        };
        Distribution {
            n,
            p50_us: at(50),
            p90_us: at(90),
            p95_us: at(95),
            p99_us: at(99),
            max_us: at(100),
            total_us: self.0.iter().map(|&v| v as f64 / 1000.).sum(),
        }
    }
}

fn depth(hand: &Hand) -> usize {
    let actor = hand.to_act();
    usize::from(hand.stack(actor) + hand.hand_commit(actor) >= 100 * BB)
        + usize::from(hand.stack(actor) + hand.hand_commit(actor) >= 200 * BB)
}

fn players(hand: &Hand) -> usize {
    (hand.live_count() - 2).min(2)
}

fn initial(seed: u64, stacks: [u32; 8], fees: &Fees) -> Hand {
    let mut deck = fresh_deck();
    deck.shuffle(&mut SmallRng::seed_from_u64(seed));
    deal(deck, &stacks, fees, 0)
}

fn profile(
    teacher: &Teacher<'_>,
    hands: u32,
    seed: u64,
    student: Option<(&model::Model, [u8; 32])>,
) -> Result<(), String> {
    const PHASES: [&str; 6] = [
        "base",
        "profile",
        "settlement",
        "repeated_rollout",
        "planning",
        "local_decision",
    ];
    let mut phases: [Latency; 6] = Default::default();
    let profiles = practice::study_profiles(
        1500,
        teacher.planner.anchor,
        teacher.planner.rounds,
        teacher.fees,
    );
    let mut scopes = BTreeMap::<String, Latency>::new();
    let mut planned_scopes = BTreeMap::<String, Latency>::new();
    let mut sampled_actions = 0;
    let mut gate_count = 0;
    let mut rollouts = 0;
    let mut menu_counts = [0u64; ACTIONS + 1];
    let mut student_latency: [[Latency; 3]; 2] = Default::default();
    let mut student_routes = [[0u64; 6]; 2];
    let mut model_path_by_street = [[0u64; 4]; 2];
    let mut isolated = planning::ProjectionAudit {
        timing: true,
        ..Default::default()
    };
    // Warm the common preflop evaluator and the loaded base before measuring.
    let startup = initial(seed, [100 * BB; 8], teacher.fees);
    std::hint::black_box(teacher.planner.base(&startup));
    let cpu_start = cpu_us();
    let start = Instant::now();
    for i in 0..hands {
        let d = scramble(seed ^ u64::from(i) ^ 0xe911_37ad_6cf2_459b);
        let stack = random_stacks(&mut SmallRng::seed_from_u64(league::policy_seed(d)));
        let mut hand = initial(d, stack, teacher.fees);
        let pool = i as usize % league::POOLS.len();
        let p = &profiles[pool];
        let mut history = league::PublicHistory::default();
        let mut ordinals = Ordinals::default();
        while !hand.is_terminal() {
            let key = decision_seed(&hand, &mut ordinals, league::policy_seed(d));
            let started = Instant::now();
            let pstart = Instant::now();
            let base = teacher.planner.base(&hand);
            phases[0].add(elapsed_ns(pstart));
            let pstart = Instant::now();
            let supported = p.prefer_lookahead(&hand);
            phases[1].add(elapsed_ns(pstart));
            let pstart = Instant::now();
            let eligible = supported && teacher.planner.accepts(&hand, base);
            let selected = if eligible {
                gate_count += 1;
                teacher.planner.action(&hand, &history, key, None)
            } else {
                base
            };
            let planning = elapsed_ns(pstart);
            let total = elapsed_ns(started);
            let scope = format!(
                "{}/{}/{}/{}",
                STREET_NAMES[hand.street() as usize],
                depth(&hand),
                players(&hand),
                if eligible { "planned" } else { "ordinary" }
            );
            if eligible {
                phases[4].add(planning);
                planned_scopes
                    .entry(scope.clone())
                    .or_default()
                    .add(planning);
            }
            if let Some((m, _)) = student {
                let complex = hand.n_raises() >= 2
                    || (!hand.board().is_empty() && hand.live_count() >= 3)
                    || (0..8).any(|p| hand.all_in(p) && !hand.folded(p));
                for (idx, id) in [model::Student::A, model::Student::B]
                    .into_iter()
                    .enumerate()
                {
                    let started = Instant::now();
                    let base = teacher.planner.base(&hand);
                    let choice =
                        std::hint::black_box(m.choose(id, teacher, &hand, &history, p, base));
                    let strike = elapsed_ns(started);
                    student_latency[idx][0].add(strike);
                    if eligible {
                        student_latency[idx][1].add(strike);
                    }
                    if complex {
                        student_latency[idx][2].add(strike);
                    }
                    model_path_by_street[idx][hand.street() as usize] +=
                        u64::from(choice.confidence.is_some());
                    student_routes[idx][choice.route as usize] += 1;
                }
            }
            phases[5].add(total);
            scopes.entry(scope).or_default().add(total);
            let legal = menu(&hand).iter().flatten().count();
            if (eligible || (legal > 1 && (i as usize + hand.to_act()) % 11 == 0)) && legal != 0 {
                let mut audit = planning::ProjectionAudit {
                    timing: true,
                    ..Default::default()
                };
                let measured = Instant::now();
                teacher
                    .planner
                    .project_audit(&hand, &history, key, base, &mut audit);
                phases[3].add(elapsed_ns(measured));
                menu_counts[legal] += 1;
                rollouts += audit.end_to_end_rollouts_ns.len();
                sampled_actions += audit.sampled_actions;
                isolated.settlements_ns.extend(audit.settlements_ns);
                isolated
                    .end_to_end_rollouts_ns
                    .extend(audit.end_to_end_rollouts_ns);
            }
            let choice = if hand.to_act() == i as usize % 8 {
                selected
            } else {
                league::pool_action(
                    &hand,
                    pool,
                    key,
                    teacher.planner.anchor,
                    teacher.planner.rounds,
                )
            };
            history.record(&hand, choice);
            hand.apply(choice);
        }
    }
    phases[2].0 = isolated.settlements_ns;
    let decision_count = phases[5].0.len();
    let summaries: BTreeMap<_, _> = PHASES
        .into_iter()
        .zip(phases.map(Latency::finish))
        .collect();
    let student_latency = student_latency.map(|row| row.map(Latency::finish));
    let render = |map: BTreeMap<String, Latency>| {
        map.into_iter()
            .map(|(k, v)| (k, v.finish()))
            .collect::<BTreeMap<_, _>>()
    };
    let mut report = serde_json::json!({
        "format": "zoom8-fast-profile-v1", "release": !cfg!(debug_assertions),
        "platform": std::env::consts::OS, "seed": seed, "hands": hands, "decision_count": decision_count,
        "house_rules": teacher.fees, "anchor_sha256": hex(&teacher.anchor_hash), "champion_sha256": hex(&teacher.champion_hash),
        "latency": summaries,
        "cpu_us_process": cpu_start.zip(cpu_us()).map(|(a,b)|b-a),
        "peak_working_set_bytes": peak_memory(),
        "logical_cpus": std::thread::available_parallelism().ok().map(|n| n.get()),
        "processor_id": std::env::var("PROCESSOR_IDENTIFIER").ok(),
        "wall_us_process": elapsed_ns(start) as f64 / 1000.,
        "rollouts": rollouts, "simulated_actions": sampled_actions, "planned_decisions": gate_count,
        "per_rollout_including_settlement": Latency(isolated.end_to_end_rollouts_ns).finish(),
        "actions_per_root_histogram": menu_counts,
        "street_depth_players_scope": render(scopes), "planning_by_scope": render(planned_scopes),
        "scope_depth": ["50-<100", "100-<200", "200-300"], "scope_players": ["two", "three", "four-or-more"],
        "student_latency": student.map(|_|student_latency), "student_routes":student.map(|_|student_routes),
        "model_sha256":student.map(|(_,m)|hex(&m)), "model_path_by_street":model_path_by_street,
        "student_timing_columns":["all_decisions","same_profile_and_planner_eligible_states","pressure_multiway_or_all_in"],
        "timing_note": "local action pipeline in memory; isolated rollout measurements and sample instrumentation run separately from local decision latency",
    });
    report["engineering_gates"] = if let Some((_, sha)) = student {
        serde_json::json!([
            performance_gate(teacher, sha, &report, 0),
            performance_gate(teacher, sha, &report, 1)
        ])
    } else {
        serde_json::Value::Null
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    Ok(())
}

fn performance_gate(
    teacher: &Teacher<'_>,
    sha: [u8; 32],
    report: &serde_json::Value,
    student: usize,
) -> bool {
    let measures = &report["student_latency"][student];
    let timing = |phase: usize, key: &str| {
        measures[phase][key]
            .as_f64()
            .filter(|v| v.is_finite() && *v >= 0.)
    };
    report["format"] == "zoom8-fast-profile-v1"
        && report["platform"] == "windows"
        && report["release"] == true
        && report["model_sha256"] == hex(&sha)
        && report["anchor_sha256"] == hex(&teacher.anchor_hash)
        && report["champion_sha256"] == hex(&teacher.champion_hash)
        && serde_json::to_value(teacher.fees).ok().as_ref() == Some(&report["house_rules"])
        && measures[0]["n"].as_u64().is_some_and(|n| n >= 1000)
        && measures[1]["n"].as_u64().is_some_and(|n| n >= 100)
        && measures[2]["n"].as_u64().is_some_and(|n| n >= 100)
        && (0..4).all(|s| {
            report["model_path_by_street"][student][s]
                .as_u64()
                .is_some_and(|n| n >= 20)
        })
        && timing(0, "p95_us").is_some_and(|x| x <= 100_000.)
        && timing(2, "p99_us").is_some_and(|x| x <= 250_000.)
        && timing(1, "p99_us")
            .zip(report["latency"]["planning"]["p99_us"].as_f64())
            .is_some_and(|(x, t)| t.is_finite() && t > 0. && x <= t * 0.5)
}

pub(super) fn run(
    args: Args,
    anchor: &StackPolicy,
    anchor_hash: [u8; 32],
    fees: &Fees,
) -> Result<(), String> {
    let (champion, champion_hash) = read(&args.champion, anchor_hash, fees)?;
    let teacher = Teacher {
        planner: planning::Planner {
            anchor,
            rounds: &champion.rounds,
            samples: opponents::PORTFOLIO_SAMPLES,
        },
        anchor_hash,
        champion_hash,
        fees,
    };
    match args.mode {
        Mode::Adaptive(args) => adaptive::run(&teacher,args),
        Mode::RiverTrial(args) => river_trial::run(&teacher, args),
        Mode::Attribution(args) => attribution::run(&teacher, args),
        Mode::PublicRange(args) => range::run(&teacher, args),
        Mode::QualityBench(args) => quality_bench::entry(&teacher, args),
        Mode::NeuralEval(args) => neural_eval::run(&teacher, args),
        Mode::ActionOracle(args) => action_oracle::run(&teacher, args),
        Mode::BlueprintEval(args) => blueprint_eval::run(&teacher, args),
        Mode::MccfrEval(args) => mccfr_eval::run(&teacher, args),
        Mode::CompactEval(args) => compact_eval::run(&teacher, args),
        Mode::Audit { operation } => run_audit(&teacher, operation),
        Mode::Profile { hands, seed, load } => {
            let student = load
                .as_ref()
                .map(|path| model::Model::load(&teacher, path))
                .transpose()?;
            profile(
                &teacher,
                hands,
                seed,
                student.as_ref().map(|(m, sha)| (m, *sha)),
            )
        }
        Mode::Collect {
            save,
            positions,
            seed,
            parent_dataset,
            behavior,
            legacy_session_stream,
            preflop_label_samples,
        } => {
            if save.exists() {
                return Err("data destination already exists".into());
            }
            let dataset = if let (Some(previous), Some(model_path)) = (parent_dataset, behavior) {
                let (mut dataset, parent_sha) = data::load(&teacher, &previous)?;
                let (student, _) = model::Model::load(&teacher, &model_path)?;
                if student.dataset != parent_sha || dataset.seeds.contains(&seed) {
                    return Err(
                        "aggregation needs the exact parent dataset and a new campaign seed".into(),
                    );
                }
                let control = |role,
                               hand: &Hand,
                               history: &league::PublicHistory,
                               profile: &opponents::Profile,
                               _,
                               base| {
                    student
                        .choose(
                            model::Student::from_driver(role),
                            &teacher,
                            hand,
                            history,
                            profile,
                            base,
                        )
                        .action
                };
                dataset.rows.extend(data::collect(
                    &teacher,
                    seed,
                    positions,
                    Some(&control),
                    legacy_session_stream,
                    preflop_label_samples,
                )?);
                dataset.seeds.push(seed);
                dataset
            } else {
                data::Dataset {
                    anchor: teacher.anchor_hash,
                    teacher: teacher.champion_hash,
                    fees: teacher.fees.clone(),
                    seeds: vec![seed],
                    rows: data::collect(&teacher, seed, positions, None, legacy_session_stream, None)?,
                }
            };
            data::validate_groups(&dataset)?;
            write_envelope(&save, data::MAGIC, &dataset)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&data::summary(&dataset)).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        Mode::Export { dataset, limit } => {
            let (data, _) = data::load(&teacher, &dataset)?;
            for row in data.rows.iter().take(limit) {
                println!("{}", serde_json::to_string(row).map_err(|e| e.to_string())?);
            }
            Ok(())
        }
        Mode::Train {
            dataset,
            save,
            seed,
            epochs,
            a_margin,
            b_margin,
            refine_preflop,
        } => {
            if save.exists()
                || ![a_margin, b_margin]
                    .into_iter()
                    .all(|v| (0.0..=2.0).contains(&v))
            {
                return Err("model destination exists or decision margin is invalid".into());
            }
            let (dataset, digest) = data::load(&teacher, &dataset)?;
            let (candidate, mut report) = if let Some(path) = refine_preflop {
                let (parent, parent_sha) = model::Model::load(&teacher, &path)?;
                model::refine_preflop(parent, parent_sha, dataset, digest, seed, epochs, b_margin)?
            } else {
                model::fit(&teacher, dataset, digest, seed, epochs, a_margin, b_margin)?
            };
            write_envelope(&save, model::MAGIC, &candidate)?;
            report["model_sha256"] =
                hex(&hash(&fs::read(&save).map_err(|e| e.to_string())?)).into();
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        Mode::Compare {
            load,
            split,
            deals,
            performance,
            replication,
        } => {
            let (m, sha) = model::Model::load(&teacher, &load)?;
            let performance: Option<serde_json::Value> = performance
                .map(|path| {
                    serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
                        .map_err(|e| e.to_string())
                })
                .transpose()?;
            let report = eval::evaluate(&teacher, &m, sha, split, deals, performance.as_ref(), replication)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        Mode::Diagnose { per_street, seed } => {
            let report = data::diagnose(&teacher, per_street as usize, seed)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        Mode::Play {
            load,
            student,
            hands,
            seed,
            pool,
            seat,
            stacks_bb,
            trace,
            explain,
        } => {
            let (m, _) = model::Model::load(&teacher, &load)?;
            let stacks = stacks_bb
                .map(|v| v.try_into().map_err(|_| "supply eight stacks"))
                .transpose()?;
            eval::play(
                &teacher,
                &m,
                student,
                hands,
                seed,
                usize::from(pool),
                seat,
                stacks,
                trace,
                explain,
            )
        }
    }
}

fn run_audit(teacher: &Teacher<'_>, operation: AuditMode) -> Result<(), String> {
    // Windows reserves 1 MiB on the main thread. Building the independent
    // markets and serializing the detailed report can exceed that reserve.
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("teacher-audit".into())
            .stack_size(16 * 1024 * 1024)
            .spawn_scoped(scope, || audit_report(teacher, operation))
            .map_err(|e| e.to_string())?
            .join()
            .map_err(|_| "teacher audit worker panicked".to_owned())?
    })
}

fn audit_report(teacher: &Teacher<'_>, operation: AuditMode) -> Result<(), String> {
    let report = match operation {
        AuditMode::Widen { load, save, positions, samples, epochs, seed, margin, exposure_cost } => {
            if save.exists() || !(0.05..=2.).contains(&margin) || !(0.0..=1.).contains(&exposure_cost) {
                return Err("sizing output exists or decision/exposure margins are invalid".into());
            }
            let (mut original, original_sha) = model::Model::load(teacher, &load)?;
            if original.has_sizing() {
                return Err("load the frozen original Student B as sizing fallback".into());
            }
            let (head, mut stats) = audit_states::fit_sizing(teacher, &original, original_sha, positions, samples, epochs, seed, margin, exposure_cost)?;
            original.save_sizing(&save, head)?;
            stats["model_sha256"] = hex(&hash(&fs::read(&save).map_err(|e|e.to_string())?)).into();
            stats
        }
        AuditMode::Math { seed, cases } => audit_math::run(seed, cases)?,
        AuditMode::States { load, candidate, split, positions, samples, details } => {
            let original = model::Model::load(teacher, &load)?;
            let candidate = candidate.map(|path| model::Model::load(teacher, &path)).transpose()?;
            audit_states::audit(teacher, &original, candidate.as_ref().unwrap_or(&original),
                split, positions, samples, details.as_deref())?
        }
        AuditMode::Collect { load, save, positions, samples } => {
            let (original, digest) = model::Model::load(teacher, &load)?;
            let dataset = audit_states::collect(teacher, &original, positions, samples)?;
            write_envelope(&save, data::MAGIC, &dataset)?;
            serde_json::json!({"format":"zoom8-audit-labels-v1","report":data::summary(&dataset),
                "prior_model":hex(&digest),"samples_per_continuation":samples,
                "dataset_sha256":hex(&hash(&fs::read(&save).map_err(|e|e.to_string())?))})
        }
        AuditMode::Refit { load, dataset, prior_dataset, save, epochs, seed } => {
            let (original, digest) = model::Model::load(teacher, &load)?;
            let (prior, prior_digest) = data::load(teacher,&prior_dataset)?;
            let (labels, labels_digest) = data::load(teacher,&dataset)?;
            let (result, mut report) = model::refit_for_audit(original,digest,prior,prior_digest,labels,labels_digest,seed,epochs)?;
            result.save_audit(&save)?;
            report["model_sha256"] = hex(&hash(&fs::read(&save).map_err(|e|e.to_string())?)).into();
            report
        }
        AuditMode::Compare { load, candidate, split, deals, performance } => {
            let original = model::Model::load(teacher,&load)?;
            let candidate = candidate.map(|path| model::Model::load(teacher,&path)).transpose()?;
            let (version, hash) = candidate.as_ref().unwrap_or(&original);
            let perf: Option<serde_json::Value> = performance.map(|path| {
                let bytes = fs::read(path).map_err(|e|e.to_string())?;
                serde_json::from_slice(&bytes).map_err(|e|e.to_string())
            }).transpose()?;
            eval::evaluate_audit(teacher,&original.0,version,original.1,*hash,split,deals,perf.as_ref())?
        }
    };
    println!("{}",serde_json::to_string_pretty(&report).map_err(|e|e.to_string())?);
    Ok(())
}

#[path = "zoom8fit_fast_data.rs"]
mod data;

#[path = "zoom8fit_fast_model.rs"]
mod model;

#[path = "zoom8fit_fast_eval.rs"]
mod eval;

#[path = "zoom8fit_audit_behavior.rs"]
mod audit_behavior;
#[path = "zoom8fit_audit_math.rs"]
mod audit_math;
#[path = "zoom8fit_audit_states.rs"]
mod audit_states;
#[path = "zoom8fit_sizing.rs"]
mod sizing;

#[path = "zoom8fit_adaptive.rs"]
mod adaptive;
#[path = "zoom8fit_river_trial.rs"]
mod river_trial;
#[path = "zoom8fit_attribution.rs"]
mod attribution;
#[path = "zoom8fit_public_range.rs"]
mod public_range;
#[path = "zoom8fit_range_data.rs"]
mod range_data;
#[path = "zoom8fit_quality_bench.rs"]
mod quality_bench;
#[path = "zoom8fit_range_bench.rs"]
mod range_bench;
#[path = "zoom8fit_range.rs"]
mod range;
#[path = "zoom8fit_blueprint_eval.rs"]
mod blueprint_eval;
#[path = "zoom8fit_mccfr_eval.rs"]
mod mccfr_eval;

#[path = "zoom8fit_quality.rs"]
pub(super) mod quality;

#[path = "zoom8fit_action_oracle.rs"]
mod action_oracle;

#[path = "zoom8fit_neural_eval.rs"]
mod neural_eval;

#[path = "zoom8fit_compact_eval.rs"]
mod compact_eval;
