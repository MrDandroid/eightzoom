//! Standalone public-range experiment and frozen production integration.
use super::*;
use std::cell::{Cell, RefCell};
use std::io::Write;
use std::time::Duration;

pub(super) struct RangeDecision {
    pub action: PlayerAction,
    pub elapsed_us: f64,
    pub fallback: Option<&'static str>,
    pub empty_ranges: u32,
    pub uniform_ranges: u32,
    pub cold_ranges: u32,
    pub low_confidence_ranges: u32,
    pub samples: u32,
    pub range_attempted: bool,
    pub range_used: bool,
}

pub(super) fn choose_candidate(
    teacher: &Teacher<'_>,
    student: &model::Model,
    config: &adaptive::Config,
    model: &public_range::Model,
    hand: &Hand,
    history: &league::PublicHistory,
    full: &[adaptive::beliefs::Event],
    path: &[(Hand, PlayerAction)],
    profiles: &public_range::Profiles,
    ids: &[u64; 8],
    profile: &opponents::Profile,
    key: u64,
) -> RangeDecision {
    let start = Instant::now();
    let attempted = Cell::new(false);
    let metrics = RefCell::new(None);
    let prepare = |state: &Hand, deadline| {
        attempted.set(true);
        let prepared = model.prepare(state, path, profiles, ids, deadline)?;
        *metrics.borrow_mut() = Some(prepared.metrics.clone());
        Some(prepared)
    };
    let result = adaptive::decide_with_river_input(
        adaptive::Policy::Adaptive,
        teacher,
        student,
        config,
        3,
        hand,
        history,
        full,
        profile,
        key,
        adaptive::RiverInput::Learned(&prepare),
    );
    let metrics = metrics.into_inner();
    RangeDecision {
        action: result.action,
        elapsed_us: start.elapsed().as_secs_f64() * 1e6,
        fallback: (result.timed_out || result.reason == "public-range-unavailable")
            .then_some(result.reason),
        empty_ranges: metrics.as_ref().map_or(0, |m| m.empty as u32),
        uniform_ranges: metrics.as_ref().map_or(0, |m| m.uniform as u32),
        cold_ranges: metrics.as_ref().map_or(0, |m| m.cold as u32),
        low_confidence_ranges: metrics.as_ref().map_or(0, |m| m.low_confidence as u32),
        samples: result.samples,
        range_attempted: attempted.get(),
        range_used: metrics.is_some() && result.samples > 0,
    }
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[command(subcommand)]
    operation: Operation,
}

#[derive(Subcommand)]
enum Operation {
    Config {
        #[arg(long)]
        output: PathBuf,
    },
    Train {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        config: Option<PathBuf>,
    },
    Score {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        rows: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, value_enum)]
        phase: Phase,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        freeze: Option<PathBuf>,
    },
    Trace {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        profiles: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 174381)]
        seed: u64,
        #[arg(long, default_value_t = 0)]
        source: usize,
        #[arg(long, default_value_t = 1)]
        style: usize,
    },
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Phase {
    Dev,
    Final,
}

#[derive(Deserialize)]
struct Freeze {
    authorized: bool,
    deals_per_cell: u32,
    final_seconds: u64,
    executable_sha256: String,
    model_sha256: String,
    protocol_sha256: String,
    student_sha256: String,
    adaptive_config_sha256: String,
}

fn read_model(path: &Path) -> Result<public_range::Model, String> {
    serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
}

fn write_new(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    let mut bytes = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    file.write_all(&bytes).map_err(|e| e.to_string())
}

fn digest(path: &Path) -> Result<String, String> {
    Ok(hex(&hash(&fs::read(path).map_err(|e| e.to_string())?)))
}

pub(super) fn run(teacher: &Teacher<'_>, args: Args) -> Result<(), String> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("public-range-v1".into())
            .stack_size(16 * 1024 * 1024)
            .spawn_scoped(scope, || {
                rayon::ThreadPoolBuilder::new()
                    .stack_size(16 * 1024 * 1024)
                    .build().map_err(|e| e.to_string())?
                    .install(|| entry(teacher, args))
            }).map_err(|e| e.to_string())?
            .join().map_err(|_| "public-range worker panicked".to_string())?
    })
}

fn entry(teacher: &Teacher<'_>, args: Args) -> Result<(), String> {
    match args.operation {
        Operation::Config { output } => write_new(&output, &public_range::Config::default())?,
        Operation::Train {
            model,
            output,
            config,
        } => {
            let (observations, mut report) = range_data::train(teacher)?;
            let settings: public_range::Config = match config {
                Some(path) => serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?,
                None => Default::default(),
            };
            let fitted = public_range::Model::fit(&observations, settings);
            write_new(&model, &fitted)?;
            let restored = read_model(&model)?;
            if serde_json::to_vec(&fitted).map_err(|e| e.to_string())?
                != serde_json::to_vec(&restored).map_err(|e| e.to_string())?
            {
                return Err("model save/restore mismatch".into());
            }
            report["model_sha256"] = digest(&model)?.into();
            report["observations"] = observations.len().into();
            write_new(&output, &report)?;
        }
        Operation::Score {
            model,
            rows,
            output,
        } => {
            let fitted = read_model(&model)?;
            let mut report = range_data::evaluate(teacher, &fitted, &rows)?;
            report["model_sha256"] = digest(&model)?.into();
            report["rows_sha256"] = digest(&rows)?.into();
            write_new(&output, &report)?;
        }
        Operation::Bench {
            model,
            phase,
            output,
            freeze,
        } => {
            let fitted = read_model(&model)?;
            let (student, _) =
                model::Model::load(teacher, Path::new("models/zoom8-fast-v1-r3.nrf"))?;
            let config = adaptive::Config::read(Some(Path::new("models/adaptive-v1.json")))?;
            let executable = digest(&std::env::current_exe().map_err(|e| e.to_string())?)?;
            let model_hash = digest(&model)?;
            let protocol_hash = digest(Path::new(
                "experiments/reports/public-range-v1-protocol.json",
            ))?;
            let (deals, domain, seconds) = match phase {
                Phase::Dev => (12, 0x17bd_e670_0ca9_352f, 600),
                Phase::Final => {
                    let path = freeze.as_ref().ok_or("final requires --freeze")?;
                    let frozen: Freeze =
                        serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
                            .map_err(|e| e.to_string())?;
                    if !frozen.authorized
                        || frozen.executable_sha256 != executable
                        || frozen.model_sha256 != model_hash
                        || frozen.protocol_sha256 != protocol_hash
                        || frozen.student_sha256
                            != digest(Path::new("models/zoom8-fast-v1-r3.nrf"))?
                        || frozen.adaptive_config_sha256
                            != digest(Path::new("models/adaptive-v1.json"))?
                    {
                        return Err("frozen range experiment does not authorize this final".into());
                    }
                    if output.exists() {
                        return Err("raw report already exists".into());
                    }
                    let folder = PathBuf::from(
                        std::env::var_os("LOCALAPPDATA").ok_or("LOCALAPPDATA missing")?,
                    )
                    .join("eightzoom")
                    .join("public-range");
                    fs::create_dir_all(&folder).map_err(|e| e.to_string())?;
                    fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(folder.join("749ac8f40d3681be.started"))
                        .map_err(|e| e.to_string())?;
                    (
                        frozen.deals_per_cell,
                        0x749a_c8f4_0d36_81be,
                        frozen.final_seconds,
                    )
                }
            };
            let mut report =
                range_bench::run(teacher, &student, &config, &fitted, deals, domain, seconds)?;
            report["artifacts"] = serde_json::json!({
                "executable_sha256":executable,"model_sha256":model_hash,"protocol_sha256":protocol_hash,
                "student_sha256":digest(Path::new("models/zoom8-fast-v1-r3.nrf"))?,
                "adaptive_config_sha256":digest(Path::new("models/adaptive-v1.json"))?,
                "freeze_sha256":freeze.as_ref().map(|p|digest(p)).transpose()?,
            });
            write_new(&output, &report)?;
        }
        Operation::Trace {
            model,
            profiles,
            output,
            seed,
            source,
            style,
        } => {
            if source >= 3 || style >= 6 {
                return Err("source must be 0..2, style 0..5".into());
            }
            let fitted = read_model(&model)?;
            let mut people: public_range::Profiles = if profiles.exists() {
                serde_json::from_slice(&fs::read(&profiles).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?
            } else {
                Default::default()
            };
            let population = range_data::Population::new(source, seed, teacher.fees);
            let ids = std::array::from_fn(|p| population.player_id(style, p));
            let mut hand = initial(
                seed,
                std::array::from_fn(|p| (50 + p as u32 * 31) * BB),
                teacher.fees,
            );
            let mut path = Vec::new();
            let mut trace = None;
            let mut ordinal = 0;
            while !hand.is_terminal() {
                if hand.board().len() >= 3 && hand.live_count() >= 2 && trace.is_none() {
                    trace=fitted.prepare_with_trace(&hand,&path,&people,&ids,Instant::now()+Duration::from_secs(3))
                        .map(|p|serde_json::json!({"board":hand.board(),"hero":hand.to_act(),"hero_hole":hand.hole(hand.to_act()),"metrics":p.metrics,"updates":p.trace}));
                }
                let action = population.action(&hand, style, scramble(seed ^ ordinal));
                path.push((hand.clone(), action));
                hand.apply(action);
                ordinal += 1;
            }
            for (before, action) in &path {
                people.observe(ids[before.to_act()], before, *action);
            }
            let snapshot = serde_json::to_vec_pretty(&people).map_err(|e| e.to_string())?;
            let restored: public_range::Profiles =
                serde_json::from_slice(&snapshot).map_err(|e| e.to_string())?;
            if serde_json::to_vec(&people).map_err(|e| e.to_string())?
                != serde_json::to_vec(&restored).map_err(|e| e.to_string())?
            {
                return Err("profile save/restore mismatch".into());
            }
            fs::write(&profiles, snapshot).map_err(|e| e.to_string())?;
            write_new(
                &output,
                &serde_json::json!({"model_sha256":digest(&model)?,"profile_sha256":digest(&profiles)?,"public_events":path.len(),"trace":trace,"profiles":people}),
            )?;
        }
    }
    Ok(())
}
