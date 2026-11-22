//! Versioned eight-seat blueprint training and public-state inference.
use crate::blueprint::{History, Policy, Profile, TrainLimits, Training};
use crate::blueprint_mccfr::Algorithm;
use crate::cards::{fresh_deck, parse_cards};
use crate::engine::{Hand, PlayerAction};
use clap::{Args as ClapArgs, Subcommand, ValueEnum};
use rand::{rngs::SmallRng, seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(ClapArgs)]
pub struct Args {
    #[command(subcommand)]
    operation: Operation,
}

#[derive(Subcommand)]
enum Operation {
    Compare {
        #[arg(long)]
        left: PathBuf,
        #[arg(long)]
        right: PathBuf,
        #[arg(long)]
        profile: Option<PathBuf>,
        #[arg(long)]
        output: PathBuf,
    },
    Profile {
        #[arg(long)]
        output: PathBuf,
    },
    Train {
        #[arg(long)]
        profile: Option<PathBuf>,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, value_enum)]
        algorithm: Option<Variant>,
        #[arg(long, default_value_t = 10000)]
        traversals: u64,
        #[arg(long, default_value_t = 2000000)]
        max_nodes: usize,
        #[arg(long, default_value_t = 1200)]
        max_seconds: u64,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        policy: PathBuf,
        #[arg(long)]
        report: PathBuf,
    },
    Inspect {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        profile: Option<PathBuf>,
    },
    Play {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        profile: Option<PathBuf>,
        #[arg(long, default_value_t = 16)]
        hands: u64,
        #[arg(long, default_value_t = 0x2f54713a)]
        seed: u64,
        #[arg(long)]
        trace: bool,
    },
    Decide {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        profile: Option<PathBuf>,
        #[arg(long)]
        state: PathBuf,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum Variant {
    Linear,
    Vanilla,
    CfrPlus,
}

impl Variant {
    fn algorithm(self) -> Algorithm {
        match self {
            Self::Linear => Algorithm::Linear,
            Self::Vanilla => Algorithm::Vanilla,
            Self::CfrPlus => Algorithm::CfrPlus,
        }
    }
}

fn profile(path: Option<&Path>) -> Result<Profile, String> {
    let value = match path {
        Some(path) => serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?,
        None => Profile::default(),
    };
    value.validate()?;
    Ok(value)
}

fn write_new(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let mut output = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let mut bytes = serde_json::to_vec_pretty(value).map_err(|e| e.to_string())?;
    bytes.push(b'\n');
    output.write_all(&bytes).map_err(|e| e.to_string())
}

pub(crate) fn sha256(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let value = ring::digest::digest(&ring::digest::SHA256, &bytes);
    Ok(value
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn legal(hand: &Hand, action: PlayerAction) -> bool {
    match action {
        PlayerAction::Fold => !hand.can_check(),
        PlayerAction::CheckCall => true,
        PlayerAction::RaiseTo(amount) => hand
            .raise_bounds()
            .is_some_and(|(lo, hi)| (lo..=hi).contains(&amount)),
    }
}

pub fn run(args: Args) -> Result<(), String> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("blueprint-v1".into())
            .stack_size(32 * 1024 * 1024)
            .spawn_scoped(scope, || entry(args))
            .map_err(|e| e.to_string())?
            .join()
            .map_err(|_| "blueprint worker panicked".to_string())?
    })
}

fn entry(args: Args) -> Result<(), String> {
    match args.operation {
        Operation::Compare {
            left,
            right,
            profile: source,
            output,
        } => {
            let settings = profile(source.as_deref())?;
            let first = Policy::load(&left, &settings)?;
            let second = Policy::load(&right, &settings)?;
            let mut drift = first.drift(&second)?;
            drift["left_sha256"] = sha256(&left)?.into();
            drift["right_sha256"] = sha256(&right)?.into();
            write_new(&output, &drift)?;
        }
        Operation::Profile { output } => write_new(&output, &Profile::default())?,
        Operation::Train {
            profile: source,
            resume,
            seed,
            algorithm,
            traversals,
            max_nodes,
            max_seconds,
            checkpoint,
            policy,
            report,
        } => {
            if traversals == 0 || max_nodes == 0 || max_seconds == 0 {
                return Err("positive traversal, node and time budgets required".into());
            }
            for path in [&checkpoint, &policy, &report] {
                if path.exists() {
                    return Err(format!("output already exists: {}", path.display()));
                }
            }
            let paths = [&checkpoint, &policy, &report];
            let normalized = paths
                .iter()
                .map(|path| {
                    let folder = path
                        .parent()
                        .filter(|p| !p.as_os_str().is_empty())
                        .unwrap_or(Path::new("."));
                    Ok::<_, String>(
                        fs::canonicalize(folder)
                            .map_err(|e| e.to_string())?
                            .join(path.file_name().ok_or("output must name a file")?),
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            if normalized
                .iter()
                .enumerate()
                .any(|(i, p)| normalized[..i].contains(p))
            {
                return Err("checkpoint, policy and report require distinct paths".into());
            }
            let settings = profile(source.as_deref())?;
            let mut trainer = match resume {
                Some(path) => Training::load(&path, &settings)?,
                None => Training::new(
                    settings,
                    seed.unwrap_or(0),
                    algorithm.unwrap_or(Variant::Linear).algorithm(),
                )?,
            };
            if seed.is_some_and(|seed| seed != trainer.seed())
                || algorithm.is_some_and(|mode| mode.algorithm() != trainer.algorithm())
            {
                return Err("requested seed/algorithm differs from the restored checkpoint".into());
            }
            let start = Instant::now();
            let before = process_cpu_us();
            let summary = trainer.train(TrainLimits {
                traversals,
                max_nodes,
                deadline: Some(start + Duration::from_secs(max_seconds)),
            });
            let after = process_cpu_us();
            trainer.save(&checkpoint)?;
            trainer.export(&policy)?;
            let result = json!({
                "format":"eightzoom-blueprint-training-v1",
                "summary":summary,"inspection":trainer.inspect(),
                "windows_process_cpu_seconds":before.zip(after).map(|(a,b)|b.saturating_sub(a) as f64/1e6),
                "peak_process_memory_bytes":peak_memory(),
                "total_wall_including_save_seconds":start.elapsed().as_secs_f64(),
                "checkpoint_sha256":sha256(&checkpoint)?,"policy_sha256":sha256(&policy)?,
                "executable_sha256":sha256(&std::env::current_exe().map_err(|e|e.to_string())?)?,
                "outputs":{"checkpoint":checkpoint,"policy":policy},
                "units":"One traversal updates one sampled seat. A separate average trajectory uses the same dealt chance; these are not independent completed poker hands.",
            });
            write_new(&report, &result)?;
            println!(
                "{}",
                serde_json::to_string(&result["summary"]).map_err(|e| e.to_string())?
            );
        }
        Operation::Inspect {
            model,
            profile: source,
        } => {
            let settings = profile(source.as_deref())?;
            let value: Value = match Training::load(&model, &settings) {
                Ok(value) => serde_json::to_value(value.inspect()).map_err(|e| e.to_string())?,
                Err(_) => serde_json::to_value(Policy::load(&model, &settings)?.inspect())
                    .map_err(|e| e.to_string())?,
            };
            println!(
                "{}",
                serde_json::to_string_pretty(&value).map_err(|e| e.to_string())?
            );
        }
        Operation::Play {
            model,
            profile: source,
            hands,
            seed,
            trace,
        } => {
            let settings = profile(source.as_deref())?;
            let policy = Policy::load(&model, &settings)?;
            let mut utilities = [0i64; 8];
            for index in 0..hands {
                let mut rng = SmallRng::seed_from_u64(seed.wrapping_add(index));
                let mut deck = fresh_deck();
                deck.shuffle(&mut rng);
                let mut hand = settings.deal(deck, 0);
                let mut history = History::default();
                let mut ordinal = 0u64;
                while !hand.is_terminal() {
                    let action = policy
                        .choose_or_uniform(&hand, &history, seed ^ index.rotate_left(31) ^ ordinal)
                        .ok_or("policy rejected the game state")?;
                    if !legal(&hand, action) {
                        return Err("blueprint returned illegal action".into());
                    }
                    if trace {
                        println!(
                            "{}",
                            json!({"hand":index,"street":hand.street() as u8,"actor":hand.to_act(),"pot_ticks":hand.pot(),"action":action})
                        );
                    }
                    history.record(&settings, &hand, action);
                    hand.apply(action);
                    ordinal += 1;
                }
                let net = hand.utilities();
                if net.iter().sum::<i64>() != -(hand.rake_chips() as i64) {
                    return Err("settlement conservation failure".into());
                }
                for (sum, value) in utilities.iter_mut().zip(net) {
                    *sum += value;
                }
            }
            println!(
                "{}",
                json!({"hands":hands,"net_ticks_by_seat":utilities,"profile":settings,"mode":"blueprint-average-selfplay"})
            );
        }
        Operation::Decide {
            model,
            profile: source,
            state,
            seed,
        } => {
            let settings = profile(source.as_deref())?;
            let policy = Policy::load(&model, &settings)?;
            let input: PublicState =
                serde_json::from_slice(&fs::read(state).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
            let (hand, history) = input.reconstruct(&settings)?;
            let start = Instant::now();
            let learned = policy.probabilities(&hand, &history);
            let action = policy
                .choose_or_uniform(&hand, &history, seed)
                .ok_or("policy rejected the public state")?;
            if !legal(&hand, action) {
                return Err("illegal blueprint action".into());
            }
            println!(
                "{}",
                json!({
                    "action":action,"action_ticks_are_raise_to":true,"tick_bb":1./settings.bb as f64,
                    "average_strategy":learned,"learned":learned.is_some(),
                    "unseen_fallback":"uniform over this state's legal abstract menu",
                    "elapsed_us":start.elapsed().as_secs_f64()*1e6,
                })
            );
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct PublicState {
    hero: usize,
    hole: String,
    #[serde(default)]
    board: String,
    #[serde(default)]
    button: usize,
    actions: Vec<PublicAction>,
}

#[derive(Clone, Copy, Deserialize)]
enum PublicAction {
    Fold,
    CheckCall,
    RaiseTo(u32),
}

impl From<PublicAction> for PlayerAction {
    fn from(action: PublicAction) -> Self {
        match action {
            PublicAction::Fold => Self::Fold,
            PublicAction::CheckCall => Self::CheckCall,
            PublicAction::RaiseTo(amount) => Self::RaiseTo(amount),
        }
    }
}

impl PublicState {
    fn reconstruct(&self, profile: &Profile) -> Result<(Hand, History), String> {
        if self.hero >= 8 || self.button >= 8 {
            return Err("hero/button must be 0..7".into());
        }
        let own = parse_cards(&self.hole).ok_or("invalid Hero cards")?;
        let board = parse_cards(&self.board).ok_or("invalid public cards")?;
        if own.len() != 2 || ![0, 3, 4, 5].contains(&board.len()) {
            return Err("two Hero cards and a valid public board required".into());
        }
        let mut used = own.clone();
        used.extend(&board);
        used.sort_unstable();
        used.dedup();
        if used.len() != own.len() + board.len() {
            return Err("duplicate known card".into());
        }
        let mut unknown = fresh_deck().into_iter().filter(|c| !own.contains(c));
        let deck = std::array::from_fn(|i| {
            if i / 2 == self.hero {
                own[i % 2]
            } else {
                unknown.next().unwrap()
            }
        });
        let mut hand = profile.deal(deck, self.button);
        hand.install_board_prefix(&board, &[self.hero])?;
        let mut history = History::default();
        for &action in &self.actions {
            let action = PlayerAction::from(action);
            if hand.is_terminal() || !legal(&hand, action) {
                return Err("invalid public action prefix".into());
            }
            history.record(profile, &hand, action);
            hand.apply(action);
        }
        if hand.is_terminal() || hand.to_act() != self.hero || hand.board() != board {
            return Err("public actions do not end at the specified Hero and street".into());
        }
        Ok((hand, history))
    }
}

#[cfg(windows)]
fn process_cpu_us() -> Option<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct Time {
        lo: u32,
        hi: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(h: isize, c: *mut Time, e: *mut Time, k: *mut Time, u: *mut Time)
            -> i32;
    }
    let [mut c, mut e, mut k, mut u] = std::array::from_fn(|_| Time::default());
    let good = unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
    (good != 0)
        .then(|| (((u.hi as u64) << 32 | u.lo as u64) + ((k.hi as u64) << 32 | k.lo as u64)) / 10)
}
#[cfg(not(windows))]
fn process_cpu_us() -> Option<u64> {
    None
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
        fn K32GetProcessMemoryInfo(h: isize, c: *mut Counters, size: u32) -> i32;
    }
    let mut counts = Counters {
        size: std::mem::size_of::<Counters>() as u32,
        faults: 0,
        values: [0; 8],
    };
    let good = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counts, counts.size) };
    (good != 0).then_some(counts.values[0])
}
#[cfg(not(windows))]
fn peak_memory() -> Option<usize> {
    None
}
