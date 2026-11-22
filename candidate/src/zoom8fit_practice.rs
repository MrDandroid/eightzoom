//! Local eight-seat practice with public evidence carried between hands.
use super::*;
use crate::zoom8mix::LocalPolicy;
use opponents::{Counts, Profile};

const MAGIC: &[u8; 8] = b"NR8SES01";
const WARMUP_DOMAIN: u64 = 0xa580_309e_8bcc_154a;
const POPULATION_DOMAIN: u64 = 0xdaf9_aa61_e251_1d2b;
const DEAL_DOMAIN: u64 = 0xfa3c_7893_ea65_7cb7;
const SOURCES: &[&str] = &[
    "specific",
    "pooled",
    "fallback",
    "exact-river",
    "fitted",
    "profile-lookahead",
    "practice-opponent",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Serialize, Deserialize)]
enum Pool {
    Tight,
    Loose,
    Mixed,
    Pressure,
    SelfPlay,
}

impl Pool {
    const ALL: [Self; 5] = [
        Self::Tight,
        Self::Loose,
        Self::Mixed,
        Self::Pressure,
        Self::SelfPlay,
    ];

    fn index(self) -> usize {
        match self {
            Self::Tight => 0,
            Self::Loose => 1,
            Self::Mixed => 2,
            Self::Pressure => 3,
            Self::SelfPlay => 4,
        }
    }
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long, default_value = "models/zoom8-fit-v1.nrf")]
    champion: PathBuf,
    #[arg(long, value_enum)]
    pool: Option<Pool>,
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=7))]
    hero: Option<u8>,
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..=1000000), default_value_t = 50)]
    hands: u64,
    #[arg(long)]
    seed: Option<u64>,
    #[arg(long, value_parser = clap::value_parser!(u32).range(0..=20000), conflicts_with = "resume")]
    warmup_hands: Option<u32>,
    #[arg(long)]
    interactive: bool,
    #[arg(long)]
    trace: bool,
    #[arg(long, value_delimiter = ',', value_parser = parse_stack)]
    stacks_bb: Option<Vec<u32>>,
    #[arg(long)]
    resume: Option<PathBuf>,
    #[arg(long)]
    save: Option<PathBuf>,
}

#[derive(Serialize, Deserialize)]
struct State {
    champion_hash: [u8; 32],
    pool: Pool,
    hero: usize,
    seed: u64,
    fixed_stacks: Option<[u32; 8]>,
    played: u64,
    changed: u64,
    warmed_up: u32,
    profile: Profile,
}

pub(super) fn common_population(anchor: &StackPolicy, rounds: &[Round], fees: &Fees) -> Counts {
    (0..league::POOLS.len())
        .into_par_iter()
        .map(|pool| {
            let mut counts = Counts::default();
            for i in 0..400 {
                let key = scramble(POPULATION_DOMAIN ^ (pool as u64) << 40 ^ i);
                opponents::play_observed(pool, key, anchor, rounds, fees, |hand, a| {
                    counts.record(hand, a)
                });
            }
            counts
        })
        .reduce(Counts::default, |mut first, second| {
            first.merge(&second);
            first
        })
}

fn warmup(
    pool: Pool,
    hero: usize,
    count: u32,
    anchor: &StackPolicy,
    rounds: &[Round],
    fees: &Fees,
) -> Counts {
    (0..count)
        .into_par_iter()
        .map(|i| {
            let mut counts = Counts::default();
            let key = scramble(WARMUP_DOMAIN ^ u64::from(i));
            opponents::play_observed(pool.index(), key, anchor, rounds, fees, |hand, a| {
                if hand.to_act() != hero {
                    counts.record(hand, a);
                }
            });
            counts
        })
        .reduce(Counts::default, |mut first, second| {
            first.merge(&second);
            first
        })
}

pub(super) fn study_profiles(
    count: u32,
    anchor: &StackPolicy,
    rounds: &[Round],
    fees: &Fees,
) -> [Profile; league::POOLS.len()] {
    let population = common_population(anchor, rounds, fees);
    Pool::ALL.map(|pool| Profile {
        own: warmup(pool, 8, count, anchor, rounds, fees),
        population: population.clone(),
    })
}

struct Session<'a> {
    planner: planning::Planner<'a>,
    state: State,
    history: league::PublicHistory,
    pending: Counts,
    changed: u64,
    ordinals: Ordinals,
    action_key: u64,
}

impl LocalPolicy for Session<'_> {
    fn deal_seed(&self, _index: u64) -> Option<u64> {
        Some(scramble(self.state.seed ^ DEAL_DOMAIN ^ self.state.played))
    }

    fn begin_hand(&mut self, index: u64) {
        self.action_key = league::policy_seed(self.deal_seed(index).unwrap());
        self.pending = Counts::default();
        self.history = league::PublicHistory::default();
        self.ordinals = Ordinals::default();
        self.changed = 0;
    }

    fn recommend(&mut self, hand: &Hand) -> (PlayerAction, usize) {
        let key = decision_seed(hand, &mut self.ordinals, self.action_key);
        if hand.to_act() != self.state.hero {
            return (
                league::pool_action(
                    hand,
                    self.state.pool.index(),
                    key,
                    self.planner.anchor,
                    self.planner.rounds,
                ),
                6,
            );
        }
        let (base, source) = decide(hand, self.planner.anchor, self.planner.rounds);
        let action = self
            .state
            .profile
            .action(&self.planner, hand, &self.history, key, base);
        if action != base {
            self.changed += 1;
            (action, 5)
        } else {
            (base, source)
        }
    }

    fn observe(&mut self, hand: &Hand, action: PlayerAction) {
        self.history.record(hand, action);
        if hand.to_act() != self.state.hero {
            self.pending.record(hand, action);
        }
    }

    fn settle(&mut self, _hand: &Hand) {
        self.state.profile.own.merge(&self.pending);
        self.state.played += 1;
        self.state.changed += self.changed;
    }
}

pub(super) fn run(
    args: Args,
    anchor: &StackPolicy,
    anchor_hash: [u8; 32],
    fees: &Fees,
) -> Result<(), String> {
    let (champion, champion_hash) = read(&args.champion, anchor_hash, fees)?;
    if hex(&champion_hash) != league::CHAMPION_SHA256 || *fees != Fees::default() {
        return Err("practice requires the validated v1 checkpoint and default fees".into());
    }
    if args.save.as_ref().is_some_and(|path| path.exists()) {
        return Err("practice save already exists; choose a new output file".into());
    }
    let fixed_stacks: Option<[u32; 8]> = args
        .stacks_bb
        .map(|stacks| stacks.try_into().map_err(|_| "supply eight stacks"))
        .transpose()?;
    let mut supplied_pool = args.pool;
    let mut supplied_hero = args.hero.map(usize::from);
    let state = if let Some(path) = &args.resume {
        let (state, _): (State, _) = read_envelope(path, MAGIC)?;
        if state.champion_hash != champion_hash
            || state.hero >= 8
            || supplied_pool.is_some_and(|pool| pool != state.pool)
            || supplied_hero.is_some_and(|hero| hero != state.hero)
            || args.seed.is_some_and(|seed| seed != state.seed)
            || fixed_stacks.is_some_and(|stacks| Some(stacks) != state.fixed_stacks)
            || state.played.checked_add(args.hands).is_none()
        {
            return Err("practice checkpoint model, seats, seed or stacks differ".into());
        }
        state
    } else {
        let pool = supplied_pool.take().unwrap_or(Pool::Mixed);
        let hero = supplied_hero.take().unwrap_or(0);
        let warmed_up = args.warmup_hands.unwrap_or(0);
        State {
            champion_hash,
            pool,
            hero,
            seed: args.seed.unwrap_or(29109),
            fixed_stacks,
            played: 0,
            changed: 0,
            warmed_up,
            profile: Profile {
                own: warmup(pool, hero, warmed_up, anchor, &champion.rounds, fees),
                population: common_population(anchor, &champion.rounds, fees),
            },
        }
    };
    let hero = args.interactive.then_some(state.hero as u8);
    let mut player = Session {
        planner: planning::Planner {
            anchor,
            rounds: &champion.rounds,
            samples: opponents::PORTFOLIO_SAMPLES,
        },
        state,
        history: league::PublicHistory::default(),
        pending: Counts::default(),
        changed: 0,
        ordinals: Ordinals::default(),
        action_key: 0,
    };
    crate::zoom8mix::play_session(
        args.hands,
        player.state.seed,
        player.state.fixed_stacks,
        hero,
        args.trace,
        fees,
        &random_stacks,
        &mut player,
        SOURCES,
    )?;
    if let Some(path) = args.save {
        write_envelope(&path, MAGIC, &player.state)?;
    }
    if args.interactive {
        println!();
    }
    println!(
        "{}",
        serde_json::json!({
            "mode": "synthetic-offline-practice", "pool": player.state.pool,
            "completed_hands": player.state.played, "warmup_hands": player.state.warmed_up,
            "public_observations": player.state.profile.own.observations(),
            "profile_lookahead_changes": player.state.changed,
        })
    );
    Ok(())
}
