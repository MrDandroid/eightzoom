//! Fitted policy improvement on the exact eight-seat cash engine.
//! Each label is a paired terminal payoff difference relative to the current
//! policy. Two heads keep pure self-play and diversified continuation separate.
use crate::cards::{fresh_deck, rank, suit};
use crate::engine::{Hand, PlayerAction};
use crate::net::{train_epoch, Adam, Example, Mlp};
use crate::universal_eval::Split;
use crate::zoom8::{parse_stack, BB};
use crate::zoom8mix::{deal, read_model_contents, Fees};
use crate::zoom8policy::{
    continuation_strength, menu, preflop, public_pot, sample_equity, training_opponent,
    StackPolicy, ACTIONS,
};
use clap::{Args, Subcommand};
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use rayon::prelude::*;
use ring::digest::{digest, SHA256};
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const INPUTS: usize = 59;
const ANCHOR_ACTION_START: usize = 51;
const LAYOUT: &[usize] = &[INPUTS, 48, 32, 2 * ACTIONS];
const MIN_GAIN: f32 = 0.065;
const MIN_ACTION_SAMPLES: u32 = 32;
const MAGIC: &[u8; 8] = b"NR8FIT02";
const STREET_NAMES: [&str; 4] = ["preflop", "flop", "turn", "river"];
type Ordinals = [[u16; 8]; 4];
type Moves = [Option<PlayerAction>; ACTIONS];

#[derive(Args)]
pub struct FitArgs {
    #[arg(long)]
    anchor: PathBuf,
    #[command(flatten)]
    fees: Fees,
    #[command(subcommand)]
    mode: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// Finish a training round, optionally starting from a completed round.
    Train {
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long)]
        save: PathBuf,
        #[arg(long, default_value_t = 40_000, value_parser = clap::value_parser!(u32).range(100..=2_000_000))]
        deals: u32,
        /// Training seed for a new checkpoint (default 723061).
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, default_value_t = 8, value_parser = clap::value_parser!(u32).range(1..=60))]
        epochs: u32,
    },
    /// Play locally with the fitted strategy.
    Play {
        #[arg(long)]
        load: PathBuf,
        #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u64).range(1..))]
        hands: u64,
        #[arg(long, default_value_t = 29109)]
        seed: u64,
        /// BTN,SB,BB,UTG,UTG+1,LJ,HJ,CO in original BB.
        #[arg(long, value_delimiter = ',', value_parser = parse_stack)]
        stacks_bb: Option<Vec<u32>>,
        #[arg(long, value_parser = clap::value_parser!(u8).range(0..=7))]
        seat: Option<u8>,
        #[arg(long)]
        trace: bool,
        /// Read historical public action observations for optional bounded lookahead.
        #[arg(long, requires = "players")]
        profile_store: Option<PathBuf>,
        /// Eight known player IDs in BTN,SB,BB,UTG,UTG+1,LJ,HJ,CO order.
        #[arg(long, value_delimiter = ',', requires = "profile_store")]
        players: Option<Vec<String>>,
    },
    /// Compare to the guarded anchor on full duplicate-deal holdout games.
    Bench {
        #[arg(long)]
        load: PathBuf,
        #[arg(long, value_enum, default_value = "calibration")]
        split: Split,
        #[arg(long, default_value_t = 600, value_parser = clap::value_parser!(u32).range(2..=1_000_000))]
        deals: u32,
    },
    /// Compare a challenger to the shipped fitted champion.
    League(league::Args),
    /// Train or evaluate function-approximation MCCFR with a fitted prior.
    Cfr(neural_cfr::Args),
    /// Evaluate public-history-conditioned continuation planning.
    Plan(planning::Args),
    /// Measure action forecasts and opponent-specific rollout adaptation.
    Adapt(opponents::Args),
    /// Play a local table that updates and saves its observations between hands.
    Practice(practice::Args),
    Web(web::Args),
    /// Profile and train a fast approximation of the validated planner.
    Fast(fast::Args),
}

#[derive(Serialize, Deserialize)]
struct Round {
    deals: u32,
    epochs: u32,
    observations: [[usize; 2]; 4],
    action_samples: [[[u32; ACTIONS]; 2 * ACTIONS]; 4],
    nets: [Mlp; 4],
}

#[derive(Serialize, Deserialize)]
struct Checkpoint {
    fees: Fees,
    anchor_hash: [u8; 32],
    seed: u64,
    rounds: Vec<Round>,
}

fn hash(bytes: &[u8]) -> [u8; 32] {
    digest(&SHA256, bytes).as_ref().try_into().unwrap()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn read(path: &Path, anchor_hash: [u8; 32], fees: &Fees) -> Result<(Checkpoint, [u8; 32]), String> {
    let (file, file_hash): (Checkpoint, _) = read_envelope(path, MAGIC)?;
    if file.anchor_hash != anchor_hash || file.fees != *fees {
        return Err("checkpoint anchor or rake differs".into());
    }
    if file.rounds.is_empty()
        || file
            .rounds
            .iter()
            .flat_map(|r| &r.nets)
            .any(|net| !valid_network(net, LAYOUT))
    {
        return Err("invalid checkpoint layout".into());
    }
    Ok((file, file_hash))
}

fn valid_network(net: &Mlp, layout: &[usize]) -> bool {
    net.sizes == layout
        && net.w.len() == layout.len() - 1
        && net.b.len() == layout.len() - 1
        && layout
            .windows(2)
            .enumerate()
            .all(|(i, sizes)| net.w[i].len() == sizes[0] * sizes[1] && net.b[i].len() == sizes[1])
        && net.w.iter().chain(&net.b).flatten().all(|x| x.is_finite())
}

fn read_envelope<T: serde::de::DeserializeOwned>(
    path: &Path,
    magic: &[u8; 8],
) -> Result<(T, [u8; 32]), String> {
    let bytes = fs::read(path).map_err(|e| e.to_string())?;
    let content = bytes
        .strip_prefix(magic)
        .ok_or("unrecognized checkpoint format")?;
    let (stored_hash, payload) = content.split_at_checked(32).ok_or("truncated checkpoint")?;
    if hash(payload) != stored_hash {
        return Err("checkpoint checksum mismatch".into());
    }
    let file = bincode::deserialize(payload).map_err(|e| e.to_string())?;
    Ok((file, hash(&bytes)))
}

fn write(path: &Path, file: &Checkpoint) -> Result<(), String> {
    write_envelope(path, MAGIC, file)
}

fn write_envelope(path: &Path, magic: &[u8; 8], file: &impl Serialize) -> Result<(), String> {
    let payload = bincode::serialize(file).map_err(|e| e.to_string())?;
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".{}.tmp", std::process::id()));
    let temp = PathBuf::from(name);
    let mut out = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(|e| e.to_string())?;
    let result = (|| -> io::Result<()> {
        out.write_all(magic)?;
        out.write_all(&hash(&payload))?;
        out.write_all(&payload)?;
        out.sync_all()?;
        drop(out);
        fs::hard_link(&temp, path)?;
        Ok(())
    })();
    let cleanup = fs::remove_file(temp);
    result.and(cleanup).map_err(|e| e.to_string())
}

fn scramble(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn decision_seed(hand: &Hand, ordinals: &mut Ordinals, seed: u64) -> u64 {
    let street = hand.street() as usize;
    let actor = hand.to_act();
    let ordinal = &mut ordinals[street][actor];
    let key =
        scramble(seed ^ ((street as u64) << 48) ^ ((actor as u64) << 40) ^ u64::from(*ordinal));
    *ordinal += 1;
    key
}

fn features(hand: &Hand, base: PlayerAction) -> Vec<f32> {
    let p = hand.to_act();
    let button = hand.button();
    let board = hand.board();
    let mut hole = hand.hole(p);
    hole.sort_unstable();
    let ranks = hole.map(rank);
    let visible = hole
        .iter()
        .chain(board)
        .fold(0u64, |mask, &c| mask | (1u64 << c));
    let equity = if board.is_empty() {
        preflop(hole)
    } else {
        sample_equity(hole, board, visible, 48)
    };
    let call = hand.to_call().min(hand.stack(p));
    let pot = public_pot(hand) + call;
    let max_opp = (0..8)
        .filter(|&q| q != p && !hand.folded(q))
        .map(|q| hand.stack(q) + hand.street_commit(q))
        .max()
        .unwrap_or(0);
    let wager = hand.current_bet();
    let effective = (hand.stack(p) + hand.street_commit(p)).min(max_opp);
    let log = |n: u32, d: u32| (n as f32 / d as f32).ln_1p();
    let mut rank_counts = [0u8; 13];
    let mut suit_counts = [0u8; 4];
    let mut rank_mask = 0u16;
    for &c in board {
        rank_counts[rank(c) as usize] += 1;
        suit_counts[suit(c) as usize] += 1;
        rank_mask |= 1 << rank(c);
    }
    let top = board.iter().map(|&c| rank(c)).max().unwrap_or(0);
    let mut x = Vec::with_capacity(INPUTS);
    x.extend([
        equity as f32,
        continuation_strength(hand) as f32,
        ranks[0] as f32 / 12.0,
        ranks[1] as f32 / 12.0,
        f32::from(ranks[0] == ranks[1]),
        f32::from(suit(hole[0]) == suit(hole[1])),
        call as f32 / pot as f32,
        log(pot, BB),
        log(effective.saturating_sub(wager), pot),
        log(hand.stack(p), BB),
        log(wager, BB),
        hand.live_count() as f32 / 8.0,
        f32::from(hand.n_raises().min(8)) / 4.0,
        f32::from(rank_counts.into_iter().max().unwrap()) / 4.0,
        f32::from(suit_counts.into_iter().max().unwrap()) / 5.0,
        f32::from(top) / 12.0,
        (0..=8)
            .map(|i| ((rank_mask >> i) & 31).count_ones())
            .max()
            .unwrap() as f32
            / 5.0,
        f32::from(rank_counts[ranks[0] as usize] > 0),
        f32::from(rank_counts[ranks[1] as usize] > 0),
        f32::from(suit_counts[suit(hole[0]) as usize]) / 5.0,
        f32::from(suit_counts[suit(hole[1]) as usize]) / 5.0,
        f32::from(hand.can_check()),
    ]);
    x.extend((0..8).map(|i| f32::from((p + 8 - button) % 8 == i)));
    for q in (1..8).map(|i| (p + i) % 8) {
        x.extend([
            f32::from(!hand.folded(q)),
            log(hand.street_commit(q), pot),
            log(hand.stack(q).min(hand.stack(p)), pot),
        ]);
    }
    debug_assert_eq!(x.len(), ANCHOR_ACTION_START);
    for action in menu(hand) {
        x.push(f32::from(action == Some(base)));
    }
    x.extend([
        log(hand.hand_commit(p), pot),
        f32::from(hand.raise_bounds().is_some()),
        f32::from(effective <= wager),
    ]);
    debug_assert_eq!(x.len(), INPUTS);
    x
}

fn improvement(moves: Moves, predictions: &[f32], base: PlayerAction) -> PlayerAction {
    let mut best_action = base;
    let mut best_gain = MIN_GAIN;
    for (i, action) in moves.into_iter().enumerate() {
        let Some(action) = action.filter(|&a| a != base) else {
            continue;
        };
        let self_gain = predictions[i];
        let mixed_gain = predictions[ACTIONS + i];
        let gain = self_gain.min(mixed_gain);
        if self_gain.is_finite() && mixed_gain.is_finite() && gain > best_gain {
            best_gain = gain;
            best_action = action;
        }
    }
    best_action
}

fn decide(hand: &Hand, anchor: &StackPolicy, rounds: &[Round]) -> (PlayerAction, usize) {
    if let Some(exact) = crate::exact_river::dominant_action(hand) {
        return (exact, 3);
    }
    let (mut action, coverage) = anchor.decide(hand);
    let original = action;
    let moves = menu(hand);
    if !rounds.is_empty() && moves.iter().flatten().count() > 1 {
        let mut x = features(hand, action);
        for round in rounds {
            let street = hand.street() as usize;
            let mut pred = round.nets[street].forward(&x);
            if let Some(base_slot) = moves.iter().position(|&a| a == Some(action)) {
                for (prediction, samples) in pred.iter_mut().zip(&round.action_samples[street]) {
                    if samples[base_slot] < MIN_ACTION_SAMPLES {
                        *prediction = f32::NEG_INFINITY;
                    }
                }
            }
            let next = improvement(moves, &pred, action);
            if next != action {
                for (value, candidate) in x[ANCHOR_ACTION_START..ANCHOR_ACTION_START + ACTIONS]
                    .iter_mut()
                    .zip(moves)
                {
                    *value = f32::from(candidate == Some(next));
                }
                action = next;
            }
        }
    }
    let source = if action != original {
        4
    } else {
        match coverage {
            crate::zoom8policy::Coverage::Specific => 0,
            crate::zoom8policy::Coverage::Pooled => 1,
            crate::zoom8policy::Coverage::Fallback => 2,
        }
    };
    (action, source)
}

fn paired_targets(
    hand: &Hand,
    base: PlayerAction,
    mut endpoint: impl FnMut(Hand, PlayerAction) -> i64,
) -> [(f32, f32); ACTIONS] {
    let caller = hand.to_act();
    let scale = (public_pot(hand) + hand.to_call().min(hand.stack(caller))) as f32;
    let anchor_payoff = endpoint(hand.clone(), base);
    menu(hand).map(|m| match m {
        Some(a) if a != base => (
            (endpoint(hand.clone(), a) - anchor_payoff) as f32 / scale,
            1.0,
        ),
        _ => (0.0, 0.0),
    })
}

fn random_stacks(rng: &mut SmallRng) -> [u32; 8] {
    std::array::from_fn(|_| rng.random_range(50 * BB..=300 * BB))
}

struct TrainingTable<'a> {
    anchor: &'a StackPolicy,
    rounds: &'a [Round],
    seed: u64,
    script_mask: u8,
}

impl TrainingTable<'_> {
    fn action(&self, hand: &Hand, ordinals: &mut Ordinals) -> PlayerAction {
        let seed = decision_seed(hand, ordinals, self.seed);
        let actor = hand.to_act();
        if self.script_mask & (1 << actor) != 0 {
            training_opponent(
                hand,
                scramble(self.seed ^ 0x285e_4d8f_7532_61c9 ^ (actor as u64) << 40),
                &mut SmallRng::seed_from_u64(seed),
            )
        } else {
            decide(hand, self.anchor, self.rounds).0
        }
    }
}

fn collect(
    index: u32,
    seed: u64,
    fees: &Fees,
    anchor: &StackPolicy,
    rounds: &[Round],
) -> [Option<(usize, Example)>; 4] {
    let seed = scramble(seed ^ u64::from(index));
    let mut rng = SmallRng::seed_from_u64(seed);
    let stacks = random_stacks(&mut rng);
    let mut deck = fresh_deck();
    deck.shuffle(&mut rng);
    let mut game = deal(deck, &stacks, fees, 0);
    let mut ordinals = Ordinals::default();
    let mut selected: [Option<(Hand, Ordinals, PlayerAction)>; 4] = Default::default();
    let mut seen = [0u32; 4];
    let group = (index % 2) as usize;
    let table = TrainingTable {
        anchor,
        rounds,
        seed,
        script_mask: if group == 0 {
            0
        } else {
            (rng.random::<u8>() | rng.random::<u8>()) & !(1 << rng.random_range(0..8))
        },
    };
    while !game.is_terminal() {
        let s = game.street() as usize;
        let actor = game.to_act();
        let action = table.action(&game, &mut ordinals);
        if table.script_mask & (1 << actor) == 0 && menu(&game).iter().flatten().count() > 1 {
            seen[s] += 1;
            if rng.random_range(0..seen[s]) == 0 {
                selected[s] = Some((game.clone(), ordinals, action));
            }
        }
        game.apply(action);
    }
    std::array::from_fn(|street| {
        let slot = selected[street].take();
        let (hand, ordinals, base) = slot?;
        let hero = hand.to_act();
        let targets = paired_targets(&hand, base, |mut h, action| {
            h.apply(action);
            let mut current = ordinals;
            while !h.is_terminal() {
                let a = table.action(&h, &mut current);
                h.apply(a);
            }
            h.utilities()[hero]
        });
        let mut target = vec![0.0; ACTIONS * 2];
        let mut weights = target.clone();
        for (i, (value, weight)) in targets.into_iter().enumerate() {
            target[group * ACTIONS + i] = value;
            // Correct uniform reservoir inclusion (1 / seen). Otherwise
            // early decisions oversample deals with short betting rounds.
            weights[group * ACTIONS + i] = weight * seen[street] as f32;
        }
        Some((group, (features(&hand, base), target, weights)))
    })
}

fn train(
    file: &mut Checkpoint,
    anchor: &StackPolicy,
    deals: u32,
    epochs: u32,
) -> Result<(), String> {
    let round = file.rounds.len();
    let seed = scramble(file.seed ^ (round as u64).wrapping_mul(0x1bb0_256d_340f_5c03));
    let mut data: [Vec<Example>; 4] = Default::default();
    let mut observations = [[0; 2]; 4];
    let mut action_samples = [[[0; ACTIONS]; 2 * ACTIONS]; 4];
    let started = std::time::Instant::now();
    for from in (0..deals).step_by(5_000) {
        let to = (from + 5_000).min(deals);
        let batch: Vec<_> = (from..to)
            .into_par_iter()
            .map(|i| collect(i, seed, &file.fees, anchor, &file.rounds))
            .collect();
        for game in batch {
            for (street, slot) in game.into_iter().enumerate() {
                if let Some((group, sample)) = slot {
                    observations[street][group] += 1;
                    let flags = &sample.0[ANCHOR_ACTION_START..ANCHOR_ACTION_START + ACTIONS];
                    if let Some(base) = flags.iter().position(|&x| x == 1.0) {
                        for (row, &weight) in action_samples[street].iter_mut().zip(&sample.2) {
                            row[base] += u32::from(weight > 0.0);
                        }
                    }
                    data[street].push(sample);
                }
            }
        }
        eprintln!(
            "round={} rollouts={to}/{deals} time={:.1}s",
            round + 1,
            started.elapsed().as_secs_f64()
        );
    }
    if observations.iter().flatten().any(|&n| n == 0) {
        return Err("at least one street/population had no training observations".into());
    }
    let nets = std::array::from_fn(|street| {
        let mut net = Mlp::new(LAYOUT, scramble(seed ^ (street as u64) << 52));
        let mut opt = Adam::new(&net, 0.001);
        let mut rng = SmallRng::seed_from_u64(scramble(seed ^ (street as u64) << 47));
        for epoch in 1..=epochs {
            let loss = train_epoch(&mut net, &mut opt, &data[street], 512, &mut rng);
            eprintln!(
                "round={} street={} epoch={epoch}/{epochs} mse={loss:.5}",
                round + 1,
                STREET_NAMES[street]
            );
        }
        net
    });
    file.rounds.push(Round {
        deals,
        epochs,
        observations,
        action_samples,
        nets,
    });
    Ok(())
}

pub fn run(args: FitArgs) -> Result<(), String> {
    let anchor_bytes = fs::read(&args.anchor).map_err(|e| e.to_string())?;
    let anchor_hash = hash(&anchor_bytes);
    let anchor = read_model_contents(anchor_bytes.as_slice(), &args.fees)?;
    match args.mode {
        Mode::Train {
            resume,
            save,
            deals,
            seed,
            epochs,
        } => {
            if save.exists() {
                return Err(format!("destination already exists: {}", save.display()));
            }
            let mut file = match resume {
                Some(path) => {
                    let (file, _) = read(&path, anchor_hash, &args.fees)?;
                    if seed.is_some_and(|requested| requested != file.seed) {
                        return Err("resume seed differs from checkpoint".into());
                    }
                    file
                }
                None => Checkpoint {
                    fees: args.fees,
                    anchor_hash,
                    seed: seed.unwrap_or(723_061),
                    rounds: Vec::new(),
                },
            };
            train(&mut file, &anchor, deals, epochs)?;
            write(&save, &file)?;
            let r = file.rounds.last().unwrap();
            println!(
                "rounds={} deals={} epochs={} observations={:?} saved={}",
                file.rounds.len(),
                r.deals,
                r.epochs,
                r.observations,
                save.display()
            );
        }
        Mode::Play {
            load,
            hands,
            seed,
            stacks_bb,
            seat,
            trace,
            profile_store,
            players,
        } => {
            let (file, file_hash) = read(&load, anchor_hash, &args.fees)?;
            let stacks = stacks_bb
                .map(|s| s.try_into().map_err(|_| "supply eight stacks"))
                .transpose()?;
            if let (Some(path), Some(players)) = (profile_store, players) {
                if hex(&file_hash) != league::CHAMPION_SHA256 || args.fees != Fees::default() {
                    return Err(
                        "profile lookahead requires the validated v1 checkpoint and default fees"
                            .into(),
                    );
                }
                let profile = opponents::Profile::from_store(&path, players)?;
                let mut coach = opponents::LocalCoach::new(&anchor, &file.rounds, profile, seed);
                return crate::zoom8mix::play_session(
                    hands,
                    seed,
                    stacks,
                    seat,
                    trace,
                    &args.fees,
                    &random_stacks,
                    &mut coach,
                    &[
                        "specific",
                        "pooled",
                        "fallback",
                        "exact-river",
                        "fitted",
                        "profile-lookahead",
                    ],
                );
            }
            crate::zoom8mix::play_policy(
                hands,
                seed,
                stacks,
                seat,
                trace,
                &args.fees,
                &random_stacks,
                &|hand| decide(hand, &anchor, &file.rounds),
                &["specific", "pooled", "fallback", "exact-river", "fitted"],
            )?;
        }
        Mode::League(mode) => league::run(mode, &anchor, anchor_hash, &args.fees)?,
        Mode::Cfr(mode) => neural_cfr::run(mode, &anchor, anchor_hash, &args.fees)?,
        Mode::Plan(mode) => planning::run(mode, &anchor, anchor_hash, &args.fees)?,
        Mode::Adapt(mode) => opponents::run(mode, &anchor, anchor_hash, &args.fees)?,
        Mode::Practice(mode) => practice::run(mode, &anchor, anchor_hash, &args.fees)?,
        Mode::Web(mode) => web::run(mode, &anchor, anchor_hash, &args.fees)?,
        Mode::Fast(mode) => fast::run(mode, &anchor, anchor_hash, &args.fees)?,
        Mode::Bench { load, split, deals } => {
            let (file, sha) = read(&load, anchor_hash, &args.fees)?;
            let report = bench::evaluate(&anchor, &file, sha, split, deals)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
            );
        }
    }
    Ok(())
}

#[path = "zoom8fit_bench.rs"]
mod bench;

#[path = "zoom8fit_adapt.rs"]
mod opponents;

#[path = "zoom8fit_practice.rs"]
mod practice;

#[path = "zoom8fit_fast.rs"]
mod fast;

#[path = "zoom8fit_plan.rs"]
mod planning;

#[path = "zoom8fit_cfr.rs"]
mod neural_cfr;

#[path = "zoom8fit_league.rs"]
mod league;

#[cfg(test)]
#[path = "zoom8fit_tests.rs"]
mod tests;

#[path = "zoom8fit_web.rs"]
mod web;
