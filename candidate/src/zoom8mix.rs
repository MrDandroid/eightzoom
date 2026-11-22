//! Command line for the small stack-generalizing eight-seat strategy.
use crate::abstraction::{AbsConfig, Abstraction};
use crate::cards::{cards_str, fresh_deck};
use crate::engine::{Hand, HandConfig, ZoomRules};
use crate::zoom8::{choose_at_keyboard, describe, parse_stack, BB};
use crate::zoom8policy::{Coverage, StackPolicy};
use clap::{Args, Subcommand};
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

pub(super) const MAGIC: &[u8; 8] = b"NR8MIX01";
pub(crate) const INCUMBENT_SHA256: &str =
    "fa62bc36f68c062164c549cd3e7d0654005cd04adc80705bb1d609fe0e7971f9";
const STREETS: [&str; 4] = ["preflop", "flop", "turn", "river"];

#[derive(Args, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fees {
    /// Basis points; 500 means 5 percent of the matched pot.
    #[arg(long, default_value_t = 500, value_parser = clap::value_parser!(u32).range(0..=10000))]
    pub rake_bps: u32,
    /// Combined cap on main and side pots in original big blinds.
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u32).range(0..=1_000_000))]
    pub cap_bb: u32,
    /// Include pots won before the flop (default: no flop, no drop).
    #[arg(long)]
    pub rake_preflop: bool,
}

impl Default for Fees {
    fn default() -> Self {
        Self { rake_bps: 500, cap_bb: 5, rake_preflop: false }
    }
}

pub fn deal(deck: [u8; 52], stacks: &[u32; 8], fees: &Fees, button: usize) -> Hand {
    let config = HandConfig { num_players: 8, stack: stacks[0], sb: BB / 2, bb: BB };
    let rules = ZoomRules { rake_bps: fees.rake_bps, cap_bb: fees.cap_bb, rake_preflop: fees.rake_preflop };
    Hand::new_zoom8(&config, button, deck, stacks, &rules)
}

#[derive(Args)]
pub struct MixArgs {
    #[command(subcommand)]
    mode: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// Train across new short, middle, deep and mixed lineups. Save a new file.
    Train {
        #[arg(long, default_value_t = 30_000, value_parser = clap::value_parser!(u64).range(1..))]
        hands: u64,
        #[arg(long, default_value_t = 20261)]
        seed: u64,
        #[arg(long)]
        save: PathBuf,
        #[command(flatten)]
        fees: Fees,
    },
    /// Load a trained policy; use fresh random lineups or give eight BB depths.
    Play {
        #[arg(long)]
        load: PathBuf,
        #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u64).range(1..))]
        hands: u64,
        #[arg(long, default_value_t = 29109)]
        seed: u64,
        /// BTN,SB,BB,UTG,UTG+1,LJ,HJ,CO in original BB. Defaults to fresh lineups.
        #[arg(long, value_delimiter = ',', value_parser = parse_stack)]
        stacks_bb: Option<Vec<u32>>,
        /// Human seat by position, 0=BTN, 1=SB, 2=BB, 3=UTG.
        #[arg(long, value_parser = clap::value_parser!(u8).range(0..=7))]
        seat: Option<u8>,
        /// Print all public actions, amounts, board and lookup provenance.
        #[arg(long)]
        trace: bool,
        /// Use exact all-range dominance on supported closing river calls.
        #[arg(long)]
        exact_river_guard: bool,
        #[command(flatten)]
        fees: Fees,
    },
}

// Integers in training; in holdout play every random profile includes a depth
// not on that grid. Seat order is random within every stack regime.
fn sample_stacks(rng: &mut SmallRng, fresh: bool) -> [u32; 8] {
    let regime = rng.random_range(0..4);
    let mut stacks = std::array::from_fn(|_| {
        let range = match regime {
            0 => 50..=100,
            1 => 100..=180,
            2 => 180..=300,
            _ => 50..=300,
        };
        rng.random_range(range) * BB
    });
    if fresh {
        let i = rng.random_range(0..8);
        let fraction = rng.random_range(1..BB);
        if stacks[i] == 300 * BB { stacks[i] -= fraction; } else { stacks[i] += fraction; }
    }
    stacks
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Metadata {
    fees: Fees,
    training_seed: u64,
}

pub fn read_model(path: &Path, fees: &Fees) -> Result<StackPolicy, String> {
    read_model_contents(BufReader::new(File::open(path).map_err(|e| e.to_string())?), fees)
}

pub(crate) fn read_model_contents(mut file: impl Read, fees: &Fees) -> Result<StackPolicy, String> {
    let mut header = [0; 8];
    file.read_exact(&mut header).map_err(|e| e.to_string())?;
    if &header != MAGIC { return Err("expected a zoom8-mix strategy of this version".into()); }
    let metadata: Metadata = bincode::deserialize_from(&mut file).map_err(|e| e.to_string())?;
    if &metadata.fees != fees {
        return Err(format!("rake settings differ; file has {} bps, cap {} BB, preflop={}",
            metadata.fees.rake_bps, metadata.fees.cap_bb, metadata.fees.rake_preflop));
    }
    bincode::deserialize_from(file).map_err(|e| e.to_string())
}

fn save_model(path: &Path, metadata: &Metadata, policy: &StackPolicy) -> Result<(), String> {
    let mut temp = path.as_os_str().to_owned();
    temp.push(format!(".{}.tmp", std::process::id()));
    let temp = PathBuf::from(temp);
    let file = OpenOptions::new().write(true).create_new(true).open(&temp).map_err(|e| e.to_string())?;
    let result = (|| {
        let mut out = BufWriter::new(file);
        out.write_all(MAGIC).map_err(|e| e.to_string())?;
        bincode::serialize_into(&mut out, metadata).map_err(|e| e.to_string())?;
        bincode::serialize_into(&mut out, policy).map_err(|e| e.to_string())?;
        out.flush().map_err(|e| e.to_string())?;
        drop(out);
        fs::hard_link(&temp, path).map_err(|e| e.to_string())
    })();
    let cleanup = fs::remove_file(temp);
    result.and_then(|_| cleanup.map_err(|e| e.to_string()))
}

pub fn run(args: MixArgs) -> Result<(), String> {
    match args.mode {
        Mode::Train { hands, seed, save, fees } => {
            if save.exists() { return Err(format!("destination already exists: {}", save.display())); }
            let mut policy = StackPolicy::default();
            let mut deals = SmallRng::seed_from_u64(seed);
            let mut choices = SmallRng::seed_from_u64(seed ^ 0xebb4_0cc4_ec92);
            for _ in 0..hands {
                let stacks = sample_stacks(&mut deals, false);
                let mut deck = fresh_deck();
                deck.shuffle(&mut deals);
                policy.train_hand(deal(deck, &stacks, &fees, 0), &mut choices);
            }
            save_model(&save, &Metadata { fees, training_seed: seed }, &policy)?;
            println!("trained {} hands; seed={seed} strategy={}", policy.trained_hands(), save.display());
            Ok(())
        }
        Mode::Play { hands, seed, load, stacks_bb, seat, trace, exact_river_guard, fees } => {
            let fixed: Option<[u32; 8]> = stacks_bb.map(|s| s.try_into()
                .map_err(|_| "supply exactly eight BTN-first stacks in original BB".to_owned())).transpose()?;
            let policy = read_model(&load, &fees)?;
            println!("training_hands={} rake_bps={} cap_bb={} rake_preflop={}",
                policy.trained_hands(), fees.rake_bps, fees.cap_bb, fees.rake_preflop);
            let sources: &[&str] = if exact_river_guard {
                &["specific", "pooled", "fallback", "exact-river"]
            } else {
                &["specific", "pooled", "fallback"]
            };
            play_policy(
                hands, seed, fixed, seat, trace, &fees, &|rng| sample_stacks(rng, true),
                &|hand| {
                    if exact_river_guard {
                        if let Some(exact) = crate::exact_river::dominant_action(hand) {
                            return (exact, 3);
                        }
                    }
                    let (base, source) = policy.decide(hand);
                    let index = match source {
                        Coverage::Specific => 0,
                        Coverage::Pooled => 1,
                        Coverage::Fallback => 2,
                    };
                    (base, index)
                },
                sources,
            )
        }
    }
}

pub(crate) fn play_policy(
    hands: u64,
    seed: u64,
    fixed: Option<[u32; 8]>,
    seat: Option<u8>,
    trace: bool,
    fees: &Fees,
    sample: &dyn Fn(&mut SmallRng) -> [u32; 8],
    policy: &dyn Fn(&Hand) -> (crate::engine::PlayerAction, usize),
    sources: &[&str],
) -> Result<(), String> {
    play_session(hands, seed, fixed, seat, trace, fees, sample, &mut |hand: &Hand| policy(hand), sources)
}

pub(crate) trait LocalPolicy {
    fn deal_seed(&self, _index: u64) -> Option<u64> { None }
    fn begin_hand(&mut self, _index: u64) {}
    fn recommend(&mut self, hand: &Hand) -> (crate::engine::PlayerAction, usize);
    fn observe(&mut self, _hand: &Hand, _action: crate::engine::PlayerAction) {}
    fn settle(&mut self, _hand: &Hand) {}
}

impl<F: FnMut(&Hand) -> (crate::engine::PlayerAction, usize)> LocalPolicy for F {
    fn recommend(&mut self, hand: &Hand) -> (crate::engine::PlayerAction, usize) {
        self(hand)
    }
}

pub(crate) fn play_session(
    hands: u64,
    seed: u64,
    fixed: Option<[u32; 8]>,
    seat: Option<u8>,
    trace: bool,
    fees: &Fees,
    sample: &dyn Fn(&mut SmallRng) -> [u32; 8],
    policy: &mut impl LocalPolicy,
    sources: &[&str],
) -> Result<(), String> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut coverage = vec![vec![0u64; sources.len()]; 4];
    let mut rake = 0u64;
    let menu = Abstraction::new(AbsConfig::default());
    for i in 1..=hands {
        let mut independent = policy.deal_seed(i).map(SmallRng::seed_from_u64);
        let deal_rng = independent.as_mut().unwrap_or(&mut rng);
        let stacks = fixed.unwrap_or_else(|| sample(deal_rng));
        let mut deck = fresh_deck();
        deck.shuffle(deal_rng);
        let mut hand = deal(deck, &stacks, fees, 0);
        policy.begin_hand(i);
        if trace || seat.is_some() {
            println!("hand={i} BTN=0 stacks_bb={:?}", stacks.map(|v| v as f64 / f64::from(BB)));
        }
        if let Some(p) = seat { println!("your cards [{}]", cards_str(&hand.hole(usize::from(p)))); }
        while !hand.is_terminal() {
            let street = hand.street();
            let actor = hand.to_act();
            let (recommendation, index) = policy.recommend(&hand);
            coverage[street as usize][index] += 1;
            let label = sources[index];
            let mut action = recommendation;
            if seat.map(usize::from) == Some(actor) {
                let mut actions: Vec<_> = menu.abstract_actions(&hand).into_iter().map(|a| menu.concrete(&hand, a)).collect();
                let recommended = actions.iter().position(|a| *a == action).unwrap_or_else(|| {
                    actions.push(action); actions.len() - 1
                });
                let labels = actions.iter().map(|a| describe(&hand, *a)).collect::<Vec<_>>();
                println!("{street:?} board=[{}] pot={:.2} stack={:.2} suggestion={} source={label}",
                    cards_str(hand.board()), hand.pot() as f64 / 100.0, hand.stack(actor) as f64 / 100.0,
                    labels[recommended]);
                match choose_at_keyboard(&labels, recommended).map_err(|e| e.to_string())? {
                    Some(choice) => action = actions[choice],
                    None => return Ok(()),
                }
            }
            if trace || seat.is_some() {
                println!("hand={i} {street:?} board=[{}] pot={:.2} seat={actor} {} source={label} override={}",
                    cards_str(hand.board()), hand.pot() as f64 / 100.0, describe(&hand, action), action != recommendation);
            }
            policy.observe(&hand, action);
            hand.apply(action);
        }
        let fee = hand.rake_chips();
        rake += fee;
        policy.settle(&hand);
        if trace || seat.is_some() {
            let outcomes = hand.utilities().map(|v| v as f64 / f64::from(BB));
            println!("hand={i} net_bb={outcomes:?} rake_bb={:.3} final_board=[{}]", fee as f64 / f64::from(BB), cards_str(hand.board()));
        }
    }
    for (street, counts) in STREETS.iter().zip(coverage) {
        print!("street={street}");
        for (source, count) in sources.iter().zip(counts) {
            print!(" {}={count}", source.replace('-', "_"));
        }
        println!();
    }
    println!("hands={hands} total_rake_bb={:.3}", rake as f64 / f64::from(BB));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn random_play_lineups_cannot_have_been_trained() {
        let mut rng = SmallRng::seed_from_u64(335);
        for _ in 0..1024 {
            for fresh in [false,true] {
                let stacks = sample_stacks(&mut rng, fresh);
                assert!(stacks.iter().all(|x| (50*BB..=300*BB).contains(x)));
                assert_eq!(stacks.iter().any(|x| x % BB != 0), fresh);
            }
        }
    }
    #[test]
    fn model_roundtrip_rejects_other_fees_and_preserves_previous_file() {
        let prefix = format!("nr8mix-save-{}-{:?}",std::process::id(), std::thread::current().id());
        let p = std::env::temp_dir().join(prefix);
        let model = StackPolicy::default();
        let metadata = Metadata { fees: Fees::default(), training_seed: 992 };
        save_model(&p, &metadata, &model).unwrap();
        assert_eq!(read_model(&p, &metadata.fees).unwrap().trained_hands(), 0);
        assert!(save_model(&p, &metadata, &model).is_err());
        let custom = Fees { rake_preflop: true, ..Fees::default() };
        assert!(read_model(&p, &custom).is_err());
        assert!(crate::cfr::Blueprint::load(p.to_str().unwrap()).is_err());
        fs::remove_file(p).unwrap();
    }
}
