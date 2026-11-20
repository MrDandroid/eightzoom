//! Fixed-profile eight-handed cash self-play. Positions are normalized to BTN = 0.
//! Each model is trained on the exact starting stacks and fee rules used at play.
use crate::abstraction::{AbsConfig, Abstraction, TOKEN_STREET_SEP};
use crate::bot::{fallback_report, fallback_stats, menu_mismatch_count, Policy};
use crate::cards::{cards_str, fresh_deck};
use crate::cfr::{sample_index, Blueprint, TrainConfig, Trainer};
use crate::engine::{Hand, HandConfig, PlayerAction, ZoomRules};
use clap::Args;
use rand::{rngs::SmallRng, seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(crate) const MAGIC: &[u8; 8] = b"NRZOOM01";
pub(super) const BB: u32 = 200; // One internal chip is 0.01 table unit (SB 1, BB 2, UTG 4).

#[derive(Args)]
pub struct ZoomArgs {
    /// Eight stacks in original BB, ordered BTN, SB, BB, UTG, UTG+1, ..., CO.
    #[arg(long = "stacks-bb", value_delimiter = ',', value_parser = parse_stack,
          default_value = "100,50,75,125,150,200,250,300")]
    stacks: Vec<u32>,
    /// Basis points (500 = 5%).
    #[arg(long, default_value_t = 500, value_parser = clap::value_parser!(u32).range(0..=10000))]
    rake_bps: u32,
    /// Cap per whole hand, in original BB.
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u32).range(0..=1_000_000))]
    cap_bb: u32,
    /// Charge rake even when the hand ends before the flop.
    #[arg(long)]
    rake_preflop: bool,
    /// External-sampling traversals for a fresh model (demo budget).
    #[arg(long, default_value_t = 128, value_parser = clap::value_parser!(u64).range(1..), conflicts_with = "load")]
    iters: u64,
    /// Number of fresh evaluation hands with the same position/stack profile.
    #[arg(long, default_value_t = 8)]
    hands: u64,
    #[arg(long, default_value_t = 1)]
    seed: u64,
    /// Write a new Zoom8 strategy file; existing files are preserved.
    #[arg(long, conflicts_with = "load")]
    save: Option<PathBuf>,
    /// Reuse a Zoom8 strategy; its stacks and rake must match these arguments.
    #[arg(long)]
    load: Option<PathBuf>,
    /// Print each public action, its amount and whether the lookup fell back.
    #[arg(long)]
    trace: bool,
    /// Human seat (0=BTN, 1=SB, 2=BB, 3=UTG); choose from the trained menu.
    #[arg(long, value_parser = clap::value_parser!(u8).range(0..=7))]
    seat: Option<u8>,
}

pub(super) fn parse_stack(text: &str) -> Result<u32, String> {
    let amount = text
        .parse::<f64>()
        .map_err(|_| format!("invalid stack: {text}"))?;
    let units = amount * f64::from(BB);
    if !(50.0..=300.0).contains(&amount) || (units.round() - units).abs() > 1e-7 {
        return Err(format!(
            "stack {text} must be 50–300 BB in increments of 0.005 BB"
        ));
    }
    Ok(units.round() as u32)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Profile {
    stacks: [u32; 8],
    rake_bps: u32,
    cap_bb: u32,
    rake_preflop: bool,
}

impl Profile {
    fn hand_config(&self) -> HandConfig {
        HandConfig {
            num_players: 8,
            stack: self.stacks[0],
            sb: BB / 2,
            bb: BB,
        }
    }

    fn deal(&self, deck: [u8; 52]) -> Hand {
        let rules = ZoomRules {
            rake_bps: self.rake_bps,
            cap_bb: self.cap_bb,
            rake_preflop: self.rake_preflop,
        };
        Hand::new_zoom8(&self.hand_config(), 0, deck, &self.stacks, &rules)
    }
}

fn verify_profile(requested: &Profile, stored: &Profile) -> Result<(), String> {
    if requested == stored {
        Ok(())
    } else {
        Err("strategy rules or position-specific stacks differ; use matching parameters or train again".into())
    }
}

fn load_strategy(path: &Path, requested: &Profile) -> Result<Blueprint, String> {
    let mut reader = BufReader::new(File::open(path).map_err(|e| e.to_string())?);
    let mut magic = [0; 8];
    reader.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != MAGIC {
        return Err("file is not a compatible Zoom8 strategy".into());
    }
    let stored: Profile = bincode::deserialize_from(&mut reader).map_err(|e| e.to_string())?;
    verify_profile(requested, &stored)?;
    let blueprint: Blueprint = bincode::deserialize_from(reader).map_err(|e| e.to_string())?;
    if blueprint.num_players != 8 {
        return Err("invalid player count in Zoom8 strategy".into());
    }
    Ok(blueprint)
}

fn save_strategy(path: &Path, profile: &Profile, bp: &Blueprint) -> Result<(), String> {
    // Publish only a fully serialized file, without replacing another trainer's output.
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".{}.tmp", std::process::id()));
    let temp = PathBuf::from(name);
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp)
        .map_err(|e| e.to_string())?;
    let result = (|| -> Result<(), String> {
        let mut writer = BufWriter::new(file);
        writer.write_all(MAGIC).map_err(|e| e.to_string())?;
        bincode::serialize_into(&mut writer, profile).map_err(|e| e.to_string())?;
        bincode::serialize_into(&mut writer, bp).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
        drop(writer);
        fs::hard_link(&temp, path).map_err(|e| e.to_string())
    })();
    let cleanup = fs::remove_file(&temp);
    result.and_then(|_| cleanup.map_err(|e| e.to_string()))
}

pub(super) fn describe(hand: &Hand, action: PlayerAction) -> String {
    match action {
        PlayerAction::Fold => "fold".into(),
        PlayerAction::CheckCall if hand.can_check() => "check".into(),
        PlayerAction::CheckCall => format!(
            "call {:.2} more",
            hand.to_call().min(hand.stack(hand.to_act())) as f64 / 100.0
        ),
        PlayerAction::RaiseTo(total) => format!("raise to {:.2}", total as f64 / 100.0),
    }
}

pub(super) fn choose_at_keyboard(options: &[String], recommended: usize) -> io::Result<Option<usize>> {
    for (i, label) in options.iter().enumerate() {
        println!("  {i}: {label}");
    }
    loop {
        print!(
            "Select 0–{} [Enter = {recommended}, q = quit]: ",
            options.len() - 1
        );
        io::stdout().flush()?;
        let mut answer = String::new();
        if io::stdin().read_line(&mut answer)? == 0 || answer.trim().eq_ignore_ascii_case("q") {
            return Ok(None);
        }
        if answer.trim().is_empty() {
            return Ok(Some(recommended));
        }
        if let Ok(i) = answer.trim().parse::<usize>() {
            if i < options.len() {
                return Ok(Some(i));
            }
        }
    }
}

pub fn run(args: ZoomArgs) -> Result<(), String> {
    let stacks: [u32; 8] = args.stacks.as_slice().try_into().map_err(|_| {
        "supply exactly eight comma-separated stacks in BTN-first order".to_string()
    })?;
    let profile = Profile {
        stacks,
        rake_bps: args.rake_bps,
        cap_bb: args.cap_bb,
        rake_preflop: args.rake_preflop,
    };
    let bp = if let Some(path) = &args.load {
        load_strategy(path, &profile)?
    } else {
        let abstraction = Arc::new(Abstraction::new(AbsConfig::default()));
        let trainer = Trainer::new(
            abstraction,
            TrainConfig {
                hand: profile.hand_config(),
                seed: args.seed,
                ..TrainConfig::default()
            },
        );
        trainer.run_with_dealer(args.iters, &|_| {}, |deck| profile.deal(deck));
        trainer.to_blueprint()
    };
    if let Some(path) = &args.save {
        save_strategy(path, &profile, &bp)?;
    }
    println!(
        "Zoom8 1/2/4, BTN=0; {:.2}% rake, cap {} BB, rake before flop: {}",
        f64::from(profile.rake_bps) / 100.0,
        profile.cap_bb,
        profile.rake_preflop
    );
    println!(
        "{} traversals, {} learned strategy entries; seat stacks in BB: {:?}",
        bp.iterations,
        bp.strategies.len(),
        stacks.map(|s| f64::from(s) / f64::from(BB))
    );
    let abs = Arc::new(Abstraction::with_centroids(
        bp.abs_cfg.clone(),
        bp.centroids.clone(),
    ));
    let policy = Policy::new(bp, abs);
    let mut rng = SmallRng::seed_from_u64(args.seed ^ 0xc49d_17a3_81ce);
    let mut rake_sum = 0;
    for i in 0..args.hands {
        let mut deck = fresh_deck();
        deck.shuffle(&mut rng);
        let mut hand = profile.deal(deck);
        let mut history = Vec::new();
        if let Some(seat) = args.seat {
            println!(
                "Hand {}: your cards [{}]",
                i + 1,
                cards_str(&hand.hole(usize::from(seat)))
            );
        }
        while !hand.is_terminal() {
            let street = hand.street();
            let seat = hand.to_act();
            let falls_before = fallback_stats()[street as usize].1;
            let (actions, probs) = policy.blueprint_dist(&hand, &history, &mut rng);
            let fallback = fallback_stats()[street as usize].1 > falls_before;
            let mut chosen = sample_index(&probs, &mut rng);
            if args.seat.map(usize::from) == Some(seat) {
                let options: Vec<_> = actions
                    .iter()
                    .map(|a| describe(&hand, policy.abs.concrete(&hand, *a)))
                    .collect();
                println!(
                    "{street:?}, board [{}], pot {:.2}, {}: {}",
                    cards_str(hand.board()),
                    hand.pot() as f64 / 100.0,
                    if fallback {
                        "unseen; fallback"
                    } else {
                        "sampled strategy action"
                    },
                    options[chosen]
                );
                let answer = choose_at_keyboard(&options, chosen).map_err(|e| e.to_string())?;
                match answer {
                    Some(index) => chosen = index,
                    None => return Ok(()),
                }
            }
            let action = actions[chosen];
            let concrete = policy.abs.concrete(&hand, action);
            if args.trace || args.seat.is_some() {
                println!(
                    "hand={} {street:?} board=[{}] pot={:.2} seat={} {} policy={}",
                    i + 1,
                    cards_str(hand.board()),
                    hand.pot() as f64 / 100.0,
                    seat,
                    describe(&hand, concrete),
                    if fallback { "fallback" } else { "learned" }
                );
            }
            hand.apply(concrete);
            history.push(action.token());
            if hand.street() != street && !hand.is_terminal() {
                history.push(TOKEN_STREET_SEP);
            }
        }
        let outcomes = hand.utilities();
        let fee = -outcomes.iter().sum::<i64>();
        rake_sum += fee;
        if args.trace || args.seat.is_some() {
            let in_bb: Vec<_> = outcomes
                .iter()
                .take(8)
                .map(|&v| v as f64 / f64::from(BB))
                .collect();
            println!(
                "hand={} net_bb={in_bb:?} rake_bb={:.3}",
                i + 1,
                fee as f64 / f64::from(BB)
            );
        }
    }
    if let Some(report) = fallback_report() {
        println!("{report}");
    }
    if menu_mismatch_count() != 0 {
        return Err("strategy action menu mismatch".into());
    }
    println!(
        "completed {} hands; total rake {:.3} BB",
        args.hands,
        rake_sum as f64 / f64::from(BB)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_mixed_stacks_including_half_centiblinds() {
        assert_eq!(parse_stack("50"), Ok(10_000));
        assert_eq!(parse_stack("54.005"), Ok(10_801));
        assert_eq!(parse_stack("300"), Ok(60_000));
        assert!(parse_stack("49.5").is_err());
        assert!(parse_stack("300.005").is_err());
        assert!(parse_stack("55.0001").is_err());
        assert!(parse_stack("NaN").is_err());
    }

    #[test]
    fn refuses_mismatched_rake_or_seat_stacks() {
        let profile = Profile {
            stacks: [20_000; 8],
            rake_bps: 500,
            cap_bb: 5,
            rake_preflop: false,
        };
        let mut other = profile.clone();
        other.stacks[1] = 10_000;
        assert!(verify_profile(&profile, &other).is_err());
        other = profile.clone();
        other.rake_preflop = true;
        assert!(verify_profile(&profile, &other).is_err());
        assert!(verify_profile(&profile, &profile).is_ok());
    }
    #[test]
    fn saved_strategy_is_private_to_one_zoom_ruleset() {
        let profile = Profile {
            stacks: [20_000; 8],
            rake_bps: 500,
            cap_bb: 5,
            rake_preflop: false,
        };
        let bp = Blueprint {
            strategies: Default::default(),
            iterations: 99,
            num_players: 8,
            abs_cfg: AbsConfig::default(),
            centroids: None,
        };
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "noregrets-zoom8-{}-{nonce}.bin",
            std::process::id()
        ));
        save_strategy(&path, &profile, &bp).unwrap();
        assert_eq!(load_strategy(&path, &profile).unwrap().iterations, 99);
        assert!(save_strategy(&path, &profile, &bp).is_err());
        assert!(Blueprint::load(path.to_str().unwrap()).is_err());
        let mut changed = profile.clone();
        changed.cap_bb = 0;
        assert!(load_strategy(&path, &changed).is_err());
        fs::remove_file(path).unwrap();
    }
}
