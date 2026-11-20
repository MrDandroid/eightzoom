use crate::abstraction::{AbsConfig, MenuShape, TOKEN_STREET_SEP};
use crate::cards::{cards_str, fresh_deck};
use crate::cfr::sample_index;
use crate::universal::{sample_stacks, FileKind, UniversalConfig, UniversalTrainer};
use crate::zoom8::{describe, parse_stack};
use crate::zoom8mix::{deal, Fees};
use clap::{Parser, Subcommand};
use rand::{rngs::SmallRng, seq::SliceRandom, SeedableRng};
use std::path::PathBuf;

#[derive(Parser)]
pub struct Args {
    #[command(subcommand)]
    pub mode: Mode,
}
#[derive(Subcommand)]
pub enum Mode {
    /// Train a shared mixed-stack MCCFR table; --iters adds traversals on resume.
    Train {
        #[arg(long,default_value_t=10000,value_parser=clap::value_parser!(u64).range(1..))]
        iters: u64,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long,default_value_t=1000,value_parser=clap::value_parser!(u64).range(1..))]
        chunk: u64,
        #[arg(long, default_value_t = 1)]
        threads: usize,
        #[arg(long, default_value_t = 2000000)]
        max_nodes: usize,
        #[arg(long, default_value_t = 20261120)]
        seed: u64,
        #[arg(long, default_value_t = 12)]
        buckets: u16,
        #[arg(long, default_value_t = 200)]
        rollouts: u32,
        #[arg(long,value_enum,default_value_t=MenuShape::Pluribus)]
        menu: MenuShape,
        #[command(flatten)]
        fees: Fees,
    },
    /// Play independent held-out fractional stacks or an explicit eight-seat lineup.
    Play {
        #[arg(long)]
        model: PathBuf,
        #[arg(long,default_value_t=100,value_parser=clap::value_parser!(u64).range(1..))]
        hands: u64,
        #[arg(long, default_value_t = 113)]
        seed: u64,
        #[arg(long,value_delimiter=',',value_parser=parse_stack)]
        stacks_bb: Option<Vec<u32>>,
        #[arg(long)]
        trace: bool,
    },
    Inspect {
        #[arg(long)]
        model: PathBuf,
    },
}

pub fn run(args: Args) -> Result<(), String> {
    match args.mode {
        Mode::Train {
            iters,
            output,
            checkpoint,
            resume,
            chunk,
            threads,
            max_nodes,
            seed,
            buckets,
            rollouts,
            menu,
            fees,
        } => {
            if threads == 0 || max_nodes == 0 {
                return Err("threads and max-nodes must be positive".into());
            }
            let absolute = |p: &std::path::Path| std::path::absolute(p).map_err(|e| e.to_string());
            if checkpoint
                .as_ref()
                .is_some_and(|p| absolute(p).ok() == absolute(&output).ok())
                || resume
                    .as_ref()
                    .is_some_and(|p| absolute(p).ok() == absolute(&output).ok())
            {
                return Err("policy output must differ from checkpoint/resume path".into());
            }
            let cfg = UniversalConfig {
                seed,
                fees,
                abstraction: AbsConfig {
                    postflop_buckets: buckets,
                    equity_rollouts: rollouts,
                    menu,
                    ..UniversalConfig::default().abstraction
                },
            };
            let t = match resume {
                Some(p) => UniversalTrainer::load(&p, Some(&cfg), true)?,
                None => UniversalTrainer::new(cfg)?,
            };
            let start = std::time::Instant::now();
            let mut left = iters;
            while left > 0 {
                let n = left.min(chunk);
                t.train(n, threads, max_nodes)?;
                left -= n;
                if let Some(p) = &checkpoint {
                    t.save(p, FileKind::Checkpoint)?;
                }
                println!(
                    "traversals={} nodes={} elapsed_seconds={:.3}",
                    t.iterations(),
                    t.node_count(),
                    start.elapsed().as_secs_f64()
                );
            }
            t.save(&output, FileKind::Policy)?;
            println!("saved universal policy {}; lossy state abstraction; empirical multiplayer average; strategy quality not certified",output.display());
            Ok(())
        }
        Mode::Inspect { model } => {
            let t = UniversalTrainer::load(&model, None, false)?;
            println!(
                "{}",
                serde_json::json!({"format":"NR8UNI01","traversals":t.iterations(),"nodes":t.node_count(),"config":t.config,"quality_validated":false})
            );
            Ok(())
        }
        Mode::Play {
            model,
            hands,
            seed,
            stacks_bb,
            trace,
        } => {
            let t = UniversalTrainer::load(&model, None, false)?;
            let fixed: Option<[u32; 8]> = stacks_bb
                .map(|s| {
                    s.try_into()
                        .map_err(|_| "exactly eight stacks are required".to_owned())
                })
                .transpose()?;
            let mut rng = SmallRng::seed_from_u64(seed);
            let mut counts = [[0u64; 2]; 4];
            let mut rake = 0.;
            for i in 0..hands {
                let stacks = fixed.unwrap_or_else(|| sample_stacks(seed, i + 1, true));
                let mut deck = fresh_deck();
                deck.shuffle(&mut rng);
                let mut h = deal(deck, &stacks, &t.config.fees, 0);
                let mut hist = Vec::new();
                while !h.is_terminal() {
                    let d = t.decide(&h, &hist)?;
                    let street = h.street();
                    counts[street as usize][usize::from(!d.learned)] += 1;
                    let a = d.actions[sample_index(&d.probs, &mut rng)];
                    let action = t.abs.concrete(&h, a);
                    if trace {
                        println!("hand={} street={:?} actor={} board=[{}] action={} source={} probabilities={:?}",
                        i+1,street,h.to_act(),cards_str(h.board()),describe(&h,action),
                        if d.learned {"learned"}else{"fallback-checkcall"},d.probs);
                    }
                    h.apply(action);
                    hist.push(a.token());
                    if !h.is_terminal() && h.street() != street {
                        hist.push(TOKEN_STREET_SEP);
                    }
                }
                let fee = h.rake_chips();
                rake += fee as f64 / 200.;
                if h.utilities().iter().sum::<i64>() != -(fee as i64) {
                    return Err("cash conservation failure".into());
                }
            }
            println!(
                "{}",
                serde_json::json!({"hands":hands,"street_order":["preflop","flop","turn","river"],
                "learned_fallback":counts,"rake_bb":rake,"strategy_quality_validated":false})
            );
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    #[test]
    fn training_play_and_resume_share_one_versioned_model() {
        let dir = std::env::temp_dir().join(format!("universal-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("model.uni");
        let cp = dir.join("train.ckpt");
        let train = |resume: bool| {
            let mut args = vec![
                "universal".to_owned(),
                "train".into(),
                "--iters".into(),
                "16".into(),
                "--output".into(),
                out.display().to_string(),
                "--checkpoint".into(),
                cp.display().to_string(),
                "--buckets".into(),
                "4".into(),
                "--rollouts".into(),
                "8".into(),
                "--chunk".into(),
                "8".into(),
            ];
            if resume {
                args.extend(["--resume".into(), cp.display().to_string()]);
            }
            run(Args::parse_from(args)).unwrap();
        };
        train(false);
        train(true);
        let t = UniversalTrainer::load(&cp, None, true).unwrap();
        assert_eq!(t.iterations(), 32);
        let args = Args::parse_from([
            "universal",
            "play",
            "--model",
            out.to_str().unwrap(),
            "--hands",
            "3",
            "--stacks-bb",
            "50,75.005,100,150,200,250,299.5,300",
        ]);
        run(args).unwrap();
        std::fs::remove_file(out).unwrap();
        std::fs::remove_file(cp).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}
