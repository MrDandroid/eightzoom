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
    /// Frozen paired comparison; smoke budgets never certify promotion.
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, conflicts_with = "reference_mix")]
        reference_model: Option<PathBuf>,
        #[arg(long)]
        reference_mix: Option<PathBuf>,
        #[arg(long)]
        candidate_knowledge: Option<PathBuf>,
        #[arg(long,value_enum,default_value_t=crate::universal_eval::Split::Calibration)]
        split: crate::universal_eval::Split,
        #[arg(long,default_value_t=200,value_parser=clap::value_parser!(u32).range(2..=1000000))]
        deals: u32,
        #[arg(long)]
        report: PathBuf,
    },
}

pub fn run(args: Args) -> Result<(), String> {
    match args.mode {
        Mode::Bench {
            model,
            reference_model,
            reference_mix,
            candidate_knowledge,
            split,
            deals,
            report,
        } => {
            if report.exists() {
                return Err(
                    "evaluation report already exists; choose a new immutable report path".into(),
                );
            }
            let candidate_stamp = ArtifactStamp::read(&model)?;
            let reference_stamp = reference_model
                .as_ref()
                .or(reference_mix.as_ref())
                .map(|p| ArtifactStamp::read(p))
                .transpose()?;
            let before = candidate_stamp.sha256.clone();
            let t = UniversalTrainer::load(&model, None, false)?;
            let other = reference_model
                .as_ref()
                .map(|p| UniversalTrainer::load(p, None, false))
                .transpose()?;
            let mix = reference_mix
                .as_ref()
                .map(|p| crate::zoom8mix::read_model(p, &t.config.fees))
                .transpose()?;
            let reference = match (&other, &mix) {
                (Some(o), _) => crate::universal_eval::Reference::Universal(o),
                (_, Some(m)) => crate::universal_eval::Reference::Mix(m),
                _ => crate::universal_eval::Reference::Script,
            };
            let knowledge_hash = candidate_knowledge
                .as_ref()
                .map(|p| file_sha256(p))
                .transpose()?;
            let knowledge = candidate_knowledge
                .as_ref()
                .map(|p| crate::learning::LearningStore::load(p))
                .transpose()?;
            let r = crate::universal_eval::evaluate_candidate(
                &t,
                reference,
                split,
                deals,
                knowledge.as_ref(),
            )?;
            candidate_stamp.verify()?;
            if let Some(s) = &reference_stamp {
                s.verify()?;
            }
            let mut json = serde_json::to_value(r).map_err(|e| e.to_string())?;
            json["candidate_sha256"] = before.into();
            if let Some(p) = &candidate_knowledge {
                if knowledge_hash.as_ref() != Some(&file_sha256(p)?) {
                    return Err("candidate knowledge changed during evaluation".into());
                }
                json["candidate_knowledge_sha256"] = knowledge_hash.unwrap().into();
            }
            json["reference"] = match &reference_stamp {
                Some(s) => serde_json::json!({"path":s.path,"sha256":s.sha256}),
                None => serde_json::json!({"kind":"frozen-tight-script","version":1}),
            };
            const INCUMBENT: &str =
                "fa62bc36f68c062164c549cd3e7d0654005cd04adc80705bb1d609fe0e7971f9";
            let approved = reference_mix.is_some()
                && reference_stamp
                    .as_ref()
                    .is_some_and(|s| s.sha256 == INCUMBENT);
            if !approved {
                json["gate_reasons"].as_array_mut().ok_or("invalid gate report")?
                .push("comparison is diagnostic: reference is not the designated frozen incumbent".into());
            }
            json["promotable"] =
                (approved && json["passes_numeric_gate"].as_bool().unwrap_or(false)).into();
            json["promotion_incumbent_sha256"] = INCUMBENT.into();
            json["evaluation_version"] = 2.into();
            let bytes = serde_json::to_vec_pretty(&json).map_err(|e| e.to_string())?;
            use std::io::Write;
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&report)
                .and_then(|mut f| f.write_all(&bytes))
                .map_err(|e| e.to_string())?;
            println!(
                "{}",
                serde_json::to_string(&json).map_err(|e| e.to_string())?
            );
            Ok(())
        }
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
            for p in checkpoint.iter().chain(resume.iter()) {
                if same_artifact(p, &output)? {
                    return Err("policy output must differ from checkpoint/resume path".into());
                }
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

pub fn file_sha256(path: &std::path::Path) -> Result<String, String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
    let mut chunk = [0u8; 65536];
    loop {
        let n = f.read(&mut chunk).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hash.update(&chunk[..n]);
    }
    Ok(hash
        .finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

struct ArtifactStamp {
    path: PathBuf,
    sha256: String,
}
impl ArtifactStamp {
    fn read(path: &std::path::Path) -> Result<Self, String> {
        Ok(Self {
            path: path.into(),
            sha256: file_sha256(path)?,
        })
    }
    fn verify(&self) -> Result<(), String> {
        if file_sha256(&self.path)? != self.sha256 {
            return Err(format!(
                "evaluation artifact changed: {}",
                self.path.display()
            ));
        }
        Ok(())
    }
}

fn same_artifact(a: &std::path::Path, b: &std::path::Path) -> Result<bool, String> {
    let identity = |p: &std::path::Path| -> Result<PathBuf, String> {
        let absolute = std::path::absolute(p).map_err(|e| e.to_string())?;
        if absolute.exists() {
            return std::fs::canonicalize(absolute).map_err(|e| e.to_string());
        }
        let parent = absolute.parent().ok_or("artifact has no parent")?;
        let parent = std::fs::canonicalize(parent).map_err(|e| e.to_string())?;
        Ok(parent.join(absolute.file_name().ok_or("artifact has no filename")?))
    };
    let a = identity(a)?;
    let b = identity(b)?;
    #[cfg(windows)]
    {
        Ok(a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase())
    }
    #[cfg(not(windows))]
    {
        Ok(a == b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    #[test]
    fn artifact_stamp_rejects_replacement_after_loading() {
        let p =
            std::env::temp_dir().join(format!("evaluation-reference-{}.bin", std::process::id()));
        std::fs::write(&p, b"evaluated-A").unwrap();
        let stamp = ArtifactStamp::read(&p).unwrap();
        std::fs::write(&p, b"replacement-B").unwrap();
        assert!(stamp.verify().is_err());
        std::fs::remove_file(p).unwrap();
    }
    #[cfg(windows)]
    #[test]
    fn artifact_identity_handles_windows_case_aliases() {
        let dir = std::env::temp_dir();
        assert!(same_artifact(&dir.join("MODEL.UNI"), &dir.join("model.uni")).unwrap());
    }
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
        let report = dir.join("report.json");
        run(Args::parse_from([
            "universal",
            "bench",
            "--model",
            out.to_str().unwrap(),
            "--reference-model",
            out.to_str().unwrap(),
            "--deals",
            "2",
            "--split",
            "final",
            "--report",
            report.to_str().unwrap(),
        ]))
        .unwrap();
        let r: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&report).unwrap()).unwrap();
        assert_eq!(r["promotable"], false);
        assert_eq!(r["overall"]["paired_bb100"], 0.);
        std::fs::remove_file(report).unwrap();
        let knowledge = dir.join("knowledge.json");
        let experimental = dir.join("experimental.json");
        crate::learning::LearningStore::default()
            .save(&knowledge)
            .unwrap();
        run(Args::parse_from([
            "universal",
            "bench",
            "--model",
            out.to_str().unwrap(),
            "--reference-model",
            out.to_str().unwrap(),
            "--deals",
            "2",
            "--split",
            "calibration",
            "--candidate-knowledge",
            knowledge.to_str().unwrap(),
            "--report",
            experimental.to_str().unwrap(),
        ]))
        .unwrap();
        let r: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&experimental).unwrap()).unwrap();
        assert!(r["gate_reasons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r.as_str().unwrap().contains("knowledge")));
        std::fs::remove_file(knowledge).unwrap();
        std::fs::remove_file(experimental).unwrap();
        std::fs::remove_file(out).unwrap();
        std::fs::remove_file(cp).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }
}
