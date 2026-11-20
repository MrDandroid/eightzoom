use crate::learning::{KnowledgeContext, KnowledgeRecord, LearningStore, Observation};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

#[derive(Parser)]
pub struct Args {
    #[command(subcommand)]
    mode: Mode,
}
#[derive(Subcommand)]
enum Mode {
    Observe {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        store: PathBuf,
    },
    Profile {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        player: String,
        #[arg(long,value_parser=clap::value_parser!(u8).range(0..=3))]
        street: u8,
        #[arg(long,value_parser=clap::value_parser!(u8).range(0..=7))]
        position: u8,
        #[arg(long)]
        context: String,
    },
    KnowledgeImport {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        store: PathBuf,
    },
    KnowledgeQuery {
        #[arg(long)]
        store: PathBuf,
        #[arg(long)]
        context: PathBuf,
    },
}
pub fn run(args: Args) -> Result<(), String> {
    use std::io::BufRead;
    match args.mode {
        Mode::Observe { input, store } => {
            let mut s = if store.exists() {
                LearningStore::load(&store)?
            } else {
                LearningStore::default()
            };
            let f = std::fs::File::open(input).map_err(|e| e.to_string())?;
            let mut count = 0;
            for (i, line) in std::io::BufReader::new(f).lines().enumerate() {
                let line = line.map_err(|e| e.to_string())?;
                if line.trim().is_empty() {
                    continue;
                }
                let o: Observation = serde_json::from_str(&line)
                    .map_err(|e| format!("observation line {}: {e}", i + 1))?;
                if s.observe(o)? {
                    count += 1;
                }
            }
            s.save(&store)?;
            println!(
                "{}",
                serde_json::json!({"new_observations":count,"policy_changed":false})
            );
            Ok(())
        }
        Mode::Profile {
            store,
            player,
            street,
            position,
            context,
        } => {
            let p = LearningStore::load(&store)?.profile(&player, street, position, &context)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&p).map_err(|e| e.to_string())?
            );
            Ok(())
        }
        Mode::KnowledgeImport { input, store } => {
            let mut s = if store.exists() {
                LearningStore::load(&store)?
            } else {
                LearningStore::default()
            };
            let f = std::fs::File::open(input).map_err(|e| e.to_string())?;
            let records: Vec<KnowledgeRecord> =
                serde_json::from_reader(f).map_err(|e| e.to_string())?;
            let count = records.len();
            for k in records {
                s.add_knowledge(k)?;
            }
            s.save(&store)?;
            println!(
                "{}",
                serde_json::json!({"candidate_knowledge_records":count,"validated_records":0,"policy_changed":false})
            );
            Ok(())
        }
        Mode::KnowledgeQuery { store, context } => {
            let f = std::fs::File::open(context).map_err(|e| e.to_string())?;
            let q: KnowledgeContext = serde_json::from_reader(f).map_err(|e| e.to_string())?;
            let advice = LearningStore::load(&store)?.candidate_advice(&q)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&advice).map_err(|e| e.to_string())?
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
    fn invalid_batch_does_not_overwrite_existing_observations() {
        let dir = std::env::temp_dir().join(format!("learning-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = dir.join("store.json");
        let input = dir.join("observations.jsonl");
        LearningStore::default().save(&store).unwrap();
        let before = std::fs::read(&store).unwrap();
        std::fs::write(&input, "not json\n").unwrap();
        let args = Args::parse_from([
            "learning",
            "observe",
            "--store",
            store.to_str().unwrap(),
            "--input",
            input.to_str().unwrap(),
        ]);
        assert!(run(args).is_err());
        assert_eq!(before, std::fs::read(&store).unwrap());
        for p in [input, store] {
            std::fs::remove_file(p).unwrap();
        }
        std::fs::remove_dir(dir).unwrap();
    }
}
