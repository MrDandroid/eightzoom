use crate::learning::{KnowledgeContext, KnowledgeRecord, LearningStore, Observation};
use clap::{Parser, Subcommand};
use std::path::PathBuf;

struct StoreWriteLock {
    path: PathBuf,
    file: Option<std::fs::File>,
}
impl StoreWriteLock {
    fn acquire(path: &std::path::Path) -> Result<Self, String> {
        let p = std::path::absolute(path).map_err(|e| e.to_string())?;
        let p = if p.exists() {
            std::fs::canonicalize(p).map_err(|e| e.to_string())?
        } else {
            std::fs::canonicalize(p.parent().ok_or("store has no parent")?)
                .map_err(|e| e.to_string())?
                .join(p.file_name().ok_or("store has no filename")?)
        };
        let mut name = p.into_os_string();
        name.push(".lock");
        let lock = PathBuf::from(name);
        let file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&lock)
            .map_err(|e| {
                format!(
                    "store write lock {}: {e}; another writer may be active",
                    lock.display()
                )
            })?;
        Ok(Self {
            path: lock,
            file: Some(file),
        })
    }
}
impl Drop for StoreWriteLock {
    fn drop(&mut self) {
        drop(self.file.take());
        let _ = std::fs::remove_file(&self.path);
    }
}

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
            let _lock = StoreWriteLock::acquire(&store)?;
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
            let _lock = StoreWriteLock::acquire(&store)?;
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
    fn a_concurrent_store_transaction_cannot_discard_accepted_events() {
        let dir = std::env::temp_dir().join(format!("learning-lock-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = dir.join("store.json");
        let input = dir.join("input.jsonl");
        LearningStore::default().save(&store).unwrap();
        std::fs::write(&input,r#"{"id":"a","player":"p","street":0,"position":7,"context":"facing-open","action":"call","source":"hand:a","revealed_hole":null}"#).unwrap();
        let lock = dir.join("store.json.lock");
        std::fs::write(&lock, "other-writer").unwrap();
        let args = Args::parse_from([
            "learning",
            "observe",
            "--store",
            store.to_str().unwrap(),
            "--input",
            input.to_str().unwrap(),
        ]);
        assert!(run(args).is_err());
        assert_eq!(
            LearningStore::load(&store)
                .unwrap()
                .profile("p", 0, 7, "facing-open")
                .unwrap()
                .samples,
            0
        );
        for p in [lock, input, store] {
            std::fs::remove_file(p).unwrap();
        }
        std::fs::remove_dir(dir).unwrap();
    }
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
