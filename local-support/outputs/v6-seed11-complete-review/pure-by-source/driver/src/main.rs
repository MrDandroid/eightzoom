#![allow(dead_code,unused_imports)]
//! Frozen, independent synthetic-opponent evaluation; never updates a model.
//! All actors use the training menu: this is not an off-menu robustness test.
use abstraction::tables::BucketTables;
use blueprint::store::Store;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha_cards::Rng;
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;
use zoom8_mccfr::checkpoint_io as model_io;
use zoom8_mccfr::game::{
    abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State, Street,
};
use zoom8_mccfr::mixed;
use zoom8_mccfr::public_state::{history_key, InformationMode};
use zoom8_mccfr::synthetic::{action_uniform, fold_or_check, mix, opponent_index, sample};

fn file_hash(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut digest = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buffer = [0u8; 1 << 16];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        digest.update(&buffer[..n]);
    }
    Ok(digest
        .finish()
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn verify_model_hash(path: &Path, expected: &str) -> std::io::Result<()> {
    if file_hash(path)? != expected {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "frozen export changed during evaluation: {}",
                path.display()
            ),
        ));
    }
    Ok(())
}

fn verify_information_mode(path: &Path, mode: InformationMode, model_hash: &str) -> std::io::Result<()> {
    use std::io::{Error,ErrorKind};
    let mut companion=path.as_os_str().to_os_string();companion.push(".meta.json");
    let meta=match File::open(Path::new(&companion)) {
        Ok(file)=>serde_json::from_reader::<_,Value>(file)?,
        Err(e) if e.kind()==ErrorKind::NotFound && mode==InformationMode::Legacy=>return Ok(()),
        Err(e)=>return Err(e),
    };
    let declared:InformationMode=match meta.get("information_mode") {
        Some(value)=>serde_json::from_value(value.clone()).map_err(|e|Error::new(ErrorKind::InvalidData,e))?,
        None=>InformationMode::Legacy,
    };
    if declared!=mode {return Err(Error::new(ErrorKind::InvalidData,format!("model information mode {} differs from requested {}: {}",declared.name(),mode.name(),path.display())));}
    match meta.get("model_sha256").and_then(Value::as_str) {
        Some(hash) if hash!=model_hash=>return Err(Error::new(ErrorKind::InvalidData,"model metadata SHA256 differs from model bytes")),
        None if mode==InformationMode::PublicStateV1=>return Err(Error::new(ErrorKind::InvalidData,"public-state model metadata requires model_sha256")),
        _=>{},
    }
    Ok(())
}
#[derive(Deserialize)]
struct Config {
    #[serde(default)]
    format: String,
    #[serde(default)]
    bucket_hashes: BTreeMap<String, String>,
    #[serde(default)]
    information_mode: InformationMode,
    game: GameConfig,
    sizing: BetSizing,
}

impl Config {
    fn formal(&self) -> bool {
        mixed::formal(&self.format)
    }

    fn key(&self, state: &State, hist: &HistKey) -> u64 {
        match self.format.as_str() {
            mixed::FORMAT_V4 => mixed::history_key_v4(state, hist, &self.sizing),
            mixed::FORMAT_V5 | mixed::FORMAT_V6 => mixed::history_key_v5(state, hist, &self.sizing),
            _ => history_key(self.information_mode, state, hist, &self.sizing),
        }
    }

    fn key_name(&self) -> &str {
        mixed::formal_representation(&self.format).unwrap_or(self.information_mode.name())
    }

    fn game_for_cluster(&self, seed: u64, cluster: u64) -> GameConfig {
        let mut game = self.game.clone();
        if self.formal() {
            game.stacks = mixed::sample_stacks(seed ^ 0x5354_414b_4553, cluster);
        }
        game
    }

    fn check_inputs(&self, directory: &Path) -> Result<(), Box<dyn std::error::Error>> {
        let expected = mixed::formal_sizing(&self.format);
        if expected.is_some() != self.sizing.formal_menu.is_some()
            || expected.is_some_and(|sizing| sizing != self.sizing) {
            return Err("training profile and action menu disagree".into());
        }
        if self.formal() {
            self.game.validate()?;
            if self.information_mode != InformationMode::Legacy || self.game.rake_bps != 500
                || self.game.cap_bb != mixed::profile_rake_cap_bb(&self.format)
                || self.game.rake_preflop || self.bucket_hashes.len() != 4 {
                return Err("invalid formal mixed-stack rules or bucket manifest".into());
            }
            for name in ["meta.txt", "flop.u16", "turn.u16", "river.u16"] {
                if self.bucket_hashes.get(name) != Some(&file_hash(&directory.join(name))?) {
                    return Err(format!("formal card abstraction hash mismatch for {name}").into());
                }
            }
        }
        Ok(())
    }

    fn check_export(&self, path: &Path, hash: &str) -> Result<(), Box<dyn std::error::Error>> {
        let mut sidecar = path.as_os_str().to_owned();
        sidecar.push(".export.json");
        let meta = match File::open(Path::new(&sidecar)) {
            Ok(file) => serde_json::from_reader::<_, Value>(file)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !self.formal() => Value::Null,
            Err(e) => return Err(e.into()),
        };
        if self.formal() {
            if meta["rules"].as_str() != Some(self.format.as_str()) || meta["mode"] != "average_or_uniform"
                || meta["policy_sha256"] != hash || meta["bucket_hashes"] != json!(self.bucket_hashes)
                || meta["mixed_depth"]["representation"] != self.key_name()
                || meta["mixed_depth"]["rake_bps"] != self.game.rake_bps
                || meta["mixed_depth"]["rake_cap_bb"] != self.game.cap_bb
                || meta["mixed_depth"]["rake_preflop"] != self.game.rake_preflop {
                return Err(format!("export does not match {} and its verified buckets", self.format).into());
            }
        } else {
            if meta["rules"].as_str().is_some_and(mixed::formal) {
                return Err("use the matching formal training configuration for this export".into());
            }
            verify_information_mode(path, self.information_mode, hash)?;
        }
        Ok(())
    }
}

include!("probe.rs");
