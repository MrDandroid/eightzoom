//! Read-only switching of the two frozen final policies. There is no training entry point.
#[path = "../evaluation.rs"]
mod evaluation;
#[allow(dead_code)]
#[path = "../storage.rs"]
mod storage;

use ring::digest::{digest, SHA256};
use serde::Deserialize;
use std::{env, error::Error, fs, io, path::{Path, PathBuf}};
use storage::{Lookup, Store};
use zoom8_mccfr::{
    game::{BetSizing, GameConfig}, mixed, sha_abstraction::tables::BucketTables,
};

const REJECT_SHA256: &str = "dc2d55613eb33bc57f430cf39d69c4c439a6b84fba33608e902fee2b03bd9a3c";
const SHARED_SHA256: &str = "c43f209a3d111e9fd6603a2444b29a11ea335eb1cc99c93108df1e5433387253";
const CONFIG_SHA256: &str = "d7ac564c3f90d9c8fd0e2339531c8b95d1770a3d73d8397a6934b063e3b454ef";

#[derive(Deserialize)]
struct Config {
    format: String,
    game: GameConfig,
    sizing: BetSizing,
    buckets: PathBuf,
}

#[derive(Clone, Copy)]
enum Combination { Rr, Rs, Sr, Ss }

impl Combination {
    fn parse(s: &str) -> io::Result<Self> {
        match s {
            "RR" => Ok(Self::Rr),
            "RS" => Ok(Self::Rs),
            "SR" => Ok(Self::Sr),
            "SS" => Ok(Self::Ss),
            _ => Err(io::Error::other("expected combination RR, RS, SR or SS")),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Rr => "reject",
            Self::Rs => "old_reject_new_shared",
            Self::Sr => "old_shared_new_reject",
            Self::Ss => "shared",
        }
    }

    fn choose(self, reject: Lookup, shared: Lookup) -> io::Result<Lookup> {
        // Assignment follows key membership, even when a real row's weights
        // are all zero. Empty exact rows must still use the nominated exact arm.
        match (reject.class, shared.class) {
            (0, 0) | (1, 1) => Ok(match self {
                Self::Rr | Self::Rs => reject,
                Self::Sr | Self::Ss => shared,
            }),
            (3, 2) => Ok(match self {
                Self::Rr | Self::Sr => reject,
                Self::Rs | Self::Ss => shared,
            }),
            _ => Err(io::Error::other("inconsistent exact membership / overflow routing")),
        }
    }
}

fn verify_file(path: &Path, expected: &str) -> io::Result<()> {
    let value = digest(&SHA256, &fs::read(path)?);
    let actual: String = value.as_ref().iter().map(|byte| format!("{byte:02x}")).collect();
    if actual != expected {
        return Err(io::Error::other("frozen input digest mismatch"));
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [config, base, reject_path, shared_path, arm, seed, first, count, output, threads] =
        args.as_slice() else {
            return Err("expected CONFIG BASE REJECT_DELTA SHARED_DELTA RR|RS|SR|SS DECK_SEED FIRST_CLUSTER CLUSTERS OUTPUT THREADS".into())
        };
    let combination = Combination::parse(arm)?;
    let config_path = Path::new(config);
    verify_file(config_path, CONFIG_SHA256)?;
    verify_file(Path::new(reject_path), REJECT_SHA256)?;
    verify_file(Path::new(shared_path), SHARED_SHA256)?;
    let config: Config = serde_json::from_slice(&fs::read(config_path)?)?;
    if config.format != mixed::FORMAT_V7 {
        return Err("unexpected config format".into());
    }
    let tables = BucketTables::load(&config.buckets)?;
    let reject = Store::restore(Path::new(base), Path::new(reject_path))?;
    let shared = Store::restore(Path::new(base), Path::new(shared_path))?;
    reject.check_crossover_pair(&shared)?;
    evaluation::run_arm_span(&config.game, &config.sizing, &tables, combination.label(),
        seed.parse()?, first.parse()?, count.parse()?, threads.parse()?, Path::new(output),
        |state, hist, menu, bucket, _| {
            let r = reject.lookup(state, hist, menu, bucket, false)?;
            let s = shared.lookup(state, hist, menu, bucket, false)?;
            let row = combination.choose(r, s)?;
            Ok((row.regrets.map(|x| x.max(0) as f32), row.class))
        })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(class: u8, value: i32) -> Lookup {
        Lookup { regrets: [value; 8], id: None, class }
    }

    #[test]
    fn crossover_preserves_exact_membership_including_empty_and_pruned_regrets() {
        for class in [0, 1] {
            for (arm, value) in [(Combination::Rr, 0), (Combination::Rs, 0),
                                 (Combination::Sr, -4), (Combination::Ss, -4)] {
                let routed = arm.choose(row(class, 0), row(class, -4)).unwrap();
                assert_eq!(routed.class, class);
                assert_eq!(routed.regrets, [value; 8]);
            }
        }
    }

    #[test]
    fn crossover_uses_only_specified_overflow_even_when_shared_has_no_evidence() {
        for value in [0, 14] {
            for (arm, expected) in [(Combination::Rr, 3), (Combination::Rs, 2),
                                    (Combination::Sr, 3), (Combination::Ss, 2)] {
                let routed = arm.choose(row(3, 0), row(2, value)).unwrap();
                assert_eq!(routed.class, expected);
                assert_eq!(routed.regrets, [if expected == 3 {0} else {value}; 8]);
            }
        }
    }

    #[test]
    fn mismatched_membership_fails_closed() {
        for (r,s) in [(0,1),(1,0),(3,0),(0,2),(3,3),(2,3)] {
            assert!(Combination::Rs.choose(row(r, 0), row(s, 2)).is_err());
        }
    }
}
