//! Frozen, independent synthetic-opponent evaluation; never updates a model.
//! All actors use the training menu: this is not an off-menu robustness test.
use abstraction::tables::BucketTables;
use blueprint::store::Store;
use serde::Deserialize;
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
    abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State,
};
use zoom8_mccfr::synthetic::{action_uniform, fold_or_check, mix, opponent_index, sample};

fn file_hash(path: &Path) -> std::io::Result<String> {
    let mut file = File::open(path)?;
    let mut digest = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buffer = [0u8; 1 << 16];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 { break; }
        digest.update(&buffer[..n]);
    }
    Ok(digest.finish().as_ref().iter().map(|byte| format!("{byte:02x}")).collect())
}

fn verify_model_hash(path: &Path, expected: &str) -> std::io::Result<()> {
    if file_hash(path)? != expected {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,
            format!("frozen export changed during evaluation: {}", path.display())));
    }
    Ok(())
}

#[derive(Deserialize)]
struct Config {
    game: GameConfig,
    sizing: BetSizing,
}

#[derive(Default)]
struct Diagnostics {
    decisions: [u64; 4],
    matched: [u64; 4],
    missing: [u64; 4],
    shape_mismatch: [u64; 4],
    empty_weights: [u64; 4],
    latency_ns: Vec<u64>,
    latency_count: u64,
    latency_max: u64,
    current_field: usize,
    queries: BTreeMap<(usize, u64, u32, usize, usize), u64>,
}
impl Diagnostics {
    fn latency(&mut self, ns: u64) {
        self.latency_count += 1;
        self.latency_max = self.latency_max.max(ns);
        // Deterministic reservoir; bounded memory, covering the whole run.
        const CAP: usize = 100_000;
        if self.latency_ns.len() < CAP {
            self.latency_ns.push(ns);
        } else {
            let j = mix(self.latency_count) % self.latency_count;
            if j < CAP as u64 {
                self.latency_ns[j as usize] = ns;
            }
        }
    }
    fn percentiles(&mut self) -> Value {
        self.latency_ns.sort_unstable();
        let q = |p: f64| {
            self.latency_ns
                .get(((self.latency_ns.len().saturating_sub(1)) as f64 * p) as usize)
                .copied()
                .unwrap_or(0)
        };
        json!({"unit":"ns", "p50":q(0.50), "p95":q(0.95), "p99":q(0.99),
            "max":self.latency_max,"count":self.latency_count,"sample_count":self.latency_ns.len(),"sampling":"deterministic reservoir"})
    }
}

enum Arm<'a> {
    Model(&'a Store),
    Uniform,
    FoldFreeCheck,
}
fn hero_action(
    arm: &Arm<'_>,
    state: &State,
    hist: &HistKey,
    tables: &BucketTables,
    menu: &[Action],
    u: f64,
    d: &mut Diagnostics,
) -> usize {
    let start = Instant::now();
    let s = state.street().idx();
    d.decisions[s] += 1;
    let action = match arm {
        Arm::Uniform => (u * menu.len() as f64) as usize,
        Arm::FoldFreeCheck => fold_or_check(menu),
        Arm::Model(store) => {
            let actor = state.to_act().unwrap();
            let h = state.hand();
            let bucket = tables.bucket(h.hole(actor), h.board());
            *d.queries
                .entry((d.current_field, hist.key(), bucket, s, menu.len()))
                .or_default() += 1;
            match store.lookup(hist.key(), bucket) {
                Some(slot) if slot.n_actions as usize == menu.len() => {
                    d.matched[s] += 1;
                    if store.regrets(slot).iter().all(|x| x.load(Relaxed) <= 0) {
                        d.empty_weights[s] += 1;
                    }
                    let mut weights = vec![0.0; menu.len()];
                    store.strategy(slot, &mut weights);
                    sample(&weights, u)
                }
                slot => {
                    if slot.is_none() {
                        d.missing[s] += 1;
                    } else {
                        d.shape_mismatch[s] += 1;
                    }
                    (u * menu.len() as f64) as usize
                }
            }
        }
    };
    d.latency(start.elapsed().as_nanos().min(u64::MAX as u128) as u64);
    action
}

fn write_row(out: &mut BufWriter<File>, value: Value) -> Result<(), Box<dyn std::error::Error>> {
    serde_json::to_writer(&mut *out, &value)?;
    out.write_all(b"\n")?;
    Ok(())
}

fn run_arm(
    out: &mut BufWriter<File>,
    label: &str,
    arm: Arm<'_>,
    config: &Config,
    tables: &BucketTables,
    clusters: u64,
    seed: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut d = Diagnostics::default();
    let started = Instant::now();
    let mut completed = 0u64;
    let mut total_rake = 0u64;
    for field in 0..3 {
        d.current_field = field;
        for cluster in 0..clusters {
            let deal = Deal::random(&mut Rng::new(mix(seed ^ mix(cluster))));
            let mut returns_ticks = [0i64; 8];
            let mut rakes = [0u64; 8];
            let before_decisions = d.decisions;
            let before_missing = d.missing;
            let before_matched = d.matched;
            let before_shape = d.shape_mismatch;
            let before_empty = d.empty_weights;
            for hero in 0..8 {
                let mut state = State::from_deal(&config.game, &deal);
                let mut hist = HistKey::new();
                let mut ordinals = [[0u64; 4]; 8];
                let mut steps = 0usize;
                while !state.is_terminal() {
                    steps += 1;
                    if steps > 4096 {
                        return Err("hand exceeded 4096 decisions".into());
                    }
                    let actor = state.to_act().ok_or("nonterminal without actor")?;
                    let street = state.street().idx();
                    let u = action_uniform(
                        seed,
                        cluster,
                        field,
                        hero,
                        actor,
                        street,
                        ordinals[actor][street],
                    );
                    ordinals[actor][street] += 1;
                    let mut list = ActionList::new();
                    abstract_actions(&state, &config.sizing, &mut list);
                    let menu = list.as_slice();
                    if menu.is_empty() {
                        return Err("empty action menu".into());
                    }
                    let index = if actor == hero {
                        hero_action(&arm, &state, &hist, tables, menu, u, &mut d)
                    } else {
                        opponent_index(field, &state, menu, u)
                    };
                    let action = menu[index];
                    let legal = match action {
                        Action::Fold => state.hand().to_call() > 0,
                        Action::CheckCall => true,
                        Action::RaiseTo(to) => state
                            .hand()
                            .raise_bounds()
                            .is_some_and(|(lo, hi)| to >= lo && to <= hi),
                    };
                    if !legal {
                        return Err(
                            format!("illegal action {action:?} at cluster {cluster}").into()
                        );
                    }
                    state.apply(action);
                    hist = hist.pushed(index);
                }
                let payoffs = state.payoffs(&deal);
                let rake = state.hand().rake_chips();
                if payoffs.iter().sum::<i64>() != -(rake as i64) {
                    return Err("terminal utility/rake conservation failure".into());
                }
                returns_ticks[hero] = payoffs[hero];
                rakes[hero] = rake;
                total_rake += rake;
                completed += 1;
            }
            let diff = |a: [u64; 4], b: [u64; 4]| std::array::from_fn::<_, 4, _>(|i| a[i] - b[i]);
            let field_name = [
                "rank_price_tree",
                "categorical_spend_budget",
                "synthetic_stochastic_lag",
            ][field];
            write_row(
                out,
                json!({"type":"cluster","arm":label,"field":field_name,
                "cluster":cluster,"returns_ticks":returns_ticks,"returns_original_bb":returns_ticks.map(|x|x as f64 / 200.0),
                "rake_ticks":rakes,"complete_hands":8,"illegal_count":0,"conservation_failures":0,
                "hero_decisions_by_street":diff(d.decisions,before_decisions),"matched_by_street":diff(d.matched,before_matched),
                "missing_by_street":diff(d.missing,before_missing),"shape_mismatch_by_street":diff(d.shape_mismatch,before_shape),
                "empty_export_weights_by_street":diff(d.empty_weights,before_empty)}),
            )?;
        }
        out.flush()?;
    }
    let latency = d.percentiles();
    for (&(field, history, bucket, street, n_actions), &count) in &d.queries {
        write_row(
            out,
            json!({"type":"source_query","arm":label,"field":field,"history":history,"bucket":bucket,
            "street":street,"n_actions":n_actions,"count":count}),
        )?;
    }
    write_row(
        out,
        json!({"type":"summary","arm":label,"complete_hands":completed,"total_rake_ticks":total_rake,
        "illegal_count":0,"conservation_failures":0,"seconds":started.elapsed().as_secs_f64(),"latency":latency,
        "hero_decisions_by_street":d.decisions,"matched_by_street":d.matched,"missing_by_street":d.missing,
        "shape_mismatch_by_street":d.shape_mismatch,"empty_export_weights_by_street":d.empty_weights}),
    )?;
    out.flush()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        return Err(
            "usage: evaluate CONFIG_JSON BUCKETS CLUSTERS DECK_SEED OUT_JSONL [MODEL_EXPORT ...]"
                .into(),
        );
    }
    let config: Config = serde_json::from_reader(File::open(&args[1])?)?;
    if config.game.players != 8 || config.game.bb != 200 {
        return Err("evaluation requires eight players and original BB=200 ticks".into());
    }
    let clusters: u64 = args[3].parse()?;
    if clusters == 0 {
        return Err("CLUSTERS must be positive".into());
    }
    let seed: u64 = args[4].parse()?;
    let tables = BucketTables::load(Path::new(&args[2]))?;
    let model_sha256: BTreeMap<String, String> = args[6..].iter()
        .map(|path| Ok((path.clone(), file_hash(Path::new(path))?)))
        .collect::<std::io::Result<_>>()?;
    let mut out = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&args[5])?,
    );
    write_row(
        &mut out,
        json!({"type":"protocol","version":"zoom8-independent-synthetic-v1","deck_seed":seed,"clusters_per_field":clusters,
        "fields":3,"hero_rotations":8,"models":&args[6..],"model_sha256":model_sha256,"configuration":serde_json::from_reader::<_,Value>(File::open(&args[1])?)?,
        "bucket_directory":args[2],"original_bb_ticks":200,"menu_scope":"all actors restricted to training abstract menu; no off-menu claim",
        "opponent_scope":"three frozen synthetic mechanisms; uncalibrated; own hole, visible board and public betting only",
        "probability_source":"frozen PLBP4 probability export read from regret slots; average/current provenance unavailable in cleared export",
        "missing_policy":"uniform legal menu; never Teacher","pairing":"same full deck and keyed action variates across arms; hero seats 0..7",
        "ci_unit":"full deal cluster, eight hero rotations; do not treat rotations as independent"}),
    )?;
    out.flush()?;
    for path in &args[6..] {
        eprintln!("loading frozen export {path}");
        let model = model_io::load(Path::new(path), 0, 0)?;
        run_arm(
            &mut out,
            path,
            Arm::Model(&model),
            &config,
            &tables,
            clusters,
            seed,
        )?;
        verify_model_hash(Path::new(path), &model_sha256[path])?;
        write_row(&mut out, json!({"type":"model_integrity","arm":path,
            "sha256":model_sha256[path],"unchanged_after_evaluation":true}))?;
        out.flush()?;
    }
    run_arm(
        &mut out,
        "uniform",
        Arm::Uniform,
        &config,
        &tables,
        clusters,
        seed,
    )?;
    run_arm(
        &mut out,
        "fold_free_check",
        Arm::FoldFreeCheck,
        &config,
        &tables,
        clusters,
        seed,
    )?;
    out.get_ref().sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hashes_model_bytes_and_rejects_changes_after_evaluation() {
        let path = std::env::temp_dir().join(format!("zoom8-eval-integrity-{}-{}.bin",
            std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        std::fs::write(&path, b"abc").unwrap();
        let result = std::panic::catch_unwind(|| {
            let digest = file_hash(&path).unwrap();
            assert_eq!(digest, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
            verify_model_hash(&path, &digest).unwrap();
            std::fs::write(&path, b"changed").unwrap();
            let error = verify_model_hash(&path, &digest).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
            assert!(error.to_string().contains("changed during evaluation"));
        });
        std::fs::remove_file(path).unwrap();
        if let Err(error) = result { std::panic::resume_unwind(error); }
    }
    #[test]
    fn weighted_sampling_respects_zeros_and_boundaries() {
        assert_eq!(sample(&[0.0, 1.0, 0.0], 0.0), 1);
        assert_eq!(sample(&[1.0, 3.0], 0.249), 0);
        assert_eq!(sample(&[1.0, 3.0], 0.25), 1);
        assert_eq!(sample(&[0.0, 0.0], 0.75), 1);
    }
    #[test]
    fn paired_draws_are_reproducible_and_seat_specific() {
        let a = action_uniform(12, 23, 1, 4, 2, 0, 3);
        assert_eq!(a, action_uniform(12, 23, 1, 4, 2, 0, 3));
        assert_ne!(a, action_uniform(12, 23, 1, 4, 3, 0, 3));
        assert!((0.0..1.0).contains(&a));
    }
}
