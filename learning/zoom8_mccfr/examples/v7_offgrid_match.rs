//! Frozen average-policy, full-hand off-grid stack comparison. One immutable model per run.
use abstraction::tables::BucketTables;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use sha_cards::Rng;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;
use zoom8_mccfr::checkpoint_io;
use zoom8_mccfr::game::{
    abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State, MAX_ACTIONS,
};
use zoom8_mccfr::mixed;
use zoom8_mccfr::public_state::{history_key, InformationMode};
use zoom8_mccfr::store::Store;
use zoom8_mccfr::synthetic::{action_uniform, mix, opponent_index, sample};

include!("../src/bin/support/formal_config.rs");

const LEVELS: [u32; 3] = [75, 180, 260];
const FIELDS: [&str; 3] = [
    "rank_price_tree",
    "categorical_spend_budget",
    "synthetic_stochastic_lag",
];
// [hero stack band][field][street][positive weights, empty, missing]
type Counts = [[[[u64; 3]; 4]; 3]; 3];

fn bands(seed: u64, cluster: u64) -> [u8; 8] {
    let domain = mix(seed ^ 0x4f46464752494453 ^ mix(cluster));
    std::array::from_fn(|seat| {
        let mut counter = domain ^ mix(seat as u64);
        loop {
            let draw = mix(counter);
            if draw < u64::MAX {
                return (draw % 3) as u8;
            }
            counter = counter.wrapping_add(0x9e3779b97f4a7c15);
        }
    })
}

fn choose(store: &Store, key: u64, bucket: u32, actions: usize, u: f64) -> (usize, usize) {
    let Some(slot) = store.lookup(key, bucket) else {
        return ((u * actions as f64) as usize, 2);
    };
    assert_eq!(
        usize::from(slot.n_actions),
        actions,
        "incompatible action menu"
    );
    let mut weights = [0.0; MAX_ACTIONS];
    let out = &mut weights[..actions];
    let mut sum = 0.0;
    for (weight, cell) in out.iter_mut().zip(store.regrets(slot)) {
        let v = cell.load(Relaxed);
        assert!(v >= 0, "expected a formal average export");
        *weight = v as f32;
        sum += *weight;
    }
    if sum > 0.0 {
        for x in out.iter_mut() {
            *x /= sum;
        }
        (sample(out, u), 0)
    } else {
        // Same uniform weights + sampling order as the formal V7 evaluator.
        out.fill(1.0 / actions as f32);
        (sample(out, u), 1)
    }
}

struct Match<'a> {
    config: &'a Config,
    model: &'a Store,
    tables: &'a BucketTables,
    seed: u64,
}
impl Match<'_> {
    fn cluster(&self, cluster: u64) -> (Vec<u8>, Counts) {
        let bands = bands(self.seed, cluster);
        let mut game = self.config.game.clone();
        game.stacks = bands.map(|b| LEVELS[b as usize] * game.bb);
        let deal = Deal::random(&mut Rng::new(mix(self.seed ^ mix(cluster))));
        let mut buckets = [[None; 4]; 8];
        let mut counts: Counts = Default::default();
        let mut ledger = Vec::with_capacity(200);
        ledger.extend_from_slice(&bands);
        for field in 0..FIELDS.len() {
            for hero in 0..8 {
                let mut state = State::from_deal(&game, &deal);
                let mut history = HistKey::new();
                let mut ordinal = [[0; 4]; 8];
                let mut steps = 0;
                while let Some(actor) = state.to_act() {
                    let street = state.street().idx();
                    let mut menu = ActionList::new();
                    abstract_actions(&state, &self.config.sizing, &mut menu);
                    let u = action_uniform(
                        self.seed,
                        cluster,
                        field,
                        hero,
                        actor,
                        street,
                        ordinal[actor][street],
                    );
                    ordinal[actor][street] += 1;
                    let index = if actor == hero {
                        let h = state.hand();
                        let bucket = *buckets[hero][street]
                            .get_or_insert_with(|| self.tables.bucket(h.hole(hero), h.board()));
                        let (index, source) = choose(
                            self.model,
                            self.config.key(&state, &history),
                            bucket,
                            menu.len(),
                            u,
                        );
                        counts[bands[hero] as usize][field][street][source] += 1;
                        index
                    } else {
                        opponent_index(field, &state, menu.as_slice(), u)
                    };
                    let action = menu.get(index);
                    match action {
                        Action::Fold => assert!(!state.hand().can_check()),
                        Action::RaiseTo(to) => {
                            let (lo, hi) = state.hand().raise_bounds().unwrap();
                            assert!((lo..=hi).contains(&to));
                        }
                        Action::CheckCall => {}
                    }
                    history = mixed::advance_menu_history(
                        &self.config.format,
                        &state,
                        history,
                        &menu,
                        index,
                    );
                    state.apply(action);
                    steps += 1;
                    assert!(steps <= 4096);
                }
                let payouts = state.payoffs(&deal);
                let rake = state.hand().rake_chips() as i64;
                assert!((0..=1000).contains(&rake));
                assert_eq!(payouts.iter().sum::<i64>(), -rake);
                for (seat, &win) in payouts.iter().enumerate() {
                    assert!(win >= -i64::from(game.stacks[seat]));
                }
                ledger.extend_from_slice(&i32::try_from(payouts[hero]).unwrap().to_le_bytes());
                ledger.extend_from_slice(&i32::try_from(rake).unwrap().to_le_bytes());
            }
        }
        (ledger, counts)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 6 {
        return Err(
            "v7_offgrid_match CONFIG AVERAGE_EXPORT CLUSTERS DECIMAL_DECK_SEED OUTPUT THREADS"
                .into(),
        );
    }
    let config_path = Path::new(&args[0]);
    let model_path = Path::new(&args[1]);
    let n = args[2].to_str().unwrap().parse::<u64>()?;
    let seed = args[3].to_str().unwrap().parse()?;
    let out = Path::new(&args[4]);
    let threads = args[5].to_str().unwrap().parse()?;
    assert!(threads > 0 && n > 0);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let profile: Value = serde_json::from_reader(File::open(config_path)?)?;
    let config: Config = serde_json::from_value(profile.clone())?;
    assert_eq!(config.format, mixed::FORMAT_V7);
    let buckets = Path::new(profile["buckets"].as_str().unwrap());
    config.check_inputs(buckets)?;
    let hash = file_hash(model_path)?;
    config.check_export(model_path, &hash)?;
    let mut side = model_path.as_os_str().to_owned();
    side.push(".export.json");
    let meta: Value = serde_json::from_reader(File::open(side)?)?;
    assert_eq!(meta["config_sha256"], file_hash(config_path)?);
    assert_eq!(meta["mixed_depth"], profile["mixed_depth"]);
    assert_eq!(meta["seed"], profile["seed"]);
    assert_ne!(meta["diagnostic_only"], true);
    let tables = BucketTables::load(buckets)?;
    let store = checkpoint_io::load_policy(model_path, &config.format)?;
    std::fs::create_dir_all(out)?;
    let path = out.join("hands.bin");
    let mut writer = BufWriter::new(File::create_new(&path)?);
    let simulation = Match {
        config: &config,
        model: &store,
        tables: &tables,
        seed,
    };
    let mut totals: Counts = Default::default();
    for start in (0..n).step_by(256) {
        let rows: Vec<_> = (start..n.min(start + 256))
            .into_par_iter()
            .map(|id| simulation.cluster(id))
            .collect();
        for (bytes, counts) in rows {
            writer.write_all(&bytes)?;
            for band in 0..3 {
                for field in 0..3 {
                    for street in 0..4 {
                        for src in 0..3 {
                            totals[band][field][street][src] += counts[band][field][street][src];
                        }
                    }
                }
            }
        }
    }
    writer.flush()?;
    writer.get_ref().sync_all()?;
    assert_eq!(writer.get_ref().metadata()?.len(), 200 * n);
    verify_model_hash(model_path, &hash)?;
    let stats = json!({"clusters":n,"cards_seed":seed,"hands":24*n,"fields":FIELDS,"bands_bb":LEVELS,
        "seed":meta["seed"],"iteration":meta["iteration"],"version":profile["mixed_depth"]["sampler"],
        "export_sha256":hash,"config_sha256":meta["config_sha256"],"mode":meta["mode"],"snapshots":meta["snapshot_count"],
        "bb_ticks":config.game.bb,"threads":threads,"counts_by_band_field_street_positive_empty_missing":totals,
        "illegal":0,"settlement_errors":0,"ledger_sha256":file_hash(&path)?});
    serde_json::to_writer_pretty(File::create_new(out.join("run.json"))?, &stats)?;
    Ok(())
}
