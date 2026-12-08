//! Inference-only comparison against seven copies of a frozen historical policy.
use abstraction::tables::BucketTables;
use zoom8_mccfr::store::Store;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha_cards::Rng;
use std::collections::BTreeMap;
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;
use zoom8_mccfr::checkpoint_io;
use zoom8_mccfr::game::{
    abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State, Street,
    MAX_ACTIONS, MAX_PLAYERS,
};
use zoom8_mccfr::synthetic::{fold_or_check, mix, sample};
use zoom8_mccfr::trainer::Bucketer;
use zoom8_mccfr::{mixed, synthetic::action_uniform};

const FIELDS: [&str; 3] = [
    "reference_seed_11",
    "reference_seed_22",
    "reference_seed_33",
];
const CONTROLS: [&str; 2] = ["uniform", "fold_free_check"];

#[derive(Deserialize)]
struct Config {
    #[serde(default)]
    format: String,
    #[serde(default)]
    mixed_depth: Value,
    game: GameConfig,
    sizing: BetSizing,
    bucket_hashes: Option<BTreeMap<String, String>>,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum LeagueRules {
    Legacy,
    V3,
    V5,
}

impl LeagueRules {
    fn cluster_game(self, game: &GameConfig, seed: u64, cluster: u64) -> GameConfig {
        let mut game = game.clone();
        if self != Self::Legacy {
            game.stacks = mixed::sample_stacks(seed ^ 0x5354_414b_4553, cluster);
        }
        game
    }

    fn history(self, state: &State, history: &HistKey, sizing: &BetSizing) -> u64 {
        match self {
            Self::Legacy => history.key(),
            Self::V3 => mixed::price_history_key(state, history, sizing),
            Self::V5 => mixed::history_key_v5(state, history, sizing),
        }
    }
}

fn verify_v5_metadata(
    config: &Config,
    path: &Path,
    hash: &str,
    reference: bool,
) -> Result<Value, Box<dyn Error>> {
    let mut sidecar = path.as_os_str().to_owned();
    sidecar.push(".export.json");
    let mut meta: Value = serde_json::from_reader(File::open(Path::new(&sidecar))?)?;
    let v3 = reference && meta["rules"] == mixed::FORMAT_V3;
    let mut expected_profile = config.mixed_depth.clone();
    if v3 {
        expected_profile["representation"] = json!(mixed::REPRESENTATION_V3);
    }
    // Mosaics truthfully describe their averaging source; the game, abstraction and
    // query representation are still required to match the original V5 exactly.
    if !reference && meta["diagnostic_only"] == true {
        if meta["mixed_depth"]["averaging"]
            .as_str()
            .is_none_or(str::is_empty)
            || meta["format"] != "zoom8-diagnostic-row-selection-v1"
            || meta["trained_checkpoint"] != false
        {
            return Err("diagnostic Hero is missing its averaging provenance".into());
        }
        let parents = meta["source_exports"]
            .as_array()
            .filter(|s| s.len() == 2)
            .ok_or("diagnostic Hero requires both frozen input policies")?;
        for parent in parents {
            let source = Path::new(
                parent["path"]
                    .as_str()
                    .ok_or("diagnostic source path missing")?,
            );
            if parent["sha256"] != file_hash(source)? {
                return Err("diagnostic source policy digest mismatch".into());
            }
        }
        expected_profile["averaging"] = meta["mixed_depth"]["averaging"].clone();
    }
    if meta["policy_sha256"] != hash
        || (!v3 && meta["rules"] != mixed::FORMAT_V5)
        || meta["mode"] != "average_or_uniform"
        || meta["mixed_depth"] != expected_profile
        || meta["bucket_hashes"] != json!(config.bucket_hashes)
        || meta["seed"].as_u64().is_none()
        || meta["iteration"].as_u64().unwrap_or(0) == 0
    {
        return Err(format!(
            "V5 export/rule/bucket provenance mismatch: {}",
            path.display()
        )
        .into());
    }
    if reference {
        if meta["format"] != "zoom8-export-provenance-v1"
            || meta["diagnostic_only"] == true
            || !meta["experimental_pl_recording"].is_null()
        {
            return Err("a reference must be a native frozen training export".into());
        }
        let src = Path::new(meta["source"].as_str().ok_or("missing source checkpoint")?);
        let cfg_path = src
            .parent()
            .ok_or("missing training run")?
            .join("config.json");
        let cfg: Value = serde_json::from_reader(File::open(&cfg_path)?)?;
        let checkpoint: Value = serde_json::from_reader(File::open(src.join("complete.json"))?)?;
        let expected_sizing = if v3 {
            BetSizing::default()
        } else {
            config.sizing.clone()
        };
        if cfg["seed"] != meta["seed"]
            || cfg["game"] != json!(config.game)
            || cfg["sizing"] != json!(expected_sizing)
            || cfg["format"] != meta["rules"]
            || cfg["mixed_depth"] != meta["mixed_depth"]
            || cfg["bucket_hashes"] != meta["bucket_hashes"]
            || meta["config_sha256"] != file_hash(&cfg_path)?
            || zoom8_mccfr::checkpoint_encoding::verify(&src,&checkpoint).is_err()
            || [
                "seed",
                "rules",
                "mixed_depth",
                "iteration",
                "config_sha256",
                "checkpoint_sha256",
                "bucket_hashes",
            ]
            .iter()
            .any(|key| checkpoint[*key] != meta[*key])
        {
            return Err(
                "independent source checkpoint or its training configuration failed validation"
                    .into(),
            );
        }
        meta["native_sizing"] = cfg["sizing"].clone();
    }
    Ok(meta)
}

struct Tables(BucketTables);

impl Bucketer for Tables {
    fn bucket(&self, _: Street, hole: [u8; 2], board: &[u8]) -> u32 {
        self.0.bucket(hole, board)
    }

    fn n_buckets(&self, street: Street) -> u32 {
        match street {
            Street::Preflop => 169,
            _ => self.0.buckets[street.idx() - 1].into(),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Source {
    Positive,
    Empty,
    Missing,
    Shape,
    Uniform,
    FoldFreeCheck,
}

#[derive(Clone, Copy)]
struct Observation<'a> {
    street: Street,
    hole: [u8; 2],
    board: &'a [u8],
    history: u64,
}

#[derive(Clone, Copy)]
enum Arm<'a> {
    Model(&'a Store),
    Uniform,
    FoldFreeCheck,
}

fn model_weights(
    store: &Store,
    history: u64,
    bucket: u32,
    len: usize,
    weights: &mut [f32; MAX_ACTIONS],
) -> Source {
    let Some(slot) = store.lookup(history, bucket) else {
        return Source::Missing;
    };
    if usize::from(slot.n_actions) != len {
        return Source::Shape;
    }
    let cells = store.regrets(slot);
    if cells.iter().any(|weight| weight.load(Relaxed) < 0) {
        return Source::Shape;
    }
    if cells.iter().all(|weight| weight.load(Relaxed) == 0) {
        return Source::Empty;
    }
    store.strategy(slot, &mut weights[..len]);
    Source::Positive
}

fn choose(
    arm: Arm<'_>,
    bucketer: &impl Bucketer,
    visible: Observation<'_>,
    menu: &[Action],
    u: f64,
) -> Result<(usize, Source), Source> {
    let uniform = || (u * menu.len() as f64) as usize;
    match arm {
        Arm::Uniform => Ok((uniform(), Source::Uniform)),
        Arm::FoldFreeCheck => Ok((fold_or_check(menu), Source::FoldFreeCheck)),
        Arm::Model(store) => {
            let bucket = bucketer.bucket(visible.street, visible.hole, visible.board);
            if bucket >= bucketer.n_buckets(visible.street) {
                return Err(Source::Shape);
            }
            let mut weights = [0.; MAX_ACTIONS];
            let source = model_weights(store, visible.history, bucket, menu.len(), &mut weights);
            match source {
                Source::Positive => Ok((sample(&weights[..menu.len()], u), source)),
                Source::Empty | Source::Missing => Ok((uniform(), source)),
                Source::Shape => Err(source),
                Source::Uniform | Source::FoldFreeCheck => unreachable!(),
            }
        }
    }
}

#[derive(Default, Serialize)]
struct Totals {
    complete_hands: u64,
    illegal_count: u64,
    conservation_failures: u64,
    shape_mismatch_count: u64,
    selfplay_identity_checked_clusters: u64,
    selfplay_identity_errors: u64,
    hero_decisions_by_street: [u64; 4],
    opponent_decisions_by_street: [u64; 4],
    hero_source_counts_by_street: [SourceCounts; 4],
    opponent_source_counts_by_street: [SourceCounts; 4],
}

impl Totals {
    fn record_cluster(&mut self, cluster: &Cluster) -> Result<(), &'static str> {
        let roles = [
            (
                &cluster.hero_decisions_by_street,
                &cluster.hero_source_counts_by_street,
            ),
            (
                &cluster.opponent_decisions_by_street,
                &cluster.opponent_source_counts_by_street,
            ),
        ];
        let sources_match = roles.iter().all(|&(decisions, sources)| {
            decisions
                .iter()
                .zip(sources)
                .all(|(&n, counts)| n == counts.total())
        });
        if !sources_match {
            return Err("decision source counts do not match the number of decisions");
        }
        for street in 0..4 {
            self.hero_decisions_by_street[street] += cluster.hero_decisions_by_street[street];
            self.opponent_decisions_by_street[street] +=
                cluster.opponent_decisions_by_street[street];
            self.hero_source_counts_by_street[street]
                .add(&cluster.hero_source_counts_by_street[street]);
            self.opponent_source_counts_by_street[street]
                .add(&cluster.opponent_source_counts_by_street[street]);
        }
        Ok(())
    }
}

#[derive(Debug, Default, Serialize)]
struct SourceCounts {
    positive: u64,
    empty: u64,
    missing: u64,
    shape: u64,
    uniform: u64,
    fold_free_check: u64,
}

impl SourceCounts {
    fn total(&self) -> u64 {
        self.positive + self.empty + self.missing + self.shape + self.uniform + self.fold_free_check
    }

    fn add(&mut self, counts: &Self) {
        self.positive += counts.positive;
        self.empty += counts.empty;
        self.missing += counts.missing;
        self.shape += counts.shape;
        self.uniform += counts.uniform;
        self.fold_free_check += counts.fold_free_check;
    }

    fn record(&mut self, source: Source) {
        let count = match source {
            Source::Positive => &mut self.positive,
            Source::Empty => &mut self.empty,
            Source::Missing => &mut self.missing,
            Source::Shape => &mut self.shape,
            Source::Uniform => &mut self.uniform,
            Source::FoldFreeCheck => &mut self.fold_free_check,
        };
        *count += 1;
    }
}

#[derive(Debug)]
struct Cluster {
    returns_ticks: [i64; MAX_PLAYERS],
    rake_ticks: [u64; MAX_PLAYERS],
    hero_decisions_by_street: [u64; 4],
    opponent_decisions_by_street: [u64; 4],
    hero_source_counts_by_street: [SourceCounts; 4],
    opponent_source_counts_by_street: [SourceCounts; 4],
    hero_actions_outside_reference_menu_by_street: [u64; 4],
    opponent_actions_outside_hero_menu_by_street: [u64; 4],
}

struct ClusterRunner<'a, B> {
    rules: LeagueRules,
    reference_rules: LeagueRules,
    reference_sizing: &'a BetSizing,
    game: &'a GameConfig,
    sizing: &'a BetSizing,
    buckets: &'a B,
    seed: u64,
    field: usize,
    reference: &'a Store,
}

impl<B: Bucketer> ClusterRunner<'_, B> {
    fn run(
        &self,
        cluster: u64,
        arm: Arm<'_>,
        same_export: bool,
        totals: &mut Totals,
    ) -> Result<Cluster, &'static str> {
        let deal_key = mix(self.seed ^ mix(cluster));
        let deal = Deal::random(&mut Rng::new(deal_key));
        let game = self.rules.cluster_game(self.game, self.seed, cluster);
        let seat_rng = std::array::from_fn::<_, MAX_PLAYERS, _>(|seat| {
            Rng::new(mix(
                deal_key ^ mix(1 + (self.field * MAX_PLAYERS + seat) as u64)
            ))
        });
        let mut result = Cluster {
            returns_ticks: [0; MAX_PLAYERS],
            rake_ticks: [0; MAX_PLAYERS],
            hero_decisions_by_street: [0; 4],
            opponent_decisions_by_street: [0; 4],
            hero_source_counts_by_street: Default::default(),
            opponent_source_counts_by_street: Default::default(),
            hero_actions_outside_reference_menu_by_street: [0; 4],
            opponent_actions_outside_hero_menu_by_street: [0; 4],
        };
        let mut menu = ActionList::new();
        let mut other_menu = ActionList::new();
        for hero in 0..MAX_PLAYERS {
            let mut state = State::from_deal(&game, &deal);
            let mut history = HistKey::new();
            let mut rng = seat_rng.clone();
            let mut ordinals = [[0u64; 4]; MAX_PLAYERS];
            let mut decisions = 0;
            while let Some(actor) = state.to_act() {
                decisions += 1;
                if decisions > 4096 {
                    return Err("hand exceeded 4096 decisions");
                }
                let (actor_rules, sizing, other_sizing) = if actor == hero {
                    (self.rules, self.sizing, self.reference_sizing)
                } else {
                    (self.reference_rules, self.reference_sizing, self.sizing)
                };
                abstract_actions(&state, sizing, &mut menu);
                if menu.is_empty() {
                    totals.illegal_count += 1;
                    return Err("nonterminal hand has no legal menu");
                }
                let street = state.street();
                let visible = Observation {
                    street,
                    hole: state.hand().hole(actor),
                    board: state.hand().board(),
                    history: actor_rules.history(&state, &history, sizing),
                };
                let (policy, counts) = if hero == actor {
                    result.hero_decisions_by_street[street.idx()] += 1;
                    (arm, &mut result.hero_source_counts_by_street[street.idx()])
                } else {
                    result.opponent_decisions_by_street[street.idx()] += 1;
                    (
                        Arm::Model(self.reference),
                        &mut result.opponent_source_counts_by_street[street.idx()],
                    )
                };
                let u = match self.rules {
                    LeagueRules::Legacy => rng[actor].f64(),
                    LeagueRules::V5 | LeagueRules::V3 => {
                        let ordinal = &mut ordinals[actor][street.idx()];
                        let u = action_uniform(
                            self.seed,
                            cluster,
                            self.field,
                            hero,
                            actor,
                            street.idx(),
                            *ordinal,
                        );
                        *ordinal += 1;
                        u
                    }
                };
                let (index, source) =
                    match choose(policy, self.buckets, visible, menu.as_slice(), u) {
                        Ok(choice) => choice,
                        Err(source) => {
                            counts.record(source);
                            totals.shape_mismatch_count += 1;
                            return Err("export row or bucket does not fit the current menu");
                        }
                    };
                counts.record(source);
                let action = menu.get(index);
                if sizing != other_sizing {
                    abstract_actions(&state, other_sizing, &mut other_menu);
                    if !other_menu.as_slice().contains(&action) {
                        if actor == hero {
                            result.hero_actions_outside_reference_menu_by_street[street.idx()] += 1;
                        } else {
                            result.opponent_actions_outside_hero_menu_by_street[street.idx()] += 1;
                        }
                    }
                }
                let hand = state.hand();
                let legal = match action {
                    Action::Fold => hand.to_call() > 0,
                    Action::CheckCall => true,
                    Action::RaiseTo(to) => hand
                        .raise_bounds()
                        .is_some_and(|(lo, hi)| (lo..=hi).contains(&to)),
                };
                if !legal {
                    totals.illegal_count += 1;
                    return Err("selected action is illegal in the current state");
                }
                state.apply(action);
                history = history.pushed(index);
            }
            let payoffs = state.payoffs(&deal);
            let rake = state.hand().rake_chips();
            if payoffs.iter().sum::<i64>() != -(rake as i64) {
                totals.conservation_failures += 1;
                return Err("terminal utility and rake do not conserve chips");
            }
            result.returns_ticks[hero] = payoffs[hero];
            result.rake_ticks[hero] = rake;
            totals.complete_hands += 1;
        }
        if same_export && self.rules == LeagueRules::Legacy {
            totals.selfplay_identity_checked_clusters += 1;
            let rake = result.rake_ticks[0];
            if result.rake_ticks != [rake; MAX_PLAYERS]
                || result.returns_ticks.iter().sum::<i64>() != -(rake as i64)
            {
                totals.selfplay_identity_errors += 1;
                return Err("matching-export seat rotations did not replay one table outcome");
            }
        }
        Ok(result)
    }
}

fn file_hash(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut digest = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buffer = vec![0; 1 << 20];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(digest
        .finish()
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn write_row(out: &mut BufWriter<File>, value: Value) -> Result<(), Box<dyn Error>> {
    serde_json::to_writer(&mut *out, &value)?;
    out.write_all(b"\n")?;
    Ok(())
}

fn write_arm(
    out: &mut BufWriter<File>,
    runner: &ClusterRunner<'_, Tables>,
    field: &str,
    name: &str,
    arm: Arm<'_>,
    same_export: bool,
    clusters: u64,
    totals: &mut Totals,
) -> Result<(), Box<dyn Error>> {
    for cluster in 0..clusters {
        let result = runner
            .run(cluster, arm, same_export, totals)
            .map_err(|error| format!("{field}, {name}, cluster {cluster}: {error}"))?;
        totals
            .record_cluster(&result)
            .map_err(|error| format!("{field}, {name}, cluster {cluster}: {error}"))?;
        write_row(
            out,
            json!({
                "type": "cluster",
                "arm": name,
                "field": field,
                "cluster": cluster,
                "complete_hands": MAX_PLAYERS,
                "returns_ticks": result.returns_ticks,
                "rake_ticks": result.rake_ticks,
                "returns_original_bb": result.returns_ticks.map(|v| v as f64 / f64::from(runner.game.bb)),
                "illegal_count": 0,
                "conservation_failures": 0,
                "shape_mismatch_count": 0,
                "hero_decisions_by_street": result.hero_decisions_by_street,
                "opponent_decisions_by_street": result.opponent_decisions_by_street,
                "hero_source_counts_by_street": result.hero_source_counts_by_street,
                "opponent_source_counts_by_street": result.opponent_source_counts_by_street,
                "hero_actions_outside_reference_menu_by_street": result.hero_actions_outside_reference_menu_by_street,
                "opponent_actions_outside_hero_menu_by_street": result.opponent_actions_outside_hero_menu_by_street,
            }),
        )?;
    }
    out.flush()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let started = Instant::now();
    let args: Vec<String> = std::env::args().collect();
    let split = args.iter().position(|s| s == "--");
    if !split.is_some_and(|i| i >= 7 && i + 1 < args.len()) {
        return Err("usage: league CONFIG BUCKETS CLUSTERS DECK_SEED NEW_JSONL REF_EXPORTS... -- HERO_EXPORTS...".into());
    }
    let config: Config = serde_json::from_reader(File::open(&args[1])?)?;
    config.game.validate()?;
    let rules = if config.format == mixed::FORMAT_V5 {
        if config.sizing != BetSizing::formal_v5()
            || config.game.players != MAX_PLAYERS
            || config.game.bb != 200
            || config.game.sb != 100
            || config.game.rake_bps != 500
            || config.game.cap_bb != 10
            || config.game.rake_preflop
            || config.mixed_depth["live_utg_straddle_ticks"] != 400
            || config.mixed_depth["ante_ticks"] != 0
            || config.mixed_depth["sampler"] != mixed::SAMPLER
            || config.mixed_depth["representation"] != mixed::REPRESENTATION_V5
        {
            return Err(
                "league V5 configuration does not match original eight-seat mixed rules".into(),
            );
        }
        LeagueRules::V5
    } else {
        if split != Some(9) || mixed::formal(&config.format) {
            return Err("legacy league requires exactly three references and a legacy menu".into());
        }
        LeagueRules::Legacy
    };
    if config.sizing.fractions.iter().any(|&[_, den]| den == 0) {
        return Err("pot fraction denominator must be positive".into());
    }
    let bucket_dir = Path::new(&args[2]);
    let clusters: u64 = args[3].parse()?;
    let seed: u64 = args[4].parse()?;
    let output = Path::new(&args[5]);
    let split = split.unwrap();
    let references = &args[6..split];
    let heroes = &args[split + 1..];
    let controls = if rules == LeagueRules::V5 {
        &[][..]
    } else {
        &CONTROLS[..]
    };
    let mut hero_names = std::collections::BTreeSet::new();
    if heroes
        .iter()
        .any(|path| path == "--" || CONTROLS.contains(&path.as_str()) || !hero_names.insert(path))
        || references.iter().any(|path| path == "--")
    {
        return Err("model arguments must be paths and Hero arm names must be unique".into());
    }
    let expected_hands = clusters
        .checked_mul((heroes.len() + controls.len()) as u64)
        .and_then(|n| n.checked_mul((references.len() * MAX_PLAYERS) as u64))
        .filter(|&n| n > 0)
        .ok_or("invalid cluster count for the number of arms")?;
    if output.try_exists()? {
        return Err(format!("output already exists: {}", output.display()).into());
    }

    let bucket_hashes: BTreeMap<&str, String> = ["meta.txt", "flop.u16", "turn.u16", "river.u16"]
        .into_iter()
        .map(|name| Ok((name, file_hash(&bucket_dir.join(name))?)))
        .collect::<io::Result<_>>()?;
    if rules == LeagueRules::V5 && config.bucket_hashes.is_none() {
        return Err("V5 league requires original bucket hashes".into());
    }
    if let Some(expected) = &config.bucket_hashes {
        if expected.len() != bucket_hashes.len()
            || bucket_hashes
                .iter()
                .any(|(&name, hash)| expected.get(name) != Some(hash))
        {
            return Err("bucket hashes do not match configuration".into());
        }
    }
    let tables = Tables(BucketTables::load(bucket_dir)?);
    let canonical: BTreeMap<&str, PathBuf> = references
        .iter()
        .chain(heroes)
        .map(String::as_str)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .map(|name| Ok((name, Path::new(name).canonicalize()?)))
        .collect::<io::Result<_>>()?;
    let hashes: BTreeMap<&str, String> = canonical
        .iter()
        .map(|(&name, path)| Ok((name, file_hash(path)?)))
        .collect::<io::Result<_>>()?;
    let mut metadata = BTreeMap::new();
    let field_names: Vec<String> = if rules == LeagueRules::V5 {
        for (&name, path) in &canonical {
            let reference = references.iter().any(|r| r == name);
            metadata.insert(
                name,
                verify_v5_metadata(&config, path, &hashes[name], reference)?,
            );
        }
        let mut seeds = std::collections::BTreeSet::new();
        let mut names = Vec::new();
        for reference in references {
            let seed = metadata[reference.as_str()]["seed"].as_u64().unwrap();
            if !seeds.insert(seed) || heroes.iter().any(|h| metadata[h.as_str()]["seed"] == seed) {
                return Err(
                    "reference training seeds must be distinct from each other and every candidate"
                        .into(),
                );
            }
            names.push(format!("reference_seed_{seed}"));
        }
        names
    } else {
        FIELDS.into_iter().map(str::to_owned).collect()
    };
    let reference_roles: BTreeMap<_, _> = field_names.iter().zip(references).collect();
    let reference_sizing: BTreeMap<_, _> = field_names
        .iter()
        .zip(references)
        .map(|(field, reference)| {
            let sizing = if rules == LeagueRules::V5 {
                serde_json::from_value::<BetSizing>(
                    metadata[reference.as_str()]["native_sizing"].clone(),
                )?
            } else {
                config.sizing.clone()
            };
            Ok((field, sizing))
        })
        .collect::<Result<_, serde_json::Error>>()?;
    let mut out = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(output)?,
    );
    write_row(
        &mut out,
        json!({
            "type": "protocol",
            "version": if rules == LeagueRules::V5 {"zoom8-v5-held-seed-league-v1"} else {"zoom8-historical-policy-league-v1"},
            "fields": field_names,
            "references": reference_roles,
            "reference_native_sizing": reference_sizing,
            "models": heroes,
            "controls": controls,
            "model_metadata": metadata,
            "model_sha256": hashes,
            "model_canonical_paths": canonical,
            "clusters_per_field": clusters,
            "deck_seed": seed,
            "configuration": if rules == LeagueRules::V5 {json!({"game":config.game,"sizing":config.sizing,"format":config.format,"mixed_depth":config.mixed_depth})} else {json!({"game": config.game, "sizing": config.sizing})},
            "bucket_directory": bucket_dir.canonicalize()?,
            "bucket_hashes": bucket_hashes,
            "original_bb_ticks": config.game.bb,
            "hero_rotations": MAX_PLAYERS,
            "teacher_used": false,
            "menu_scope": "Each actor chooses from its native training menu using its own native public key on the actual game state. Every chosen legal amount is applied directly in ticks with no translation.",
            "opponent_scope": "Seven seats share one historical export per field. The references share a training architecture. Uncalibrated against human players.",
            "probability_source": "Frozen PLBP4 export weights from the regret slots. A positive row alone establishes no learning provenance.",
            "missing_policy": "Explicit uniform legal actions for missing and all-zero export rows for every model seat.",
            "visibility": "Each model queries with the actor's own hole cards, visible board, and public betting history.",
            "pairing": if rules==LeagueRules::V5 {"Shared full deck and eight independently sampled mixed stacks per cluster across fields, arms and rotations. Action variates keyed by deck seed, cluster, field, hero rotation, acting seat, street and within-street ordinal."} else {"Shared full deck per cluster across fields, arms, and rotations. Actor RNG streams keyed by deck seed, field, cluster, and actual seat."},
            "ci_unit": "Full sampled deck, with all fields, arms, and rotations jointly paired.",
        }),
    )?;
    out.flush()?;

    let mut totals = Totals::default();
    let evaluation = (|| -> Result<(), Box<dyn Error>> {
        for (field, reference) in references.iter().enumerate() {
            let reference = reference.as_str();
            eprintln!("{} loading {reference}", field_names[field]);
            let reference_store = checkpoint_io::load(&canonical[reference], 0, 0)?;
            let runner = ClusterRunner {
                rules,
                reference_rules: if metadata
                    .get(reference)
                    .is_some_and(|v| v["rules"] == mixed::FORMAT_V3)
                {
                    LeagueRules::V3
                } else {
                    rules
                },
                reference_sizing: &reference_sizing[&field_names[field]],
                game: &config.game,
                sizing: &config.sizing,
                buckets: &tables,
                seed,
                field,
                reference: &reference_store,
            };
            for hero in heroes {
                let hero = hero.as_str();
                let same_export = hashes[hero] == hashes[reference];
                let loaded;
                let hero_store = if same_export {
                    &reference_store
                } else {
                    eprintln!("{} loading {hero}", field_names[field]);
                    loaded = checkpoint_io::load(&canonical[hero], 0, 0)?;
                    &loaded
                };
                write_arm(
                    &mut out,
                    &runner,
                    &field_names[field],
                    hero,
                    Arm::Model(hero_store),
                    same_export,
                    clusters,
                    &mut totals,
                )?;
            }
            for (name, arm) in controls.iter().zip([Arm::Uniform, Arm::FoldFreeCheck]) {
                write_arm(
                    &mut out,
                    &runner,
                    &field_names[field],
                    name,
                    arm,
                    false,
                    clusters,
                    &mut totals,
                )?;
            }
        }
        Ok(())
    })();
    let mut all_unchanged = true;
    for (&name, path) in &canonical {
        let after = file_hash(path);
        let unchanged = after
            .as_ref()
            .is_ok_and(|observed| observed == &hashes[name])
            && Path::new(name)
                .canonicalize()
                .is_ok_and(|current| current == *path);
        all_unchanged &= unchanged;
        write_row(
            &mut out,
            json!({
                "type": "model_integrity",
                "arm": name,
                "sha256": hashes[name],
                "sha256_after_evaluation": after.as_ref().ok(),
                "unchanged_after_evaluation": unchanged,
            }),
        )?;
    }
    let accepted = all_unchanged && evaluation.is_ok() && totals.complete_hands == expected_hands;
    let mut summary = serde_json::to_value(&totals)?;
    summary["type"] = json!("summary");
    summary["accepted"] = json!(accepted);
    summary["seconds"] = json!(started.elapsed().as_secs_f64());
    if let Err(error) = &evaluation {
        summary["error"] = json!(error.to_string());
    }
    write_row(&mut out, summary)?;
    out.flush()?;
    out.get_ref().sync_all()?;
    evaluation?;
    if !accepted {
        return Err("evaluation rejected by model integrity or hand completeness check".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct VisibleCards;

    #[test]
    fn v5_uses_real_cluster_stacks_and_the_native_v5_lookup_key() {
        let game = GameConfig::default();
        let sizing = BetSizing::formal_v5();
        let seed = 124;
        let cluster = 7;
        let profile = LeagueRules::V5;
        let g = profile.cluster_game(&game, seed, cluster);
        assert_eq!(
            g.stacks,
            zoom8_mccfr::mixed::sample_stacks(seed ^ 0x5354_414b_4553, cluster)
        );
        assert_ne!(g.stacks, game.stacks);
        let st = State::from_deal(&g, &Deal::random(&mut Rng::new(271)));
        let hist = HistKey::new();
        assert_eq!(
            profile.history(&st, &hist, &sizing),
            zoom8_mccfr::mixed::history_key_v5(&st, &hist, &sizing)
        );
        assert_ne!(profile.history(&st, &hist, &sizing), hist.key());
        assert_eq!(
            LeagueRules::Legacy
                .cluster_game(&game, seed, cluster)
                .stacks,
            game.stacks
        );
        assert_eq!(LeagueRules::Legacy.history(&st, &hist, &sizing), hist.key());
    }

    #[test]
    fn mixed_league_preserves_actual_tick_amounts_and_reads_each_actors_native_key() {
        let game = GameConfig::default();
        let hero_sizing = BetSizing::formal_v5();
        let reference_sizing = BetSizing::default();
        let seed = 8246;
        let cluster = 3;
        let deal = Deal::random(&mut Rng::new(mix(seed ^ mix(cluster))));
        let g = LeagueRules::V5.cluster_game(&game, seed, cluster);
        let state = State::from_deal(&g, &deal);
        let actor = state.to_act().unwrap();
        let bucket = VisibleCards.bucket(Street::Preflop, state.hand().hole(actor), &[]);
        let hist = HistKey::new();
        let mut hero_menu = ActionList::new();
        let mut ref_menu = ActionList::new();
        abstract_actions(&state, &hero_sizing, &mut hero_menu);
        abstract_actions(&state, &reference_sizing, &mut ref_menu);
        let hero = Store::new(64);
        let reference = Store::new(64);
        for (store, policy, sizing, menu, other) in [
            (&hero, LeagueRules::V5, &hero_sizing, &hero_menu, &ref_menu),
            (
                &reference,
                LeagueRules::V3,
                &reference_sizing,
                &ref_menu,
                &hero_menu,
            ),
        ] {
            let index = menu
                .as_slice()
                .iter()
                .position(|action| !other.as_slice().contains(action))
                .unwrap();
            let slot = store.infoset(
                policy.history(&state, &hist, sizing),
                bucket,
                menu.len(),
                101,
                true,
            );
            store.add_regret(slot, index, 10.);
        }
        let runner = ClusterRunner {
            rules: LeagueRules::V5,
            reference_rules: LeagueRules::V3,
            game: &game,
            sizing: &hero_sizing,
            reference_sizing: &reference_sizing,
            buckets: &VisibleCards,
            seed,
            field: 0,
            reference: &reference,
        };
        let mut totals = Totals::default();
        let result = runner
            .run(cluster, Arm::Model(&hero), false, &mut totals)
            .unwrap();
        assert!(result.hero_source_counts_by_street[0].positive >= 1);
        assert!(result.opponent_source_counts_by_street[0].positive >= 7);
        assert!(result.hero_actions_outside_reference_menu_by_street[0] >= 1);
        assert!(result.opponent_actions_outside_hero_menu_by_street[0] >= 7);
        assert_eq!(totals.complete_hands, 8);
        assert_eq!(totals.conservation_failures, 0);
    }
    impl Bucketer for VisibleCards {
        fn bucket(&self, _: Street, hole: [u8; 2], board: &[u8]) -> u32 {
            hole.into_iter()
                .chain(board.iter().copied())
                .fold(0, |a, b| (a * 53 + u32::from(b)) % 101)
        }

        fn n_buckets(&self, _: Street) -> u32 {
            101
        }
    }

    #[test]
    fn positive_export_weights_are_normalized_and_zero_weights_stay_zero() {
        let store = Store::new(64);
        let row = store.infoset(11, 1, 3, 3, false);
        store.add_regret(row, 0, 10.);
        store.add_regret(row, 2, 30.);

        let mut weights = [0.; MAX_ACTIONS];
        assert_eq!(
            model_weights(&store, 11, 1, 3, &mut weights),
            Source::Positive
        );
        assert_eq!(&weights[..3], &[0.25, 0., 0.75]);
    }

    #[test]
    fn missing_and_empty_exports_use_uniform_but_wrong_shape_is_fatal() {
        let store = Store::new(64);
        let visible = Observation {
            street: Street::Preflop,
            hole: [1, 2],
            board: &[],
            history: 10,
        };
        let bucket = VisibleCards.bucket(visible.street, visible.hole, visible.board);
        store.infoset(11, bucket, 3, 101, false);
        store.infoset(12, bucket, 2, 101, false);
        let menu = [Action::Fold, Action::CheckCall, Action::RaiseTo(800)];
        let select = |history, u| {
            choose(
                Arm::Model(&store),
                &VisibleCards,
                Observation { history, ..visible },
                &menu,
                u,
            )
        };
        for (index, u) in [0., 0.4, 0.9].into_iter().enumerate() {
            assert_eq!(select(10, u), Ok((index, Source::Missing)));
            assert_eq!(select(11, u), Ok((index, Source::Empty)));
            assert_eq!(select(12, u), Err(Source::Shape));
        }
    }

    #[test]
    fn hidden_and_future_cards_cannot_change_a_current_policy_query() {
        let original = Deal::random(&mut Rng::new(7517));
        let mut changed = original;
        changed.deck.swap(2, 4);
        changed.deck.swap(19, 40);
        changed.deck.swap(20, 41);
        let flop = |deal| {
            let mut state = State::from_deal(&GameConfig::default(), deal);
            let mut hist = HistKey::new();
            let mut list = ActionList::new();
            for _ in 0..MAX_PLAYERS {
                abstract_actions(&state, &BetSizing::default(), &mut list);
                let index = list
                    .as_slice()
                    .iter()
                    .position(|&a| a == Action::CheckCall)
                    .unwrap();
                hist = hist.pushed(index);
                state.apply(Action::CheckCall);
            }
            (state, hist)
        };
        let (a, history) = flop(&original);
        let (b, changed_history) = flop(&changed);
        assert_eq!(a.street(), Street::Flop);
        assert_eq!(a.to_act(), Some(0));
        assert_ne!(a.hand().hole(1), b.hand().hole(1));
        assert_ne!(&original.deck[19..21], &changed.deck[19..21]);
        assert_eq!(a.hand().board(), b.hand().board());
        let mut list = ActionList::new();
        abstract_actions(&a, &BetSizing::default(), &mut list);
        let menu = list.as_slice();
        let store = Store::new(64);
        let row = store.infoset(
            history.key(),
            VisibleCards.bucket(a.street(), a.hand().hole(0), a.hand().board()),
            menu.len(),
            101,
            false,
        );
        store.add_regret(row, 0, 10.);
        let choose_visible = |state: &State, key: u64, u| {
            choose(
                Arm::Model(&store),
                &VisibleCards,
                Observation {
                    street: state.street(),
                    history: key,
                    hole: state.hand().hole(state.to_act().unwrap()),
                    board: state.hand().board(),
                },
                menu,
                u,
            )
        };
        let mut rng = Rng::new(1423);
        let mut without_diagnostics = rng.clone();
        let u = rng.f64();
        assert_eq!(
            choose_visible(&a, history.key(), u),
            Ok((0, Source::Positive))
        );
        assert_eq!(
            choose_visible(&b, changed_history.key(), u),
            Ok((0, Source::Positive))
        );
        without_diagnostics.f64();
        assert_eq!(rng.next_u64(), without_diagnostics.next_u64());
    }

    #[test]
    fn matching_policy_rotations_settle_eight_hands_with_one_shared_rake() {
        let game = GameConfig::default();
        let sizing = BetSizing::default();
        let reference = Store::new(64);
        // Give the first public decision a deterministic call, while later
        // decisions exercise uniform actions from missing rows.
        for bucket in [0, 1] {
            let row = reference.infoset(HistKey::new().key(), bucket, 5, 101, false);
            reference.add_regret(row, 1, 10.);
        }
        let runner = ClusterRunner {
            rules: LeagueRules::Legacy,
            reference_rules: LeagueRules::Legacy,
            reference_sizing: &sizing,
            game: &game,
            sizing: &sizing,
            buckets: &VisibleCards,
            seed: 908,
            field: 2,
            reference: &reference,
        };
        let mut totals = Totals::default();
        let mut raked = false;
        let mut expected_hero_decisions = [0; 4];
        let mut expected_opponent_decisions = [0; 4];
        for cluster in 0..32 {
            let result = runner
                .run(cluster, Arm::Model(&reference), true, &mut totals)
                .unwrap();
            assert_eq!(result.rake_ticks, [result.rake_ticks[0]; MAX_PLAYERS]);
            assert_eq!(
                result.returns_ticks.iter().sum::<i64>(),
                -(result.rake_ticks[0] as i64)
            );
            raked |= result.rake_ticks[0] > 0;
            for street in 0..4 {
                let hero = result.hero_decisions_by_street[street];
                let opponent = result.opponent_decisions_by_street[street];
                assert_eq!(hero, result.hero_source_counts_by_street[street].total());
                assert_eq!(
                    opponent,
                    result.opponent_source_counts_by_street[street].total()
                );
                assert_eq!(opponent, 7 * hero);
                expected_hero_decisions[street] += hero;
                expected_opponent_decisions[street] += opponent;
            }
            totals.record_cluster(&result).unwrap();
        }
        assert!(raked, "fixture must include a hand with nonzero rake");
        assert_eq!(totals.hero_decisions_by_street, expected_hero_decisions);
        assert_eq!(
            totals.opponent_decisions_by_street,
            expected_opponent_decisions
        );
        assert_eq!(totals.complete_hands, 32 * 8);
        assert_eq!(totals.illegal_count, 0);
        assert_eq!(totals.conservation_failures, 0);
        assert_eq!(totals.shape_mismatch_count, 0);
        assert_eq!(totals.selfplay_identity_checked_clusters, 32);
        assert_eq!(totals.selfplay_identity_errors, 0);
        let summary = serde_json::to_value(&totals).unwrap();
        for role in ["hero", "opponent"] {
            let decisions = summary[format!("{role}_decisions_by_street")]
                .as_array()
                .expect("summary must contain independent decision counts");
            let sources = summary[format!("{role}_source_counts_by_street")]
                .as_array()
                .expect("summary must contain aggregate source counts");
            assert_eq!(decisions.len(), 4);
            assert_eq!(sources.len(), 4);
            assert!(decisions[0].as_u64().unwrap() > 0);
            for (decisions, sources) in decisions.iter().zip(sources) {
                let sum: u64 = sources
                    .as_object()
                    .unwrap()
                    .values()
                    .map(|n| n.as_u64().unwrap())
                    .sum();
                assert_eq!(decisions.as_u64().unwrap(), sum);
            }
        }
    }
}
