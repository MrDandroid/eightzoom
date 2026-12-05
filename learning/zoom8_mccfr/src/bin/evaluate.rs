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
    abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State, Street,
};
use zoom8_mccfr::mixed;
use zoom8_mccfr::public_state::{history_key, InformationMode};
use zoom8_mccfr::synthetic::{action_uniform, fold_or_check, mix, opponent_index, sample};

#[cfg(test)]
#[path = "support/v7_zero_step_inference.rs"]
mod v7_zero_step_inference;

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
            mixed::FORMAT_V7 => mixed::history_key_v7(state, hist, &self.sizing),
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
    queries: BTreeMap<(usize, u64, u32, usize, usize, Source), u64>,
    source_actions: BTreeMap<(usize, usize, Source), [u64; 4]>,
    checkpoint_preflop_used: [u64; 3],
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
    fn validate_shapes(&self) -> Result<(), Box<dyn std::error::Error>> {
        if self.shape_mismatch.iter().any(|&n| n > 0) {
            Err("shape mismatch encountered; evaluation cannot pass".into())
        } else {
            Ok(())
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum UnknownPolicy {
    #[default]
    Uniform,
    FoldFreeCheck,
    PositiveRegret,
}
impl UnknownPolicy {
    fn parse(value: &str) -> Result<Self, String> {
        match value {
            "uniform" => Ok(Self::Uniform),
            "fold_free_check" => Ok(Self::FoldFreeCheck),
            _ => Err(format!("unsupported fallback {value:?}, expected uniform or fold_free_check")),
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::FoldFreeCheck => "fold_free_check",
            Self::PositiveRegret => "positive_regret",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Source {
    Matched,
    Missing,
    Empty,
    NonPositive,
    Shape,
    Uniform,
    Fold,
    Opponent,
}
impl Source {
    fn name(self) -> &'static str {
        match self {
            Self::Matched => "MATCHED_EXPORT_WEIGHT",
            Self::Missing => "KEY_MISSING",
            Self::Empty => "EMPTY_EXPORT_WEIGHT",
            Self::NonPositive => "NONPOSITIVE_NONZERO_EXPORT_WEIGHT",
            Self::Shape => "SHAPE_MISMATCH",
            Self::Uniform => "BASELINE_UNIFORM",
            Self::Fold => "BASELINE_FOLD_FREE_CHECK",
            Self::Opponent => "SYNTHETIC_OPPONENT",
        }
    }
}
struct Choice {
    index: usize,
    source: Source,
    bucket: Option<u32>,
    weights: Option<Vec<f32>>,
    used_checkpoint_regrets: bool,
}
fn model_choice(
    store: &Store,
    history: u64,
    bucket: u32,
    menu: &[Action],
    u: f64,
    unknown: UnknownPolicy,
) -> Choice {
    let (index, source, weights) = match store.lookup(history, bucket) {
        Some(slot) if slot.n_actions as usize == menu.len() => {
            let empty = store.regrets(slot).iter().all(|x| x.load(Relaxed) == 0);
            let nonpositive = !empty && store.regrets(slot).iter().all(|x| x.load(Relaxed) <= 0);
            let mut weights = vec![0.; menu.len()];
            store.strategy(slot, &mut weights);
            (
                sample(&weights, u),
                if empty {
                    Source::Empty
                } else if nonpositive {
                    Source::NonPositive
                } else {
                    Source::Matched
                },
                Some(weights),
            )
        }
        slot => (
            (u * menu.len() as f64) as usize,
            if slot.is_none() {
                Source::Missing
            } else {
                Source::Shape
            },
            None,
        ),
    };
    let mut result = Choice {
        index,
        source,
        bucket: Some(bucket),
        weights,
        used_checkpoint_regrets: false,
    };
    if unknown == UnknownPolicy::FoldFreeCheck && matches!(source, Source::Missing | Source::Empty)
    {
        result.index = fold_or_check(menu);
        result.weights = Some(
            (0..menu.len())
                .map(|i| if i == result.index { 1. } else { 0. })
                .collect(),
        );
    }
    result
}

fn use_positive_preflop_regrets(
    choice: &mut Choice, checkpoint: &Store, key: u64, bucket: u32, actions: usize, u: f64,
) -> Result<(), String> {
    if !matches!(choice.source, Source::Empty | Source::Missing) {
        return Ok(());
    }
    if let Some(slot) = checkpoint.lookup(key, bucket) {
        if !slot.with_avg || usize::from(slot.n_actions) != actions {
            return Err(format!("preflop checkpoint/menu mismatch for key {key}, bucket {bucket}"));
        }
        if checkpoint.regrets(slot).iter().any(|w| w.load(Relaxed) > 0) {
            let mut weights = vec![0.; actions];
            checkpoint.strategy(slot, &mut weights);
            choice.index = sample(&weights, u);
            choice.weights = Some(weights);
            choice.used_checkpoint_regrets = true;
        }
    }
    Ok(())
}
enum Arm<'a> {
    Model(&'a Store),
    Uniform,
    FoldFreeCheck,
}
fn baseline_choice(arm: &Arm<'_>, menu: &[Action], u: f64) -> Option<Choice> {
    match arm {
        Arm::Uniform => Some(Choice {
            index: (u * menu.len() as f64) as usize,
            source: Source::Uniform,
            bucket: None,
            weights: None,
            used_checkpoint_regrets: false,
        }),
        Arm::FoldFreeCheck => Some(Choice {
            index: fold_or_check(menu),
            source: Source::Fold,
            bucket: None,
            weights: None,
            used_checkpoint_regrets: false,
        }),
        Arm::Model(_) => None,
    }
}
/// Same key boundary as Trainer's Bucketer hook, with the unchanged card bucket supplied separately.
fn state_model_choice(store: &Store, state: &State, hist: &HistKey, config: &Config, bucket: u32, menu: &[Action], u: f64, unknown: UnknownPolicy) -> Choice {
    model_choice(store, config.key(state, hist), bucket, menu, u, unknown)
}
fn hero_action(
    arm: &Arm<'_>,
    state: &State,
    hist: &HistKey,
    tables: &BucketTables,
    menu: &[Action],
    u: f64,
    d: &mut Diagnostics,
    unknown: UnknownPolicy,
    checkpoint: Option<&Store>,
    config: &Config,
) -> Result<Choice, String> {
    let start = Instant::now();
    let street = state.street().idx();
    d.decisions[street] += 1;
    let choice = match arm {
        Arm::Uniform | Arm::FoldFreeCheck => baseline_choice(arm, menu, u).unwrap(),
        Arm::Model(store) => {
            let actor = state.to_act().unwrap();
            let bucket = tables.bucket(state.hand().hole(actor), state.hand().board());
            let query_key = config.key(state, hist);
            let mut result = state_model_choice(store, state, hist, config, bucket, menu, u, unknown);
            if unknown == UnknownPolicy::PositiveRegret {
                use_positive_preflop_regrets(&mut result, checkpoint.ok_or("missing regret checkpoint")?, query_key, bucket, menu.len(), u)?;
                d.checkpoint_preflop_used[d.current_field] += u64::from(result.used_checkpoint_regrets);
            }
            *d.queries
                .entry((
                    d.current_field,
                    query_key,
                    bucket,
                    street,
                    menu.len(),
                    result.source,
                ))
                .or_default() += 1;
            match result.source {
                Source::Matched => d.matched[street] += 1,
                Source::Empty | Source::NonPositive => {
                    d.matched[street] += 1;
                    d.empty_weights[street] += 1;
                }
                Source::Missing => d.missing[street] += 1,
                Source::Shape => d.shape_mismatch[street] += 1,
                _ => unreachable!(),
            }
            result
        }
    };
    d.latency(start.elapsed().as_nanos().min(u64::MAX as u128) as u64);
    Ok(choice)
}

const FIELD_NAMES: [&str; 3] = [
    "rank_price_tree",
    "categorical_spend_budget",
    "synthetic_stochastic_lag",
];
struct Options {
    unknown: UnknownPolicy,
    preflop_unknown: UnknownPolicy,
    regret_checkpoint: Option<Store>,
    regret_sha256: Option<String>,
    trace_clusters: u64,
    trace_path: Option<String>,
    trace: Option<BufWriter<File>>,
}
impl Options {
    fn unknown_for_street(&self, street: Street) -> UnknownPolicy {
        if street == Street::Preflop { self.preflop_unknown } else { self.unknown }
    }

    fn from_env() -> Result<Self, Box<dyn std::error::Error>> {
        let env = |name| match std::env::var(name) {
            Ok(value) => Ok(Some(value)),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(error) => Err(error),
        };
        let unknown =
            UnknownPolicy::parse(env("ZOOM8_UNKNOWN_POLICY")?.as_deref().unwrap_or("uniform"))
                .map_err(|e| format!("ZOOM8_UNKNOWN_POLICY: {e}"))?;
        let preflop_unknown = match env("ZOOM8_PREFLOP_UNKNOWN_POLICY")?.as_deref() {
            Some("positive_regret") => UnknownPolicy::PositiveRegret,
            Some(value) => UnknownPolicy::parse(value).map_err(|e| format!("ZOOM8_PREFLOP_UNKNOWN_POLICY: {e}; positive_regret is also valid preflop"))?,
            None => unknown,
        };
        let path = env("ZOOM8_PREFLOP_REGRET_CHECKPOINT")?;
        if path.is_some() != (preflop_unknown == UnknownPolicy::PositiveRegret) {
            return Err("positive_regret requires ZOOM8_PREFLOP_REGRET_CHECKPOINT and other modes do not use it".into());
        }
        let (regret_checkpoint, regret_sha256) = match path {
            Some(path) => {
                let path = Path::new(&path);
                (Some(model_io::load(path, 0, 0)?), Some(file_hash(path)?))
            }
            None => (None, None),
        };
        let trace_clusters = env("ZOOM8_TRACE_CLUSTERS")?
            .map(|v| v.parse::<u64>())
            .transpose()?
            .unwrap_or(0);
        let path = env("ZOOM8_TRACE_OUTPUT")?;
        if (trace_clusters > 0) != path.is_some() {
            return Err("trace requires positive ZOOM8_TRACE_CLUSTERS and a new ZOOM8_TRACE_OUTPUT together".into());
        }
        let trace = path
            .as_ref()
            .map(|p| {
                OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(p)
                    .map(BufWriter::new)
            })
            .transpose()?;
        Ok(Self {
            unknown,
            preflop_unknown,
            regret_checkpoint,
            regret_sha256,
            trace_clusters,
            trace_path: path,
            trace,
        })
    }
    fn sync_trace(&mut self) -> std::io::Result<()> {
        if let Some(out) = &mut self.trace {
            out.flush()?;
            out.get_ref().sync_all()?;
        }
        Ok(())
    }
}
fn action_category(state: &State, action: Action) -> usize {
    let h = state.hand();
    match action {
        Action::Fold => 0,
        Action::CheckCall if h.to_call() >= h.stack(h.to_act()) && h.stack(h.to_act()) > 0 => 3,
        Action::CheckCall => 1,
        Action::RaiseTo(to) if to == h.street_commit(h.to_act()) + h.stack(h.to_act()) => 3,
        Action::RaiseTo(_) => 2,
    }
}
fn source_actions(d: &Diagnostics) -> Vec<Value> {
    d.source_actions.iter().map(|(&(field,street,source),counts)|json!({"field":FIELD_NAMES[field],"field_id":field,"street":street,"source":source.name(),"actions":counts,"decisions":counts.iter().sum::<u64>()})).collect()
}
fn selection_probabilities(choice: &Choice, menu_len: usize) -> Option<Vec<f64>> {
    if let Some(weights) = &choice.weights {
        let total: f64 = weights.iter().map(|&v| f64::from(v.max(0.))).sum();
        return Some(
            weights
                .iter()
                .map(|&v| f64::from(v.max(0.)) / total)
                .collect(),
        );
    }
    match choice.source {
        Source::Fold => Some(
            (0..menu_len)
                .map(|i| if i == choice.index { 1. } else { 0. })
                .collect(),
        ),
        Source::Opponent => None, // Shared mechanism exposes keyed decisions, not a probability vector.
        _ => Some(vec![1. / menu_len as f64; menu_len]),
    }
}
/// Only explicitly whitelisted observable values enter a decision row. Never serialize Hand/Deal.
fn visible_decision(
    state: &State,
    hero: usize,
    hist: &HistKey,
    menu: &[Action],
    choice: &Choice,
    u: f64,
) -> Value {
    let h = state.hand();
    json!({"type":"decision","hero":hero,"actor":h.to_act(),"street":state.street().idx(),"hero_hole":h.hole(hero),"board":h.board(),
        "stacks":(0..8).map(|p|h.stack(p)).collect::<Vec<_>>(),"street_commitments":(0..8).map(|p|h.street_commit(p)).collect::<Vec<_>>(),
        "hand_commitments":(0..8).map(|p|h.hand_commit(p)).collect::<Vec<_>>(),"folded":(0..8).map(|p|h.folded(p)).collect::<Vec<_>>(),
        "pot":h.pot(),"current_bet":h.current_bet(),"price_ticks":h.to_call(),"legal_raise_bounds":h.raise_bounds(),
        "menu":menu,"history":hist.key(),"bucket":choice.bucket,"query_source":choice.source.name(),
        "used_checkpoint_regrets":choice.used_checkpoint_regrets,"sampling_u":u,"selection_probabilities":selection_probabilities(choice,menu.len()),"selection_weights_f32":choice.weights,
        "action_index":choice.index,"action":menu[choice.index]})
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
    options: &mut Options,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut d = Diagnostics::default();
    let started = Instant::now();
    let mut completed = 0u64;
    let mut total_rake = 0u64;
    for field in 0..3 {
        d.current_field = field;
        for cluster in 0..clusters {
            let deal = Deal::random(&mut Rng::new(mix(seed ^ mix(cluster))));
            let game = config.game_for_cluster(seed, cluster);
            let mut returns_ticks = [0i64; 8];
            let mut rakes = [0u64; 8];
            let before_decisions = d.decisions;
            let before_missing = d.missing;
            let before_matched = d.matched;
            let before_shape = d.shape_mismatch;
            let before_empty = d.empty_weights;
            for hero in 0..8 {
                let mut state = State::from_deal(&game, &deal);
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
                    let choice = if actor == hero {
                        hero_action(
                            &arm,
                            &state,
                            &hist,
                            tables,
                            menu,
                            u,
                            &mut d,
                            options.unknown_for_street(state.street()),
                            options.regret_checkpoint.as_ref(),
                            config,
                        )?
                    } else {
                        Choice {
                            index: opponent_index(field, &state, menu, u),
                            source: Source::Opponent,
                            bucket: None,
                            weights: None,
                            used_checkpoint_regrets: false,
                        }
                    };
                    let index = choice.index;
                    let action = menu[index];
                    if actor == hero {
                        d.source_actions
                            .entry((field, street, choice.source))
                            .or_default()[action_category(&state, action)] += 1;
                    }
                    if cluster < options.trace_clusters {
                        if let Some(trace) = &mut options.trace {
                            let mut event = visible_decision(&state, hero, &hist, menu, &choice, u);
                            event["query_history"] = json!(config.key(&state, &hist));
                            event["information_mode"] = json!(config.key_name());
                            if config.information_mode == InformationMode::PublicStateV1 && state.street() != zoom8_mccfr::game::Street::Preflop {
                                event["public_state_witness"] = json!(zoom8_mccfr::public_state::witness(&state, &config.sizing));
                            }
                            event["arm"] = json!(label);
                            event["field"] = json!(FIELD_NAMES[field]);
                            event["cluster"] = json!(cluster);
                            event["step"] = json!(steps);
                            write_row(trace, event)?;
                        }
                    }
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
                    hist = mixed::advance_menu_history(&config.format, &state, hist, &list, index);
                    state.apply(action);
                }
                let payoffs = state.payoffs(&deal);
                let rake = state.hand().rake_chips();
                if payoffs.iter().sum::<i64>() != -(rake as i64) {
                    return Err("terminal utility/rake conservation failure".into());
                }
                returns_ticks[hero] = payoffs[hero];
                rakes[hero] = rake;
                if cluster < options.trace_clusters {
                    if let Some(trace) = &mut options.trace {
                        write_row(
                            trace,
                            json!({"type":"end_hand","arm":label,"field":FIELD_NAMES[field],"cluster":cluster,"hero":hero,"net_ticks":payoffs[hero],"rake_ticks":rake,"decisions":steps}),
                        )?;
                    }
                }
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
    for (&(field, history, bucket, street, n_actions, source), &count) in &d.queries {
        write_row(
            out,
            json!({"type":"source_query","arm":label,"field":field,"history":history,"bucket":bucket,
            "street":street,"n_actions":n_actions,"count":count,"query_source":source.name()}),
        )?;
    }
    write_row(
        out,
        json!({"type":"summary","arm":label,"complete_hands":completed,"total_rake_ticks":total_rake,
        "illegal_count":0,"conservation_failures":0,"seconds":started.elapsed().as_secs_f64(),"latency":latency,
        "hero_decisions_by_street":d.decisions,"matched_by_street":d.matched,"missing_by_street":d.missing,
        "shape_mismatch_by_street":d.shape_mismatch,"empty_export_weights_by_street":d.empty_weights,
        "unknown_policy":options.unknown.name(),"preflop_unknown_policy":options.preflop_unknown.name(),"unknown_policy_applies":matches!(arm,Arm::Model(_)),
        "preflop_positive_regret_used_by_field":d.checkpoint_preflop_used,
        "source_actions":source_actions(&d),"action_count_categories":["fold","checkcall","raise","allin"],
        "allin_category":"disjoint; includes all-in calls and all-in raises",
        "shape_mismatch_is_fatal":true,"accepted":d.shape_mismatch.iter().sum::<u64>()==0}),
    )?;
    out.flush()?;
    options.sync_trace()?;
    d.validate_shapes()?;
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
    let mut options = Options::from_env()?;
    let config: Config = serde_json::from_reader(File::open(&args[1])?)?;
    if config.game.players != 8 || config.game.bb != 200 {
        return Err("evaluation requires eight players and original BB=200 ticks".into());
    }
    let clusters: u64 = args[3].parse()?;
    if clusters == 0 {
        return Err("CLUSTERS must be positive".into());
    }
    let seed: u64 = args[4].parse()?;
    config.check_inputs(Path::new(&args[2]))?;
    let tables = BucketTables::load(Path::new(&args[2]))?;
    let model_sha256: BTreeMap<String, String> = args[6..]
        .iter()
        .map(|path| Ok((path.clone(), file_hash(Path::new(path))?)))
        .collect::<std::io::Result<_>>()?;
    for (path, hash) in &model_sha256 {
        config.check_export(Path::new(path), hash)?;
        if let Some(checkpoint_hash) = &options.regret_sha256 {
            let sidecar: Value = serde_json::from_reader(File::open(format!("{path}.export.json"))?)?;
            if sidecar["checkpoint_sha256"].as_str() != Some(checkpoint_hash.as_str()) {
                return Err("positive-regret checkpoint SHA256 does not match the frozen export's source".into());
            }
        }
    }
    let mut out = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&args[5])?,
    );
    let mut protocol = json!({"type":"protocol","version":"zoom8-independent-synthetic-v1","deck_seed":seed,"clusters_per_field":clusters,
        "fields":3,"hero_rotations":8,"models":&args[6..],"model_sha256":model_sha256,"configuration":serde_json::from_reader::<_,Value>(File::open(&args[1])?)?,
        "information_mode":config.key_name(),"public_state_scope":if config.formal() { "formal mixed-stack training key and action slots, with an independent stack sample per deal" } else { "public_state_v1 discards cumulative postflop history and coarsens public money; imperfect recall; no CFR convergence guarantee" },
        "bucket_directory":args[2],"original_bb_ticks":200,"menu_scope":"all actors restricted to training abstract menu; no off-menu claim",
        "opponent_scope":"three frozen synthetic mechanisms; uncalibrated; own hole, visible board and public betting only",
        "opponent_price":zoom8_mccfr::synthetic::PRICE_VERSION,
        "probability_source":"frozen PLBP4 probability export read from regret slots; average/current provenance unavailable in cleared export",
        "missing_policy":if options.unknown==UnknownPolicy::Uniform {"uniform legal menu; never Teacher"}else{"fold if priced, otherwise check; only missing/empty export weights; never Teacher"},
        "unknown_policy":options.unknown.name(),"unknown_policy_sources":["KEY_MISSING","EMPTY_EXPORT_WEIGHT"],
        "scope":"coverage attribution ablation; conservative fallback is not learned policy or promotion",
        "trace_clusters":options.trace_clusters,"trace_output":options.trace_path,"trace_sampling":"all fields/arms/seats with cluster < preselected limit; no outcome filtering",
        "trace_visibility":"decision rows contain Hero hole and current public board only; previous step rows encode public action history; synthetic opponent probability vectors are unavailable (null)",
        "shape_mismatch_is_fatal":true,"pairing":"same full deck and keyed action variates across arms; hero seats 0..7",
        "ci_unit":"full deal cluster, eight hero rotations; do not treat rotations as independent"});
    if options.preflop_unknown != options.unknown {
        protocol["preflop_unknown_policy"] = json!(options.preflop_unknown.name());
        protocol["missing_policy"] = json!("apply preflop_unknown_policy before the flop, unknown_policy on other streets, to missing keys or all-zero weights only");
    }
    if let Some(hash) = &options.regret_sha256 {
        protocol["preflop_regret_checkpoint_sha256"] = json!(hash);
    }
    write_row(&mut out, protocol)?;
    out.flush()?;
    if let Some(trace) = &mut options.trace {
        write_row(
            trace,
            json!({"type":"trace_protocol","version":"zoom8-coverage-visible-trace-v1","evaluation_output":args[5],"deck_seed":seed,
            "clusters_per_field":clusters,"trace_cluster_limit":options.trace_clusters,"unknown_policy":options.unknown.name(),"preflop_unknown_policy":options.preflop_unknown.name(),"models":&args[6..],"model_sha256":model_sha256,
            "scope":"preselected prefix of every field/arm/Hero rotation, never selected by outcome; prior step rows encode public action history",
            "visibility":"Hero hole and currently visible board; no opponent private cards or future board in decision rows",
            "synthetic_probabilities":"null; shared mechanism exposes keyed decisions, not an explicit probability vector"}),
        )?;
    }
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
            &mut options,
        )?;
        verify_model_hash(Path::new(path), &model_sha256[path])?;
        write_row(
            &mut out,
            json!({"type":"model_integrity","arm":path,
            "sha256":model_sha256[path],"unchanged_after_evaluation":true}),
        )?;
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
        &mut options,
    )?;
    run_arm(
        &mut out,
        "fold_free_check",
        Arm::FoldFreeCheck,
        &config,
        &tables,
        clusters,
        seed,
        &mut options,
    )?;
    out.get_ref().sync_all()?;
    options.sync_trace()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn current_regret_rescue_uses_only_positive_evidence_for_the_original_unknown_rows() {
        let average = Store::new(128);
        let raw = Store::new(128);
        let menu = [Action::Fold, Action::CheckCall, Action::RaiseTo(800)];
        let known = average.infoset(1, 1, 3, 1, true);
        average.add_regret(known, 2, 10.);
        average.infoset(2, 1, 3, 1, true);
        for key in 1..=3 {
            let slot = raw.infoset(key, 1, 3, 1, true);
            raw.add_regret(slot, 0, 3.);
            raw.add_regret(slot, 1, 1.);
            raw.add_regret(slot, 2, -4.);
        }
        let negative = raw.infoset(4, 1, 3, 1, true);
        raw.add_regret(negative, 2, -5.);
        raw.infoset(6, 1, 2, 1, true);
        for key in 1..=6 {
            let mut choice = model_choice(&average, key, 1, &menu, 0.99, UnknownPolicy::Uniform);
            let result = use_positive_preflop_regrets(&mut choice, &raw, key, 1, menu.len(), 0.99);
            if key == 6 {
                assert!(result.is_err());
                continue;
            }
            result.unwrap();
            if key == 2 || key == 3 {
                assert!(choice.used_checkpoint_regrets);
                assert_eq!(choice.index, 1);
                assert_eq!(choice.weights.as_deref(), Some(&[0.75, 0.25, 0.0][..]));
            } else {
                assert!(!choice.used_checkpoint_regrets);
                assert_eq!(choice.index, 2);
            }
        }
    }

    #[test]
    fn preflop_override_changes_only_empty_or_missing_priced_and_free_decisions() {
        let options = Options {
            unknown: UnknownPolicy::Uniform,
            preflop_unknown: UnknownPolicy::FoldFreeCheck,
            regret_checkpoint: None,
            regret_sha256: None,
            trace_clusters: 0,
            trace_path: None,
            trace: None,
        };
        let store = Store::new(64);
        let known = store.infoset(1, 0, 2, 1, true);
        store.add_regret(known, 1, 10.);
        store.infoset(2, 0, 2, 1, true);
        let menus = [
            [Action::Fold, Action::CheckCall],
            [Action::CheckCall, Action::RaiseTo(800)],
        ];
        for street in [Street::Preflop, Street::Flop, Street::Turn, Street::River] {
            for menu in &menus {
                for (key, source) in [(1, Source::Matched), (2, Source::Empty), (3, Source::Missing)] {
                    let base = model_choice(&store, key, 0, menu, 0.99, options.unknown);
                    let actual = model_choice(&store, key, 0, menu, 0.99, options.unknown_for_street(street));
                    assert_eq!(actual.source, source);
                    assert_eq!(base.index, 1);
                    if street == Street::Preflop && source != Source::Matched {
                        assert_eq!(actual.index, 0);
                        assert_eq!(actual.weights.as_deref(), Some(&[1.0, 0.0][..]));
                    } else {
                        assert_eq!(actual.index, base.index);
                        assert_eq!(actual.weights, base.weights);
                    }
                }
            }
        }
    }

    #[test]
    fn unknown_fold_affects_missing_and_empty_but_never_real_weights_or_shape_errors() {
        let store = Store::new(64);
        let menu = [Action::Fold, Action::CheckCall, Action::RaiseTo(800)];
        let known = store.infoset(11, 1, 3, 1, true);
        store.add_regret(known, 2, 10.);
        store.infoset(12, 1, 3, 1, true); // allocated but pure average has zero exported weights
        store.infoset(13, 1, 2, 1, true); // shape mismatch is an error, never an unknown policy
        let negative = store.infoset(15, 1, 3, 1, true);
        store.add_regret(negative, 0, -10.); // not a pure-average zero row, so never change it
        for history in [11, 12, 13, 14, 15] {
            let a = model_choice(&store, history, 1, &menu, 0.9, UnknownPolicy::Uniform);
            let b = model_choice(&store, history, 1, &menu, 0.9, UnknownPolicy::FoldFreeCheck);
            if matches!(a.source, Source::Missing | Source::Empty) {
                assert_eq!(b.index, 0);
            } else {
                assert_eq!(a.index, b.index);
            }
        }
        let mut diagnostics = Diagnostics::default();
        assert!(diagnostics.validate_shapes().is_ok());
        diagnostics.shape_mismatch[2] = 1;
        assert!(diagnostics.validate_shapes().is_err());
    }
    #[test]
    fn default_uniform_matches_legacy_sampling_action_for_action() {
        let store = Store::new(64);
        let menu = [Action::Fold, Action::CheckCall, Action::RaiseTo(800)];
        let known = store.infoset(31, 1, 3, 1, true);
        store.add_regret(known, 0, 7.);
        store.add_regret(known, 2, 13.);
        store.infoset(32, 1, 3, 1, true);
        store.infoset(33, 1, 2, 1, true);
        let legacy = |history, u| match store.lookup(history, 1) {
            Some(slot) if slot.n_actions as usize == menu.len() => {
                let mut weights = vec![0.; menu.len()];
                store.strategy(slot, &mut weights);
                sample(&weights, u)
            }
            _ => (u * menu.len() as f64) as usize,
        };
        assert_eq!(UnknownPolicy::default(), UnknownPolicy::Uniform);
        for history in [31, 32, 33, 34] {
            for i in 0..2000 {
                let u = i as f64 / 2000.;
                assert_eq!(
                    model_choice(&store, history, 1, &menu, u, UnknownPolicy::default()).index,
                    legacy(history, u)
                );
                if history == 31 {
                    assert_eq!(
                        model_choice(&store, history, 1, &menu, u, UnknownPolicy::FoldFreeCheck)
                            .index,
                        legacy(history, u),
                        "known positive probabilities must never change"
                    );
                }
            }
        }
        for menu in [
            &[Action::Fold, Action::CheckCall][..],
            &[Action::CheckCall, Action::RaiseTo(800)][..],
        ] {
            let fallback = model_choice(&store, 999, 1, menu, 0.99, UnknownPolicy::FoldFreeCheck);
            assert!(matches!(
                menu[fallback.index],
                Action::Fold | Action::CheckCall
            ));
            let probabilities = selection_probabilities(&fallback, menu.len()).unwrap();
            assert_eq!(probabilities[fallback.index], 1.);
            assert_eq!(baseline_choice(&Arm::Uniform, menu, 0.99).unwrap().index, 1);
            assert_eq!(
                baseline_choice(&Arm::FoldFreeCheck, menu, 0.99)
                    .unwrap()
                    .index,
                0
            );
        }
        let mut state = State::new(&GameConfig::default());
        for phase in 0..2 {
            let mut list = ActionList::new();
            abstract_actions(&state, &BetSizing::default(), &mut list);
            let choice = model_choice(
                &store,
                999,
                1,
                list.as_slice(),
                0.99,
                UnknownPolicy::FoldFreeCheck,
            );
            match list.get(choice.index) {
                Action::Fold => assert!(state.hand().to_call() > 0),
                Action::CheckCall => assert!(state.hand().can_check()),
                _ => panic!("unknown fold/free-check fallback must never raise"),
            }
            if phase == 0 {
                for _ in 0..8 {
                    state.apply(Action::CheckCall);
                }
            }
        }
    }

    #[test]
    fn trace_contains_only_hero_cards_and_current_public_board_without_changing_actions_or_rng() {
        let mut rng = Rng::new(5717);
        let original = Deal::random(&mut rng);
        let mut changed = original;
        changed.deck.swap(0, 4); // opponents' hidden private cards
        changed.deck.swap(19, 40); // unrevealed turn
        changed.deck.swap(20, 41); // unrevealed river
        let mut a = State::from_deal(&GameConfig::default(), &original);
        let mut b = State::from_deal(&GameConfig::default(), &changed);
        for _ in 0..8 {
            a.apply(Action::CheckCall);
            b.apply(Action::CheckCall);
        }
        assert_eq!(a.street(), zoom8_mccfr::game::Street::Flop);
        assert_eq!(a.hand().board(), b.hand().board());
        let mut list = ActionList::new();
        abstract_actions(&a, &BetSizing::default(), &mut list);
        let menu = list.as_slice();
        let mut hist = HistKey::new();
        let before = rng.clone().next_u64();
        let u = action_uniform(6060757, 0, 2, 3, a.to_act().unwrap(), a.street().idx(), 0);
        let store = Store::new(32);
        let without_trace = model_choice(&store, hist.key(), 1, menu, u, UnknownPolicy::Uniform);
        let with_trace = model_choice(&store, hist.key(), 1, menu, u, UnknownPolicy::Uniform);
        let va = visible_decision(&a, 3, &hist, menu, &with_trace, u);
        let vb = visible_decision(&b, 3, &hist, menu, &with_trace, u);
        assert_eq!(
            va, vb,
            "hidden opponent cards or future board leaked into trace"
        );
        assert_eq!(va["board"].as_array().unwrap().len(), 3);
        assert_eq!(va["hero_hole"], json!(a.hand().hole(3)));
        for forbidden in ["deck", "holes", "opponent_holes", "future_board"] {
            assert!(va.get(forbidden).is_none());
        }
        assert_eq!(rng.next_u64(), before, "trace must consume no random draws");
        assert_eq!(without_trace.index, with_trace.index);
        hist = hist.pushed(with_trace.index);
        assert_eq!(hist.key(), HistKey::new().pushed(without_trace.index).key());
    }
    #[test]
    fn hashes_model_bytes_and_rejects_changes_after_evaluation() {
        let path = std::env::temp_dir().join(format!(
            "zoom8-eval-integrity-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, b"abc").unwrap();
        let result = std::panic::catch_unwind(|| {
            let digest = file_hash(&path).unwrap();
            assert_eq!(
                digest,
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            );
            verify_model_hash(&path, &digest).unwrap();
            std::fs::write(&path, b"changed").unwrap();
            let error = verify_model_hash(&path, &digest).unwrap_err();
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
            assert!(error.to_string().contains("changed during evaluation"));
        });
        std::fs::remove_file(path).unwrap();
        if let Err(error) = result {
            std::panic::resume_unwind(error);
        }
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


#[cfg(test)]
mod information_mode_tests {
    use super::*;
    #[test]
    fn evaluator_requires_the_rake_cap_of_the_selected_rules() {
        let buckets = std::env::temp_dir().join(format!("zoom8-eval-rake-{}", std::process::id()));
        std::fs::create_dir(&buckets).unwrap();
        let mut hashes = BTreeMap::new();
        for name in ["meta.txt", "flop.u16", "turn.u16", "river.u16"] {
            let path = buckets.join(name);
            std::fs::write(&path, name).unwrap();
            hashes.insert(name, file_hash(&path).unwrap());
        }
        for (format, expected, other) in [(mixed::FORMAT_V6, 5, 10), (mixed::FORMAT_V5, 10, 5)] {
            let game = GameConfig {cap_bb: expected, ..GameConfig::default()};
            let mut cfg: Config = serde_json::from_value(json!({
                "format": format, "sizing": BetSizing::formal_v5(), "game":game, "bucket_hashes":hashes,
            })).unwrap();
            assert!(cfg.check_inputs(&buckets).is_ok());
            cfg.game.cap_bb = other;
            assert!(cfg.check_inputs(&buckets).is_err());
            cfg.game.cap_bb = expected;
            cfg.game.rake_preflop = true;
            assert!(cfg.check_inputs(&buckets).is_err());
        }
        std::fs::remove_dir_all(buckets).unwrap();
    }
    #[test]
    fn formal_policy_uses_trained_key_and_mixed_stacks_on_held_out_deals() {
        for (format, sizing, expected_raise) in [
            (mixed::FORMAT_V4, BetSizing::formal_v4(), 900),
            (mixed::FORMAT_V5, BetSizing::formal_v5(), 950),
            (mixed::FORMAT_V6, BetSizing::formal_v5(), 950),
        ] {
            check_formal_policy(format, sizing, expected_raise);
        }
    }

    fn check_formal_policy(format: &str, sizing: BetSizing, expected_raise: u32) {
        let cfg: Config = serde_json::from_value(json!({
            "format": format, "game": GameConfig::default(), "sizing": sizing,
        })).unwrap();
        let game = cfg.game_for_cluster(101, 7);
        assert_ne!(game.stacks, cfg.game.stacks);
        assert_eq!(game.stacks, cfg.game_for_cluster(101, 7).stacks);
        assert_ne!(game.stacks, cfg.game_for_cluster(101, 8).stacks);
        let state = State::new(&game);
        let hist = HistKey::new();
        let mut menu = ActionList::new();
        abstract_actions(&state, &cfg.sizing, &mut menu);
        let trained_key = match format {
            mixed::FORMAT_V4 => mixed::history_key_v4(&state, &hist, &cfg.sizing),
            mixed::FORMAT_V5 | mixed::FORMAT_V6 => mixed::history_key_v5(&state, &hist, &cfg.sizing),
            _ => unreachable!(),
        };
        let store = Store::new(64);
        let slot = store.infoset(trained_key, 7, menu.len(), 169, true);
        store.add_regret(slot, 3, 10.);
        let choice = state_model_choice(&store, &state, &hist, &cfg, 7, menu.as_slice(), 0.25, UnknownPolicy::Uniform);
        assert_eq!((choice.source, choice.index), (Source::Matched, 3));
        assert_eq!(menu.get(choice.index), Action::RaiseTo(expected_raise));
    }

    #[test]
    fn formal_export_cannot_cross_between_menus_or_rake_rules() {
        let model = std::env::temp_dir().join(format!("zoom8-formal-export-{}", std::process::id()));
        let sidecar = std::path::PathBuf::from(format!("{}.export.json", model.display()));
        let profiles = [
            (mixed::FORMAT_V4, BetSizing::formal_v4(), mixed::REPRESENTATION_V4),
            (mixed::FORMAT_V5, BetSizing::formal_v5(), mixed::REPRESENTATION_V5),
            (mixed::FORMAT_V6, BetSizing::formal_v5(), mixed::REPRESENTATION_V5),
        ];
        for (format, _, repr) in &profiles {
            std::fs::write(&sidecar, json!({
                "rules": format, "mode": "average_or_uniform", "policy_sha256": "test-hash",
                "bucket_hashes": {}, "mixed_depth": {"representation": repr, "rake_bps":500,
                    "rake_cap_bb":mixed::profile_rake_cap_bb(format), "rake_preflop":false}
            }).to_string()).unwrap();
            for (cfg_format, sizing, _) in &profiles {
                let game = GameConfig {cap_bb: mixed::profile_rake_cap_bb(cfg_format), ..GameConfig::default()};
                let mut cfg: Config = serde_json::from_value(json!({
                    "format": cfg_format, "game": game, "sizing": sizing
                })).unwrap();
                assert_eq!(cfg.check_export(&model, "test-hash").is_ok(), format == cfg_format);
                cfg.game.cap_bb += 1;
                assert!(cfg.check_export(&model, "test-hash").is_err());
            }
        }
        std::fs::remove_file(sidecar).unwrap();
    }
    #[test]
    fn evaluator_reads_compact_training_key_and_legacy_keeps_old_lookup() {
        let cfg=Config {game:GameConfig::default(), sizing:BetSizing::default(), information_mode:InformationMode::PublicStateV1, format:String::new(), bucket_hashes:BTreeMap::new()};
        let mut s=State::new(&cfg.game);for _ in 0..8{s.apply(Action::CheckCall);}
        let mut list=ActionList::new();abstract_actions(&s,&cfg.sizing,&mut list);let h=HistKey::new();
        let store=Store::new(64);let key=history_key(cfg.information_mode,&s,&h,&cfg.sizing);
        let slot=store.infoset(key,7,list.len(),8,false);store.add_regret(slot,list.len()-1,100.);
        let result=state_model_choice(&store,&s,&h,&cfg,7,list.as_slice(),0.0,UnknownPolicy::Uniform);
        assert_eq!(result.source,Source::Matched);assert_eq!(result.index,list.len()-1);
        let legacy=Config {information_mode:InformationMode::Legacy,..cfg};
        assert_eq!(state_model_choice(&store,&s,&h,&legacy,7,list.as_slice(),0.0,UnknownPolicy::Uniform).source,Source::Missing);
    }
    #[test]
    fn model_metadata_mode_and_hash_must_match_before_evaluation() {
        let path=std::env::temp_dir().join(format!("zoom8-mode-{}-{}.bin",std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        let meta=std::path::PathBuf::from(format!("{}.meta.json",path.display()));
        assert!(verify_information_mode(&path,InformationMode::Legacy,"abc").is_ok());
        assert!(verify_information_mode(&path,InformationMode::PublicStateV1,"abc").is_err());
        std::fs::write(&meta,r#"{"information_mode":"public_state_v1","model_sha256":"abc"}"#).unwrap();
        let result=std::panic::catch_unwind(||{
            assert!(verify_information_mode(&path,InformationMode::PublicStateV1,"abc").is_ok());
            assert!(verify_information_mode(&path,InformationMode::Legacy,"abc").is_err());
            assert!(verify_information_mode(&path,InformationMode::PublicStateV1,"wrong").is_err());
            std::fs::write(&meta,r#"{"model_sha256":"abc"}"#).unwrap();
            assert!(verify_information_mode(&path,InformationMode::Legacy,"abc").is_ok());
            assert!(verify_information_mode(&path,InformationMode::PublicStateV1,"abc").is_err());
        });
        std::fs::remove_file(meta).unwrap();if let Err(e)=result{std::panic::resume_unwind(e);}
    }
    #[test]
    fn config_defaults_to_legacy_and_accepts_only_explicit_candidate_name() {
        let base=json!({"game":GameConfig::default(),"sizing":BetSizing::default()});
        let legacy:Config=serde_json::from_value(base.clone()).unwrap();assert_eq!(legacy.information_mode,InformationMode::Legacy);
        let mut candidate=base;candidate["information_mode"]=json!("public_state_v1");
        let candidate:Config=serde_json::from_value(candidate).unwrap();assert_eq!(candidate.information_mode,InformationMode::PublicStateV1);
        assert!(serde_json::from_value::<InformationMode>(json!("compact")).is_err());
    }
}



