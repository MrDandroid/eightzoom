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

#[derive(Default)]
struct Diagnostics {
    decisions: [u64; 4],
    support_by_field_street: [[[u64;4];4];3],
    common_different: [[u64;4];3],
    common_l1_sum: [[f64;4];3],
    late_used_by_field_street: [[[u64;4];4];3],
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

#[derive(Copy, Clone, Debug)]
enum Mode { Early, Late, LateOnCommon, EarlyOnCommon, PreflopRescue, EarlyOnPostflopCommon }
impl Mode {
    const ALL: [Self; 6] = [Self::Early, Self::Late, Self::LateOnCommon, Self::EarlyOnCommon,
                            Self::PreflopRescue, Self::EarlyOnPostflopCommon];
    fn label(self) -> &'static str {
        match self {
            Self::Early => "EE", Self::Late => "LL", Self::LateOnCommon => "LE",
            Self::EarlyOnCommon => "EL", Self::PreflopRescue => "PR", Self::EarlyOnPostflopCommon => "LC",
        }
    }
    fn use_late(self, street: Street, support: Support) -> bool {
        match self {
            Self::Early => false,
            Self::Late => true,
            Self::LateOnCommon => support == Support::Both,
            Self::EarlyOnCommon => support != Support::Both,
            Self::PreflopRescue => street == Street::Preflop && support == Support::LateOnly,
            Self::EarlyOnPostflopCommon => street == Street::Preflop || support != Support::Both,
        }
    }
}
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(usize)]
enum Support { Both, EarlyOnly, LateOnly, Neither }
impl Support {
    fn classify(early: Source, late: Source) -> Result<Self,String> {
        fn usable(s: Source) -> Result<bool,String> {
            match s {
                Source::Matched => Ok(true),
                Source::Missing | Source::Empty => Ok(false),
                other => Err(format!("invalid V6 model lookup {other:?}")),
            }
        }
        Ok(match (usable(early)?, usable(late)?) {
            (true, true) => Self::Both, (true, false) => Self::EarlyOnly,
            (false, true) => Self::LateOnly, (false, false) => Self::Neither,
        })
    }
}
struct Arm<'a> { mode: Mode, early: &'a Store, late: &'a Store }
fn hero_action(arm: &Arm, state: &State, hist: &HistKey, tables: &BucketTables, menu: &[Action],
               u: f64, d: &mut Diagnostics, config: &Config) -> Result<Choice,String> {
    let now = Instant::now();
    let street = state.street();
    let s = street.idx();
    let f = d.current_field;
    let actor = state.to_act().unwrap();
    let bucket = tables.bucket(state.hand().hole(actor), state.hand().board());
    let key = config.key(state, hist);
    let early = model_choice(arm.early, key, bucket, menu, u, UnknownPolicy::Uniform);
    let late = model_choice(arm.late, key, bucket, menu, u, UnknownPolicy::Uniform);
    let support = Support::classify(early.source, late.source)?;
    d.support_by_field_street[f][s][support as usize] += 1;
    if support == Support::Both {
        d.common_different[f][s] += u64::from(early.index != late.index);
        let a = early.weights.as_ref().unwrap();
        let b = late.weights.as_ref().unwrap();
        d.common_l1_sum[f][s] += a.iter().zip(b).map(|(x,y)|(f64::from(*x)-f64::from(*y)).abs()).sum::<f64>();
    }
    let use_late = arm.mode.use_late(street,support);
    if use_late { d.late_used_by_field_street[f][s][support as usize] += 1; }
    let selected = if use_late {late} else {early};
    d.decisions[s] += 1;
    match selected.source {
        Source::Matched => d.matched[s] += 1,
        Source::Missing => d.missing[s] += 1,
        Source::Empty => { d.matched[s] += 1; d.empty_weights[s] += 1; }
        _ => unreachable!(),
    }
    d.latency(now.elapsed().as_nanos().min(u64::MAX as u128) as u64);
    Ok(selected)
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


include!("conditional.rs");
