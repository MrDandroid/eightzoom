//! Frozen, independent synthetic-opponent evaluation; never updates a model.
//! All actors use the training menu: this is not an off-menu robustness test.
static CHECKS:std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(0);
static SCHEME:std::sync::OnceLock<String>=std::sync::OnceLock::new();
mod price;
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

type Error = Box<dyn std::error::Error>;
#[derive(Clone, Copy, Serialize)]
struct Pressure { actor: usize, pot: u32, call: u32, previous: u32, to: u32,
    increment: u32, allin: bool, prior_raises: u8 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Outcome { net: i64, rake: u64 }

#[derive(Clone)]
struct PathState {
    st: State, hist: HistKey, ord: [[u64; 4]; 8], steps: usize, pressure: Option<Pressure>
}
struct Context<'a> {
    early: &'a Store, late: &'a Store, cfg:&'a Config, tables:&'a BucketTables,
    deal:&'a Deal, seed:u64, cluster:u64, field:usize, hero:usize,
}
struct Selection {
    actor:usize, u:f64, lc:usize, ll:usize, different:Option<(Choice,Choice,u64)>,
}

fn select(ctx:&Context, path:&mut PathState, menu:&[Action]) -> Result<Selection, Error> {
    let st=&path.st;
    let actor=st.to_act().ok_or("no current actor")?;
    let s=st.street().idx();
    let ord=&mut path.ord[actor][s];
    let u=action_uniform(ctx.seed,ctx.cluster,ctx.field,ctx.hero,actor,s,*ord);
    *ord+=1;
    path.steps+=1;
    if path.steps>4096 || menu.is_empty() { return Err("hand exceeds decision limit or empty menu".into()); }
    if actor!=ctx.hero {
        let ix=price::probe_opponent(ctx.field,st,menu,u,SCHEME.get().unwrap());
        let primary=opponent_index(ctx.field,st,menu,u);
        assert_eq!(ix,primary,"production and independent corrected opponents disagree");
        CHECKS.fetch_add(1,Relaxed);
        return Ok(Selection {actor,u,lc:ix,ll:ix,different:None});
    }
    let key=ctx.cfg.key(st,&path.hist);
    let bucket=ctx.tables.bucket(st.hand().hole(actor),st.hand().board());
    let late=model_choice(ctx.late,key,bucket,menu,u,UnknownPolicy::Uniform);
    if matches!(late.source,Source::Shape|Source::NonPositive) {return Err("invalid final model".into());}
    let ll=late.index;
    if s==0 || late.source!=Source::Matched {
        return Ok(Selection{actor,u,lc:ll,ll,different:None});
    }
    let early=model_choice(ctx.early,key,bucket,menu,u,UnknownPolicy::Uniform);
    let both=Support::classify(early.source,late.source)?==Support::Both;
    let lc=if both {early.index} else {ll};
    let different=(lc!=ll).then_some((early,late,key));
    Ok(Selection{actor,u,lc,ll,different})
}
fn apply(path:&mut PathState, menu:&[Action], ix:usize) -> Result<(), Error> {
    let action=*menu.get(ix).ok_or("out-of-menu index")?;
    let old=path.st.street();
    let h=path.st.hand();
    let actor=h.to_act();
    match action {
        Action::Fold if h.to_call()==0 => return Err("free fold".into()),
        Action::RaiseTo(to) => {
            if !h.raise_bounds().is_some_and(|(lo,hi)| (lo..=hi).contains(&to)) {
                return Err("out-of-bounds raise".into());
            }
            path.pressure=Some(Pressure{actor,pot:h.pot(),call:h.to_call().min(h.stack(actor)),
                previous:h.current_bet(),to,increment:to-h.current_bet(),
                allin:to==h.stack(actor)+h.street_commit(actor),prior_raises:h.n_raises()});
        }
        _=>{}
    }
    path.st.apply(action);
    if !path.st.is_terminal() && path.st.street()!=old { path.pressure=None; }
    path.hist=path.hist.pushed(ix);
    Ok(())
}
fn settle(ctx:&Context, path:&PathState) -> Result<Outcome,Error> {
    let net=path.st.payoffs(ctx.deal);
    let rake=path.st.hand().rake_chips();
    if net.iter().sum::<i64>()!=-(rake as i64) {return Err("rake conservation failure".into());}
    Ok(Outcome {net:net[ctx.hero],rake})
}
// Both branches at an event use exactly this same full-hand LC continuation.
fn continue_lc(ctx:&Context, at:&PathState, menu:&[Action], ix:usize)->Result<Outcome,Error>{
    let mut path=at.clone();
    apply(&mut path,menu,ix)?;
    while !path.st.is_terminal() {
        let mut actions=ActionList::new();
        abstract_actions(&path.st,&ctx.cfg.sizing,&mut actions);
        let selected=select(ctx,&mut path,actions.as_slice())?;
        apply(&mut path,actions.as_slice(),selected.lc)?;
    }
    settle(ctx,&path)
}
fn describe(st:&State,action:Action)->(&'static str,u32){
    let h=st.hand();
    let a=h.to_act();
    let c=h.street_commit(a);
    let max=c+h.stack(a);
    match action {
        Action::Fold=>("fold",c),
        Action::CheckCall if h.can_check()=>("check",c),
        Action::CheckCall if h.to_call()>=h.stack(a)=>("call_allin",max),
        Action::CheckCall=>("call",c+h.to_call()),
        Action::RaiseTo(to) => (match (h.current_bet()>0,to==max) {
            (false,false)=>"bet", (false,true)=>"bet_allin",
            (true,false)=>"raise", (true,true)=>"raise_allin"
        },to),
    }
}
#[derive(Default)]
struct Sum {
    visits:u64, weights:[[f64;3];2], sampled:[[u64;3];3], delta:[[i64;3];3],
    agree_pure_early:u64, multi:u64,
}
fn category(st:&State, a:Action)->usize {
    match describe(st,a).0 {
        "check"=>0, "bet"=>1, "bet_allin"=>2, other=>panic!("unexpected free-flop action {other}")
    }
}
fn record(ctx:&Context, path:&PathState, menu:&[Action], sel:&Selection, sums:&mut BTreeMap<(u64,u32),Sum>) -> Result<(), Error> {
    let st=&path.st;
    if sel.actor!=ctx.hero || st.street()!=Street::Flop || !st.hand().can_check() || menu.len()<2 { return Ok(()); }
    let key=ctx.cfg.key(st,&path.hist);
    let bucket=ctx.tables.bucket(st.hand().hole(ctx.hero),st.hand().board());
    let early=model_choice(ctx.early,key,bucket,menu,sel.u,UnknownPolicy::Uniform);
    let late=model_choice(ctx.late,key,bucket,menu,sel.u,UnknownPolicy::Uniform);
    if Support::classify(early.source,late.source)?!=Support::Both { return Ok(()); }
    assert_eq!(sel.lc,early.index); assert_eq!(sel.ll,late.index);
    let sums=sums.entry((key,bucket)).or_default();
    sums.visits+=1;
    sums.multi+=u64::from(st.hand().live_count()>2);
    let mut raw=[[0.;3];2];
    for (n, choice) in [early,late].iter().enumerate() {
        let weights=choice.weights.as_ref().unwrap();
        let t=weights.iter().map(|v|f64::from(*v)).sum::<f64>();
        assert!((t-1.).abs()<1e-5);
        for (&a,w) in menu.iter().zip(weights) { raw[n][category(st,a)]+=f64::from(*w)/t; }
        for j in 0..3 {sums.weights[n][j]+=raw[n][j];}
    }
    if raw[0].iter().copied().fold(0.0,f64::max)>0.999 {sums.agree_pure_early+=1;}
    let a=category(st,menu[sel.lc]); let b=category(st,menu[sel.ll]);
    sums.sampled[a][b]+=1;
    if (a==1 && b==0) || (b==1 && a==0) {
        let before=continue_lc(ctx,path,menu,sel.lc)?;
        let after=continue_lc(ctx,path,menu,sel.ll)?;
        sums.delta[a][b]+=after.net-before.net;
    }
    Ok(())
}
fn run_pairs(out:&mut BufWriter<File>,early:&Store,late:&Store,cfg:&Config,tables:&BucketTables,clusters:u64,seed:u64)->Result<(),Error>{
    let mut sums=BTreeMap::new();
    let mut fields=[0i64;3];
    let mut n=0;
    for field in 0..3 {
        for cluster in 0..clusters {
            let game=cfg.game_for_cluster(seed,cluster);
            let deal=Deal::random(&mut Rng::new(mix(seed^mix(cluster))));
            let mut returns=[0i64;8];
            let mut rakes=[0u64;8];
            for hero in 0..8 {
                let ctx=Context{early,late,cfg,tables,deal:&deal,seed,cluster,field,hero};
                let mut path=PathState{st:State::from_deal(&game,&deal),hist:HistKey::new(),ord:[[0;4];8],steps:0,pressure:None};
                while !path.st.is_terminal() {
                    let mut acts=ActionList::new(); abstract_actions(&path.st,&cfg.sizing,&mut acts);
                    let menu=acts.as_slice(); let sel=select(&ctx,&mut path,menu)?;
                    record(&ctx,&path,menu,&sel,&mut sums)?;
                    apply(&mut path,menu,sel.ll)?;
                }
                let end=settle(&ctx,&path)?;
                fields[field]+=end.net; returns[hero]=end.net; rakes[hero]=end.rake;n+=1;
            }
            write_row(out,json!({"type":"cluster","cluster":cluster,"field":FIELD_NAMES[field],"ll_ticks":returns,"ll_rake":rakes}))?;
        }
    }
    for ((key,bucket),r) in sums.iter() {
        write_row(out,json!({"type":"probe","key":key,"bucket":bucket,"visits":r.visits,"weights":r.weights,"sampled":r.sampled,"delta":r.delta,"early_pure":r.agree_pure_early,"multi":r.multi}))?;
    }
    write_row(out,json!({"type":"summary","hands":n,"net_ticks_by_field":fields,"keys":sums.len(),"opponent_decisions_verified":CHECKS.load(Relaxed)}))?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let scheme=std::env::var("PROBE_SCHEME")?;
    assert!(["original","post","actual"].contains(&scheme.as_str()));SCHEME.set(scheme).unwrap();
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 8 {
        return Err("usage: overlap_eval CONFIG BUCKETS CLUSTERS DECK_SEED OUT_JSONL EARLY_7M_POLICY LATE_100M_POLICY".into());
    }
    let mut options = Options::from_env()?;
    let config: Config = serde_json::from_reader(File::open(&args[1])?)?;
    if options.unknown != UnknownPolicy::Uniform || options.preflop_unknown != UnknownPolicy::Uniform || options.trace_path.is_some() {
        return Err("diagnostic requires frozen uniform fallback and no trace overrides".into());
    }
    if config.format != mixed::FORMAT_V6 || config.game.players != 8 || config.game.bb != 200 {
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
    protocol["scope"] = json!("Full-hand intervention on common positive export hits, random fallback unchanged; only Hero policy varies");
    protocol["arms"] = json!(["LC","LL"]);
    protocol["support_order"] = json!(["both","early_only","late_only","neither"]);
    protocol["support_basis"] = json!("Each visited Hero state queried on both models with same abstract key, card bucket, menu and sampling uniform; usable means matched action count and at least one strictly positive legal export weight");
    let cfg_hash = file_hash(Path::new(&args[1]))?;
    for (path, iteration) in [(&args[6],7_000_000),(&args[7],100_000_000)] {
        let meta: Value = serde_json::from_reader(File::open(format!("{path}.export.json"))?)?;
        let correct_stage = meta["iteration"] == iteration || (iteration == 7_000_000 && meta["iteration"] == 98_952_000);
        if !correct_stage || meta["seed"] != protocol["configuration"]["seed"] ||
            meta["config_sha256"].as_str() != Some(&cfg_hash) {
            return Err("checkpoint stage, seed or config binding mismatch".into());
        }
    }
    protocol["trace_version"] = json!(1);
    protocol["scope"] = json!("Earlier-checkpoint action vs final-checkpoint action only on common effective postflop hits. Both counterfactual branches get identical LC continuation; atom contributions telescope to LL-LC along the realized LL path.");
    protocol["probe_scheme"]=json!(SCHEME.get().unwrap()); protocol["probe_target"]=json!("LL path, every both-hit flop where hero may check or bet; both checkpoints queried on identical state and uniform");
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
    let early = model_io::load(Path::new(&args[6]), 0, 0)?;
    let late = model_io::load(Path::new(&args[7]), 0, 0)?;
    run_pairs(&mut out,&early,&late,&config,&tables,clusters,seed)?;
    for path in &args[6..] {
        verify_model_hash(Path::new(path), &model_sha256[path])?;
        write_row(&mut out, json!({"type":"model_integrity","arm":path,
              "sha256":model_sha256[path],"unchanged_after_evaluation":true}))?;
    }
    out.get_ref().sync_all()?;
    options.sync_trace()?;
    Ok(())
}
