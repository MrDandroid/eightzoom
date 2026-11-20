//! Mixed-stack external-sampling Linear MCCFR on a lossy public abstraction.
//! Simple sampled multiplayer averaging is empirical, not an equilibrium proof.
use crate::abstraction::{AbsAction, AbsConfig, Abstraction, TOKEN_STREET_SEP};
use crate::cards::fresh_deck;
use crate::cfr::{regret_matching, sample_index};
use crate::engine::Hand;
use crate::universal_state::{decision_key, KEY_VERSION};
use crate::zoom8mix::{deal, Fees};
use dashmap::DashMap;
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Mutex,
    },
};

const MAGIC: &[u8; 8] = b"NR8UNI01";
const MAX_FILE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UniversalConfig {
    pub fees: Fees,
    pub abstraction: AbsConfig,
    pub seed: u64,
}
impl Default for UniversalConfig {
    fn default() -> Self {
        Self {
            fees: Fees::default(),
            abstraction: AbsConfig {
                cache_cap: 250000,
                ..AbsConfig::default()
            },
            seed: 20261120,
        }
    }
}
impl UniversalConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.fees.rake_bps > 10000
            || self.fees.cap_bb > 1000000
            || self.abstraction.postflop_buckets == 0
            || self.abstraction.equity_rollouts == 0
            || self.abstraction.postflop_buckets > 4096
        {
            return Err("invalid universal rules or abstraction".into());
        }
        Ok(())
    }
    fn compatible(&self, other: &Self) -> bool {
        bincode::serialize(self).ok() == bincode::serialize(other).ok()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UniversalNode {
    actions: Vec<u8>,
    regret: Vec<f64>,
    average: Vec<f64>,
    visits: u64,
}
impl UniversalNode {
    fn strategy(&self) -> Vec<f64> {
        let mut s = Vec::new();
        regret_matching(&self.regret, &mut s);
        s
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FileKind {
    Checkpoint,
    Policy,
}
#[derive(Serialize, Deserialize)]
struct Stored {
    version: u32,
    key_version: u32,
    kind: FileKind,
    config: UniversalConfig,
    iterations: u64,
    nodes: Vec<(Vec<u8>, UniversalNode)>,
}
pub struct Decision {
    pub actions: Vec<AbsAction>,
    pub probs: Vec<f64>,
    pub learned: bool,
}

pub struct UniversalTrainer {
    pub config: UniversalConfig,
    pub abs: Abstraction,
    nodes: DashMap<Vec<u8>, UniversalNode, ahash::RandomState>,
    done: AtomicU64,
    tainted: AtomicBool,
    inference_only: bool,
    allocated: AtomicUsize,
    mutation: Mutex<()>,
}

pub fn sample_stacks(seed: u64, t: u64, holdout: bool) -> [u32; 8] {
    let mut rng =
        SmallRng::seed_from_u64(seed ^ t.wrapping_mul(0x9e3779b97f4a7c15) ^ 0x535441434b53);
    std::array::from_fn(|_| {
        let mut chips = rng.random_range(50..=300) * 200;
        if holdout {
            let f = rng.random_range(1..200);
            chips = if chips == 60000 { chips - f } else { chips + f };
        }
        chips
    })
}

impl UniversalTrainer {
    pub fn new(config: UniversalConfig) -> Result<Self, String> {
        config.validate()?;
        Ok(Self {
            abs: Abstraction::new(config.abstraction.clone()),
            config,
            nodes: DashMap::with_hasher(ahash::RandomState::new()),
            done: AtomicU64::new(0),
            tainted: AtomicBool::new(false),
            inference_only: false,
            allocated: AtomicUsize::new(0),
            mutation: Mutex::new(()),
        })
    }
    pub fn iterations(&self) -> u64 {
        self.done.load(Ordering::Relaxed)
    }
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    pub fn sorted_nodes(&self) -> Vec<(Vec<u8>, UniversalNode)> {
        let mut v: Vec<_> = self
            .nodes
            .iter()
            .map(|n| (n.key().clone(), n.value().clone()))
            .collect();
        v.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        v
    }
    pub fn train(&self, iterations: u64, threads: usize, max_nodes: usize) -> Result<(), String> {
        let _guard = self
            .mutation
            .try_lock()
            .map_err(|_| "another training/save operation is active")?;
        if self.inference_only || self.tainted.load(Ordering::Relaxed) {
            return Err("cannot train policy-only or incomplete state".into());
        }
        if threads == 0 || max_nodes == 0 || self.node_count() > max_nodes {
            return Err("invalid thread/node budget".into());
        }
        let end = self
            .iterations()
            .checked_add(iterations)
            .ok_or("iteration overflow")?;
        let start = self.iterations();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| e.to_string())?;
        let result: Result<(), String> = pool.install(|| {
            (start..end).into_par_iter().try_for_each(|i| {
                if self.tainted.load(Ordering::Relaxed) {
                    return Err("training aborted after node limit".into());
                }
                let t = i + 1;
                let mut rng =
                    SmallRng::seed_from_u64(self.config.seed ^ t.wrapping_mul(0xD1B54A32D192ED03));
                let mut deck = fresh_deck();
                deck.shuffle(&mut rng);
                let stacks = sample_stacks(self.config.seed, t, false);
                let hand = deal(deck, &stacks, &self.config.fees, 0);
                self.traverse(
                    &hand,
                    &mut Vec::new(),
                    (i % 8) as usize,
                    t as f64,
                    &mut rng,
                    max_nodes,
                )?;
                Ok(())
            })
        });
        if result.is_err() {
            self.tainted.store(true, Ordering::Relaxed);
        } else {
            self.done.store(end, Ordering::Relaxed);
        }
        result
    }
    fn traverse(
        &self,
        h: &Hand,
        hist: &mut Vec<u8>,
        traverser: usize,
        weight: f64,
        rng: &mut SmallRng,
        max_nodes: usize,
    ) -> Result<f64, String> {
        if h.is_terminal() {
            return Ok(h.utilities()[traverser] as f64 / 200.);
        }
        let actions = self.abs.abstract_actions(h);
        let ids: Vec<_> = actions.iter().map(|a| a.token()).collect();
        let key = decision_key(h, hist, &self.abs);
        let sigma = {
            let mut node = match self.nodes.entry(key.clone()) {
                dashmap::mapref::entry::Entry::Occupied(o) => o.into_ref(),
                dashmap::mapref::entry::Entry::Vacant(v) => {
                    self.allocated.fetch_update(Ordering::Relaxed,Ordering::Relaxed,
                        |n|if n<max_nodes {Some(n+1)}else{None})
                        .map_err(|_|"node budget exhausted; partial updates cannot be exported; resume the last completed checkpoint with a larger budget")?;
                    v.insert(UniversalNode {
                        actions: ids.clone(),
                        regret: vec![0.; ids.len()],
                        average: vec![0.; ids.len()],
                        visits: 0,
                    })
                }
            };
            if node.actions != ids {
                return Err("universal action domain mismatch".into());
            }
            node.visits += 1;
            node.strategy()
        };
        if h.to_act() == traverser {
            let mut values = Vec::with_capacity(actions.len());
            for &a in &actions {
                let mut child = h.clone();
                child.apply(self.abs.concrete(h, a));
                let len = hist.len();
                hist.push(a.token());
                if !child.is_terminal() && child.street() != h.street() {
                    hist.push(TOKEN_STREET_SEP);
                }
                let v = self.traverse(&child, hist, traverser, weight, rng, max_nodes);
                hist.truncate(len);
                values.push(v?);
            }
            let expected: f64 = values.iter().zip(&sigma).map(|(u, p)| u * p).sum();
            let mut n = self.nodes.get_mut(&key).ok_or("missing node")?;
            for (r, v) in n.regret.iter_mut().zip(values) {
                *r += weight * (v - expected);
            }
            Ok(expected)
        } else {
            {
                let mut n = self.nodes.get_mut(&key).ok_or("missing node")?;
                for (s, p) in n.average.iter_mut().zip(&sigma) {
                    *s += weight * p;
                }
            }
            let a = actions[sample_index(&sigma, rng)];
            let mut child = h.clone();
            child.apply(self.abs.concrete(h, a));
            let len = hist.len();
            hist.push(a.token());
            if !child.is_terminal() && child.street() != h.street() {
                hist.push(TOKEN_STREET_SEP);
            }
            let v = self.traverse(&child, hist, traverser, weight, rng, max_nodes);
            hist.truncate(len);
            v
        }
    }
    pub fn decide(&self, h: &Hand, hist: &[u8]) -> Result<Decision, String> {
        if h.is_terminal() || h.num_players() != 8 || !h.is_zoom8() {
            return Err("expected a live Zoom8 state".into());
        }
        if h.big_blind() != 200
            || (0..8).any(|p| !(10000..=60000).contains(&(h.stack(p) + h.hand_commit(p))))
        {
            return Err(
                "universal policy requires 1/2/4 blinds and 50–300 original BB per seat".into(),
            );
        }
        let fees = &self.config.fees;
        if h.zoom_rules()
            != Some(crate::engine::ZoomRules {
                rake_bps: fees.rake_bps,
                cap_bb: fees.cap_bb,
                rake_preflop: fees.rake_preflop,
            })
        {
            return Err("decision state's rake rules differ from policy".into());
        }
        let actions = self.abs.abstract_actions(h);
        let ids: Vec<_> = actions.iter().map(|a| a.token()).collect();
        if let Some(n) = self.nodes.get(&decision_key(h, hist, &self.abs)) {
            if n.actions != ids {
                return Err("saved action identities differ from legal menu".into());
            }
            let sum: f64 = n.average.iter().sum();
            if sum > 0. && sum.is_finite() {
                return Ok(Decision {
                    actions,
                    probs: n.average.iter().map(|v| v / sum).collect(),
                    learned: true,
                });
            }
        }
        let probs = actions
            .iter()
            .map(|a| if *a == AbsAction::CheckCall { 1. } else { 0. })
            .collect();
        Ok(Decision {
            actions,
            probs,
            learned: false,
        })
    }
    pub fn save(&self, path: &Path, kind: FileKind) -> Result<(), String> {
        use std::io::Write;
        let _guard = self
            .mutation
            .try_lock()
            .map_err(|_| "another training/save operation is active")?;
        if self.tainted.load(Ordering::Relaxed) {
            return Err("refusing to save incomplete training updates".into());
        }
        if self.inference_only && kind == FileKind::Checkpoint {
            return Err("policy artifacts contain no resumable regrets".into());
        }
        let mut nodes = self.sorted_nodes();
        if kind == FileKind::Policy {
            for (_, n) in &mut nodes {
                n.regret.clear();
            }
        }
        let s = Stored {
            version: 1,
            key_version: KEY_VERSION,
            kind,
            config: self.config.clone(),
            iterations: self.iterations(),
            nodes,
        };
        let mut tmp = path.as_os_str().to_os_string();
        tmp.push(format!(".{}.tmp", std::process::id()));
        let temp = std::path::PathBuf::from(tmp);
        let result = (|| {
            let f = std::fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&temp)
                .map_err(|e| e.to_string())?;
            let mut w = std::io::BufWriter::new(f);
            w.write_all(MAGIC).map_err(|e| e.to_string())?;
            bincode::serialize_into(&mut w, &s).map_err(|e| e.to_string())?;
            w.flush().map_err(|e| e.to_string())?;
            w.get_ref().sync_all().map_err(|e| e.to_string())?;
            drop(w);
            // An explicit checkpoint/output path is a replaceable artifact.
            // rename is atomic on platforms where destination replacement is supported.
            std::fs::rename(&temp, path).map_err(|e| e.to_string())
        })();
        if temp.exists() {
            let _ = std::fs::remove_file(&temp);
        }
        result
    }
    pub fn load(
        path: &Path,
        expected: Option<&UniversalConfig>,
        require_checkpoint: bool,
    ) -> Result<Self, String> {
        use bincode::Options;
        use std::io::Read;
        let f = std::fs::File::open(path).map_err(|e| e.to_string())?;
        if f.metadata().map_err(|e| e.to_string())?.len() > MAX_FILE_BYTES {
            return Err("universal file too large".into());
        }
        let mut r = std::io::BufReader::new(f);
        let mut magic = [0; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != MAGIC {
            return Err("not a universal strategy file".into());
        }
        let s: Stored = bincode::DefaultOptions::new()
            .with_fixint_encoding()
            .with_limit(MAX_FILE_BYTES)
            .reject_trailing_bytes()
            .deserialize_from(&mut r)
            .map_err(|e| e.to_string())?;
        // deserialize_from does not check trailing bytes on streams.
        let mut extra = [0];
        if r.read(&mut extra).map_err(|e| e.to_string())? != 0 {
            return Err("trailing universal data".into());
        }
        if s.version != 1
            || s.key_version != KEY_VERSION
            || (require_checkpoint && s.kind != FileKind::Checkpoint)
        {
            return Err("incompatible universal version or checkpoint kind".into());
        }
        if expected.is_some_and(|e| !e.compatible(&s.config)) {
            return Err("universal training configuration differs".into());
        }
        let mut t = Self::new(s.config)?;
        t.inference_only = s.kind == FileKind::Policy;
        for (k, n) in s.nodes {
            let len = n.actions.len();
            if k.len() < 8
                || !k.starts_with(&KEY_VERSION.to_le_bytes())
                || !(1..=16).contains(&len)
                || n.average.len() != len
                || (s.kind == FileKind::Checkpoint && n.regret.len() != len)
                || (s.kind == FileKind::Policy && !n.regret.is_empty())
                || n.average.iter().any(|v| !v.is_finite() || *v < 0.)
                || n.regret.iter().any(|v| !v.is_finite())
                || t.nodes.insert(k, n).is_some()
            {
                return Err("invalid universal node data".into());
            }
        }
        t.allocated.store(t.nodes.len(), Ordering::Relaxed);
        t.done.store(s.iterations, Ordering::Relaxed);
        Ok(t)
    }
}

#[cfg(test)]
#[path = "universal_tests.rs"]
mod tests;
