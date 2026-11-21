//! Offline evidence and candidate-advice interfaces. No stored observation or
//! hypothesis silently changes a production policy or asserts a measured EV.
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ObservedAction {
    Fold,
    Check,
    Call,
    Raise,
}
impl ObservedAction {
    fn index(self) -> usize {
        match self {
            Self::Fold => 0,
            Self::Check => 1,
            Self::Call => 2,
            Self::Raise => 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    pub id: String,
    pub player: String,
    pub street: u8,
    pub position: u8,
    pub context: String,
    pub action: ObservedAction,
    pub source: String,
    pub revealed_hole: Option<[u8; 2]>,
}
fn validate_context(street: u8, position: u8, context: &str) -> Result<(), String> {
    if street > 3
        || position > 7
        || ![
            "unopened",
            "facing-open",
            "facing-3bet",
            "facing-bet",
            "checked-to",
        ]
        .contains(&context)
    {
        return Err("invalid observation scope: street 0..3, BTN-first position 0..7 and a known opportunity context required".into());
    }
    if (["unopened", "facing-open", "facing-3bet"].contains(&context) && street != 0)
        || (context == "facing-bet" && street == 0)
    {
        return Err("opportunity is inconsistent with its street".into());
    }
    Ok(())
}
impl Observation {
    fn validate(&self) -> Result<(), String> {
        validate_context(self.street, self.position, &self.context)?;
        if self.id.trim().is_empty()
            || self.player.trim().is_empty()
            || self.source.trim().is_empty()
        {
            return Err("observations require immutable event id, player id and source".into());
        }
        if self
            .revealed_hole
            .is_some_and(|h| h[0] >= 52 || h[1] >= 52 || h[0] == h[1])
        {
            return Err("invalid revealed hole cards".into());
        }
        if (self.context == "checked-to"
            && matches!(self.action, ObservedAction::Call | ObservedAction::Fold))
            || (self.context != "checked-to" && self.action == ObservedAction::Check)
        {
            return Err("action is inconsistent with the recorded opportunity".into());
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct PlayerProfile {
    pub player: String,
    pub street: u8,
    pub position: u8,
    pub context: String,
    pub observed: [u64; 4],
    pub pool_observed_excluding_player: [u64; 4],
    pub samples: u64,
    pub inferred_probabilities: [f64; 4],
    pub inferred_standard_deviations: [f64; 4],
    pub action_order: [&'static str; 4],
    pub interpretation: &'static str,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Condition {
    Street { street: u8 },
    Position { seats: Vec<u8> },
    LivePlayers { min: u8, max: u8 },
    Spr { min: f64, max: f64 },
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ActionFamily {
    Fold,
    CheckCall,
    Raise,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Proposal {
    pub family: ActionFamily,
    pub log_weight: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KnowledgeRecord {
    pub id: String,
    pub source: String,
    pub principle: String,
    pub rationale: String,
    pub counterexamples: Vec<String>,
    pub conditions: Vec<Condition>,
    pub proposal: Proposal,
}
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KnowledgeContext {
    pub street: u8,
    pub position: u8,
    pub live: u8,
    pub spr: f64,
}
#[derive(Debug, Serialize)]
pub struct CandidateAdvice {
    pub record_id: String,
    pub source: String,
    pub rationale: String,
    pub proposal: Proposal,
    pub status: &'static str,
}
impl KnowledgeRecord {
    fn validate(&self) -> Result<(), String> {
        if [&self.id, &self.source, &self.principle, &self.rationale]
            .iter()
            .any(|s| s.trim().is_empty())
            || self.counterexamples.is_empty()
            || self.counterexamples.iter().any(|s| s.trim().is_empty())
            || self.conditions.is_empty()
            || !self.proposal.log_weight.is_finite()
            || self.proposal.log_weight.abs() > std::f64::consts::LN_2
        {
            return Err("knowledge needs source, rationale, conditions, counterexamples and bounded candidate weights".into());
        }
        for c in &self.conditions {
            let valid = match c {
                Condition::Street { street } => *street <= 3,
                Condition::Position { seats } => !seats.is_empty() && seats.iter().all(|&p| p <= 7),
                Condition::LivePlayers { min, max } => *min >= 2 && *max <= 8 && min <= max,
                Condition::Spr { min, max } => {
                    min.is_finite() && max.is_finite() && *min >= 0. && min <= max
                }
            };
            if !valid {
                return Err("invalid executable knowledge condition".into());
            }
        }
        Ok(())
    }
    fn matches(&self, q: &KnowledgeContext) -> bool {
        self.conditions.iter().all(|c| match c {
            Condition::Street { street } => q.street == *street,
            Condition::Position { seats } => seats.contains(&q.position),
            Condition::LivePlayers { min, max } => (*min..=*max).contains(&q.live),
            Condition::Spr { min, max } => (*min..=*max).contains(&q.spr),
        })
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LearningStore {
    version: u32,
    observations: BTreeMap<String, Observation>,
    knowledge: BTreeMap<String, KnowledgeRecord>,
}
impl Default for LearningStore {
    fn default() -> Self {
        Self {
            version: 1,
            observations: BTreeMap::new(),
            knowledge: BTreeMap::new(),
        }
    }
}
impl LearningStore {
    pub(crate) fn observations(&self) -> impl Iterator<Item = &Observation> {
        self.observations.values()
    }

    pub fn observe(&mut self, o: Observation) -> Result<bool, String> {
        o.validate()?;
        if let Some(old) = self.observations.get(&o.id) {
            if old == &o {
                return Ok(false);
            }
            return Err("an existing observation id cannot be changed".into());
        }
        self.observations.insert(o.id.clone(), o);
        Ok(true)
    }
    pub fn profile(
        &self,
        player: &str,
        street: u8,
        position: u8,
        context: &str,
    ) -> Result<PlayerProfile, String> {
        validate_context(street, position, context)?;
        let mut own = [0u64; 4];
        let mut pool = [0u64; 4];
        for o in self
            .observations
            .values()
            .filter(|o| o.street == street && o.position == position && o.context == context)
        {
            if o.player == player {
                own[o.action.index()] += 1;
            } else {
                pool[o.action.index()] += 1;
            }
        }
        let allowed = if context == "checked-to" {
            [false, true, false, true]
        } else {
            [true, false, true, true]
        };
        let total_pool =
            pool.iter().sum::<u64>() as f64 + allowed.iter().filter(|&&a| a).count() as f64;
        // Leave this player's facts out of the population prior, preventing
        // the same observations from being counted twice.
        let alpha: [f64; 4] = std::array::from_fn(|i| {
            if allowed[i] {
                8. * (pool[i] as f64 + 1.) / total_pool + own[i] as f64
            } else {
                0.
            }
        });
        let total = alpha.iter().sum::<f64>();
        Ok(PlayerProfile{player:player.into(),street,position,context:context.into(),
            observed:own,pool_observed_excluding_player:pool,samples:own.iter().sum(),
            inferred_probabilities:alpha.map(|a|a/total),
            inferred_standard_deviations:alpha.map(|a|(a*(total-a)/(total*total*(total+1.))).sqrt()),
            action_order:["fold","check","call","raise"],
            interpretation:"Empirical-Bayes Dirichlet action posterior in this scope, conditional on a fixed pool prior; not a hand range or a certain player label"})
    }
    pub fn add_knowledge(&mut self, k: KnowledgeRecord) -> Result<(), String> {
        k.validate()?;
        if self.knowledge.contains_key(&k.id) {
            return Err("knowledge ids are immutable; use a new revision id".into());
        }
        self.knowledge.insert(k.id.clone(), k);
        Ok(())
    }
    pub fn candidate_advice(&self, q: &KnowledgeContext) -> Result<Vec<CandidateAdvice>, String> {
        if q.street > 3
            || q.position > 7
            || !(2..=8).contains(&q.live)
            || !q.spr.is_finite()
            || q.spr < 0.
        {
            return Err("invalid knowledge query context".into());
        }
        Ok(self
            .knowledge
            .values()
            .filter(|k| k.matches(q))
            .map(|k| CandidateAdvice {
                record_id: k.id.clone(),
                source: k.source.clone(),
                rationale: k.rationale.clone(),
                proposal: k.proposal.clone(),
                status: "hypothesis-awaiting-independent-validation",
            })
            .collect())
    }
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos();
        let temp = path.with_extension(format!("{}.{}.tmp", std::process::id(), nonce));
        let result = (|| {
            use std::io::Write;
            let f = std::fs::OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&temp)
                .map_err(|e| e.to_string())?;
            let mut w = std::io::BufWriter::new(f);
            serde_json::to_writer_pretty(&mut w, self).map_err(|e| e.to_string())?;
            w.flush().map_err(|e| e.to_string())?;
            if w.get_ref().metadata().map_err(|e| e.to_string())?.len() > 64 * 1024 * 1024 {
                return Err("learning store exceeds 64MB; previous store retained".into());
            }
            w.get_ref().sync_all().map_err(|e| e.to_string())?;
            drop(w);
            std::fs::rename(&temp, path).map_err(|e| e.to_string())
        })();
        if temp.exists() {
            let _ = std::fs::remove_file(temp);
        }
        result
    }
    pub fn load(path: &Path) -> Result<Self, String> {
        let f = std::fs::File::open(path).map_err(|e| e.to_string())?;
        if f.metadata().map_err(|e| e.to_string())?.len() > 64 * 1024 * 1024 {
            return Err("learning store exceeds 64MB".into());
        }
        let data: Self =
            serde_json::from_reader(std::io::BufReader::new(f)).map_err(|e| e.to_string())?;
        if data.version != 1 {
            return Err("unsupported learning store version".into());
        }
        for (id, o) in &data.observations {
            o.validate()?;
            if id != &o.id {
                return Err("observation id mismatch".into());
            }
        }
        for (id, k) in &data.knowledge {
            k.validate()?;
            if id != &k.id {
                return Err("knowledge id mismatch".into());
            }
        }
        Ok(data)
    }
}

/// Compile applicable hypotheses to an experimental distribution. This does
/// not mark them validated and must be evaluated as a separate candidate.
pub fn candidate_distribution(
    actions: &[crate::abstraction::AbsAction],
    base: &[f64],
    advice: &[CandidateAdvice],
) -> Result<Vec<f64>, String> {
    use crate::abstraction::AbsAction;
    if actions.len() != base.len()
        || base.is_empty()
        || base.iter().any(|p| !p.is_finite() || *p < 0.)
    {
        return Err("invalid baseline action distribution".into());
    }
    let mut weights = base.to_vec();
    for a in advice {
        if !a.proposal.log_weight.is_finite()
            || a.proposal.log_weight.abs() > std::f64::consts::LN_2
        {
            return Err("invalid candidate weight".into());
        }
        for (action, p) in actions.iter().zip(&mut weights) {
            if matches!(
                (a.proposal.family, action),
                (ActionFamily::Fold, AbsAction::Fold)
                    | (ActionFamily::CheckCall, AbsAction::CheckCall)
                    | (ActionFamily::Raise, AbsAction::Bet(_) | AbsAction::AllIn)
            ) {
                *p *= a.proposal.log_weight.exp();
            }
        }
    }
    let sum: f64 = weights.iter().sum();
    if !sum.is_finite() || sum <= 0. {
        return Err("candidate has no finite probability mass".into());
    }
    Ok(weights.into_iter().map(|p| p / sum).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn oversized_save_preserves_the_readable_store() {
        let path = std::env::temp_dir().join(format!("learning-size-{}.json", std::process::id()));
        LearningStore::default().save(&path).unwrap();
        let before = std::fs::read(&path).unwrap();
        let mut s = LearningStore::default();
        let mut o = observation("large");
        o.source = "x".repeat(64 * 1024 * 1024);
        s.observe(o).unwrap();
        assert!(s.save(&path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), before);
        std::fs::remove_file(path).unwrap();
    }
    fn observation(id: &str) -> Observation {
        Observation {
            id: id.into(),
            player: "villain".into(),
            street: 0,
            position: 7,
            context: "facing-open".into(),
            action: ObservedAction::Call,
            source: "hand-history:1".into(),
            revealed_hole: Some([48, 9]),
        }
    }
    #[test]
    fn facts_are_immutable_deduplicated_and_context_specific() {
        let mut s = LearningStore::default();
        let o = observation("h1:7:0");
        assert!(s.observe(o.clone()).unwrap());
        assert!(!s.observe(o.clone()).unwrap());
        let mut changed = o;
        changed.action = ObservedAction::Raise;
        assert!(s.observe(changed).is_err());
        let p = s.profile("villain", 0, 7, "facing-open").unwrap();
        assert_eq!(p.observed, [0, 0, 1, 0]);
        assert_eq!(p.samples, 1);
        assert_eq!(
            p.inferred_probabilities[1], 0.,
            "a facing-open profile must not infer a check"
        );
        assert!(p.inferred_probabilities[2] < 0.5);
        assert_eq!(s.profile("villain", 1, 7, "facing-bet").unwrap().samples, 0);
        assert_eq!(
            s.profile("villain", 0, 0, "facing-open").unwrap().samples,
            0
        );
        let mut impossible = observation("bad");
        impossible.street = 3;
        assert!(s.observe(impossible).is_err());
    }
    #[test]
    fn knowledge_is_executable_candidate_advice_with_provenance_and_boundaries() {
        let mut s = LearningStore::default();
        let record = KnowledgeRecord {
            id: "principle-1".into(),
            source: "user-supplied:chapter-2".into(),
            principle: "Test a small value-sizing adjustment".into(),
            rationale: "A hypothesis requiring paired validation".into(),
            counterexamples: vec!["Does not apply to a multiway pot".into()],
            conditions: vec![
                Condition::Street { street: 1 },
                Condition::LivePlayers { min: 2, max: 2 },
                Condition::Spr { min: 1., max: 4. },
            ],
            proposal: Proposal {
                family: ActionFamily::Raise,
                log_weight: 0.15,
            },
        };
        s.add_knowledge(record).unwrap();
        let q = KnowledgeContext {
            street: 1,
            position: 0,
            live: 2,
            spr: 2.,
        };
        let a = s.candidate_advice(&q).unwrap();
        assert_eq!(a.len(), 1);
        assert_eq!(a[0].status, "hypothesis-awaiting-independent-validation");
        let probabilities = candidate_distribution(
            &[
                crate::abstraction::AbsAction::CheckCall,
                crate::abstraction::AbsAction::AllIn,
            ],
            &[0.5, 0.5],
            &a,
        )
        .unwrap();
        assert!(probabilities[1] > 0.5);
        assert!((probabilities.iter().sum::<f64>() - 1.).abs() < 1e-12);
        assert!(s
            .candidate_advice(&KnowledgeContext { live: 3, ..q })
            .unwrap()
            .is_empty());
        assert!(s
            .candidate_advice(&KnowledgeContext { spr: 8., ..q })
            .unwrap()
            .is_empty());
        let path = std::env::temp_dir().join(format!("learning-store-{}.json", std::process::id()));
        s.save(&path).unwrap();
        let loaded = LearningStore::load(&path).unwrap();
        assert_eq!(loaded.candidate_advice(&q).unwrap().len(), 1);
        std::fs::remove_file(path).unwrap();
    }
}
