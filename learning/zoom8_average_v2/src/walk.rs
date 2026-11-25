use crate::FrozenPolicy;
use serde::Serialize;
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};
use zoom8_mccfr::{
    game::{abstract_actions, ActionList, Deal, HistKey, State, Street},
    sha_cards::{preflop_class, Rng},
    store::infoset_key,
};

pub(crate) use crate::count_row::CountRow;
pub(crate) type Counts = BTreeMap<u64, CountRow>;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Limits {
    pub max_nodes: u64,
    pub seconds: u64,
}
impl Limits {
    pub fn new(max_nodes: u64, seconds: u64) -> Result<Self, String> {
        if max_nodes == 0
            || seconds == 0
            || Instant::now()
                .checked_add(Duration::from_secs(seconds))
                .is_none()
        {
            return Err("positive representable per-pass budgets required".into());
        }
        Ok(Self { max_nodes, seconds })
    }
}
#[derive(Debug, Serialize)]
pub struct PassReport {
    pub seat: usize,
    pub stream_seed: u64,
    pub hole: [u8; 2],
    pub preflop_class: usize,
    pub nodes: u64,
    pub hero_updates: u64,
    pub missing_rows: u64,
    pub zero_opponent_branches: u64,
    pub status: &'static str,
    pub seconds: f64,
}

fn stream(seed: u64, boundary: u64, seat: usize) -> u64 {
    let mut h = ring::digest::Context::new(&ring::digest::SHA256);
    h.update(b"zoom8-average-v2/own-reach-deal-and-actions");
    h.update(&seed.to_le_bytes());
    h.update(&boundary.to_le_bytes());
    h.update(&[seat as u8]);
    u64::from_le_bytes(h.finish().as_ref()[..8].try_into().unwrap())
}

pub(crate) struct Walk<'a> {
    pub source: &'a FrozenPolicy,
    pub hero: usize,
    pub legacy: bool,
    pub rng: Rng,
    pub deal: Deal,
    pub report: PassReport,
    pub limits: Limits,
    pub deadline: Instant,
    pub counts: &'a mut Counts,
}
impl Walk<'_> {
    pub(crate) fn visit(&mut self, st: State, hist: HistKey) -> Result<(), String> {
        self.visit_path(st, hist, &mut Vec::new())
    }
    fn child(
        &mut self,
        st: State,
        hist: HistKey,
        index: usize,
        path: &mut Vec<u8>,
    ) -> Result<(), String> {
        path.push(u8::try_from(index).map_err(|_| "action index out of range")?);
        let result = self.visit_path(st, hist.pushed(index), path);
        path.pop();
        result
    }
    fn visit_path(&mut self, st: State, hist: HistKey, path: &mut Vec<u8>) -> Result<(), String> {
        if st.is_terminal() || st.is_folded(self.hero) || st.street() != Street::Preflop {
            return Ok(());
        }
        if self.report.nodes >= self.limits.max_nodes {
            self.report.status = "node-limit";
            return Ok(());
        }
        if self.report.nodes % 256 == 0 && Instant::now() >= self.deadline {
            self.report.status = "deadline";
            return Ok(());
        }
        self.report.nodes += 1;
        let actor = st.to_act().ok_or("missing actor")?;
        let [a, b] = self.deal.holes[actor];
        let bucket = preflop_class(a, b) as u8;
        let key = infoset_key(hist.key(), u32::from(bucket));
        let mut list = ActionList::new();
        abstract_actions(&st, &self.source.profile.sizing, &mut list);
        let n = list.len();
        if n == 0 {
            return Err("empty action menu".into());
        }
        let row = self.source.rows.get(&key);
        if let Some(r) = row {
            if r.len() != n {
                return Err("source action shape mismatch".into());
            }
        } else {
            self.report.missing_rows += 1;
            if self.legacy {
                return Ok(());
            }
        }
        let sum: u64 = row.map_or(0, |r| r.iter().map(|v| (*v).max(0) as u64).sum());
        if actor == self.hero {
            // Positive integer weights; use rejection sampling to avoid modulo bias.
            let weight = if sum == 0 { n as u64 } else { sum };
            let threshold = weight.wrapping_neg() % weight;
            let mut draw = self.rng.next_u64();
            while draw < threshold {
                draw = self.rng.next_u64();
            }
            let mut ticket = draw % weight;
            let index = if sum == 0 {
                ticket as usize
            } else {
                row.unwrap()
                    .iter()
                    .position(|&r| {
                        let w = r.max(0) as u64;
                        if ticket < w {
                            true
                        } else {
                            ticket -= w;
                            false
                        }
                    })
                    .ok_or("invalid regret weights")?
            };
            let entry = self.counts.entry(key).or_insert_with(|| CountRow::new(path, bucket, vec![0; n]));
            if entry.history() != path.as_slice() || entry.bucket() != bucket {
                return Err("delta infoset key collision".into());
            }
            if entry.count_len() != n {
                return Err("delta action shape mismatch".into());
            }
            entry.increment(index)?;
            self.report.hero_updates += 1;
            let mut child = st;
            child.apply(list.get(index));
            self.child(child, hist, index, path)
        } else {
            for index in 0..n {
                if sum > 0 && row.unwrap()[index] <= 0 {
                    self.report.zero_opponent_branches += 1;
                    if self.legacy {
                        continue;
                    }
                }
                let mut child = st.clone();
                child.apply(list.get(index));
                self.child(child, hist, index, path)?;
                if self.report.status != "complete" {
                    break;
                }
            }
            Ok(())
        }
    }
}
pub(crate) fn pass(
    source: &FrozenPolicy,
    hero: usize,
    legacy: bool,
    limits: Limits,
    counts: &mut Counts,
) -> Result<PassReport, String> {
    let start = Instant::now();
    let deadline = start
        .checked_add(Duration::from_secs(limits.seconds))
        .ok_or("invalid deadline")?;
    let seed = stream(source.profile.seed, source.boundary, hero);
    let mut rng = Rng::new(seed);
    let deal = Deal::random(&mut rng);
    let hole = deal.holes[hero];
    let report = PassReport {
        seat: hero,
        stream_seed: seed,
        hole,
        preflop_class: preflop_class(hole[0], hole[1]),
        nodes: 0,
        hero_updates: 0,
        missing_rows: 0,
        zero_opponent_branches: 0,
        status: "complete",
        seconds: 0.0,
    };
    let mut walk = Walk {
        source,
        hero,
        legacy,
        limits,
        rng,
        deal,
        report,
        counts,
        deadline,
    };
    walk.visit(State::new(&source.profile.game), HistKey::new())?;
    if walk.report.status == "complete" && Instant::now() >= deadline {
        walk.report.status = "deadline";
    }
    walk.report.seconds = start.elapsed().as_secs_f64();
    Ok(walk.report)
}

#[cfg(all(test, feature = "compact-average"))]
mod compact_tests {
    use super::*;
    #[test]
    fn compact_row_has_single_fat_pointer_footprint() {
        assert_eq!(std::mem::size_of::<CountRow>(), 16);
    }
    #[test]
    fn compact_row_retains_legacy_json_long_history_and_wide_counts() {
        let history: Vec<u8> = (0..=255).collect();
        let counts = vec![0, 255, 256, 65536, u32::MAX as u64 + 1, u64::MAX];
        let json = serde_json::json!({"history":history,"bucket":168,"counts":counts});
        let row: CountRow = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(serde_json::to_value(row).unwrap(), json);
    }
}
