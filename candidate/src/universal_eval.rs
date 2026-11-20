//! Frozen paired-deal evaluation. Eight seat rotations form one observation.
//! A working evaluation pipeline is separate from passing its quality gate.
use crate::abstraction::TOKEN_STREET_SEP;
use crate::cards::fresh_deck;
use crate::cfr::sample_index;
use crate::engine::{Hand, PlayerAction};
use crate::universal::UniversalTrainer;
use crate::zoom8mix::deal;
use crate::zoom8policy::StackPolicy;
use rand::{rngs::SmallRng, seq::SliceRandom, SeedableRng};
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, Serialize)]
pub enum Split {
    Calibration,
    Final,
}

pub fn profiles(split: Split) -> [[u32; 8]; 4] {
    match split {
        Split::Calibration => [
            [10100, 15001, 20100, 30100, 40100, 50100, 59900, 60000],
            [59900, 10100, 45001, 20100, 15001, 55001, 30100, 40100],
            [19901, 20101, 19999, 20001, 25001, 15001, 35001, 55001],
            [50101, 59901, 40101, 55101, 30101, 45101, 20101, 10101],
        ],
        Split::Final => [
            [10001, 18001, 24001, 32001, 42001, 52001, 58001, 59999],
            [58001, 12001, 50001, 22001, 16001, 56001, 36001, 40001],
            [19001, 21001, 19501, 20501, 27001, 17001, 37001, 57001],
            [51001, 59001, 41001, 54001, 31001, 46001, 23001, 11001],
        ],
    }
}

pub enum Reference<'a> {
    Universal(&'a UniversalTrainer),
    Mix(&'a StackPolicy),
    Script,
}

#[derive(Clone, Default)]
struct Moment {
    n: u64,
    mean: f64,
    m2: f64,
}
impl Moment {
    fn add(&mut self, x: f64) {
        self.n += 1;
        let d = x - self.mean;
        self.mean += d / self.n as f64;
        self.m2 += d * (x - self.mean);
    }
    fn variance_of_mean(&self) -> f64 {
        self.m2 / ((self.n - 1) as f64 * self.n as f64)
    }
}
#[derive(Clone, Default)]
struct Cell {
    candidate: Moment,
    reference: Moment,
    paired: Moment,
}

#[derive(Debug, Serialize)]
pub struct Estimate {
    pub candidate_bb100: f64,
    pub reference_bb100: f64,
    pub paired_bb100: f64,
    pub paired_l95: f64,
    pub paired_u95: f64,
}
fn estimate(cells: &[Cell]) -> Estimate {
    let k = cells.len() as f64;
    let paired = cells.iter().map(|c| c.paired.mean).sum::<f64>() * 100. / k;
    let half = 1.96
        * 100.
        * cells
            .iter()
            .map(|c| c.paired.variance_of_mean())
            .sum::<f64>()
            .sqrt()
        / k;
    Estimate {
        candidate_bb100: cells.iter().map(|c| c.candidate.mean).sum::<f64>() * 100. / k,
        reference_bb100: cells.iter().map(|c| c.reference.mean).sum::<f64>() * 100. / k,
        paired_bb100: paired,
        paired_l95: paired - half,
        paired_u95: paired + half,
    }
}

#[derive(Debug, Serialize)]
pub struct EvalReport {
    pub split: Split,
    pub deals_per_cell: u32,
    pub independent_deals: u64,
    pub played_hands: u64,
    pub pool_order: [&'static str; 3],
    pub street_order: [&'static str; 4],
    pub overall: Estimate,
    pub pools: Vec<Estimate>,
    pub position_order: [&'static str; 8],
    pub positions: Vec<Estimate>,
    pub coverage: [[u64; 2]; 4],
    pub promotable: bool,
    pub passes_numeric_gate: bool,
    pub gate_reasons: Vec<String>,
    pub interval_method: &'static str,
}

fn scramble(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn play(
    model: &UniversalTrainer,
    reference: Option<&Reference<'_>>,
    mut h: Hand,
    hero: usize,
    pool: usize,
    seed: u64,
    coverage: &mut [[u64; 2]; 4],
    knowledge: Option<&crate::learning::LearningStore>,
) -> Result<f64, String> {
    let mut hist = Vec::new();
    let mut ordinals = [[0u32; 8]; 4];
    let mut steps = 0;
    while !h.is_terminal() {
        steps += 1;
        if steps > 500 {
            return Err("evaluation hand did not terminate".into());
        }
        let actor = h.to_act();
        let street = h.street();
        let ordinal = &mut ordinals[street as usize][actor];
        let mut rng = SmallRng::seed_from_u64(scramble(
            seed ^ ((actor as u64) << 48) ^ ((street as u64) << 40) ^ u64::from(*ordinal),
        ));
        *ordinal += 1;
        let action = if actor == hero {
            match reference {
                None => {
                    let mut d = model.decide(&h, &hist)?;
                    coverage[street as usize][usize::from(!d.learned)] += 1;
                    if let Some(k) = knowledge {
                        let other = (0..h.num_players())
                            .filter(|&p| p != actor && !h.folded(p))
                            .map(|p| h.stack(p))
                            .max()
                            .unwrap_or(0);
                        let q = crate::learning::KnowledgeContext {
                            street: street as u8,
                            position: ((actor + 8 - h.button()) % 8) as u8,
                            live: h.live_count() as u8,
                            spr: h.stack(actor).min(other) as f64 / h.pot().max(1) as f64,
                        };
                        let advice = k.candidate_advice(&q)?;
                        d.probs =
                            crate::learning::candidate_distribution(&d.actions, &d.probs, &advice)?;
                    }
                    model
                        .abs
                        .concrete(&h, d.actions[sample_index(&d.probs, &mut rng)])
                }
                Some(Reference::Universal(t)) => {
                    let d = t.decide(&h, &hist)?;
                    t.abs
                        .concrete(&h, d.actions[sample_index(&d.probs, &mut rng)])
                }
                Some(Reference::Mix(t)) => t.decide(&h).0,
                Some(Reference::Script) => crate::zoom8bench::frozen_action(&h, 0, actor, &mut rng),
            }
        } else {
            crate::zoom8bench::frozen_action(&h, pool, actor, &mut rng)
        };
        if let PlayerAction::RaiseTo(x) = action {
            if !h
                .raise_bounds()
                .is_some_and(|(lo, hi)| (lo..=hi).contains(&x))
            {
                return Err("evaluation policy proposed an illegal raise".into());
            }
        }
        let encoding = match reference {
            Some(Reference::Universal(t)) => &t.abs,
            _ => &model.abs,
        };
        let token = match action {
            PlayerAction::Fold => 0,
            PlayerAction::CheckCall => 1,
            PlayerAction::RaiseTo(x) => encoding.map_raise(&h, x).token(),
        };
        h.apply(action);
        hist.push(token);
        if !h.is_terminal() && h.street() != street {
            hist.push(TOKEN_STREET_SEP);
        }
    }
    if h.utilities().iter().sum::<i64>() != -(h.rake_chips() as i64) {
        return Err("evaluation settlement conservation failed".into());
    }
    Ok(h.utilities()[hero] as f64 / 200.)
}

pub fn evaluate(
    model: &UniversalTrainer,
    reference: Reference<'_>,
    split: Split,
    deals: u32,
) -> Result<EvalReport, String> {
    evaluate_candidate(model, reference, split, deals, None)
}

pub fn evaluate_candidate(
    model: &UniversalTrainer,
    reference: Reference<'_>,
    split: Split,
    deals: u32,
    knowledge: Option<&crate::learning::LearningStore>,
) -> Result<EvalReport, String> {
    if deals < 2 {
        return Err("at least two independent deals per cell are required".into());
    }
    let mut cells = Vec::new();
    let mut seat_cells: Vec<[Cell; 8]> = Vec::new();
    let mut coverage = [[0; 2]; 4];
    let seed = match split {
        Split::Calibration => 0x4556414c43414c49,
        Split::Final => 0x4556414c46494e41,
    };
    for (profile, stacks) in profiles(split).iter().enumerate() {
        for pool in 0..3 {
            let mut cell = Cell::default();
            let mut seats: [Cell; 8] = std::array::from_fn(|_| Cell::default());
            for d in 0..deals {
                let seed = scramble(
                    seed ^ ((profile as u64) << 32) ^ ((pool as u64) << 24) ^ u64::from(d),
                );
                let mut deck = fresh_deck();
                deck.shuffle(&mut SmallRng::seed_from_u64(seed));
                let h = deal(deck, stacks, &model.config.fees, 0);
                let mut a = 0.;
                let mut b = 0.;
                for hero in 0..8 {
                    let av = play(
                        model,
                        None,
                        h.clone(),
                        hero,
                        pool,
                        seed,
                        &mut coverage,
                        knowledge,
                    )?;
                    let bv = play(
                        model,
                        Some(&reference),
                        h.clone(),
                        hero,
                        pool,
                        seed,
                        &mut [[0; 2]; 4],
                        None,
                    )?;
                    a += av;
                    b += bv;
                    seats[hero].candidate.add(av);
                    seats[hero].reference.add(bv);
                    seats[hero].paired.add(av - bv);
                }
                cell.candidate.add(a / 8.);
                cell.reference.add(b / 8.);
                cell.paired.add((a - b) / 8.);
            }
            cells.push(cell);
            seat_cells.push(seats);
        }
    }
    let overall = estimate(&cells);
    let pools: Vec<_> = (0..3)
        .map(|p| estimate(&cells.iter().skip(p).step_by(3).cloned().collect::<Vec<_>>()))
        .collect();
    let mut reasons = Vec::new();
    if knowledge.is_some() {
        reasons.push(
            "candidate knowledge remains experimental; no validated deployment artifact".into(),
        );
    }
    if split != Split::Final {
        reasons.push("calibration data cannot certify promotion".into());
    }
    if deals < 200 {
        reasons.push("fewer than 200 independent deals per cell".into());
    }
    if coverage.iter().any(|[learned, fallback]| {
        *learned + *fallback == 0 || *learned as f64 / ((*learned + *fallback) as f64) < 0.9
    }) {
        reasons.push("learned coverage below 90% on at least one street".into());
    }
    if overall.paired_l95 <= 0. {
        reasons.push("overall paired lower confidence bound is not positive".into());
    }
    if pools.iter().any(|p| p.paired_l95 <= -5.) {
        reasons.push("a pool's paired lower bound is at most -5 BB/100".into());
    }
    Ok(EvalReport {
        split,
        deals_per_cell: deals,
        independent_deals: u64::from(deals) * 12,
        played_hands: u64::from(deals) * 12 * 16,
        pool_order: ["tight-aggressive", "loose-passive", "mixed"],
        street_order: ["preflop", "flop", "turn", "river"],
        overall,
        pools,
        position_order: ["BTN", "SB", "BB", "UTG", "UTG+1", "LJ", "HJ", "CO"],
        positions: (0..8)
            .map(|p| estimate(&seat_cells.iter().map(|c| c[p].clone()).collect::<Vec<_>>()))
            .collect(),
        coverage,
        promotable: false,
        passes_numeric_gate: reasons.is_empty(),
        gate_reasons: reasons,
        interval_method:
            "paired independent-deck clusters; equal-weight strata; normal 95% approximation",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::universal::{UniversalConfig, UniversalTrainer};
    #[test]
    fn frozen_splits_use_disjoint_fractional_lineups() {
        let a = profiles(Split::Calibration);
        let b = profiles(Split::Final);
        assert!(a.iter().all(|x| !b.contains(x)));
        for s in a.iter().chain(&b) {
            assert!(s.iter().all(|&x| (10000..=60000).contains(&x)));
            assert!(s.iter().any(|x| x % 200 != 0));
        }
    }
    #[test]
    fn identical_policy_pair_has_zero_gain_and_cannot_promote_a_smoke_run() {
        let t = UniversalTrainer::new(UniversalConfig::default()).unwrap();
        let r = evaluate(&t, Reference::Universal(&t), Split::Final, 2).unwrap();
        assert_eq!(r.independent_deals, 24);
        assert_eq!(r.overall.paired_bb100, 0.);
        assert_eq!(r.overall.paired_l95, 0.);
        assert_eq!(r.overall.paired_u95, 0.);
        assert_eq!(r.positions.len(), 8);
        assert!(r
            .positions
            .iter()
            .all(|p| p.paired_l95 == 0. && p.paired_u95 == 0.));
        assert!(!r.promotable);
        assert!(r.coverage.iter().all(|c| c[0] == 0 && c[1] > 0));
    }
}
