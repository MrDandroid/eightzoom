//! Four-way paired evaluation. Decision traces differ only after an action.
use super::*;
use model::{Model, Route, Student};

const NAME: [&str; 4] = ["v1", "teacher", "student-a", "student-b"];
const PAIR_NAMES: [&str; 5] = [
    "teacher_minus_v1",
    "a_minus_v1",
    "b_minus_v1",
    "a_minus_teacher",
    "b_minus_teacher",
];
const PAIRS: [(usize, usize); 5] = [(1, 0), (2, 0), (3, 0), (2, 1), (3, 1)];
const SPAN: u32 = 12;
const MIN_DEALS: u32 = 1200;
const NONINFERIOR_BB100: f64 = 5.0;
const SUBGROUP_LOSS_BB100: f64 = 15.0;
const CVAR_LOSS_BB: f64 = 2.0;
const SINGLE_HAND_LOSS_BB: f64 = 25.0;

#[derive(Default, Clone, Copy)]
struct Moment {
    n: u32,
    mean: f64,
    m2: f64,
}
impl Moment {
    fn add(&mut self, value: f64) {
        self.n += 1;
        let old = value - self.mean;
        self.mean += old / f64::from(self.n);
        self.m2 += old * (value - self.mean);
    }
    fn variance(self) -> f64 {
        self.m2 / (f64::from(self.n) * f64::from(self.n - 1))
    }
}

#[derive(Clone, Copy, Default)]
struct Totals {
    policies: [Moment; 4],
    pairs: [Moment; 5],
}

impl Totals {
    fn add(&mut self, values: [f64; 4]) {
        for i in 0..4 {
            self.policies[i].add(values[i]);
        }
        for (i, (left, right)) in PAIRS.into_iter().enumerate() {
            self.pairs[i].add(values[left] - values[right]);
        }
    }
}

#[derive(Clone, Copy, Serialize)]
pub(super) struct Interval {
    mean: f64,
    lower95: f64,
    upper95: f64,
}

#[derive(Serialize)]
struct Metrics {
    bb100: [f64; 4],
    paired: [Interval; 5],
    independent_clusters: u64,
}

fn measurements(cells: impl IntoIterator<Item = Totals>) -> Option<Metrics> {
    let valid: Vec<_> = cells.into_iter().filter(|m| m.pairs[0].n >= 2).collect();
    if valid.is_empty() {
        return None;
    }
    let scale = 100. / valid.len() as f64;
    let bb100 =
        std::array::from_fn(|i| scale * valid.iter().map(|v| v.policies[i].mean).sum::<f64>());
    let paired = std::array::from_fn(|i| {
        let mean = scale * valid.iter().map(|v| v.pairs[i].mean).sum::<f64>();
        let half = 1.96
            * scale
            * valid
                .iter()
                .map(|v| v.pairs[i].variance())
                .sum::<f64>()
                .sqrt();
        Interval {
            mean,
            lower95: mean - half,
            upper95: mean + half,
        }
    });
    Some(Metrics {
        bb100,
        paired,
        independent_clusters: valid.iter().map(|c| u64::from(c.pairs[0].n)).sum(),
    })
}

#[derive(Default)]
struct Cell {
    total: Totals,
    street: [Totals; 4],
    switch: [[Moment; 2]; 4],
}

#[derive(Default)]
struct Counters {
    decisions: [[u64; 4]; 4],
    chosen: [[u64; 4]; 4],
    routes: [[[u64; 6]; 4]; 2],
}

impl Counters {
    fn merge(&mut self, other: &Self) {
        for i in 0..4 {
            for j in 0..4 {
                self.decisions[i][j] += other.decisions[i][j];
                self.chosen[i][j] += other.chosen[i][j];
            }
        }
        for i in 0..2 {
            for s in 0..4 {
                for r in 0..6 {
                    self.routes[i][s][r] += other.routes[i][s][r];
                }
            }
        }
    }
}

struct Runout {
    utilities: [i64; 4],
    teacher_street_mask: u8,
}

trait MatchPopulation: Sync {
    fn act(&self, hand: &Hand, pool: usize, key: u64) -> PlayerAction;
    fn prior(&self, pool: usize) -> opponents::Profile;
}

impl MatchPopulation for data::Population {
    fn act(&self, hand: &Hand, pool: usize, key: u64) -> PlayerAction {
        self.action(hand, pool, key)
    }
    fn prior(&self, pool: usize) -> opponents::Profile {
        self.initial[pool].clone()
    }
}

impl MatchPopulation for audit_behavior::Population {
    fn act(&self, hand: &Hand, pool: usize, key: u64) -> PlayerAction {
        self.action(hand, pool, key)
    }
    fn prior(&self, pool: usize) -> opponents::Profile {
        self.profile(pool)
    }
}

struct Match<'a> {
    teacher: &'a Teacher<'a>,
    model: &'a Model,
    population: &'a dyn MatchPopulation,
    audit_candidate: Option<&'a Model>,
    pool: usize,
    stacks: [u32; 8],
    dense_switch: bool,
}

impl Match<'_> {
    fn game(
        &self,
        mut hand: Hand,
        hero: usize,
        variant: usize,
        seed: u64,
        profile: &mut opponents::Profile,
        totals: &mut Counters,
        switch_street: Option<usize>,
        track_eligible: bool,
    ) -> Result<(i64, u8, u8), String> {
        let mut hist = league::PublicHistory::default();
        let mut ordinals = Ordinals::default();
        let mut recorded = opponents::Counts::default();
        let mut reach = 0;
        let mut eligible = 0;
        while !hand.is_terminal() {
            let actor = hand.to_act();
            let key = decision_seed(&hand, &mut ordinals, seed);
            let action = if actor == hero {
                let street = hand.street() as usize;
                reach |= 1 << street;
                let base = self.teacher.planner.base(&hand);
                if track_eligible && (self.teacher.gate(&hand, profile, base)
                    || self.audit_candidate.is_some_and(|m|m.permits_independent_context(&hand,profile)
                        && if m.has_sizing() {sizing::eligible(&hand)} else {self.teacher.planner.accepts(&hand,base)})) {
                    eligible |= 1 << street;
                }
                let acted_variant = if switch_street.is_some_and(|s| s != street) {
                    1
                } else {
                    variant
                };
                let selected = match acted_variant {
                    0 => base,
                    1 => profile.action(&self.teacher.planner, &hand, &hist, key, base),
                    i => {
                        let (model, student) = match (i, self.audit_candidate) {
                            (3, Some(candidate)) => (candidate, Student::B),
                            (2, None) => (self.model, Student::A),
                            _ => (self.model, Student::B),
                        };
                        let choice = model.choose(student, self.teacher, &hand, &hist, profile, base);
                        if switch_street.is_none() {
                            totals.routes[i - 2][street][choice.route as usize] += 1;
                        }
                        choice.action
                    }
                };
                if switch_street.is_none() {
                    totals.decisions[variant][street] += 1;
                    totals.chosen[variant][street] += u64::from(selected != base);
                }
                selected
            } else {
                let action = self.population.act(&hand, self.pool, key);
                recorded.record(&hand, action);
                action
            };
            if (action == PlayerAction::Fold && hand.can_check())
                || matches!(action,PlayerAction::RaiseTo(v) if !hand.raise_bounds().is_some_and(|(lo,hi)|(lo..=hi).contains(&v)))
            {
                return Err(format!(
                    "illegal action from {} on {:?}",
                    NAME[variant],
                    hand.street()
                ));
            }
            hist.record(&hand, action);
            hand.apply(action);
        }
        let payoff = hand.utilities();
        if payoff.iter().sum::<i64>() != -(hand.rake_chips() as i64) {
            return Err("cash settlement failed conservation".into());
        }
        profile.own.merge(&recorded);
        Ok((payoff[hero], reach, eligible))
    }

    fn session(&self, key: u64, index: u32) -> Result<Session, String> {
        let mut result = Session {
            outcomes: Vec::with_capacity(SPAN as usize * 8),
            counters: Counters::default(),
            switches: [[0; 2]; 4],
            switch_hands: [0; 4],
        };
        let mut profiles: Vec<_> = (0..32)
            .map(|_| self.population.prior(self.pool))
            .collect();
        for k in 0..SPAN {
            let deck_seed = scramble(key ^ u64::from(index * SPAN + k));
            let start = initial(deck_seed, self.stacks, self.teacher.fees);
            let seed = league::policy_seed(deck_seed);
            for hero in 0..8 {
                let mut values = [0; 4];
                let mut teacher_street_mask = 0;
                let sample_switch = self.dense_switch || k % 4 == 0;
                let offset = if self.dense_switch { k } else { k / 4 };
                let switch_street = (index as usize + offset as usize + hero) % 4;
                let teacher_before = sample_switch.then(|| profiles[hero * 4 + 1].clone());
                for i in 0..4 {
                    let (v, reach, eligible) = self.game(
                        start.clone(),
                        hero,
                        i,
                        seed,
                        &mut profiles[hero * 4 + i],
                        &mut result.counters,
                        None,
                        sample_switch && i == 1,
                    )?;
                    values[i] = v;
                    if i == 1 {
                        teacher_street_mask = reach;
                        if let Some(before) = &teacher_before {
                            result.switch_hands[switch_street] += 1;
                            if eligible & (1 << switch_street) != 0 {
                                for student in 0..2 {
                                    let (switched, _, _) = self.game(
                                        start.clone(),
                                        hero,
                                        student + 2,
                                        seed,
                                        &mut before.clone(),
                                        &mut result.counters,
                                        Some(switch_street),
                                        false,
                                    )?;
                                    result.switches[switch_street][student] += switched - v;
                                }
                            }
                        }
                    }
                }
                result.outcomes.push(Runout {
                    utilities: values,
                    teacher_street_mask,
                });
            }
        }
        Ok(result)
    }
}

struct Session {
    outcomes: Vec<Runout>,
    counters: Counters,
    switches: [[i64; 2]; 4],
    switch_hands: [u32; 4],
}

fn switching_interval(all: &[Cell], s: usize, m: usize) -> Interval {
    let scale = 100.0 / all.len() as f64;
    let mean = all.iter().map(|c| c.switch[s][m].mean).sum::<f64>() * scale;
    let half = all
        .iter()
        .map(|c| c.switch[s][m].variance())
        .sum::<f64>()
        .sqrt()
        * scale
        * 1.96;
    Interval {
        mean,
        lower95: mean - half,
        upper95: mean + half,
    }
}

fn profiles(split: Split) -> Vec<(&'static str, [u32; 8])> {
    let mut list: Vec<_> = [50, 75, 100, 150, 200, 250, 300]
        .into_iter()
        .zip(["50BB", "75BB", "100BB", "150BB", "200BB", "250BB", "300BB"])
        .map(|(n, name)| (name, [n * BB; 8]))
        .collect();
    list.extend(
        ["mixed-1", "mixed-2", "mixed-3", "mixed-4"]
            .into_iter()
            .zip(crate::universal_eval::profiles(split)),
    );
    list
}

#[derive(Serialize)]
struct Risk {
    worst_hand_bb: f64,
    cvar10_bb: f64,
    terminal_hands: usize,
}

fn risk(mut values: Vec<i64>) -> Risk {
    let n = values.len();
    let tail = n.div_ceil(10);
    values.sort_unstable();
    let factor = f64::from(BB);
    Risk {
        worst_hand_bb: values[0] as f64 / factor,
        cvar10_bb: values[..tail].iter().sum::<i64>() as f64 / (tail as f64 * factor),
        terminal_hands: n,
    }
}

pub(super) const AUDIT_DEVELOPMENT_DOMAIN: u64 = 0x8fa4_7621_35bc_9d03;
pub(super) const AUDIT_FINAL_DOMAIN: u64 = 0xd02f_5a91_87e3_4c16;
pub(super) const SIZE_DEV_DOMAIN: u64 = 0xdbbe_0591_63ef_2dc4;
pub(super) const SIZE_FINAL_DOMAIN: u64 = 0x96ab_75c1_2ff0_d834;

pub(super) fn evaluate_audit(
    teacher: &Teacher<'_>, original: &Model, candidate: &Model,
    original_sha: [u8; 32], candidate_sha: [u8; 32], split: Split, deals: u32,
    performance: Option<&serde_json::Value>,
) -> Result<serde_json::Value, String> {
    if deals % (SPAN * 3) != 0 || deals < SPAN * 6 {
        return Err("audit deals must be divisible by 36 and include at least two clusters per market".into());
    }
    let domain = match (candidate.has_sizing(),split) {
        (true,Split::Final) => SIZE_FINAL_DOMAIN,
        (true,Split::Calibration) => SIZE_DEV_DOMAIN,
        (false,Split::Final) => AUDIT_FINAL_DOMAIN,
        (false,Split::Calibration) => AUDIT_DEVELOPMENT_DOMAIN,
    };
    let seeds: [u64; 3] = std::array::from_fn(|i| scramble(domain ^ 0x85d1_2217_e56a_1bc4 ^ i as u64));
    let markets = seeds.map(|seed| audit_behavior::Population::new(seed, teacher.fees));
    let names = audit_behavior::POOLS;
    let lineups = profiles(split);
    let start = Instant::now();
    let mut all = Vec::new();
    let mut by_family: [Vec<Totals>; 3] = Default::default();
    let mut by_position: [Vec<Totals>; 8] = Default::default();
    let mut candidate_vs_original = Vec::new();
    let mut tails: [Vec<i64>; 4] = Default::default();
    let mut counters = Counters::default();
    for (lineup, (name, stacks)) in lineups.iter().enumerate() {
        for (pool, opp) in names.iter().enumerate() {
            let key = domain ^ ((lineup as u64) << 44) ^ ((pool as u64) << 37);
            let sessions: Vec<_> = (0..deals / SPAN).into_par_iter().map(|idx| Match {
                teacher, model: original, population: &markets[idx as usize % 3],
                audit_candidate: Some(candidate), pool, stacks: *stacks, dense_switch: true,
            }.session(key, idx)).collect::<Result<_, _>>()?;
            let mut cell = Cell::default();
            let mut family = [Totals::default(); 3];
            let mut position = [Totals::default(); 8];
            let mut old_new = Moment::default();
            for (sample_index, sample) in sessions.into_iter().enumerate() {
                counters.merge(&sample.counters);
                for street in 0..4 {
                    for student in 0..2 {
                        cell.switch[street][student].add(sample.switches[street][student] as f64 /
                            f64::from(sample.switch_hands[street] * BB));
                    }
                }
                let mut sum = [0i64; 4];
                let mut positions = [[0i64; 4]; 8];
                for (i, runout) in sample.outcomes.iter().enumerate() {
                    for (arm, value) in runout.utilities.into_iter().enumerate() {
                        tails[arm].push(value);
                        sum[arm] += value;
                        positions[i % 8][arm] += value;
                    }
                }
                let values = sum.map(|payoff| payoff as f64 / f64::from(SPAN * 8 * BB));
                cell.total.add(values);
                family[sample_index % 3].add(values);
                old_new.add(values[3] - values[2]);
                for (total, values) in position.iter_mut().zip(positions) {
                    total.add(values.map(|v| v as f64 / f64::from(SPAN * BB)));
                }
            }
            all.push(cell);
            candidate_vs_original.push(old_new);
            for (slots, total) in by_family.iter_mut().zip(family) { slots.push(total); }
            for (slots, total) in by_position.iter_mut().zip(position) { slots.push(total); }
            eprintln!("Teacher audit {split:?}, {name}, {opp}, {:.1}s", start.elapsed().as_secs_f64());
        }
    }
    let overall = measurements(all.iter().map(|c| c.total)).unwrap();
    let by_pool: Vec<_> = (0..names.len()).map(|p|
        measurements(all.iter().skip(p).step_by(names.len()).map(|c| c.total)).unwrap()).collect();
    let by_stack: Vec<_> = all.chunks_exact(names.len()).map(|row|
        measurements(row.iter().map(|c| c.total)).unwrap()).collect();
    let by_family: Vec<_> = by_family.into_iter().map(|m| measurements(m).unwrap()).collect();
    let by_position: Vec<_> = by_position.into_iter().map(|m| measurements(m).unwrap()).collect();
    let diverse = measurements(all.iter().enumerate().filter(|(i,_)| i % names.len()!=2)
        .map(|(_, c)|c.total)).unwrap();
    let street_switch: [[Interval; 2]; 4] =
        std::array::from_fn(|s| std::array::from_fn(|arm| switching_interval(&all, s, arm)));
    let scale = 100. / all.len() as f64;
    let gain = candidate_vs_original.iter().map(|v| v.mean).sum::<f64>() * scale;
    let half = 1.96 * candidate_vs_original.iter().map(|v| v.variance()).sum::<f64>().sqrt() * scale;
    let new_old = Interval { mean: gain, lower95: gain-half, upper95: gain+half };
    let end_risk = tails.map(risk);
    let perf = performance.map(|p| performance_gate(teacher, candidate_sha, p, 1));
    let teacher_perf = overall.paired[0];
    let candidate_perf = [overall.paired[2], diverse.paired[2], overall.paired[4], new_old];
    let subgroup: Vec<Interval> = by_pool.iter().chain(&by_stack).chain(&by_family)
        .map(|m|m.paired[4]).chain(street_switch.iter().map(|s|s[1])).collect();
    let risk_ok = [1,2].into_iter().all(|i|end_risk[3].cvar10_bb >= end_risk[i].cvar10_bb-CVAR_LOSS_BB
        && end_risk[3].worst_hand_bb >= end_risk[i].worst_hand_bb-SINGLE_HAND_LOSS_BB);
    let bounds = [0., 0., -NONINFERIOR_BB100, -NONINFERIOR_BB100];
    let major_regressions = subgroup.iter().filter(|g|g.upper95 < -SUBGROUP_LOSS_BB100).count();
    let inconclusive_subgroups = subgroup.iter().filter(|g|g.lower95 <= -SUBGROUP_LOSS_BB100).count();
    let pass = split == Split::Final && deals >= MIN_DEALS && perf == Some(true) && risk_ok
        && candidate_perf.iter().zip(bounds).all(|(a,b)|a.lower95>b) && inconclusive_subgroups==0;
    let fail = perf == Some(false) || !risk_ok || major_regressions>0
        || candidate_perf.iter().zip(bounds).any(|(a,b)|a.upper95<b);
    let mut report = serde_json::json!({
        "format":"zoom8-teacher-audit-matches-v1","split":split,"deck_domain":format!("{domain:016x}"),
        "hero_policy_order":["v1","teacher","original-student-b","audit-student-b"],
        "pair_order":["teacher-minus-v1","original-minus-v1","candidate-minus-v1","original-minus-teacher","candidate-minus-teacher"],
        "teacher_sha256":hex(&teacher.champion_hash),"anchor_sha256":hex(&teacher.anchor_hash),
        "original_sha256":hex(&original_sha), "candidate_sha256":hex(&candidate_sha), "fees":teacher.fees,
        "pools":names,"market_seeds":seeds,"market_parameters":markets.iter().map(|m|m.parameters()).collect::<Vec<_>>(),
        "stack_profiles":lineups,"deals_per_cell":deals,"deck_count":u64::from(deals)*all.len() as u64,
        "main_hand_replays":u64::from(deals)*all.len() as u64*32,"illegal":0,
        "overall":overall,"excluding_loose_passive":diverse,"candidate_minus_original":new_old,"by_pool":by_pool,
        "by_stack":by_stack,"by_position_btn_first":by_position,"by_market":by_family,
        "street_switch_minus_teacher":street_switch,"whole_hand_terminal_risk":end_risk
    });
    let gates = serde_json::json!({
        "decisions_by_street":counters.decisions,"changed_by_street":counters.chosen,
        "routes":counters.routes,"route_names":Route::LABELS,"elapsed_seconds":start.elapsed().as_secs_f64(),
        "performance_pass":perf,"major_subgroup_regressions":major_regressions,"inconclusive_subgroups":inconclusive_subgroups,
        "risk_pass":risk_ok,"teacher_vs_v1_positive":teacher_perf.lower95>0.,
        "candidate_match_gate":if fail {"FAIL"} else if pass {"PASS"} else {"INCONCLUSIVE"},
        "matched_gate_limits":{"noninferiority_bb100":NONINFERIOR_BB100,"max_subgroup_loss_bb100":SUBGROUP_LOSS_BB100,
            "max_cvar_loss_bb":CVAR_LOSS_BB,"max_single_hand_loss_bb":SINGLE_HAND_LOSS_BB},
        "gate_scope":"paired full-hand strategy evidence; combine with independent exact math and state reliability audit"
    });
    report.as_object_mut().unwrap().extend(gates.as_object().unwrap().clone());
    Ok(report)
}

pub(super) fn evaluate(
    teacher: &Teacher<'_>,
    model: &Model,
    sha: [u8; 32],
    split: Split,
    deals: u32,
    performance: Option<&serde_json::Value>,
    replication: bool,
) -> Result<serde_json::Value, String> {
    if deals % SPAN != 0 || deals < 2 * SPAN {
        return Err(format!(
            "deals must be divisible by {SPAN} and provide two clusters per cell"
        ));
    }
    if replication && split != Split::Final {
        return Err("replication requires the final split".into());
    }
    let domain = if replication {
        0x7195_f126_ef6d_ba84
    } else if split == Split::Calibration {
        0xb3c7_d1a9_6229_cbfe
    } else {
        0x4538_1cd6_159d_ef77
    };
    let markets: Vec<_> = (0..if replication { 4 } else { 1 })
        .map(|i| data::Population::with_lineup(
            league::policy_seed(domain ^ 0xdd1c_a885_9a2d_1d80 ^ i),
            teacher.fees,
            split == Split::Final,
        ))
        .collect();
    let lineups = profiles(split);
    let mut all = Vec::new();
    let mut tails: [Vec<i64>; 4] = Default::default();
    let mut counters = Counters::default();
    let begin = Instant::now();
    let cpu = cpu_us();
    for (lineup, (name, stacks)) in lineups.iter().enumerate() {
        for (pool, style) in data::POOLS.iter().enumerate() {
            let key = domain ^ ((lineup as u64) << 44) ^ ((pool as u64) << 37);
            let sampled: Vec<_> = (0..deals / SPAN)
                .into_par_iter()
                .map(|idx| Match {
                    teacher,
                    model,
                    population: &markets[idx as usize % markets.len()],
                    audit_candidate: None,
                    pool,
                    stacks: *stacks,
                    dense_switch: replication,
                }.session(key, idx))
                .collect::<Result<_, _>>()?;
            let mut cell = Cell::default();
            for sample in sampled {
                counters.merge(&sample.counters);
                for street in 0..4 {
                    for student in 0..2 {
                        cell.switch[street][student].add(
                            sample.switches[street][student] as f64
                                / f64::from(sample.switch_hands[street] * BB),
                        );
                    }
                }
                let mut sum = [0i64; 4];
                let mut street = [[0i64; 4]; 4];
                let mut seen = [0u32; 4];
                for pair in sample.outcomes {
                    for i in 0..4 {
                        tails[i].push(pair.utilities[i]);
                        sum[i] += pair.utilities[i];
                    }
                    for s in 0..4 {
                        if pair.teacher_street_mask & (1 << s) != 0 {
                            seen[s] += 1;
                            for i in 0..4 {
                                street[s][i] += pair.utilities[i];
                            }
                        }
                    }
                }
                cell.total
                    .add(sum.map(|v| v as f64 / f64::from(BB * 8 * SPAN)));
                for s in 0..4 {
                    if seen[s] > 0 {
                        cell.street[s].add(street[s].map(|v| v as f64 / f64::from(BB * seen[s])));
                    }
                }
            }
            all.push(cell);
            eprintln!(
                "{split:?} {name} / {style} {:.1}s",
                begin.elapsed().as_secs_f64()
            );
        }
    }
    let aggregate = measurements(all.iter().map(|c| c.total)).unwrap();
    let by_pool: Vec<_> = (0..data::POOLS.len())
        .map(|i| {
            measurements(
                all.iter()
                    .skip(i)
                    .step_by(data::POOLS.len())
                    .map(|c| c.total),
            )
            .unwrap()
        })
        .collect();
    let by_stack: Vec<_> = (0..lineups.len())
        .map(|i| {
            measurements(
                all[i * data::POOLS.len()..(i + 1) * data::POOLS.len()]
                    .iter()
                    .map(|c| c.total),
            )
            .unwrap()
        })
        .collect();
    let by_street: Vec<_> = (0..4)
        .map(|s| measurements(all.iter().map(|c| c.street[s])))
        .collect();
    let street_switch: [[Interval; 2]; 4] =
        std::array::from_fn(|s| std::array::from_fn(|m| switching_interval(&all, s, m)));
    // Remove the loose-passive population for the second superiority check.
    let diverse = measurements(
        all.iter()
            .enumerate()
            .filter(|(i, _)| i % data::POOLS.len() != 2)
            .map(|(_, c)| c.total),
    )
    .unwrap();
    let risks = tails.map(risk);
    let sha_hex = hex(&sha);
    let elapsed = begin.elapsed().as_secs_f64();
    let gates: Vec<_> = [0, 1]
        .into_iter()
        .map(|s| {
            let p = aggregate.paired[1 + s];
            let t = aggregate.paired[3 + s];
            let without_loose = diverse.paired[1 + s];
            let worse_group = by_pool
                .iter()
                .chain(&by_stack)
                .any(|m| m.paired[3 + s].upper95 < -SUBGROUP_LOSS_BB100)
                || street_switch
                    .iter()
                    .any(|m| m[s].upper95 < -SUBGROUP_LOSS_BB100);
            let uncertain_group = by_pool
                .iter()
                .chain(&by_stack)
                .any(|m| m.paired[3 + s].lower95 <= -SUBGROUP_LOSS_BB100)
                || street_switch
                    .iter()
                    .any(|m| m[s].lower95 <= -SUBGROUP_LOSS_BB100);
            let risk_ok = risks[2 + s].cvar10_bb >= risks[1].cvar10_bb - CVAR_LOSS_BB
                && risks[2 + s].worst_hand_bb >= risks[1].worst_hand_bb - SINGLE_HAND_LOSS_BB;
            let predictive = performance.map(|p| performance_gate(teacher, sha, p, s));
            let enough = deals >= MIN_DEALS && by_street.iter().all(|s| s.is_some());
            let failure = p.upper95 <= 0.0
                || without_loose.upper95 <= 0.0
                || t.upper95 < -NONINFERIOR_BB100
                || worse_group
                || !risk_ok
                || predictive == Some(false);
            let positive = p.lower95 > 0.0
                && without_loose.lower95 > 0.0
                && t.lower95 > -NONINFERIOR_BB100
                && !uncertain_group
                && risk_ok
                && predictive == Some(true)
                && enough;
            let status = if failure {
                "FAIL"
            } else if positive
                && split == Split::Final
                && hex(&teacher.champion_hash) == league::CHAMPION_SHA256
                && hex(&teacher.anchor_hash) == crate::zoom8mix::INCUMBENT_SHA256
            {
                "PASS"
            } else {
                "INCONCLUSIVE"
            };
            serde_json::json!({"student":NAME[2+s],"status":status,"superiority":p.lower95>0.,
            "superiority_excluding_loose_passive":without_loose.lower95>0.,
            "noninferiority":t.lower95> -NONINFERIOR_BB100,"subgroup_bound":!uncertain_group,
            "risk_ok":risk_ok,"performance_gate":predictive,"sufficient_sample":enough})
        })
        .collect();
    let fallbacks: Vec<_> = (0..2)
        .map(|i| {
            std::array::from_fn::<_, 4, _>(|s| {
                counters.routes[i][s][..Route::Retained as usize]
                    .iter()
                    .sum::<u64>() as f64
                    / counters.decisions[i + 2][s].max(1) as f64
            })
        })
        .collect();
    let switch_sample = if replication {"on every deck"} else {"on a deterministic quarter of decks"};
    Ok(serde_json::json!({
        "format":"zoom8-fast-compare-v1","model_sha256":sha_hex,"teacher_sha256":hex(&teacher.champion_hash),
        "anchor_sha256":hex(&teacher.anchor_hash),"fees":teacher.fees,"split":split,"deck_domain":format!("{domain:016x}"),
        "deals_per_cell":deals,"combined_deck_count":u64::from(deals)*all.len() as u64, "total_hand_replays":u64::from(deals)*all.len() as u64*32,
        "cluster_deals":SPAN,"policies":NAME,"pairs":PAIR_NAMES,"pools":data::POOLS,"stack_profiles":lineups,
        "mixed_pool_seat_style_ids":markets[0].mixed,
        "opponent_population_count":markets.len(),
        "opponent_population_mixed_seats":markets.iter().map(|m|m.mixed).collect::<Vec<_>>(),
        "overall":aggregate,"excluding_loose_passive":diverse,"by_pool":by_pool,"by_stack":by_stack,"by_street":by_street,
        "street_statistic":"whole-hand paired net conditional on the teacher hero acting on this street; not additive EV",
        "street_switch_student_minus_teacher_bb100":street_switch,
        "street_switch_statistic":format!("{switch_sample}, assign one street per hero rotation; switch only that street and retain the teacher in all other streets; report whole-hand paired net"),
        "whole_hand_terminal_risk":risks,"decisions":counters.decisions,"changed":counters.chosen,
        "fallback_reasons":Route::LABELS,"routes":counters.routes,"fallback_rate_by_street":fallbacks,"illegal":0,
        "noninferiority_margin_bb100":NONINFERIOR_BB100,"major_subgroup_regression_bb100":SUBGROUP_LOSS_BB100,
        "cvar10_loss_limit_bb":CVAR_LOSS_BB,"worst_hand_loss_limit_bb":SINGLE_HAND_LOSS_BB,
        "gates":gates,"wall_seconds":elapsed,"cpu_us_process":cpu.zip(cpu_us()).map(|(a,b)|b-a)
    }))
}

struct Practice<'a> {
    teacher: &'a Teacher<'a>,
    model: &'a Model,
    student: Student,
    population: &'a data::Population,
    pool: usize,
    hero: usize,
    seed: u64,
    action_seed: u64,
    explain: bool,
    profile: opponents::Profile,
    pending: opponents::Counts,
    history: league::PublicHistory,
    ordinals: Ordinals,
}

impl crate::zoom8mix::LocalPolicy for Practice<'_> {
    fn begin_hand(&mut self, index: u64) {
        self.history = league::PublicHistory::default();
        self.ordinals = Ordinals::default();
        self.pending = opponents::Counts::default();
        self.action_seed = league::policy_seed(scramble(self.seed ^ index));
    }

    fn recommend(&mut self, hand: &Hand) -> (PlayerAction, usize) {
        let key = decision_seed(hand, &mut self.ordinals, self.action_seed);
        if hand.to_act() != self.hero {
            return (self.population.action(hand, self.pool, key), 6);
        }
        let base = self.teacher.planner.base(hand);
        let selected = self.model.choose(
            self.student,
            self.teacher,
            hand,
            &self.history,
            &self.profile,
            base,
        );
        if self.explain {
            println!(
                "{}",
                self.model.explain(
                    self.student,
                    self.teacher,
                    hand,
                    &self.history,
                    &self.profile,
                    base,
                    &selected
                )
            );
        }
        (selected.action, selected.route as usize)
    }

    fn observe(&mut self, hand: &Hand, action: PlayerAction) {
        self.history.record(hand, action);
        if hand.to_act() != self.hero {
            self.pending.record(hand, action);
        }
    }

    fn settle(&mut self, _: &Hand) {
        self.profile.own.merge(&self.pending);
    }
}

pub(super) fn play(
    teacher: &Teacher<'_>,
    model: &Model,
    student: Student,
    hands: u64,
    seed: u64,
    pool: usize,
    seat: Option<u8>,
    stacks: Option<[u32; 8]>,
    trace: bool,
    explain: bool,
) -> Result<(), String> {
    let population = data::Population::new(0x1105_a551_7588_60e7, teacher.fees);
    let mut player = Practice {
        teacher,
        model,
        student,
        population: &population,
        pool,
        hero: seat.map_or(0, usize::from),
        seed,
        action_seed: 0,
        explain,
        profile: population.initial[pool].clone(),
        pending: Default::default(),
        history: Default::default(),
        ordinals: Default::default(),
    };
    let mut sources = Route::LABELS.to_vec();
    sources.push("fast-practice-opponent");
    crate::zoom8mix::play_session(
        hands,
        seed,
        stacks,
        seat,
        trace,
        teacher.fees,
        &random_stacks,
        &mut player,
        &sources,
    )
}
