use super::*;

const POOLS: [&str; 4] = [
    "tight-aggressive",
    "loose-passive",
    "mixed",
    "guarded-anchor-self-play",
];
type Coverage = [[u64; 5]; 4];

#[derive(Clone, Copy, Default)]
pub(super) struct Moment {
    n: u64,
    mean: f64,
    square: f64,
}

impl Moment {
    pub(super) fn add(&mut self, x: f64) {
        self.n += 1;
        let change = x - self.mean;
        self.mean += change / self.n as f64;
        self.square += change * (x - self.mean);
    }

    fn variance_of_mean(self) -> f64 {
        self.square / (self.n as f64 * (self.n - 1) as f64)
    }
}

#[derive(Default)]
pub(super) struct Cell {
    pub(super) candidate: Moment,
    pub(super) anchor: Moment,
    pub(super) difference: Moment,
    coverage: Coverage,
}

#[derive(Serialize)]
pub(super) struct Estimate {
    candidate_bb100: f64,
    anchor_bb100: f64,
    paired_bb100: f64,
    pub(super) paired_l95: f64,
    paired_u95: f64,
}

pub(super) fn estimate<'a>(cells: impl IntoIterator<Item = &'a Cell>) -> Estimate {
    let (mut count, mut candidate, mut anchor, mut delta, mut variance) = (0, 0.0, 0.0, 0.0, 0.0);
    for cell in cells {
        count += 1;
        candidate += cell.candidate.mean;
        anchor += cell.anchor.mean;
        delta += cell.difference.mean;
        variance += cell.difference.variance_of_mean();
    }
    let scale = 100.0 / f64::from(count);
    let half = scale * 1.96 * variance.sqrt();
    Estimate {
        candidate_bb100: scale * candidate,
        anchor_bb100: scale * anchor,
        paired_bb100: scale * delta,
        paired_l95: scale * delta - half,
        paired_u95: scale * delta + half,
    }
}

#[derive(Serialize)]
pub(super) struct Report {
    benchmark: &'static str,
    split: Split,
    fees: Fees,
    anchor_sha256: String,
    checkpoint_sha256: String,
    checkpoint_training_seed: u64,
    training_deals: Vec<u32>,
    training_epochs: Vec<u32>,
    training_observations: Vec<[[usize; 2]; 4]>,
    stack_profiles: [[u32; 8]; 4],
    stack_units_per_bb: u32,
    deals_per_cell: u32,
    independent_deals: u64,
    paired_played_hands: u64,
    pools: [&'static str; 4],
    streets: [&'static str; 4],
    decision_sources: [&'static str; 5],
    decision_counts: Coverage,
    overall: Estimate,
    independent_opponents: Estimate,
    by_pool: [Estimate; 4],
    by_stack_profile: [Estimate; 4],
    designated_incumbent: bool,
    passes_numeric_gate: bool,
    final_holdout_gate: bool,
    interval_method: &'static str,
}

fn play(
    mut hand: Hand,
    anchor: &StackPolicy,
    rounds: &[Round],
    hero: usize,
    pool: usize,
    seed: u64,
    coverage: &mut Coverage,
) -> Result<i64, String> {
    let mut ordinals = Ordinals::default();
    while !hand.is_terminal() {
        let actor = hand.to_act();
        let key = decision_seed(&hand, &mut ordinals, seed);
        let action = if actor == hero {
            let (action, source) = decide(&hand, anchor, rounds);
            coverage[hand.street() as usize][source] += 1;
            action
        } else if pool == 3 {
            decide(&hand, anchor, &[]).0
        } else {
            crate::zoom8bench::frozen_action(&hand, pool, actor, &mut SmallRng::seed_from_u64(key))
        };
        if let PlayerAction::RaiseTo(x) = action {
            if !hand
                .raise_bounds()
                .is_some_and(|(lo, hi)| (lo..=hi).contains(&x))
            {
                return Err("benchmark policy chose an illegal raise".into());
            }
        }
        hand.apply(action);
    }
    let utility = hand.utilities();
    if utility.iter().sum::<i64>() != -(hand.rake_chips() as i64) {
        return Err("benchmark settlement does not conserve chips after rake".into());
    }
    Ok(utility[hero])
}

fn one_deck(
    anchor: &StackPolicy,
    file: &Checkpoint,
    stacks: &[u32; 8],
    pool: usize,
    seed: u64,
) -> Result<(i64, i64, Coverage), String> {
    let mut deck = fresh_deck();
    deck.shuffle(&mut SmallRng::seed_from_u64(seed));
    let hand = deal(deck, stacks, &file.fees, 0);
    let mut coverage = Coverage::default();
    let mut candidate = 0;
    let mut incumbent = 0;
    let mut unused = Coverage::default();
    for seat in 0..8 {
        candidate += play(
            hand.clone(),
            anchor,
            &file.rounds,
            seat,
            pool,
            seed,
            &mut coverage,
        )?;
        incumbent += play(hand.clone(), anchor, &[], seat, pool, seed, &mut unused)?;
    }
    Ok((candidate, incumbent, coverage))
}

pub(super) fn evaluate(
    anchor: &StackPolicy,
    file: &Checkpoint,
    checksum: [u8; 32],
    split: Split,
    deals: u32,
) -> Result<Report, String> {
    let profiles = crate::universal_eval::profiles(split);
    let split_seed = match split {
        Split::Calibration => 0x3622_ac9c_ab2e_8bf1,
        Split::Final => 0x5a59_1093_4e88_aef7,
    };
    let mut cells = Vec::with_capacity(16);
    let mut coverage = Coverage::default();
    let unit = 1.0 / f64::from(BB * 8);
    for (p, stacks) in profiles.iter().enumerate() {
        for (pool, name) in POOLS.iter().enumerate() {
            let cell_key = split_seed ^ ((p as u64) << 56) ^ ((pool as u64) << 48);
            let values: Vec<_> = (0..deals)
                .into_par_iter()
                .map(|d| {
                    one_deck(
                        anchor,
                        file,
                        stacks,
                        pool,
                        scramble(cell_key ^ u64::from(d)),
                    )
                })
                .collect::<Result<_, _>>()?;
            let mut cell = Cell::default();
            for (candidate, reference, counts) in values {
                cell.candidate.add(candidate as f64 * unit);
                cell.anchor.add(reference as f64 * unit);
                cell.difference.add((candidate - reference) as f64 * unit);
                for (row, sources) in cell.coverage.iter_mut().zip(counts) {
                    for (count, added) in row.iter_mut().zip(sources) {
                        *count += added;
                    }
                }
            }
            eprintln!(
                "split={split:?} profile={} pool={name} paired={:.3} BB/100",
                p + 1,
                cell.difference.mean * 100.0
            );
            for (row, sources) in coverage.iter_mut().zip(cell.coverage) {
                for (count, added) in row.iter_mut().zip(sources) {
                    *count += added;
                }
            }
            cells.push(cell);
        }
    }
    let overall = estimate(&cells);
    let independent_opponents = estimate(
        cells
            .iter()
            .enumerate()
            .filter_map(|(i, cell)| (i % POOLS.len() != POOLS.len() - 1).then_some(cell)),
    );
    let by_pool = std::array::from_fn(|i| estimate(cells.iter().skip(i).step_by(POOLS.len())));
    let by_stack_profile =
        std::array::from_fn(|i| estimate(&cells[i * POOLS.len()..(i + 1) * POOLS.len()]));
    let anchor_sha256 = hex(&file.anchor_hash);
    let designated_incumbent = anchor_sha256 == crate::zoom8mix::INCUMBENT_SHA256;
    let numeric = deals >= 600
        && overall.paired_l95 > 0.0
        && independent_opponents.paired_l95 > 0.0
        && by_pool.iter().all(|e| e.paired_l95 > -5.0)
        && coverage.iter().all(|c| c[4] >= 50);
    Ok(Report {
        benchmark: "zoom8-fit-paired-v1",
        split,
        fees: file.fees.clone(),
        anchor_sha256,
        checkpoint_sha256: hex(&checksum),
        checkpoint_training_seed: file.seed,
        training_deals: file.rounds.iter().map(|r| r.deals).collect(),
        training_epochs: file.rounds.iter().map(|r| r.epochs).collect(),
        training_observations: file.rounds.iter().map(|r| r.observations).collect(),
        stack_profiles: profiles,
        stack_units_per_bb: BB,
        deals_per_cell: deals,
        independent_deals: u64::from(deals) * cells.len() as u64,
        paired_played_hands: u64::from(deals) * cells.len() as u64 * 8 * 2,
        pools: POOLS,
        streets: STREET_NAMES,
        decision_sources: [
            "specific",
            "pooled",
            "fallback",
            "exact-river",
            "fitted-change",
        ],
        decision_counts: coverage,
        overall,
        independent_opponents,
        by_pool,
        by_stack_profile,
        designated_incumbent,
        passes_numeric_gate: numeric,
        final_holdout_gate: split == Split::Final && designated_incumbent && numeric,
        interval_method: "paired deck-cluster normal 95%, equal weight per stack profile and pool",
    })
}
