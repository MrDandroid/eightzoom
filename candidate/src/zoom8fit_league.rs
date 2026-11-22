//! Paired challenger evaluation against the previously validated fitted policy.
use super::*;
use crate::zoom8fit::bench::{estimate, Cell, Estimate};

pub(super) const CHAMPION_SHA256: &str =
    "facd2ac9bd25a54668a37ce0071c326265230ac30c55e35748227bca90430a7d";
pub(super) const POOLS: [&str; 5] = [
    "tight-aggressive",
    "loose-passive",
    "mixed",
    "pressure",
    "champion-self-play",
];
const MIN_DEALS: u32 = 1_200;
const PRACTICE_HANDS_PER_SESSION: u32 = 25;

#[derive(Clone, Copy, Debug, Serialize)]
pub(super) enum Suite {
    Continuation,
    Cfr,
    Lookahead,
    Adaptation,
    Integration,
    RegretAssisted,
    Practice,
}

impl Suite {
    fn domain(self, split: Split) -> u64 {
        let stream = match self {
            Self::Continuation => 0x3710_a98b_ec79_3b0e,
            Self::Cfr => 0x6c83_94e0_1931_5539,
            Self::Lookahead => 0x19eb_b0a0_a194_78f3,
            Self::Adaptation => 0x9b64_1ed3_276b_ae2f,
            Self::Integration => 0xd649_1c5a_c08e_2a3f,
            Self::RegretAssisted => 0xa92f_3c7d_3398_24ea,
            Self::Practice => 0x688f_be90_271d_f58a,
        };
        match split {
            Split::Calibration => stream,
            Split::Final => stream ^ 0xfd0f_0011_4e87_1519,
        }
    }
}

#[derive(Args)]
pub(super) struct Args {
    #[arg(long)]
    candidate: PathBuf,
    #[arg(long, default_value = "models/zoom8-fit-v1.nrf")]
    champion: PathBuf,
    #[arg(long, value_enum, default_value = "calibration")]
    split: Split,
    #[arg(long, default_value_t = 1200, value_parser = clap::value_parser!(u32).range(2..=200000))]
    deals: u32,
}

fn profiles(split: Split) -> [[u32; 8]; 6] {
    let [a, b, c, d] = crate::universal_eval::profiles(split);
    let [short, deep] = match split {
        Split::Calibration => [
            [10000, 11123, 12456, 13890, 14789, 15432, 15999, 17500],
            [60000, 57001, 51020, 52990, 56900, 54600, 58505, 55060],
        ],
        Split::Final => [
            [17510, 10001, 13060, 16123, 12222, 11666, 15123, 13542],
            [55001, 59999, 55789, 54010, 59850, 55999, 53888, 59023],
        ],
    };
    [a, b, c, d, short, deep]
}

#[derive(Clone, Copy)]
pub(super) struct SeenAction {
    pub(super) price: f64,
    pub(super) facing: bool,
    pub(super) raises: u8,
    pub(super) action: PlayerAction,
}

#[derive(Clone, Default)]
pub(super) struct PublicHistory {
    pub(super) moves: [[Option<SeenAction>; 8]; 4],
}

impl PublicHistory {
    pub(super) fn record(&mut self, hand: &Hand, action: PlayerAction) {
        let actor = hand.to_act();
        let call = hand.to_call().min(hand.stack(actor));
        self.moves[hand.street() as usize][actor] = Some(SeenAction {
            price: f64::from(call) / f64::from(public_pot(hand) + call),
            facing: call > 0,
            raises: hand.n_raises(),
            action,
        });
    }
}

pub(super) type Policy<'a> =
    dyn Fn(&Hand, u64, &PublicHistory, Option<&opponents::Profile>) -> PlayerAction + Sync + 'a;

pub(super) fn pool_action(
    hand: &Hand,
    pool: usize,
    seed: u64,
    anchor: &StackPolicy,
    rounds: &[Round],
) -> PlayerAction {
    if pool == POOLS.len() - 1 {
        decide(hand, anchor, rounds).0
    } else {
        crate::zoom8bench::frozen_action(
            hand,
            pool,
            hand.to_act(),
            &mut SmallRng::seed_from_u64(seed),
        )
    }
}

#[derive(Serialize)]
pub(super) struct Report {
    benchmark: &'static str,
    suite: Suite,
    split: Split,
    deck_domain: String,
    fees: Fees,
    candidate_sha256: String,
    incumbent_sha256: String,
    reference_policy_sha256: String,
    anchor_sha256: String,
    pinned_champion: bool,
    stack_profiles: [[u32; 8]; 6],
    deals_per_cell: u32,
    independent_deals: Option<u64>,
    independent_sessions: Option<u64>,
    shuffled_deals: u64,
    played_hands: u64,
    pool_names: [&'static str; 5],
    pub(super) overall: Estimate,
    pub(super) independent_opponents: Estimate,
    by_pool: [Estimate; 5],
    by_stack_profile: [Estimate; 6],
    changed_decisions: [u64; 4],
    candidate_decisions: [u64; 4],
    passes_numeric_gate: bool,
    pub(super) promotable: bool,
    interval_method: &'static str,
}

#[derive(Clone, Copy, Default)]
struct Activity {
    changed: [u64; 4],
    decisions: [u64; 4],
}

impl Activity {
    fn add(&mut self, other: Self) {
        for street in 0..4 {
            self.changed[street] += other.changed[street];
            self.decisions[street] += other.decisions[street];
        }
    }
}

fn play(
    mut hand: Hand,
    hero: usize,
    pool: usize,
    seed: u64,
    candidate: Option<&Policy<'_>>,
    champion: &Policy<'_>,
    fixed_opponent: &Policy<'_>,
    profile: Option<&opponents::Profile>,
    profile_reference: bool,
    mut observations: Option<&mut opponents::Counts>,
    activity: &mut Activity,
) -> Result<i64, String> {
    let mut ordinals = Ordinals::default();
    let mut history = PublicHistory::default();
    while !hand.is_terminal() {
        let actor = hand.to_act();
        let key = decision_seed(&hand, &mut ordinals, seed);
        let action = if actor == hero {
            let reference = champion(&hand, key, &history, profile.filter(|_| profile_reference));
            if let Some(policy) = candidate {
                let street = hand.street() as usize;
                let action = policy(&hand, key, &history, profile);
                activity.changed[street] += u64::from(action != reference);
                activity.decisions[street] += 1;
                action
            } else {
                reference
            }
        } else if pool == POOLS.len() - 1 {
            fixed_opponent(&hand, key, &history, None)
        } else {
            crate::zoom8bench::frozen_action(&hand, pool, actor, &mut SmallRng::seed_from_u64(key))
        };
        if matches!(action, PlayerAction::Fold) && hand.can_check()
            || matches!(action, PlayerAction::RaiseTo(x) if !hand.raise_bounds().is_some_and(|(lo, hi)| (lo..=hi).contains(&x)))
        {
            return Err(format!(
                "illegal league action {action:?} on {:?}",
                hand.street()
            ));
        }
        history.record(&hand, action);
        if actor != hero {
            if let Some(counts) = observations.as_deref_mut() {
                counts.record(&hand, action);
            }
        }
        hand.apply(action);
    }
    let utility = hand.utilities();
    if utility.iter().sum::<i64>() != -(hand.rake_chips() as i64) {
        return Err("league settlement does not conserve chips after rake".into());
    }
    Ok(utility[hero])
}

struct Game<'a> {
    fees: &'a Fees,
    candidate: &'a Policy<'a>,
    champion: &'a Policy<'a>,
    fixed_opponent: &'a Policy<'a>,
    profiles: Option<&'a [opponents::Profile; POOLS.len()]>,
    profile_reference: bool,
}

impl Game<'_> {
    fn deck(
        &self,
        stacks: &[u32; 8],
        pool: usize,
        seed: u64,
        mut session: Option<&mut [opponents::Profile; 8]>,
    ) -> Result<(i64, i64, Activity), String> {
        let mut deck = fresh_deck();
        deck.shuffle(&mut SmallRng::seed_from_u64(seed));
        let initial = deal(deck, stacks, self.fees, 0);
        let action_seed = policy_seed(seed);
        let mut activity = Activity::default();
        let profile = self.profiles.map(|profiles| &profiles[pool]);
        let mut candidate = 0;
        let mut reference = 0;
        for hero in 0..8 {
            let current = session.as_ref().map(|state| &state[hero]).or(profile);
            let mut observed = opponents::Counts::default();
            candidate += play(
                initial.clone(),
                hero,
                pool,
                action_seed,
                Some(self.candidate),
                self.champion,
                self.fixed_opponent,
                current,
                self.profile_reference,
                session.is_some().then_some(&mut observed),
                &mut activity,
            )?;
            if let Some(state) = session.as_deref_mut() {
                state[hero].own.merge(&observed);
            }
            reference += play(
                initial.clone(),
                hero,
                pool,
                action_seed,
                None,
                self.champion,
                self.fixed_opponent,
                profile,
                self.profile_reference,
                None,
                &mut activity,
            )?;
        }
        Ok((candidate, reference, activity))
    }

    fn cluster(
        &self,
        stacks: &[u32; 8],
        pool: usize,
        key: u64,
        cluster: u32,
        span: u32,
    ) -> Result<(i64, i64, Activity), String> {
        let mut session = if span > 1 {
            let initial = &self
                .profiles
                .ok_or("practice evaluation requires initial observations")?[pool];
            Some(std::array::from_fn(|_| initial.clone()))
        } else {
            None
        };
        let mut result = (0, 0, Activity::default());
        for i in 0..span {
            let d = cluster * span + i;
            let (left, right, activity) =
                self.deck(stacks, pool, scramble(key ^ u64::from(d)), session.as_mut())?;
            result.0 += left;
            result.1 += right;
            result.2.add(activity);
        }
        Ok(result)
    }
}

pub(super) fn policy_seed(seed: u64) -> u64 {
    let mut input = *b"zoom8-actions-v2________";
    input[16..].copy_from_slice(&seed.to_le_bytes());
    u64::from_le_bytes(hash(&input)[..8].try_into().unwrap())
}

pub(super) struct Experiment<'a> {
    pub(super) fees: &'a Fees,
    pub(super) candidate: &'a Policy<'a>,
    pub(super) champion: &'a Policy<'a>,
    pub(super) adaptive_ablation: Option<AdaptiveAblation<'a>>,
    pub(super) candidate_hash: [u8; 32],
    pub(super) champion_hash: [u8; 32],
    pub(super) anchor_hash: [u8; 32],
    pub(super) suite: Suite,
    pub(super) split: Split,
    pub(super) deals: u32,
}

pub(super) struct AdaptiveAblation<'a> {
    pub(super) profiles: &'a [opponents::Profile; POOLS.len()],
    pub(super) fixed_opponent: &'a Policy<'a>,
    pub(super) is_base_control: bool,
    pub(super) reference_policy_hash: [u8; 32],
    pub(super) profile_reference: bool,
}

pub(super) fn evaluate(e: Experiment<'_>) -> Result<Report, String> {
    let profiles = profiles(e.split);
    let span = if matches!(e.suite, Suite::Practice) {
        PRACTICE_HANDS_PER_SESSION
    } else {
        1
    };
    if !e.deals.is_multiple_of(span) || e.deals / span < 2 {
        return Err(format!("paired evaluation requires a multiple of {span} deals and at least two clusters per cell"));
    }
    let domain = e.suite.domain(e.split);
    let game = Game {
        fees: e.fees,
        candidate: e.candidate,
        champion: e.champion,
        fixed_opponent: e
            .adaptive_ablation
            .as_ref()
            .map_or(e.champion, |m| m.fixed_opponent),
        profiles: e.adaptive_ablation.as_ref().map(|m| m.profiles),
        profile_reference: e
            .adaptive_ablation
            .as_ref()
            .is_some_and(|m| m.profile_reference),
    };
    let mut cells = Vec::new();
    let mut total = Activity::default();
    let unit = 1.0 / f64::from(BB * 8 * span);
    for (profile, stacks) in profiles.iter().enumerate() {
        for (pool, name) in POOLS.iter().enumerate() {
            let cell_key = domain ^ ((profile as u64) << 40) ^ ((pool as u64) << 32);
            let values: Vec<_> = (0..e.deals / span)
                .into_par_iter()
                .map(|cluster| game.cluster(stacks, pool, cell_key, cluster, span))
                .collect::<Result<_, _>>()?;
            let mut cell = Cell::default();
            for (candidate, reference, activity) in values {
                cell.candidate.add(candidate as f64 * unit);
                cell.anchor.add(reference as f64 * unit);
                cell.difference.add((candidate - reference) as f64 * unit);
                total.add(activity);
            }
            eprintln!(
                "{:?}/{:?} profile={} pool={name}",
                e.suite,
                e.split,
                profile + 1
            );
            cells.push(cell);
        }
    }
    let overall = estimate(&cells);
    let independent_opponents = estimate(
        cells
            .iter()
            .enumerate()
            .filter_map(|(i, cell)| (i % POOLS.len() < POOLS.len() - 1).then_some(cell)),
    );
    let by_pool = std::array::from_fn(|i| estimate(cells.iter().skip(i).step_by(POOLS.len())));
    let by_stack_profile =
        std::array::from_fn(|i| estimate(&cells[i * POOLS.len()..(i + 1) * POOLS.len()]));
    let pinned_champion = hex(&e.champion_hash) == CHAMPION_SHA256
        && hex(&e.anchor_hash) == crate::zoom8mix::INCUMBENT_SHA256
        && e.adaptive_ablation
            .as_ref()
            .is_none_or(|m| m.is_base_control);
    let passes_numeric_gate = e.deals >= MIN_DEALS
        && overall.paired_l95 > 0.0
        && independent_opponents.paired_l95 > 0.0
        && by_pool.iter().all(|pool| pool.paired_l95 > -5.0)
        && total.decisions.iter().all(|&n| n >= 50)
        && total.changed.iter().sum::<u64>() >= 50;
    Ok(Report {
        benchmark: "zoom8-challenger-league-v2",
        suite: e.suite,
        split: e.split,
        deck_domain: format!("{domain:016x}"),
        fees: e.fees.clone(),
        candidate_sha256: hex(&e.candidate_hash),
        incumbent_sha256: hex(&e.champion_hash),
        reference_policy_sha256: hex(&e
            .adaptive_ablation
            .as_ref()
            .map_or(e.champion_hash, |m| m.reference_policy_hash)),
        anchor_sha256: hex(&e.anchor_hash),
        pinned_champion,
        stack_profiles: profiles,
        deals_per_cell: e.deals,
        independent_deals: (span == 1).then_some(u64::from(e.deals) * cells.len() as u64),
        independent_sessions: (span > 1).then_some(u64::from(e.deals / span) * cells.len() as u64),
        shuffled_deals: u64::from(e.deals) * cells.len() as u64,
        played_hands: u64::from(e.deals) * cells.len() as u64 * 16,
        pool_names: POOLS,
        overall,
        independent_opponents,
        by_pool,
        by_stack_profile,
        changed_decisions: total.changed,
        candidate_decisions: total.decisions,
        passes_numeric_gate,
        promotable: e.split == Split::Final && pinned_champion && passes_numeric_gate,
        interval_method: if span > 1 {
            "paired 25-deal session-cluster normal 95%, equal weight per stack profile and pool"
        } else {
            "paired deck-cluster normal 95%, equal weight per stack profile and pool"
        },
    })
}

pub(super) fn run(
    args: Args,
    anchor: &StackPolicy,
    anchor_hash: [u8; 32],
    fees: &Fees,
) -> Result<(), String> {
    let (candidate, candidate_hash) = read(&args.candidate, anchor_hash, fees)?;
    let (champion, champion_hash) = read(&args.champion, anchor_hash, fees)?;
    let report = evaluate(Experiment {
        fees,
        candidate: &|hand, _, _, _| decide(hand, anchor, &candidate.rounds).0,
        champion: &|hand, _, _, _| decide(hand, anchor, &champion.rounds).0,
        adaptive_ablation: None,
        candidate_hash,
        champion_hash,
        anchor_hash,
        suite: Suite::Continuation,
        split: args.split,
        deals: args.deals,
    })?;
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    Ok(())
}
