//! Session-separated teacher labels and public-state features.
use super::*;
use planning::{Difference, ProjectionAudit, RolloutEstimate};

pub(super) const MAGIC: &[u8; 8] = b"NR8FDT01";
pub(super) const POOLS: [&str; 6] = [
    "tight-aggressive",
    "loose-aggressive",
    "loose-passive",
    "tight-passive",
    "mixed",
    "varied-pressure",
];
pub(super) const FEATURES: usize = INPUTS + 8 * 4 + 4 * 8 * 3 + ACTIONS;
pub(super) const STRATA: usize = 4 * 3 * 3 * 2;
const SESSION_HANDS: usize = 25;
const REFINEMENT_POPULATIONS: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) enum Driver {
    Teacher,
    StudentA,
    StudentB,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct Action {
    pub(super) kind: u8,
    pub(super) raise_to_chips: u32,
}

impl From<PlayerAction> for Action {
    fn from(action: PlayerAction) -> Self {
        match action {
            PlayerAction::Fold => Self {
                kind: 0,
                raise_to_chips: 0,
            },
            PlayerAction::CheckCall => Self {
                kind: 1,
                raise_to_chips: 0,
            },
            PlayerAction::RaiseTo(amount) => Self {
                kind: 2,
                raise_to_chips: amount,
            },
        }
    }
}

pub(super) fn slot(moves: Moves, action: PlayerAction) -> Option<usize> {
    moves.iter().position(|a| *a == Some(action))
}

pub(super) fn mask(moves: Moves) -> u8 {
    moves
        .iter()
        .enumerate()
        .fold(0, |bits, (i, a)| bits | (u8::from(a.is_some()) << i))
}

fn observed_strength(counts: [u32; 3]) -> (f32, f32) {
    let n = counts.iter().map(|&n| n as f32).sum::<f32>();
    ((counts[2] as f32 + 1.0) / (n + 3.0), n)
}

pub(super) fn inputs(
    hand: &Hand,
    log: &league::PublicHistory,
    profile: &opponents::Profile,
    base: PlayerAction,
) -> Vec<f32> {
    let mut result = features(hand, base);
    let hero = hand.to_act();
    for offset in 0..8 {
        let p = (hero + offset) % 8;
        let (own, pop, pressure) = profile.opening_evidence(p);
        let (raise, n) = observed_strength(own);
        let (pool_raise, _) = observed_strength(pop);
        result.extend([raise, pool_raise, (n / 100.).ln_1p(), f32::from(pressure)]);
    }
    for s in 0..4 {
        for p in (0..8).map(|p| (p + hero) % 8) {
            let seen = log.moves[s][p];
            result.extend(if let Some(a) = seen {
                [
                    match a.action {
                        PlayerAction::Fold => -1.,
                        PlayerAction::CheckCall if a.facing => 0.5,
                        PlayerAction::CheckCall => 0.25,
                        PlayerAction::RaiseTo(_) => 1.0,
                    },
                    a.price as f32,
                    f32::from(a.raises.min(8)) / 8.,
                ]
            } else {
                [-2., 0., 0.]
            });
        }
    }
    let pot = eligible_chips(hand) as f32;
    result.extend(menu(hand).map(|a| match a {
        None => -1.,
        Some(PlayerAction::RaiseTo(size)) => {
            ((size - hand.street_commit(hero)) as f32 / pot).ln_1p()
        }
        _ => 0.,
    }));
    debug_assert_eq!(result.len(), FEATURES);
    result
}

pub(super) fn eligible_chips(hand: &Hand) -> u32 {
    public_pot(hand) + hand.to_call().min(hand.stack(hand.to_act()))
}

pub(super) fn stratum(hand: &Hand) -> usize {
    (((hand.street() as usize * 3 + depth(hand)) * 3 + players(hand)) * 2)
        + usize::from(!hand.can_check())
}

#[derive(Clone, Serialize, Deserialize)]
struct Event {
    street: usize,
    seat: usize,
    action: Action,
}

#[derive(Serialize, Deserialize)]
struct Public {
    street: usize,
    seat: usize,
    button: usize,
    hero_hole: [u8; 2],
    board: Vec<u8>,
    starting_stacks_chips: [u32; 8],
    remaining_stacks_chips: [u32; 8],
    committed_chips: [u32; 8],
    street_committed_chips: [u32; 8],
    folded: [bool; 8],
    all_in: [bool; 8],
    pot_chips: u32,
    provisional_pot_layers_chips: Vec<(u32, u32, u8)>,
    call_cost_chips: u32,
    effective_chips: u32,
    spr: f64,
    legal_raise_to_bounds_chips: Option<(u32, u32)>,
    history: Vec<Event>,
    opening_profile: [([u32; 3], [u32; 3], bool); 8],
    profile_source: String,
}

fn public(hand: &Hand, history: Vec<Event>, profile: &opponents::Profile) -> Public {
    let seat = hand.to_act();
    let committed: [u32; 8] = std::array::from_fn(|p| hand.hand_commit(p));
    let remaining: [u32; 8] = std::array::from_fn(|p| hand.stack(p));
    let effective = (0..8)
        .filter(|&p| p != seat && !hand.folded(p))
        .map(|p| hand.stack(p) + hand.street_commit(p))
        .max()
        .unwrap_or(0)
        .min(remaining[seat] + hand.street_commit(seat))
        .saturating_sub(hand.current_bet());
    let mut levels = (0..8)
        .filter(|&p| hand.all_in(p))
        .map(|p| committed[p])
        .collect::<Vec<_>>();
    levels.push(*committed.iter().max().unwrap());
    levels.sort_unstable();
    levels.dedup();
    let mut prior = 0;
    let pots = levels
        .into_iter()
        .filter(|&n| n > 0)
        .map(|to| {
            let amount = committed
                .iter()
                .map(|&c| c.min(to).saturating_sub(prior))
                .sum();
            prior = to;
            let eligible = (0..8).fold(0, |bits, p| {
                bits | (u8::from(committed[p] >= to && !hand.folded(p)) << p)
            });
            (to, amount, eligible)
        })
        .collect();
    Public {
        street: hand.street() as usize,
        seat,
        button: hand.button(),
        hero_hole: hand.hole(seat),
        board: hand.board().to_vec(),
        starting_stacks_chips: std::array::from_fn(|p| committed[p] + remaining[p]),
        remaining_stacks_chips: remaining,
        committed_chips: committed,
        street_committed_chips: std::array::from_fn(|p| hand.street_commit(p)),
        folded: std::array::from_fn(|p| hand.folded(p)),
        all_in: std::array::from_fn(|p| hand.all_in(p)),
        pot_chips: hand.pot(),
        provisional_pot_layers_chips: pots,
        call_cost_chips: hand.to_call().min(remaining[seat]),
        effective_chips: effective,
        spr: f64::from(effective) / f64::from(eligible_chips(hand)),
        legal_raise_to_bounds_chips: hand.raise_bounds(),
        history,
        opening_profile: std::array::from_fn(|p| profile.opening_evidence(p)),
        profile_source: "synthetic-public-warmup-and-completed-session-hands".into(),
    }
}

struct Snapshot {
    hand: Hand,
    history: league::PublicHistory,
    public: Public,
    x: Vec<f32>,
    base: PlayerAction,
    selected: PlayerAction,
    eligible: bool,
    gate_reason: u8,
    key: u64,
    tag: Group,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Group {
    campaign: u64,
    session: u64,
    hand: u64,
    decision: u32,
    validation: bool,
    pool: usize,
    driver: Driver,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct Label {
    action: Action,
    pub(super) q_bb: [Option<RolloutEstimate>; 2],
    pub(super) delta_bb: [Option<RolloutEstimate>; 2],
    pub(super) guarded_delta_pots: [Option<f64>; 2],
}

#[derive(Serialize, Deserialize)]
pub(super) struct Row {
    group: Group,
    state: Public,
    pub(super) x: Vec<f32>,
    pub(super) stratum: usize,
    pub(super) eligible: bool,
    pub(super) base: usize,
    pub(super) teacher: usize,
    pub(super) played: Action,
    pub(super) labels: [Option<Label>; ACTIONS],
    pub(super) unit_bb: f64,
    pub(super) committed_bb: f64,
    low_confidence: String,
}

pub(super) fn reference_row(
    hand: &Hand, history: &league::PublicHistory, actions: &[(usize, usize, PlayerAction)],
    profile: &opponents::Profile, ids: [u64; 3], pool: usize, validation: bool,
    base: PlayerAction, played: PlayerAction, reference: PlayerAction, eligible: bool,
    labels: [Option<Label>; ACTIONS],
) -> Row {
    let menu = menu(hand);
    Row {
        group: Group { campaign: ids[0], session: ids[1], hand: ids[2],
            decision: actions.len() as u32, validation, pool, driver: Driver::StudentB },
        state: public(hand, actions.iter().map(|&(street, seat, action)|
            Event { street, seat, action: action.into() }).collect(), profile),
        x: inputs(hand, history, profile, base),
        stratum: stratum(hand), eligible, base: slot(menu,base).unwrap(),
        teacher: slot(menu,reference).unwrap(), played: played.into(), labels,
        unit_bb: f64::from(eligible_chips(hand)) / f64::from(BB),
        committed_bb: f64::from(hand.hand_commit(hand.to_act())) / f64::from(BB),
        low_confidence: if !eligible { "profile-or-planner-support" } else if reference==base {
            "independent-models-did-not-support-change"
        } else { "none" }.into(),
    }
}

impl Label {
    pub(super) fn independent(action: PlayerAction, absolute: [Difference;2], delta: [Difference;2], factor: f64) -> Self {
        let guarded = delta.map(Difference::guarded_gain);
        Self {
            action: action.into(),
            q_bb: absolute.map(|q|q.statistics(1.)),
            delta_bb: delta.map(|q|q.statistics(1.)),
            guarded_delta_pots: guarded.map(|v| v.is_finite().then_some(v / factor)),
        }
    }
}

impl Row {
    pub(super) fn rollout_samples(&self) -> u32 {
        self.labels[self.base].and_then(|l| l.q_bb[0]).map_or(0, |q| q.samples)
    }

    pub(super) fn validation(&self) -> bool {
        self.group.validation
    }
    pub(super) fn driver(&self) -> Driver {
        self.group.driver
    }
    pub(super) fn eligible_change(&self) -> bool {
        self.teacher != self.base
    }
    pub(super) fn legal_mask(&self) -> u8 {
        self.labels
            .iter()
            .enumerate()
            .fold(0, |bits, (i, a)| bits | (u8::from(a.is_some()) << i))
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Dataset {
    pub(super) anchor: [u8; 32],
    pub(super) teacher: [u8; 32],
    pub(super) fees: Fees,
    pub(super) seeds: Vec<u64>,
    pub(super) rows: Vec<Row>,
}

impl Dataset {
    pub(super) fn preflop_appendix(&self, parent: [u8; 32]) -> Result<&[Row], String> {
        let (last, earlier) = self.seeds.split_last().ok_or("missing campaign seeds")?;
        let first = self.rows.iter().position(|r| r.group.campaign == *last)
            .ok_or("missing preflop refinement rows")?;
        let appendix = &self.rows[first..];
        if earlier.is_empty() || appendix.iter().any(|r| {
            r.group.campaign != *last || !r.eligible || r.state.street != 0
                || r.rollout_samples() < 64 || r.rollout_samples() != appendix[0].rollout_samples()
        }) {
            return Err("expected one append-only campaign of eligible, high-sample preflop decisions".into());
        }
        let payload = bincode::serialize(&(
            &self.anchor, &self.teacher, &self.fees, earlier, &self.rows[..first],
        )).map_err(|e| e.to_string())?;
        let mut bytes = Vec::with_capacity(MAGIC.len() + 32 + payload.len());
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&hash(&payload));
        bytes.extend_from_slice(&payload);
        if hash(&bytes) != parent {
            return Err("refinement model must match the parent dataset exactly".into());
        }
        Ok(appendix)
    }
}

pub(super) fn load(teacher: &Teacher<'_>, path: &Path) -> Result<(Dataset, [u8; 32]), String> {
    let (data, checksum): (Dataset, _) = read_envelope(path, MAGIC)?;
    if data.anchor != teacher.anchor_hash
        || data.teacher != teacher.champion_hash
        || data.fees != *teacher.fees
        || data.rows.iter().any(|r| {
            r.x.len() != FEATURES
                || r.stratum >= STRATA
                || r.base >= ACTIONS
                || r.teacher >= ACTIONS
                || r.labels[r.base].is_none()
                || r.labels[r.teacher].is_none()
                || r.x.iter().any(|v| !v.is_finite())
        })
    {
        return Err("invalid dataset schema, model identity or rake".into());
    }
    validate_groups(&data)?;
    Ok((data, checksum))
}

pub(super) fn validate_groups(data: &Dataset) -> Result<(), String> {
    let mut sessions = BTreeMap::new();
    let mut hands = BTreeMap::new();
    let mut choices = std::collections::BTreeSet::new();
    for r in &data.rows {
        let g = r.group;
        let tag = (g.campaign, g.validation, g.driver);
        if !data.seeds.contains(&g.campaign)
            || sessions
                .insert(g.session, tag)
                .is_some_and(|old| old != tag)
            || hands
                .insert(g.hand, g.session)
                .is_some_and(|old| old != g.session)
            || !choices.insert((g.hand, g.decision))
        {
            return Err("overlapping action, deck, or session groups in dataset".into());
        }
    }
    Ok(())
}

pub(super) struct Population {
    style: [u64; POOLS.len()],
    pub(super) mixed: [usize; 8],
    pub(super) initial: [opponents::Profile; POOLS.len()],
}

impl Population {
    pub(super) fn new(seed: u64, fees: &Fees) -> Self {
        Self::with_lineup(seed, fees, false)
    }

    pub(super) fn with_lineup(seed: u64, fees: &Fees, shuffle: bool) -> Self {
        let mut mixed = [1, 2, 0, 5, 3, 1, 2, 5];
        if shuffle {
            mixed.shuffle(&mut SmallRng::seed_from_u64(league::policy_seed(seed)));
        }
        let style = std::array::from_fn(|p| league::policy_seed(scramble(seed ^ (p as u64) << 34)));
        let own: [opponents::Counts; POOLS.len()] = std::array::from_fn(|pool| {
            (0..1500u64)
                .into_par_iter()
                .map(|i| {
                    let deal_key = scramble(seed ^ 0xb205_3870_7a42_1185 ^ (pool as u64) << 42 ^ i);
                    let mut hand = initial(
                        deal_key,
                        random_stacks(&mut SmallRng::seed_from_u64(league::policy_seed(deal_key))),
                        fees,
                    );
                    let mut counts = opponents::Counts::default();
                    let mut ordinals = Ordinals::default();
                    while !hand.is_terminal() {
                        let k = decision_seed(&hand, &mut ordinals, league::policy_seed(deal_key));
                        let action = crate::zoom8bench::distill_opponent(
                            &hand,
                            pool,
                            style[pool],
                            k,
                            &mixed,
                        );
                        counts.record(&hand, action);
                        hand.apply(action);
                    }
                    counts
                })
                .reduce(opponents::Counts::default, |mut a, b| {
                    a.merge(&b);
                    a
                })
        });
        let initial = std::array::from_fn(|pool| {
            let mut population = opponents::Counts::default();
            for (i, counts) in own.iter().enumerate() {
                if i != pool {
                    population.merge(counts);
                }
            }
            opponents::Profile {
                own: own[pool].clone(),
                population,
            }
        });
        Self {
            style,
            initial,
            mixed,
        }
    }

    pub(super) fn action(&self, hand: &Hand, pool: usize, key: u64) -> PlayerAction {
        crate::zoom8bench::distill_opponent(hand, pool, self.style[pool], key, &self.mixed)
    }
}

type Control<'a> = dyn Fn(
        Driver,
        &Hand,
        &league::PublicHistory,
        &opponents::Profile,
        u64,
        PlayerAction,
    ) -> PlayerAction
    + Sync
    + 'a;

struct Collection<'a> {
    teacher: &'a Teacher<'a>,
    populations: &'a [Population],
    control: Option<&'a Control<'a>>,
    seed: u64,
    legacy_stream: bool,
}

impl Collection<'_> {
    fn session(&self, index: u64) -> Vec<Snapshot> {
        let pool = index as usize % POOLS.len();
        let market = index as usize / (2 * POOLS.len()) % self.populations.len();
        let population = &self.populations[market];
        let mut profile = population.initial[pool].clone();
        let session = if self.legacy_stream {
            scramble(self.seed ^ index ^ 0xacd2_1e38_0df3_43db)
        } else {
            let mut bytes = *b"zoom8-fast-data-v2________________";
            bytes[18..26].copy_from_slice(&self.seed.to_le_bytes());
            bytes[26..].copy_from_slice(&index.to_le_bytes());
            u64::from_le_bytes(hash(&bytes)[..8].try_into().unwrap())
        };
        let mut saved = Vec::new();
        for i in 0..SESSION_HANDS {
            let hand_key = scramble(session ^ (i as u64) << 33);
            let action_seed = league::policy_seed(hand_key);
            let mut rng = SmallRng::seed_from_u64(league::policy_seed(action_seed));
            let mut hand = initial(hand_key, random_stacks(&mut rng), self.teacher.fees);
            let hero = (i + index as usize) % 8;
            let driver = match (self.control.is_some(), index / POOLS.len() as u64 % 2) {
                (true, 0) => Driver::StudentA,
                (true, _) => Driver::StudentB,
                _ => Driver::Teacher,
            };
            let mut log = league::PublicHistory::default();
            let mut events = Vec::new();
            let mut ordinals = Ordinals::default();
            let mut pending = opponents::Counts::default();
            let mut seen = [0u32; 4];
            let mut selected: [Option<Snapshot>; 4] = Default::default();
            while !hand.is_terminal() {
                let actor = hand.to_act();
                let key = decision_seed(&hand, &mut ordinals, action_seed);
                let action = if actor == hero {
                    let base = self.teacher.planner.base(&hand);
                    let p = profile.prefer_lookahead(&hand);
                    let eligible = p && self.teacher.planner.accepts(&hand, base);
                    let action = if let Some(control) = self.control {
                        control(driver, &hand, &log, &profile, key, base)
                    } else if eligible {
                        self.teacher.planner.action(&hand, &log, key, None)
                    } else {
                        base
                    };
                    let moves = menu(&hand);
                    if slot(moves, base).is_some() {
                        let s = hand.street() as usize;
                        seen[s] += 1;
                        if rng.random_range(0..seen[s]) == 0 {
                            selected[s] = Some(Snapshot {
                                hand: hand.clone(),
                                history: log.clone(),
                                public: public(&hand, events.clone(), &profile),
                                x: inputs(&hand, &log, &profile, base),
                                base,
                                selected: action,
                                eligible,
                                gate_reason: if !p {
                                    1
                                } else if !eligible {
                                    2
                                } else {
                                    0
                                },
                                key,
                                tag: Group {
                                    campaign: self.seed,
                                    session,
                                    hand: hand_key,
                                    decision: events.len() as u32,
                                    validation: index / POOLS.len() as u64 % 5 == 4,
                                    pool,
                                    driver,
                                },
                            });
                        }
                    }
                    action
                } else {
                    let action = population.action(&hand, pool, key);
                    pending.record(&hand, action);
                    action
                };
                log.record(&hand, action);
                events.push(Event {
                    street: hand.street() as usize,
                    seat: actor,
                    action: action.into(),
                });
                hand.apply(action);
            }
            profile.own.merge(&pending);
            saved.extend(selected.into_iter().flatten());
        }
        saved
    }
}

fn label(teacher: &Teacher<'_>, snap: Snapshot) -> Row {
    let mut audit = ProjectionAudit::default();
    let projection =
        teacher
            .planner
            .project_audit(&snap.hand, &snap.history, snap.key, snap.base, &mut audit);
    let recommendation = if snap.eligible {
        projection.choose(snap.base)
    } else {
        snap.base
    };
    let scale = f64::from(eligible_chips(&snap.hand)) / f64::from(BB);
    let base = slot(projection.moves, snap.base).unwrap();
    let labels = std::array::from_fn(|a| {
        projection.moves[a].map(|action| {
            let q = std::array::from_fn(|model| audit.absolute[model][a].statistics(1.0));
            let delta = std::array::from_fn(|model| {
                if a == base {
                    q[model].map(|v| RolloutEstimate {
                        mean_bb: 0.,
                        variance_bb2: 0.,
                        interval95_bb: Some([0.; 2]),
                        ..v
                    })
                } else {
                    projection.estimates[model][a].statistics(scale)
                }
            });
            let guarded_delta_pots = std::array::from_fn(|model| {
                if a == base {
                    Some(0.)
                } else {
                    let gain = projection.estimates[model][a].guarded_gain();
                    gain.is_finite().then_some(gain)
                }
            });
            Label {
                action: action.into(),
                q_bb: q,
                delta_bb: delta,
                guarded_delta_pots,
            }
        })
    });
    let low_confidence = match snap.gate_reason {
        1 => "profile-support",
        2 => "planner-eligibility",
        _ if recommendation == snap.base => "guarded-gain-below-threshold",
        _ => "none",
    };
    Row {
        group: snap.tag,
        state: snap.public,
        x: snap.x,
        stratum: stratum(&snap.hand),
        eligible: snap.eligible,
        base,
        teacher: slot(projection.moves, recommendation).unwrap(),
        played: snap.selected.into(),
        labels,
        unit_bb: scale,
        committed_bb: f64::from(snap.hand.hand_commit(snap.hand.to_act())) / f64::from(BB),
        low_confidence: low_confidence.into(),
    }
}

pub(super) fn collect(
    teacher: &Teacher<'_>,
    seed: u64,
    choices: u32,
    control: Option<&Control<'_>>,
    legacy_stream: bool,
    preflop_label_samples: Option<u32>,
) -> Result<Vec<Row>, String> {
    let population_seed = scramble(seed ^ 0x6b8d_2792_32a2_5297);
    let populations = if preflop_label_samples.is_some() {
        (0..REFINEMENT_POPULATIONS)
            .map(|market| Population::with_lineup(
                scramble(population_seed ^ market as u64), teacher.fees, true))
            .collect()
    } else {
        vec![Population::new(population_seed, teacher.fees)]
    };
    let pipeline = Collection {
        teacher,
        populations: &populations,
        control,
        seed,
        legacy_stream,
    };
    let start = Instant::now();
    let mut groups = [0u32; STRATA];
    let mut saved = Vec::with_capacity(choices as usize);
    let cap = choices.div_ceil(if preflop_label_samples.is_some() { 3 } else { 26 }).max(10);
    for first in (0..u64::from(choices)).step_by(24) {
        let batch: Vec<_> = (first..first + 24)
            .into_par_iter()
            .map(|s| pipeline.session(s))
            .collect();
        for snapshot in batch.into_iter().flatten() {
            if preflop_label_samples.is_some()
                && (snapshot.hand.street() as usize != 0 || !snapshot.eligible)
            {
                continue;
            }
            let region = stratum(&snapshot.hand);
            if groups[region] < cap || saved.len() < (choices / 3) as usize {
                groups[region] += 1;
                saved.push(snapshot);
            }
            if saved.len() == choices as usize {
                break;
            }
        }
        if saved.len() == choices as usize {
            break;
        }
    }
    if saved.len() != choices as usize {
        return Err(format!("only {} stratified snapshots reached", saved.len()));
    }
    eprintln!(
        "sampled {} public states in {:.1}s; evaluating all menu actions",
        saved.len(),
        start.elapsed().as_secs_f64()
    );
    let refined = Teacher {
        planner: planning::Planner {
            samples: preflop_label_samples.unwrap_or(teacher.planner.samples),
            ..teacher.planner
        },
        ..*teacher
    };
    let rows: Vec<_> = saved
        .into_par_iter()
        .map(|snap| label(&refined, snap))
        .collect();
    eprintln!(
        "labelled {} states in {:.1}s",
        rows.len(),
        start.elapsed().as_secs_f64()
    );
    Ok(rows)
}

pub(super) fn summary(data: &Dataset) -> serde_json::Value {
    let mut counts = [[0; 4]; 3];
    let mut strata = vec![0; STRATA];
    let names: &[&str] = if data.seeds.contains(&audit_states::TRAIN) {&audit_behavior::POOLS} else {&POOLS};
    let mut pool_counts = vec![0; names.len()];
    let mut gated = 0;
    let mut changed = 0;
    let mut validation = 0;
    let mut visits = std::collections::BTreeSet::new();
    for row in &data.rows {
        let driver = match row.driver() {
            Driver::Teacher => 0,
            Driver::StudentA => 1,
            Driver::StudentB => 2,
        };
        counts[driver][row.state.street] += 1;
        strata[row.stratum] += 1;
        pool_counts[row.group.pool] += 1;
        gated += usize::from(row.eligible);
        changed += usize::from(row.eligible_change());
        validation += usize::from(row.validation());
        visits.insert((row.group.campaign, row.group.session));
    }
    serde_json::json!({
        "rows":data.rows.len(),"validation":validation,"sessions":visits.len(),"eligible":gated,
        "teacher_overrides":changed,"teacher_retains":data.rows.len()-changed,"by_driver_and_street":counts,
        "strata":strata,"by_pool":pool_counts,"pool_names":names,"campaign_seeds":data.seeds
    })
}

pub(super) fn diagnose(
    teacher: &Teacher<'_>,
    per_street: usize,
    seed: u64,
) -> Result<serde_json::Value, String> {
    let population = Population::new(scramble(seed ^ 0x6b8d_2792_32a2_5297), teacher.fees);
    let generator = Collection {
        teacher,
        populations: std::slice::from_ref(&population),
        control: None,
        seed,
        legacy_stream: false,
    };
    let mut groups: [Vec<Snapshot>; 4] = Default::default();
    for i in (0..(per_street as u64 * 20).max(168)).step_by(24) {
        let batch: Vec<_> = (i..i + 24)
            .into_par_iter()
            .map(|s| generator.session(s))
            .collect();
        for case in batch.into_iter().flatten().filter(|s| s.eligible) {
            let street = case.hand.street() as usize;
            if groups[street].len() < per_street {
                groups[street].push(case);
            }
        }
        if groups.iter().all(|g| g.len() == per_street) {
            break;
        }
    }
    let sampled: Vec<_> = groups
        .into_iter()
        .map(|cases| {
            cases
                .into_par_iter()
                .map(|case| {
                    let pick = |key| {
                        let mut audit = ProjectionAudit::default();
                        teacher
                            .planner
                            .project_audit(&case.hand, &case.history, key, case.base, &mut audit)
                            .choose(case.base)
                    };
                    let first = pick(case.key);
                    let second = pick(scramble(case.key ^ 0x96c6_1d80_fcc4_d811));
                    [
                        1,
                        u64::from(first != case.base),
                        u64::from(second != case.base),
                        u64::from(first != case.base || second != case.base),
                        u64::from(first != second),
                        u64::from(first == second && first != case.base),
                    ]
                })
                .reduce(|| [0u64; 6], |a, b| std::array::from_fn(|i| a[i] + b[i]))
        })
        .collect();
    if sampled.iter().any(|counts| counts[0] == 0) {
        return Err("could not generate eligible comparisons for each street".into());
    }
    Ok(
        serde_json::json!({"format":"zoom8-fast-teacher-repeat-v1","seed":seed,
        "streets":STREET_NAMES, "fields":["eligible_states","first_override","second_override",
            "either_override","decision_disagrees","same_non_v1_action"],"counts":sampled,
        "note":"same visible states, independent teacher rollouts, no use of final evaluation decks"}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_features_ignore_other_cards_and_the_real_future_board() {
        let mut hand = initial(44, [150 * BB; 8], &Fees::default());
        let mut events = league::PublicHistory::default();
        while hand.street() as usize == 0 {
            events.record(&hand, PlayerAction::CheckCall);
            hand.apply(PlayerAction::CheckCall);
        }
        let actor = hand.to_act();
        let mut resampled = hand.clone();
        resampled.resample_hidden(Some(actor), &mut SmallRng::seed_from_u64(723));
        let counts = opponents::Profile {
            own: Default::default(),
            population: Default::default(),
        };
        let a = inputs(&hand, &events, &counts, PlayerAction::CheckCall);
        let b = inputs(&resampled, &events, &counts, PlayerAction::CheckCall);
        assert_eq!(a.len(), FEATURES);
        assert_eq!(a, b);
    }
}
