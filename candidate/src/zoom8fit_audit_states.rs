//! State-level blind comparisons against separately parameterized opponent models.
use super::*;
use planning::{Difference, ProjectionAudit};
use std::io::{BufWriter, Write};

#[path = "zoom8fit_adaptive_diag.rs"]
pub(super) mod adaptive_diag;

pub(super) const TRAIN: u64 = 0xb142_d8a5_61c7_e023;
const DEVELOPMENT: u64 = 0x3168_af24_71d0_ce5b;
const FINAL: u64 = 0xe1c8_582f_36b0_9ad4;
pub(super) const SIZE_TRAIN: u64 = 0x6124_78ef_5b2a_f0d9;
pub(super) const SIZE_DEV: u64 = 0x5bce_e3a0_b861_2207;
pub(super) const SIZE_FINAL: u64 = 0xac80_70ef_9922_d4f3;
const SESSION_HANDS: usize = 16;
const MATERIAL_BB: f64 = 2.;

struct State {
    hand: Hand,
    history: league::PublicHistory,
    profile: opponents::Profile,
    path: Vec<(usize, usize, PlayerAction)>,
    session: u64,
    hand_id: u64,
    key: u64,
    pool: usize,
    market: usize,
    cold_profile: bool,
    validation: bool,
    base: PlayerAction,
    played: PlayerAction,
}

fn populations(teacher: &Teacher<'_>, domain: u64) -> [audit_behavior::Population; 3] {
    std::array::from_fn(|i| {
        audit_behavior::Population::new(
            scramble(domain ^ 0x5efc_8a74_4a2a_138d ^ i as u64),
            teacher.fees,
        )
    })
}

fn sample_positions(
    teacher: &Teacher<'_>,
    original: &model::Model,
    markets: &[audit_behavior::Population; 3],
    domain: u64,
    positions: u32,
    for_training: bool,
) -> Result<Vec<State>, String> {
    let pools = audit_behavior::POOLS.len();
    let required = positions.div_ceil(4) as usize;
    let mut result: [Vec<State>; 4] = Default::default();
    let mut pool_counts = vec![[0usize; 4]; pools];
    let mut cohorts = [[0usize; 3]; 4];
    let mut cohort_pools = vec![[[0usize; 3]; 4]; pools];
    let cohort_quota = [required / 3, (required + 1) / 3, required.div_ceil(3)];
    for first in (0..u64::from(positions) * 6).step_by(42) {
        let batch: Vec<_> = (first..first + 42)
            .into_par_iter()
            .map(|index| {
                let market = index as usize / pools % markets.len();
                let pool = index as usize % pools;
                let population = &markets[market];
                let session = scramble(domain ^ index);
                let mut profile = population.profile(pool);
                // Keep cold and warm evidence separate from the policy decision.
                let cold_profile = !for_training && index / (pools * markets.len()) as u64 % 4 == 0;
                if cold_profile {
                    profile.own = opponents::Counts::default();
                }
                let mut states = Vec::new();
                for n in 0..SESSION_HANDS {
                    let hand_id = scramble(session ^ ((n as u64) << 36));
                    let seed = league::policy_seed(hand_id);
                    let mut rng = SmallRng::seed_from_u64(scramble(seed));
                    let mut hand = initial(hand_id, random_stacks(&mut rng), teacher.fees);
                    let hero = (index as usize + n) % 8;
                    let mut history = league::PublicHistory::default();
                    let mut path = Vec::new();
                    let mut pending = opponents::Counts::default();
                    let mut ordinals = Ordinals::default();
                    let mut selected: [Option<State>; 4] = Default::default();
                    let mut counts = [0u32; 4];
                    while !hand.is_terminal() {
                        let actor = hand.to_act();
                        let street = hand.street() as usize;
                        let key = decision_seed(&hand, &mut ordinals, seed);
                        let selected_action = if actor == hero {
                            let base = teacher.planner.base(&hand);
                            let action = match n % 3 {
                                0 => base,
                                1 => {
                                    original
                                        .choose(
                                            model::Student::B,
                                            teacher,
                                            &hand,
                                            &history,
                                            &profile,
                                            base,
                                        )
                                        .action
                                }
                                _ => profile.action(&teacher.planner, &hand, &history, key, base),
                            };
                            if data::slot(menu(&hand), base).is_some()
                                && (!for_training
                                    || if domain == SIZE_TRAIN {
                                        sizing::eligible(&hand)
                                    } else {
                                        teacher.planner.accepts(&hand, base)
                                    })
                            {
                                counts[street] += 1;
                                if rng.random_range(0..counts[street]) == 0 {
                                    selected[street] = Some(State {
                                        hand: hand.clone(),
                                        history: history.clone(),
                                        profile: profile.clone(),
                                        path: path.clone(),
                                        session,
                                        hand_id,
                                        key,
                                        pool,
                                        market,
                                        cold_profile,
                                        validation: (index / pools as u64) % 5 == 4,
                                        base,
                                        played: action,
                                    });
                                }
                            }
                            action
                        } else {
                            let action = population.action(&hand, pool, key);
                            pending.record(&hand, action);
                            action
                        };
                        history.record(&hand, selected_action);
                        path.push((street, actor, selected_action));
                        hand.apply(selected_action);
                    }
                    profile.own.merge(&pending);
                    states.extend(selected.into_iter().flatten());
                }
                states
            })
            .collect();
        for state in batch.into_iter().flatten() {
            let street = state.hand.street() as usize;
            if !for_training {
                let cohort = if teacher.gate(&state.hand, &state.profile, state.base) {
                    0
                } else if state.cold_profile {
                    2
                } else {
                    1
                };
                let by_pool = &mut cohort_pools[state.pool][street][cohort];
                let ceiling = if cohort == 0 {
                    cohort_quota[cohort]
                } else {
                    cohort_quota[cohort].div_ceil(5)
                };
                if cohorts[street][cohort] < cohort_quota[cohort] && *by_pool < ceiling {
                    *by_pool += 1;
                    cohorts[street][cohort] += 1;
                    result[street].push(state);
                }
                continue;
            }
            let count = &mut pool_counts[state.pool][street];
            let limit = required.div_ceil(3);
            if result[street].len() < required && *count < limit.max(4) {
                *count += 1;
                result[street].push(state);
            }
        }
        if result.iter().all(|r| r.len() == required) {
            break;
        }
    }
    if result.iter().any(|r| r.len() < required) {
        return Err(format!(
            "insufficient independent state coverage: {:?}, per-street cohort counts {cohorts:?}",
            result.each_ref().map(Vec::len),
        ));
    }
    Ok(result.into_iter().flatten().collect())
}

fn category(action: PlayerAction) -> usize {
    match action {
        PlayerAction::Fold => 0,
        PlayerAction::CheckCall => 1,
        PlayerAction::RaiseTo(_) => 2,
    }
}

fn conditioned_weight(
    teacher: &Teacher<'_>,
    state: &State,
    imagined: &Hand,
    population: &audit_behavior::Population,
) -> f64 {
    let hero = state.hand.to_act();
    let mut deck = [0u8; 52];
    let mut seen = [false; 52];
    for p in 0..8 {
        for (offset, card) in imagined.hole(p).into_iter().enumerate() {
            deck[p * 2 + offset] = card;
            seen[card as usize] = true;
        }
    }
    for (offset, &card) in imagined.board().iter().enumerate() {
        deck[16 + offset] = card;
        seen[card as usize] = true;
    }
    for (offset, card) in (0..52u8).filter(|c| !seen[*c as usize]).enumerate() {
        deck[16 + imagined.board().len() + offset] = card;
    }
    let stacks = std::array::from_fn(|p| state.hand.stack(p) + state.hand.hand_commit(p));
    let mut hand = crate::zoom8mix::deal(deck, &stacks, teacher.fees, state.hand.button());
    let mut log = 0.;
    for &(_, seat, act) in &state.path {
        debug_assert_eq!(seat, hand.to_act());
        if seat != hero {
            log += population.category_probabilities(&hand, state.pool)[category(act)]
                .max(0.01)
                .ln();
        }
        hand.apply(act);
    }
    debug_assert_eq!(hand.board(), state.hand.board());
    // Temper a categorical likelihood because observed exact raise sizes are not modeled here.
    (0.60_f64 * log).exp()
}

fn rollout(
    teacher: &Teacher<'_>,
    population: &audit_behavior::Population,
    mut hand: Hand,
    pool: usize,
    hero: usize,
    action: PlayerAction,
    key: u64,
) -> i64 {
    let mut ordinals = Ordinals::default();
    hand.apply(action);
    while !hand.is_terminal() {
        let seed = decision_seed(&hand, &mut ordinals, key);
        let action = if hand.to_act() == hero {
            teacher.planner.base(&hand)
        } else {
            population.action(&hand, pool, seed)
        };
        hand.apply(action);
    }
    hand.utilities()[hero]
}

struct Reference {
    moves: Vec<PlayerAction>,
    baseline: usize,
    rows: [Vec<(f64, Vec<i64>)>; 2],
    absolute: Vec<[Difference; 2]>,
    delta: Vec<[Difference; 2]>,
}

impl Reference {
    fn slot(&self, action: PlayerAction) -> usize {
        self.moves.iter().position(|&a| a == action).unwrap()
    }

    fn preferred(&self, scale: f64, menu_only: usize) -> usize {
        let guarded = |i: usize| {
            self.delta[i][0]
                .guarded_gain()
                .min(self.delta[i][1].guarded_gain())
        };
        (0..menu_only)
            .filter(|&i| i != self.baseline && guarded(i) > 0.10 * scale)
            .max_by(|&a, &b| guarded(a).total_cmp(&guarded(b)))
            .unwrap_or(self.baseline)
    }

    fn regret(&self, better: usize, choice: usize) -> [Option<planning::RolloutEstimate>; 2] {
        std::array::from_fn(|i| {
            let mut diff = Difference::default();
            for (w, outcomes) in &self.rows[i] {
                diff.add_weighted(
                    (outcomes[better] - outcomes[choice]) as f64 / f64::from(BB),
                    *w,
                );
            }
            diff.statistics(1.)
        })
    }
}

fn reference(
    teacher: &Teacher<'_>,
    state: &State,
    markets: &[audit_behavior::Population; 3],
    samples: u32,
    extra_sizes: bool,
) -> Reference {
    let hand = &state.hand;
    let hero = hand.to_act();
    let moves: Vec<_> = if extra_sizes {
        sizing::menu_wide(hand).into_iter().flatten().collect()
    } else {
        menu(hand).into_iter().flatten().collect()
    };
    let baseline = moves.iter().position(|&a| a == state.base).unwrap();
    let mut absolute = vec![[Difference::default(); 2]; moves.len()];
    let mut delta = absolute.clone();
    let mut rows: [Vec<_>; 2] = Default::default();
    let mut rng = SmallRng::seed_from_u64(scramble(state.key ^ 0xd9fa_b6e1_6acb_129a));
    for i in 0..samples {
        let mut imagined = hand.clone();
        imagined.resample_hidden(Some(hero), &mut rng);
        let key = scramble(state.key ^ 0x5b4e_6c2d_3acea941 ^ u64::from(i));
        for m in 0..2 {
            let population = &markets[(state.market + m) % markets.len()];
            let weight = conditioned_weight(teacher, state, &imagined, population);
            let outcomes: Vec<_> = moves
                .iter()
                .map(|&a| {
                    rollout(
                        teacher,
                        population,
                        imagined.clone(),
                        state.pool,
                        hero,
                        a,
                        key,
                    )
                })
                .collect();
            for (j, &value) in outcomes.iter().enumerate() {
                absolute[j][m].add_weighted(value as f64 / f64::from(BB), weight);
                delta[j][m]
                    .add_weighted((value - outcomes[baseline]) as f64 / f64::from(BB), weight);
            }
            if extra_sizes {
                rows[m].push((weight, outcomes));
            }
        }
    }
    Reference {
        moves,
        baseline,
        rows,
        absolute,
        delta,
    }
}

pub(super) fn collect(
    teacher: &Teacher<'_>,
    original: &model::Model,
    positions: u32,
    samples: u32,
) -> Result<data::Dataset, String> {
    let markets = populations(teacher, TRAIN);
    let states = sample_positions(teacher, original, &markets, TRAIN, positions, true)?;
    eprintln!("Independent states collected: {}", states.len());
    let rows = states
        .into_par_iter()
        .map(|s| {
            let r = reference(teacher, &s, &markets, samples, false);
            let scale = f64::from(data::eligible_chips(&s.hand)) / f64::from(BB);
            let action = r.moves[r.preferred(scale, r.moves.len())];
            let labels = menu(&s.hand).map(|a| {
                a.map(|a| {
                    let i = r.slot(a);
                    // Teacher label uses delta divided by eligible pot; retain its normalized model contract.
                    data::Label::independent(a, r.absolute[i], r.delta[i], scale)
                })
            });
            data::reference_row(
                &s.hand,
                &s.history,
                &s.path,
                &s.profile,
                [TRAIN, s.session, s.hand_id],
                s.pool,
                s.validation,
                s.base,
                s.played,
                action,
                teacher.gate(&s.hand, &s.profile, s.base),
                labels,
            )
        })
        .collect();
    let dataset = data::Dataset {
        anchor: teacher.anchor_hash,
        teacher: teacher.champion_hash,
        fees: teacher.fees.clone(),
        seeds: vec![TRAIN],
        rows,
    };
    data::validate_groups(&dataset)?;
    Ok(dataset)
}

pub(super) fn fit_sizing(
    teacher: &Teacher<'_>,
    original: &model::Model,
    parent: [u8; 32],
    positions: u32,
    samples: u32,
    epochs: u32,
    seed: u64,
    margin: f32,
    exposure_cost: f32,
) -> Result<(sizing::Policy, serde_json::Value), String> {
    let markets = populations(teacher, SIZE_TRAIN);
    let cases = sample_positions(teacher, original, &markets, SIZE_TRAIN, positions, true)?;
    eprintln!(
        "Expanded action labels: {} decisions with {samples} paired draws per reference",
        cases.len()
    );
    let rows = cases
        .into_par_iter()
        .map(|state| {
            let hand = &state.hand;
            let fallback = original
                .choose(
                    model::Student::B,
                    teacher,
                    hand,
                    &state.history,
                    &state.profile,
                    state.base,
                )
                .action;
            let actions = sizing::menu_wide(hand);
            let r = reference(teacher, &state, &markets, samples, true);
            let fallback_ref = r.slot(fallback);
            let scale = f64::from(data::eligible_chips(hand)) / f64::from(BB);
            sizing::Sample {
                input: sizing::features_wide(
                    hand,
                    &state.history,
                    &state.profile,
                    state.base,
                    fallback,
                    actions,
                ),
                stratum: data::stratum(hand),
                base: actions.iter().position(|a| *a == Some(fallback)).unwrap(),
                session: state.session,
                hand: state.hand_id,
                decision: state.path.len(),
                validation: state.validation,
                pair: actions.map(|a| a.map_or([None; 2], |a| r.regret(r.slot(a), fallback_ref))),
                scale,
                incremental_exposure: sizing::incremental_exposure(hand, actions, fallback),
            }
        })
        .collect();
    let (head, mut report) =
        sizing::fit(rows, parent, samples, seed, epochs, margin, exposure_cost)?;
    report["deck_domain"] = format!("{SIZE_TRAIN:016x}").into();
    Ok((head, report))
}

#[derive(Default, Serialize)]
struct Tally {
    states: u64,
    eligible: u64,
    original_agrees: u64,
    candidate_agrees: u64,
    common_material_original: u64,
    common_material_candidate: u64,
    models_disagree: u64,
    uncertain_reference: u64,
    sampled_32_disagreements: u64,
    sampled_128_disagreements: u64,
    teacher_overrides: u64,
    off_menu_reference: u64,
    mean_predicted_sum_bb: f64,
    mean_independent_sum_bb: f64,
    error_abs_sum_bb: f64,
    calibration_count: u64,
}

struct Finding {
    flags: [bool; 10],
    gain: Option<[f64; 2]>,
    categories: Vec<String>,
    details: serde_json::Value,
}

impl Tally {
    fn add(&mut self, f: &Finding) {
        self.states += 1;
        let [e, a, b, c, d, m, u, s, l, t] = f.flags.map(u64::from);
        self.eligible += e;
        self.original_agrees += a;
        self.candidate_agrees += b;
        self.common_material_original += c;
        self.common_material_candidate += d;
        self.models_disagree += m;
        self.uncertain_reference += u;
        self.sampled_32_disagreements += s;
        self.sampled_128_disagreements += l;
        self.teacher_overrides += t;
        self.off_menu_reference += u64::from(f.details["off_menu"].as_bool().unwrap_or(false));
        if let Some([t, independent]) = f.gain {
            self.mean_predicted_sum_bb += t;
            self.mean_independent_sum_bb += independent;
            self.error_abs_sum_bb += (t - independent).abs();
            self.calibration_count += 1;
        }
    }
}

fn summarize_state(
    teacher: &Teacher<'_>,
    original: &model::Model,
    candidate: &model::Model,
    s: State,
    markets: &[audit_behavior::Population; 3],
    samples: u32,
) -> Finding {
    let hand = &s.hand;
    let scale = f64::from(data::eligible_chips(hand)) / f64::from(BB);
    let eligible = teacher.gate(hand, &s.profile, s.base);
    let mut audit = ProjectionAudit::default();
    let projection = teacher
        .planner
        .project_audit(hand, &s.history, s.key, s.base, &mut audit);
    let teacher_action = if eligible {
        projection.choose(s.base)
    } else {
        s.base
    };
    let b = original.choose(
        model::Student::B,
        teacher,
        hand,
        &s.history,
        &s.profile,
        s.base,
    );
    let d = candidate.choose(
        model::Student::B,
        teacher,
        hand,
        &s.history,
        &s.profile,
        s.base,
    );
    let repeat = |count, key| {
        let planner = planning::Planner {
            samples: count,
            ..teacher.planner
        };
        planner
            .project_audit(
                hand,
                &s.history,
                key,
                s.base,
                &mut ProjectionAudit::default(),
            )
            .choose(s.base)
    };
    let [p32, q32, p128, q128] = if eligible {
        [
            projection.choose(s.base),
            repeat(32, scramble(s.key ^ 0x9a44_931f)),
            repeat(128, s.key),
            repeat(128, scramble(s.key ^ 0x9a44_931f)),
        ]
    } else {
        [s.base; 4]
    };
    let r = reference(teacher, &s, markets, samples, true);
    let best = r.preferred(scale, r.moves.len());
    let tr = r.slot(teacher_action);
    let br = r.slot(b.action);
    let dr = r.slot(d.action);
    let regret_t = r.regret(best, tr);
    let regret_b = r.regret(best, br);
    let regret_d = r.regret(best, dr);
    let clear = |r: [Option<planning::RolloutEstimate>; 2]| {
        r.into_iter().all(|v| {
            v.is_some_and(|v| {
                v.effective_samples >= 20.
                    && v.mean_bb - 2.9 * (v.variance_bb2 / (v.effective_samples - 1.)).sqrt()
                        > MATERIAL_BB
            })
        })
    };
    let material_t = clear(regret_t);
    let leaders = std::array::from_fn::<_, 2, _>(|m| {
        (0..r.moves.len())
            .max_by(|&a, &b| {
                r.delta[a][m]
                    .guarded_gain()
                    .total_cmp(&r.delta[b][m].guarded_gain())
            })
            .unwrap()
    });
    let disputed = leaders[0] != leaders[1];
    let teacher_slot = data::slot(projection.moves, teacher_action).unwrap();
    let predicted = projection
        .estimates
        .map(|p| p[teacher_slot].statistics(scale));
    let observed = r.delta[tr].map(|d| d.statistics(1.));
    let gain = if teacher_action != s.base {
        match (predicted, observed) {
            ([Some(a), Some(b)], [Some(c), Some(d)]) => {
                Some([(a.mean_bb + b.mean_bb) / 2., (c.mean_bb + d.mean_bb) / 2.])
            }
            _ => None,
        }
    } else {
        None
    };
    let scope = if b.route == model::Route::UnseenScope {
        "outside-student-coverage"
    } else if disputed {
        "model-sensitive"
    } else if !eligible {
        "not-activated"
    } else if p32 == q32 && p128 == q128 && p32 == p128 {
        "stable-across-seeds"
    } else if p128 == q128 {
        "needs-more-rollouts"
    } else {
        "unstable"
    };
    let s_index = hand.street() as usize;
    let board = hand.board();
    let paired = board
        .iter()
        .enumerate()
        .any(|(i, c)| board[..i].iter().any(|p| rank(*p) == rank(*c)));
    let mono = (0..4).any(|k| board.iter().filter(|c| suit(**c) == k).count() >= 3);
    let texture = if paired {
        "paired"
    } else if mono {
        "three-or-more-suited"
    } else {
        "other"
    };
    let calls = s
        .path
        .iter()
        .filter(|&&(street, _, a)| street == s_index && a == PlayerAction::CheckCall)
        .count();
    let behind = (0..8)
        .filter(|&p| {
            p != hand.to_act()
                && !hand.folded(p)
                && hand.stack(p) > 0
                && s.history.moves[s_index][p].is_none()
        })
        .count();
    let stack = hand.stack(hand.to_act());
    let spr = f64::from(stack) / f64::from(public_pot(hand));
    let wager = f64::from(hand.current_bet()) / f64::from(BB);
    let call_fraction = f64::from(hand.to_call().min(stack)) / f64::from(public_pot(hand));
    let position = (hand.to_act() + 8 - hand.button()) % 8;
    let preflop_context = match (hand.n_raises(), calls) {
        (0, 0) => "unopened",
        (0, _) => "limped",
        (1, 0) => "open",
        (1, _) => "open-with-call",
        (2, _) => "three-bet",
        _ => "four-bet-or-more",
    };
    let mut categories = vec![
        format!("street:{s_index}"),
        format!("street:{s_index}/position:{position}"),
        format!("street:{s_index}/depth:{}", depth(hand)),
        format!("street:{s_index}/players:{}", players(hand)),
        format!("street:{s_index}/pool:{}", audit_behavior::POOLS[s.pool]),
        format!("confidence:{scope}"),
        format!("street:{s_index}/behind:{behind}"),
        format!("street:{s_index}/facing:{}", !hand.can_check()),
        format!(
            "street:{s_index}/spr:{}",
            if spr < 1. {
                "low"
            } else if spr < 4. {
                "mid"
            } else {
                "high"
            }
        ),
    ];
    categories.push(format!(
        "cohort:{}",
        if eligible {
            "teacher-active"
        } else if s.cold_profile {
            "cold"
        } else {
            "warm-inactive"
        }
    ));
    if s_index == 0 {
        categories.push(format!("preflop:{preflop_context}"));
    } else {
        categories.push(format!("street:{s_index}/board:{texture}"));
    }
    if s_index == 0 && hand.n_raises() > 0 {
        categories.push(format!(
            "preflop/price-bb:{}",
            if wager <= 4. {
                "up-to-four"
            } else if wager <= 7. {
                "four-to-seven"
            } else {
                "above-seven"
            }
        ));
    }
    if s_index > 0 && call_fraction > 0. {
        categories.push(format!(
            "street:{s_index}/call-pot-fraction:{}",
            if call_fraction < 0.25 {
                "small"
            } else if call_fraction < 0.45 {
                "medium"
            } else {
                "large"
            }
        ));
    }
    if s_index == 1 || s_index == 2 {
        let last_raiser = |street| {
            s.path
                .iter()
                .rev()
                .find(|&&(s, _, a)| s == street && matches!(a, PlayerAction::RaiseTo(_)))
                .map(|&(_, p, _)| p)
        };
        let previous = last_raiser(s_index - 1);
        if previous == Some(hand.to_act()) && hand.can_check() {
            categories.push(format!("street:{s_index}/continuation-opportunity"));
            if s_index == 2 && last_raiser(0) == previous {
                categories.push("street:2/second-barrel-opportunity".into());
            }
        }
    }
    let all_in = (0..8).any(|p| {
        p != hand.to_act()
            && !hand.folded(p)
            && hand.stack(p) == 0
            && hand.street_commit(p) == hand.current_bet()
    });
    if all_in {
        categories.push(format!("street:{s_index}/facing-all-in"));
    }
    let values: Vec<_> = r
        .moves
        .iter()
        .enumerate()
        .map(|(i, &a)| {
            let slot = data::slot(projection.moves, a);
            serde_json::json!({"action":data::Action::from(a),
            "teacher_q_bb":slot.map(|j|audit.absolute.map(|v|v[j].statistics(1.))),
            "teacher_delta_bb":slot.map(|j|projection.estimates.map(|v|v[j].statistics(scale))),
            "independent_q_bb":r.absolute[i].map(|v|v.statistics(1.)),
            "independent_delta_bb":r.delta[i].map(|v|v.statistics(1.))})
        })
        .collect();
    Finding {
        flags: [
            eligible,
            b.action == teacher_action,
            d.action == teacher_action,
            material_t && clear(regret_b),
            material_t && clear(regret_d),
            disputed,
            best == r.baseline && disputed,
            p32 != q32,
            p128 != q128,
            teacher_action != s.base,
        ],
        gain,
        categories,
        details: serde_json::json!({"hand_key":s.hand_id,"session_key":s.session,"market_index":s.market,
            "pool":audit_behavior::POOLS[s.pool],"street":s_index,"position":position,"raises":hand.n_raises(),
            "players":hand.live_count(),"behind_yet_to_act":behind,"spr":spr,"board":board,"hero_hole":hand.hole(hand.to_act()),
            "call_bb":f64::from(hand.to_call().min(stack))/f64::from(BB),"facing_all_in":all_in,
            "raise_to_bounds_ticks":hand.raise_bounds(),"v1":data::Action::from(s.base),"teacher":data::Action::from(teacher_action),
            "original":data::Action::from(b.action),"candidate":data::Action::from(d.action),"reference":data::Action::from(r.moves[best]),
            "confidence_scope":scope,"cold_profile":s.cold_profile,"teacher_activated":eligible,"student_original_margin":b.confidence,"student_candidate_margin":d.confidence,
            "regret_against_model_reference_bb":[regret_t,regret_b,regret_d],"off_menu":data::slot(projection.moves,r.moves[best]).is_none(),
            "teacher_32_seed_choices":[data::Action::from(p32),data::Action::from(q32)],
            "teacher_128_seed_choices":[data::Action::from(p128),data::Action::from(q128)],"values":values}),
    }
}

pub(super) fn audit(
    teacher: &Teacher<'_>,
    original: &(model::Model, [u8; 32]),
    candidate: &(model::Model, [u8; 32]),
    split: Split,
    positions: u32,
    samples: u32,
    details: Option<&Path>,
) -> Result<serde_json::Value, String> {
    let domain = match (candidate.0.has_sizing(), split) {
        (true, Split::Final) => SIZE_FINAL,
        (true, Split::Calibration) => SIZE_DEV,
        (false, Split::Final) => FINAL,
        (false, Split::Calibration) => DEVELOPMENT,
    };
    let markets = populations(teacher, domain);
    let states = sample_positions(teacher, &original.0, &markets, domain, positions, false)?;
    let findings: Vec<_> = states
        .into_par_iter()
        .map(|s| summarize_state(teacher, &original.0, &candidate.0, s, &markets, samples))
        .collect();
    let mut counts = Tally::default();
    let mut groups: BTreeMap<String, Tally> = BTreeMap::new();
    let mut out = details
        .map(|p| {
            fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(p)
                .map(BufWriter::new)
                .map_err(|e| e.to_string())
        })
        .transpose()?;
    for item in &findings {
        counts.add(item);
        for tag in &item.categories {
            groups.entry(tag.clone()).or_default().add(item);
        }
        if let Some(out) = &mut out {
            serde_json::to_writer(&mut *out, &item.details).map_err(|e| e.to_string())?;
            out.write_all(b"\n").map_err(|e| e.to_string())?;
        }
    }
    if let Some(w) = &mut out {
        w.flush().map_err(|e| e.to_string())?;
    }
    Ok(
        serde_json::json!({"format":"zoom8-teacher-audit-states-v1","split":split,"deck_domain":format!("{domain:016x}"),
        "original_sha256":hex(&original.1),"candidate_sha256":hex(&candidate.1),"independent_samples_per_scenario":samples,
        "scope":"paired counterfactual terminal utilities from sampled hidden states and two independently parameterized response models with frozen v1 hero continuation",
        "range":"complete public path replay, action-category likelihood product tempered to power 0.6 with 0.01 floor; exact size likelihood unavailable",
        "action_coverage":"Teacher menu plus legal minimum, one-third-pot, three-quarter-pot and all-in probes; omitted legal sizes have no estimate",
        "material_definition":"same reference action exceeds tested action by >2BB using 2.9 standard errors in both independent scenarios with ESS >=20",
        "comparison_note":"balanced activated, cold and warm-inactive cohorts per street; not a frequency estimate in population play. State cases have nested session dependence",
        "summary":counts,"groups":groups,"market_parameters":markets.iter().map(|p|p.parameters()).collect::<Vec<_>>() }),
    )
}
