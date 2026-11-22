//! Replay of the frozen sizing audit's common Teacher and original Student B misses.
use super::*;
use serde_json::{json, Value};

const FROZEN_POSITIONS: u32 = 3_600;
const FROZEN_COUNT: usize = 49;
const ARCHIVE_SHA256: &str = "e6cc72cd426cb58d977ef6f2250b296f8e077ca7ea547d46158b00137b8a33c7";
const FIXTURE_SHA256: &str = "e56587e2aa1b40026223fbb8355b2101e3b9356007f16c77eaa8a43acd93b3e0";
const COHORT_SHA256: &str = "f0efd1357e072c5695e1691cec55ec19b2a5b934effd90b60c7b69e5dfff2d44";
const REFERENCE_DOMAIN: u64 = 0x3023_4ff7_ce1d_2ec1;
const REFERENCE_SAMPLES: u32 = 256;
const HIGHEST_TIER: usize = adaptive::TIERS.len() - 1;
const PROBE_TIER: usize = 1;
const PROBES_PER_STREET: usize = 3;

type Key = (u64, u8, u8);
type Estimate = [Option<planning::RolloutEstimate>; 2];

#[derive(Deserialize, Serialize)]
struct FrozenCase {
    hand_key: u64,
    session_key: u64,
    market_index: usize,
    pool: String,
    street: u8,
    position: u8,
    raises: u8,
    players: usize,
    call_bb: f64,
    raise_to_bounds_ticks: Option<(u32, u32)>,
    hero_hole: [u8; 2],
    board: Vec<u8>,
    cold_profile: bool,
    v1: data::Action,
    teacher: data::Action,
    original: data::Action,
    reference: data::Action,
    confidence_scope: String,
    teacher_activated: bool,
    off_menu: bool,
    teacher_32_seed_choices: [data::Action; 2],
    teacher_128_seed_choices: [data::Action; 2],
    regret_against_model_reference_bb: [Estimate; 3],
}

impl FrozenCase {
    fn key(&self) -> Key {
        (self.hand_key, self.street, self.position)
    }
}

fn clears(estimates: Estimate, threshold: f64) -> bool {
    estimates.into_iter().all(|estimate| {
        estimate.is_some_and(|e| {
            e.effective_samples >= 20.
                && e.mean_bb - 2.9 * (e.variance_bb2 / (e.effective_samples - 1.)).sqrt()
                    > threshold
        })
    })
}

fn frozen_cases(path: &Path) -> Result<(BTreeMap<Key, FrozenCase>, String), String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let source = hex(&hash(&bytes));
    let expected_rows = match source.as_str() {
        ARCHIVE_SHA256 => FROZEN_POSITIONS as usize,
        FIXTURE_SHA256 => FROZEN_COUNT,
        _ => {
            return Err(format!(
                "unrecognized frozen sizing evidence SHA256 {source}"
            ))
        }
    };
    let text = std::str::from_utf8(&bytes).map_err(|e| e.to_string())?;
    let mut cases = BTreeMap::new();
    let mut rows = 0;
    for (i, line) in text.lines().enumerate() {
        let row: FrozenCase =
            serde_json::from_str(line).map_err(|e| format!("{}:{}: {e}", path.display(), i + 1))?;
        rows += 1;
        let [teacher, student, _] = row.regret_against_model_reference_bb;
        if clears(teacher, MATERIAL_BB) && clears(student, MATERIAL_BB) {
            let key = row.key();
            if cases.insert(key, row).is_some() {
                return Err(format!("duplicate frozen case {key:?}"));
            }
        }
    }
    let mut keys = Vec::with_capacity(FROZEN_COUNT * 10);
    for &(hand, street, position) in cases.keys() {
        keys.extend_from_slice(&hand.to_le_bytes());
        keys.extend([street, position]);
    }
    if rows != expected_rows || cases.len() != FROZEN_COUNT || hex(&hash(&keys)) != COHORT_SHA256 {
        return Err(format!(
            "unexpected frozen case identities ({} of {rows})",
            cases.len()
        ));
    }
    Ok((cases, source))
}

fn state_key(state: &State) -> Key {
    let hand = &state.hand;
    let position = (hand.to_act() + 8 - hand.button()) % 8;
    (state.hand_id, hand.street() as u8, position as u8)
}

fn public_prefix(
    teacher: &Teacher<'_>,
    state: &State,
) -> Result<Vec<adaptive::beliefs::Event>, String> {
    let expected = &state.hand;
    let hero = expected.to_act();
    let mut deck = [u8::MAX; 52];
    deck[2 * hero..2 * hero + 2].copy_from_slice(&expected.hole(hero));
    deck[16..16 + expected.board().len()].copy_from_slice(expected.board());
    let mut unused: Vec<_> = (0..52).rev().filter(|card| !deck.contains(card)).collect();
    for card in deck.iter_mut().filter(|card| **card == u8::MAX) {
        *card = unused.pop().unwrap();
    }
    let stacks = std::array::from_fn(|p| expected.stack(p) + expected.hand_commit(p));
    let mut replay = deal(deck, &stacks, teacher.fees, expected.button());
    let mut events = Vec::with_capacity(state.path.len());
    for &(street, actor, action) in &state.path {
        if replay.is_terminal() || replay.street() as usize != street || replay.to_act() != actor {
            return Err(format!(
                "public action prefix diverged for {:?}",
                state_key(state)
            ));
        }
        events.push(adaptive::beliefs::record(&replay, action));
        replay.apply(action);
    }
    if replay.is_terminal()
        || replay.street() != expected.street()
        || replay.to_act() != hero
        || replay.board() != expected.board()
        || replay.hole(hero) != expected.hole(hero)
        || replay.raise_bounds() != expected.raise_bounds()
        || replay.raise_rights_mask() != expected.raise_rights_mask()
        || replay.n_raises() != expected.n_raises()
        || replay.current_bet() != expected.current_bet()
        || !(0..8).all(|p| {
            replay.stack(p) == expected.stack(p)
                && replay.street_commit(p) == expected.street_commit(p)
                && replay.hand_commit(p) == expected.hand_commit(p)
                && replay.folded(p) == expected.folded(p)
                && replay.all_in(p) == expected.all_in(p)
        })
    {
        return Err(format!(
            "public replay state diverged for {:?}",
            state_key(state)
        ));
    }
    Ok(events)
}

fn historical_action(hand: &Hand, action: data::Action) -> Result<PlayerAction, String> {
    let decoded = match action {
        data::Action {
            kind: 0,
            raise_to_chips: 0,
        } => PlayerAction::Fold,
        data::Action {
            kind: 1,
            raise_to_chips: 0,
        } => PlayerAction::CheckCall,
        data::Action {
            kind: 2,
            raise_to_chips,
        } => PlayerAction::RaiseTo(raise_to_chips),
        _ => return Err(format!("invalid historical action {action:?}")),
    };
    adaptive::legal(hand, decoded)
        .then_some(decoded)
        .ok_or_else(|| format!("illegal historical action {action:?}"))
}

fn historical_choices(
    teacher: &Teacher<'_>,
    original: &model::Model,
    state: &State,
    frozen: &FrozenCase,
) -> Result<[PlayerAction; 3], String> {
    let hand = &state.hand;
    let activated = teacher.gate(hand, &state.profile, state.base);
    if state.session != frozen.session_key
        || state.market != frozen.market_index
        || audit_behavior::POOLS[state.pool] != frozen.pool
        || state.cold_profile != frozen.cold_profile
        || hand.board() != frozen.board
        || hand.hole(hand.to_act()) != frozen.hero_hole
        || hand.n_raises() != frozen.raises
        || hand.live_count() != frozen.players
        || f64::from(hand.to_call().min(hand.stack(hand.to_act())))
            != (frozen.call_bb * f64::from(BB)).round()
        || hand.raise_bounds() != frozen.raise_to_bounds_ticks
        || activated != frozen.teacher_activated
        || data::Action::from(state.base) != frozen.v1
    {
        return Err(format!(
            "historical public state differs for {:?}",
            frozen.key()
        ));
    }
    let picked_student = original
        .choose(
            model::Student::B,
            teacher,
            hand,
            &state.history,
            &state.profile,
            state.base,
        )
        .action;
    let picked_teacher = if activated {
        teacher
            .planner
            .project_audit(
                hand,
                &state.history,
                state.key,
                state.base,
                &mut ProjectionAudit::default(),
            )
            .choose(state.base)
    } else {
        state.base
    };
    if data::Action::from(picked_student) != frozen.original
        || data::Action::from(picked_teacher) != frozen.teacher
    {
        return Err(format!("historical policies differ for {:?}", frozen.key()));
    }
    let reference = historical_action(hand, frozen.reference)?;
    if !sizing::menu_wide(hand).contains(&Some(reference))
        || data::slot(menu(hand), reference).is_none() != frozen.off_menu
    {
        return Err(format!(
            "historical reference menu differs for {:?}",
            frozen.key()
        ));
    }
    Ok([reference, picked_teacher, picked_student])
}

struct Observed {
    action: PlayerAction,
    summary: Value,
}

fn observe(
    teacher: &Teacher<'_>,
    original: &model::Model,
    config: &adaptive::Config,
    state: &State,
    history: &[adaptive::beliefs::Event],
    policy: adaptive::Policy,
    tier: usize,
) -> Result<Observed, String> {
    let decision = adaptive::decide(
        policy,
        teacher,
        original,
        config,
        tier,
        &state.hand,
        &state.history,
        history,
        &state.profile,
        state.key,
    );
    if !adaptive::legal(&state.hand, decision.action) {
        return Err(format!(
            "illegal adaptive diagnostic action for {:?}",
            state_key(state)
        ));
    }
    Ok(Observed {
        action: decision.action,
        summary: json!({
            "action": data::Action::from(decision.action),
            "elapsed_us": decision.elapsed_us,
            "samples": decision.samples,
            "model_samples": decision.model_samples,
            "reliability": decision.reliability,
            "reason": decision.reason,
            "profile_minimum": decision.profile_minimum,
            "behind_to_act": decision.behind_to_act,
            "timed_out": decision.timed_out,
            "checkpoints": decision.checkpoints,
        }),
    })
}

struct CaseRun {
    state: State,
    frozen: FrozenCase,
    historical: [PlayerAction; 3],
    teacher: Observed,
    teacher_high: Observed,
    student: Observed,
    natural: Vec<Observed>,
    forced_highest: Observed,
    probes: Option<[Observed; 4]>,
}

struct Independent {
    actions: Vec<PlayerAction>,
    means: Vec<[Difference; 2]>,
    rows: [Vec<(f64, Vec<i64>)>; 2],
}

impl Independent {
    fn slot(&self, action: PlayerAction) -> usize {
        self.actions.iter().position(|&a| a == action).unwrap()
    }

    fn paired(&self, first: PlayerAction, second: PlayerAction) -> Estimate {
        let (a, b) = (self.slot(first), self.slot(second));
        self.rows.each_ref().map(|rows| {
            let mut diff = Difference::default();
            for (w, utilities) in rows {
                diff.add_weighted((utilities[a] - utilities[b]) as f64 / f64::from(BB), *w);
            }
            diff.statistics(1.)
        })
    }

    fn leaders(&self) -> [PlayerAction; 2] {
        std::array::from_fn(|scenario| {
            let best = (0..self.actions.len())
                .max_by(|&a, &b| {
                    let mean = |i: usize| self.means[i][scenario].statistics(1.).unwrap().mean_bb;
                    mean(a).total_cmp(&mean(b))
                })
                .unwrap();
            self.actions[best]
        })
    }
}

fn independent(
    teacher: &Teacher<'_>,
    markets: &[audit_behavior::Population; 3],
    run: &CaseRun,
) -> Independent {
    let state = &run.state;
    let hand = &state.hand;
    let hero = hand.to_act();
    let mut actions: Vec<_> = sizing::menu_wide(hand).into_iter().flatten().collect();
    for action in run.historical.into_iter().chain(
        [
            &run.teacher,
            &run.teacher_high,
            &run.student,
            &run.forced_highest,
        ]
        .into_iter()
        .chain(&run.natural)
        .chain(run.probes.iter().flatten())
        .map(|d| d.action),
    ) {
        if !actions.contains(&action) {
            actions.push(action);
        }
    }
    let mut means = vec![[Difference::default(); 2]; actions.len()];
    let mut rows = std::array::from_fn(|_| Vec::with_capacity(REFERENCE_SAMPLES as usize));
    let key = scramble(state.key ^ REFERENCE_DOMAIN);
    let mut rng = SmallRng::seed_from_u64(key);
    for i in 0..REFERENCE_SAMPLES {
        let mut imagined = hand.clone();
        imagined.resample_hidden(Some(hero), &mut rng);
        let rollout_key = scramble(key ^ (u64::from(i) << 32) ^ 0xb79a_2a38_4dc1_5565);
        for (m, scenario) in rows.iter_mut().enumerate() {
            let population = &markets[(state.market + m) % markets.len()];
            let weight = conditioned_weight(teacher, state, &imagined, population);
            let utilities: Vec<_> = actions
                .iter()
                .enumerate()
                .map(|(j, &a)| {
                    let value = rollout(
                        teacher,
                        population,
                        imagined.clone(),
                        state.pool,
                        hero,
                        a,
                        rollout_key,
                    );
                    means[j][m].add_weighted(value as f64 / f64::from(BB), weight);
                    value
                })
                .collect();
            scenario.push((weight, utilities));
        }
    }
    Independent {
        actions,
        means,
        rows,
    }
}

fn summarize(
    teacher: &Teacher<'_>,
    markets: &[audit_behavior::Population; 3],
    run: CaseRun,
) -> Value {
    let observed = independent(teacher, markets, &run);
    let [reference, old_teacher, old_student] = run.historical;
    let old_teacher_regret = observed.paired(reference, old_teacher);
    let old_student_regret = observed.paired(reference, old_student);
    let leaders = observed.leaders();
    let [first, second] = observed.paired(leaders[0], leaders[1]);
    let decisive = |estimate: Option<planning::RolloutEstimate>, sign: f64| {
        estimate.is_some_and(|e| {
            e.effective_samples >= 20.
                && sign * e.mean_bb > 2.9 * (e.variance_bb2 / (e.effective_samples - 1.)).sqrt()
        })
    };
    let robust_scenario_reversal = decisive(first, 1.) && decisive(second, -1.);
    let summarize_decision = |d: &Observed, control| {
        let regret = observed.paired(reference, d.action);
        let over_teacher = observed.paired(d.action, old_teacher);
        let over_student = observed.paired(d.action, old_student);
        let over_control = observed.paired(d.action, control);
        json!({
            "decision": d.summary,
            "reference_minus_decision_bb": regret,
            "decision_minus_historical_teacher_bb": over_teacher,
            "decision_minus_original_student_bb": over_student,
            "decision_minus_control_bb": over_control,
            "material_gain_over_control": clears(over_control, MATERIAL_BB),
            "material_regret_vs_historical_reference": clears(regret, MATERIAL_BB),
            "material_gain_over_both_historical_arms": clears(over_teacher, MATERIAL_BB) && clears(over_student, MATERIAL_BB),
        })
    };
    let mut control = run.student.action;
    let natural: Vec<_> = run
        .natural
        .iter()
        .enumerate()
        .map(|(tier, decision)| {
            let arm = json!({
                "tier": tier,
                "vs": if tier == 0 {"student_b"} else {"previous_tier"},
                "results": summarize_decision(decision, control),
            });
            control = decision.action;
            arm
        })
        .collect();
    let changed_with_budget = run.natural.windows(2).any(|p| p[0].action != p[1].action);
    let probes = run.probes.as_ref().map(|[full, range, response, hero]| {
        let compare_with_full = |probe: &Observed| {
            let matching_checkpoint = full.summary["checkpoints"]
                .as_array()
                .unwrap()
                .iter()
                .rev()
                .find_map(|baseline| {
                    probe.summary["checkpoints"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|point| point["samples"] == baseline["samples"])
                        .map(|point| (baseline, point))
                });
            let at_common_checkpoint = matching_checkpoint.map(|(baseline, point)| {
                let rankings_changed = (0..3)
                    .map(|m| baseline["rankings"][m] != point["rankings"][m])
                    .collect::<Vec<_>>();
                json!({
                    "samples": baseline["samples"],
                    "rankings_changed_by_model": rankings_changed,
                    "model_sensitive_full": baseline["model_sensitive"],
                    "model_sensitive_probe": point["model_sensitive"],
                    "supported_action_full": baseline["supported"],
                    "supported_action_probe": point["supported"],
                })
            });
            json!({
                "action_changed_from_full": probe.action != full.action,
                "comparison_at_common_checkpoint": at_common_checkpoint,
                "results": summarize_decision(probe, full.action),
            })
        };
        json!({
            "full": summarize_decision(full, run.natural[PROBE_TIER].action),
            "legacy_range": compare_with_full(range),
            "legacy_response": compare_with_full(response),
            "fixed_hero_continuation": compare_with_full(hero),
        })
    });
    json!({
        "frozen": run.frozen,
        "public_event_count": run.state.path.len(),
        "teacher": summarize_decision(&run.teacher, old_teacher),
        "teacher_high": summarize_decision(&run.teacher_high, run.teacher.action),
        "student_b": summarize_decision(&run.student, old_student),
        "adaptive_natural": natural,
        "adaptive_forced_highest": summarize_decision(&run.forced_highest, control),
        "component_probes": probes,
        "natural_action_changed_with_budget": changed_with_budget,
        "independent_reference": {
            "scenario_market_indices": [run.state.market, (run.state.market + 1) % markets.len()],
            "frozen_reference_minus_historical_teacher_bb": old_teacher_regret,
            "frozen_reference_minus_original_student_bb": old_student_regret,
            "historical_common_miss_replicated": clears(old_teacher_regret, MATERIAL_BB)
                && clears(old_student_regret, MATERIAL_BB),
            "mean_leaders": leaders.map(data::Action::from),
            "first_leader_minus_second_leader_bb": [first, second],
            "robust_scenario_reversal": robust_scenario_reversal,
            "values": observed.actions.iter().zip(observed.means).map(|(&a, v)| {
                json!({"action": data::Action::from(a), "q_bb": v.map(|d| d.statistics(1.))})
            }).collect::<Vec<_>>(),
        },
    })
}

pub(in super::super) fn run(
    teacher: &Teacher<'_>,
    original: &model::Model,
    config: &adaptive::Config,
    frozen: &Path,
) -> Result<Value, String> {
    let (mut frozen_cases, source) = frozen_cases(frozen)?;
    let markets = populations(teacher, SIZE_FINAL);
    let states = sample_positions(
        teacher,
        original,
        &markets,
        SIZE_FINAL,
        FROZEN_POSITIONS,
        false,
    )?;
    let mut matched = BTreeMap::new();
    for state in states {
        let key = state_key(&state);
        if let Some(frozen) = frozen_cases.remove(&key) {
            let historical = historical_choices(teacher, original, &state, &frozen)?;
            let prefix = public_prefix(teacher, &state)?;
            matched.insert(key, (state, frozen, historical, prefix));
        }
    }
    if !frozen_cases.is_empty() {
        return Err(format!(
            "failed to reproduce historical cases {:?}",
            frozen_cases.keys().collect::<Vec<_>>()
        ));
    }

    let mut natural_config = config.clone();
    natural_config.capture_curves = true;
    natural_config.force_analysis = false;
    natural_config.probe_axis = adaptive::ProbeAxis::Full;
    let mut forced_config = natural_config.clone();
    forced_config.force_analysis = true;
    let mut runs = Vec::with_capacity(FROZEN_COUNT);
    let mut probes_per_street = [0usize; 4];
    // Run timed decisions serially before starting parallel reference rollouts.
    for (_, (state, frozen, historical, prefix)) in matched {
        let evaluate = |policy, tier| {
            observe(
                teacher,
                original,
                &natural_config,
                &state,
                &prefix,
                policy,
                tier,
            )
        };
        let teacher_result = evaluate(adaptive::Policy::Teacher, 0)?;
        let teacher_high = evaluate(adaptive::Policy::TeacherHigh, HIGHEST_TIER)?;
        let student = evaluate(adaptive::Policy::Student, 0)?;
        let natural = (0..=HIGHEST_TIER)
            .map(|tier| evaluate(adaptive::Policy::Adaptive, tier))
            .collect::<Result<Vec<_>, _>>()?;
        let forced_highest = observe(
            teacher,
            original,
            &forced_config,
            &state,
            &prefix,
            adaptive::Policy::Adaptive,
            HIGHEST_TIER,
        )?;
        let probe_count = &mut probes_per_street[frozen.street as usize];
        let probes = if *probe_count < PROBES_PER_STREET {
            *probe_count += 1;
            let mut probe_config = forced_config.clone();
            let mut probe = |axis| {
                probe_config.probe_axis = axis;
                observe(
                    teacher,
                    original,
                    &probe_config,
                    &state,
                    &prefix,
                    adaptive::Policy::Adaptive,
                    PROBE_TIER,
                )
            };
            use adaptive::ProbeAxis::*;
            Some([
                probe(Full)?,
                probe(LegacyRange)?,
                probe(LegacyResponse)?,
                probe(FixedHeroContinuation)?,
            ])
        } else {
            None
        };
        runs.push(CaseRun {
            state,
            frozen,
            historical,
            teacher: teacher_result,
            teacher_high,
            student,
            natural,
            forced_highest,
            probes,
        });
    }
    let cases: Vec<_> = runs
        .into_par_iter()
        .map(|run| summarize(teacher, &markets, run))
        .collect();
    let count = |predicate: fn(&Value) -> bool| cases.iter().filter(|case| predicate(case)).count();
    let tier_summary: Vec<_> = adaptive::TIERS.iter().enumerate().map(|(tier, &name)| {
        let results = || cases.iter().map(move |case| &case["adaptive_natural"][tier]["results"]);
        let mut reliability_counts = BTreeMap::new();
        for result in results() {
            let label = result["decision"]["reliability"].as_str().unwrap();
            *reliability_counts.entry(label).or_insert(0u32) += 1;
        }
        json!({
            "tier": name,
            "budget_ms": config.budgets_ms[tier],
            "sampled_cases": results().filter(|r| r["decision"]["samples"].as_u64().unwrap() > 0).count(),
            "timed_out_cases": results().filter(|r| r["decision"]["timed_out"] == true).count(),
            "material_gain_over_both_historical_arms": results().filter(|r| r["material_gain_over_both_historical_arms"] == true).count(),
            "material_regret_vs_historical_reference": results().filter(|r| r["material_regret_vs_historical_reference"] == true).count(),
            "reliability_counts": reliability_counts,
        })
    }).collect();
    Ok(json!({
        "format": "zoom8-adaptive-historical-diagnostics-v1",
        "frozen_archive_sha256": ARCHIVE_SHA256,
        "input_sha256": source,
        "cohort_key_sha256": COHORT_SHA256,
        "historical_deck_domain": format!("{SIZE_FINAL:016x}"),
        "historical_selection": "Both Teacher and original Student B lost over 2 BB to the same selected action in both audit scenarios at 2.9 standard errors, with effective sample size at least 20.",
        "independent_rollout_domain": format!("{REFERENCE_DOMAIN:016x}"),
        "independent_samples_per_scenario": REFERENCE_SAMPLES,
        "independent_scope": "Fresh paired hidden deals and terminal utilities under the two historical audit opponent models, with v1 hero continuation. The historical reference action was selected on the frozen sample. Scenario leader comparisons are exploratory and use the fresh sample for both selection and estimation.",
        "forced_scope": "Highest-tier diagnostic with the scheduler's analysis gate and early stopping bypassed. Exact settlement and legal-action availability still apply.",
        "component_probe_scope": {
            "selection": "First three frozen cases in ascending identity order on each street.",
            "sample_design": "Same decision seed, draw cap, wall-clock allowance, and forced-analysis settings across the full model and each one-component replacement. Realized sample counts can differ under the deadline.",
            "checkpoint_comparison": "Each component comparison uses the last available checkpoint shared with the full model at the same number of completed draws.",
            "tier": adaptive::TIERS[PROBE_TIER],
            "budget_ms": config.budgets_ms[PROBE_TIER],
            "case_count": probes_per_street.iter().sum::<usize>(),
            "legacy_range": "Use the historical range assumptions with the current response and hero continuation rules.",
            "legacy_response": "Use the historical opponent response rules with the current range and hero continuation rules.",
            "fixed_hero_continuation": "Use v1 hero continuation in the third scenario with the current range and response rules.",
            "legacy_range_action_changes": count(|case| case["component_probes"]["legacy_range"]["action_changed_from_full"] == true),
            "legacy_response_action_changes": count(|case| case["component_probes"]["legacy_response"]["action_changed_from_full"] == true),
            "fixed_hero_continuation_action_changes": count(|case| case["component_probes"]["fixed_hero_continuation"]["action_changed_from_full"] == true),
        },
        "case_count": cases.len(),
        "tier_order": adaptive::TIERS,
        "budgets_ms": config.budgets_ms,
        "tier_summary": tier_summary,
        "summary": {
            "historical_teacher_inactive": count(|case| case["frozen"]["teacher_activated"] == false),
            "historical_reference_off_menu": count(|case| case["frozen"]["off_menu"] == true),
            "natural_action_changed_with_budget": count(|case| case["natural_action_changed_with_budget"] == true),
            "teacher_high_material_gain_over_teacher": count(|case| case["teacher_high"]["material_gain_over_control"] == true),
            "independent_robust_scenario_reversals": count(|case| case["independent_reference"]["robust_scenario_reversal"] == true),
            "independent_historical_common_misses_replicated": count(|case| case["independent_reference"]["historical_common_miss_replicated"] == true),
            "highest_natural_tier_material_gain_over_both_historical_arms": count(|case| case["adaptive_natural"][HIGHEST_TIER]["results"]["material_gain_over_both_historical_arms"] == true),
            "highest_natural_tier_material_regret_vs_historical_reference": count(|case| case["adaptive_natural"][HIGHEST_TIER]["results"]["material_regret_vs_historical_reference"] == true),
            "forced_highest_tier_material_regret_vs_historical_reference": count(|case| case["adaptive_forced_highest"]["material_regret_vs_historical_reference"] == true),
            "forced_highest_tier_material_gain_over_natural": count(|case| case["adaptive_forced_highest"]["material_gain_over_control"] == true),
        },
        "cases": cases,
    }))
}
