//! Public-state adapter, local practice and isolated Windows latency measurement.
use super::*;
use crate::engine::PlayerAction;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PublicMove {
    seat: usize,
    kind: String,
    raise_to_ticks: Option<u32>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PublicState {
    button: usize,
    hero: usize,
    stacks_ticks: [u32; 8],
    hero_cards: String,
    board: String,
    actions: Vec<PublicMove>,
    #[serde(default)]
    key: u64,
    #[serde(default)]
    observations: Option<PathBuf>,
    #[serde(default)]
    player_ids: Option<Vec<String>>,
}

fn placeholder_deck(hero: usize, hole: [u8; 2], board: &[u8]) -> Result<[u8; 52], String> {
    if hero >= 8 || ![0, 3, 4, 5].contains(&board.len()) {
        return Err("invalid seat or visible board length".into());
    }
    let mut remaining = [true; 52];
    let mut seen = hole.into_iter().chain(board.iter().copied());
    if seen.any(|c| {
        !remaining
            .get_mut(c as usize)
            .is_some_and(|unused| std::mem::replace(unused, false))
    }) {
        return Err("duplicate or invalid visible card".into());
    }
    let mut filler = (0..52u8).filter(|&c| remaining[c as usize]);
    Ok(std::array::from_fn(|i| {
        if (2 * hero..2 * hero + 2).contains(&i) {
            hole[i - 2 * hero]
        } else if (16..16 + board.len()).contains(&i) {
            board[i - 16]
        } else {
            filler.next().unwrap()
        }
    }))
}

fn replay(
    teacher: &Teacher<'_>,
    spot: &PublicState,
) -> Result<(Hand, league::PublicHistory, beliefs::History), String> {
    if spot.button >= 8
        || spot
            .stacks_ticks
            .iter()
            .any(|s| !(50 * BB..=300 * BB).contains(s))
    {
        return Err("invalid button or initial stack outside 50–300 original BB".into());
    }
    let hero: [u8; 2] = crate::cards::parse_cards(&spot.hero_cards)
        .ok_or("invalid hero cards")?
        .try_into()
        .map_err(|_| "need two hero cards")?;
    let board = crate::cards::parse_cards(&spot.board).ok_or("invalid board cards")?;
    let deck = placeholder_deck(spot.hero, hero, &board)?;
    let mut hand = deal(deck, &spot.stacks_ticks, teacher.fees, spot.button);
    let mut history = league::PublicHistory::default();
    let mut full = Vec::new();
    for (i, entry) in spot.actions.iter().enumerate() {
        if hand.is_terminal() || hand.to_act() != entry.seat {
            return Err(format!(
                "action {} has wrong actor or follows settlement",
                i + 1
            ));
        }
        let action = match (entry.kind.as_str(), entry.raise_to_ticks) {
            ("fold", None) => PlayerAction::Fold,
            ("check", None) if hand.can_check() => PlayerAction::CheckCall,
            ("call", None) if !hand.can_check() => PlayerAction::CheckCall,
            ("raise", Some(v)) => PlayerAction::RaiseTo(v),
            _ => return Err(format!("invalid action {}", i + 1)),
        };
        if !legal(&hand, action) {
            return Err(format!("action {} is outside legal bounds", i + 1));
        }
        history.record(&hand, action);
        full.push(beliefs::record(&hand, action));
        hand.apply(action);
        if !board.starts_with(hand.board()) {
            return Err("action sequence reveals cards missing from the supplied board".into());
        }
    }
    if hand.is_terminal() || hand.to_act() != spot.hero || hand.board() != board {
        return Err(
            "public state must end at the hero's turn with exactly the supplied visible board"
                .into(),
        );
    }
    Ok((hand, history, full))
}

pub(super) fn external(
    teacher: &Teacher<'_>,
    student: &model::Model,
    config: &Config,
    path: &Path,
    tier: usize,
) -> Result<serde_json::Value, String> {
    let started = Instant::now();
    let spot: PublicState = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let (hand, history, full) = replay(teacher, &spot)?;
    let rebuilt = start_time_us(started);
    let start_profile = Instant::now();
    let evidence = match (&spot.observations, &spot.player_ids) {
        (Some(file), Some(ids)) => {
            opponents::Profile::from_store(file, ids.clone())?.from_btn_relative(spot.button)
        }
        (None, None) => opponents::Profile {
            own: Default::default(),
            population: Default::default(),
        },
        _ => {
            return Err(
                "observations and eight BTN-first player IDs must be supplied together".into(),
            )
        }
    };
    let profile_us = start_time_us(start_profile);
    let mut diagnostics = config.clone();
    diagnostics.capture_curves = true;
    let decision = decide(
        Policy::Adaptive,
        teacher,
        student,
        &diagnostics,
        tier,
        &hand,
        &history,
        &full,
        &evidence,
        spot.key,
    );
    let estimates = student.explain(
        model::Student::B,
        teacher,
        &hand,
        &history,
        &evidence,
        decision.v1,
        &student.choose(
            model::Student::B,
            teacher,
            &hand,
            &history,
            &evidence,
            decision.v1,
        ),
    );
    Ok(
        serde_json::json!({"format":"zoom8-adaptive-public-decision-v1","tier":TIERS[tier],"budget_ms":config.budgets_ms[tier],
        "decision":decision,"student_estimates":estimates,"state_rebuild_us":rebuilt,"profile_load_us":profile_us,
        "adapter_total_us":start_time_us(started),"raise_to_min_max_ticks":hand.raise_bounds(),"state":spot}),
    )
}

struct Practice<'a> {
    teacher: &'a Teacher<'a>,
    student: &'a model::Model,
    config: &'a Config,
    market: &'a audit_behavior::Population,
    prior: opponents::Profile,
    pending: opponents::Counts,
    full: beliefs::History,
    history: league::PublicHistory,
    ordinals: Ordinals,
    tier: usize,
    pool: usize,
    hero: usize,
    seed: u64,
    hand_seed: u64,
    trace: bool,
}

impl crate::zoom8mix::LocalPolicy for Practice<'_> {
    fn begin_hand(&mut self, index: u64) {
        self.history = Default::default();
        self.full.clear();
        self.ordinals = Default::default();
        self.pending = Default::default();
        self.hand_seed = scramble(self.seed ^ index);
    }
    fn recommend(&mut self, hand: &Hand) -> (PlayerAction, usize) {
        let key = decision_seed(hand, &mut self.ordinals, self.hand_seed);
        if hand.to_act() != self.hero {
            return (self.market.action(hand, self.pool, key), 1);
        }
        let d = decide(
            Policy::Adaptive,
            self.teacher,
            self.student,
            self.config,
            self.tier,
            hand,
            &self.history,
            &self.full,
            &self.prior,
            key,
        );
        if self.trace {
            println!(
                "{}",
                serde_json::json!({"street":hand.street() as usize,"key":key,"public_prefix":self.full,"decision":d})
            );
        }
        (d.action, 0)
    }
    fn observe(&mut self, hand: &Hand, action: PlayerAction) {
        self.full.push(beliefs::record(hand, action));
        self.history.record(hand, action);
        if hand.to_act() != self.hero {
            self.pending.record(hand, action);
        }
    }
    fn settle(&mut self, _: &Hand) {
        self.prior.own.merge(&self.pending);
    }
}

pub(super) fn play(
    teacher: &Teacher<'_>,
    student: &model::Model,
    config: &Config,
    tier: usize,
    hands: u64,
    hero: Option<u8>,
    pool: usize,
    seed: u64,
    trace: bool,
) -> Result<(), String> {
    let market = audit_behavior::Population::new(0x992c_0365_8843_6cf7, teacher.fees);
    let mut player = Practice {
        teacher,
        student,
        config,
        market: &market,
        prior: market.profile(pool),
        pending: Default::default(),
        full: Vec::new(),
        history: Default::default(),
        ordinals: Default::default(),
        tier,
        pool,
        hero: hero.map_or(0, usize::from),
        seed,
        hand_seed: 0,
        trace,
    };
    crate::zoom8mix::play_session(
        hands,
        seed,
        None,
        hero,
        trace,
        teacher.fees,
        &random_stacks,
        &mut player,
        &["adaptive", "independent-opponent"],
    )
}

fn measure(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

fn record_value(stages: &mut BTreeMap<&'static str, Latency>, name: &'static str, t: u64) {
    stages.entry(name).or_default().add(t);
}

fn append(stages: &mut BTreeMap<&'static str, Latency>, name: &'static str, samples: Vec<u64>) {
    stages.entry(name).or_default().0.extend(samples);
}

pub(super) fn profile(
    teacher: &Teacher<'_>,
    student: &model::Model,
    config: &Config,
    hands: u32,
) -> Result<serde_json::Value, String> {
    let market = audit_behavior::Population::new(0xbc68_4ab1_5054_93c2, teacher.fees);
    let mut stages = BTreeMap::<&'static str, Latency>::new();
    let mut scopes = BTreeMap::<String, (u32, Latency, [Latency; 4])>::new();
    let mut adaptive: [Latency; 4] = Default::default();
    let mut timeouts = [0u32; 4];
    let mut draws = [0u64; 4];
    let mut by_model = [0u64; 2];
    let mut by_action = [[0u64; ACTIONS]; 2];
    let mut processed = 0u64;
    let mut total_actions = 0u64;
    let cpu = cpu_us();
    let wall = Instant::now();
    for i in 0..hands {
        let seed = scramble(u64::from(i) ^ 0x7cb0_5391_e2af_4426);
        let stacks = random_stacks(&mut SmallRng::seed_from_u64(seed ^ 0x09a2));
        let pool = i as usize % audit_behavior::POOLS.len();
        let prior = market.profile(pool);
        let mut hand = initial(seed, stacks, teacher.fees);
        let mut history = league::PublicHistory::default();
        let mut full = Vec::new();
        let mut prefix = Vec::new();
        let mut ordinals = Ordinals::default();
        while !hand.is_terminal() {
            let before = Instant::now();
            let actor = hand.to_act();
            let key = decision_seed(&hand, &mut ordinals, seed);
            let street = hand.street() as usize;
            let high = hand.n_raises() >= 2
                || hand.to_call() > 4 * BB
                || (0..8).any(|s| !hand.folded(s) && hand.all_in(s));
            let scope = scopes
                .entry(format!(
                    "{}/{}/{}/{}",
                    STREET_NAMES[street],
                    depth(&hand),
                    players(&hand),
                    if high { "pressure" } else { "normal" }
                ))
                .or_default();
            if scope.0 < 4 && menu(&hand).iter().flatten().count() > 1 {
                let rebuild = Instant::now();
                let public = PublicState {
                    button: hand.button(),
                    hero: actor,
                    stacks_ticks: stacks,
                    hero_cards: crate::cards::cards_str(&hand.hole(actor)),
                    board: crate::cards::cards_str(hand.board()),
                    actions: prefix.clone(),
                    key,
                    observations: None,
                    player_ids: None,
                };
                let (rebuilt, rebuilt_history, _) = replay(teacher, &public)?;
                record_value(&mut stages, "public_state_rebuild", measure(rebuild));
                let read = Instant::now();
                let snapshot = prior.clone();
                std::hint::black_box(snapshot.prefer_lookahead(&rebuilt));
                for seat in 0..8 {
                    std::hint::black_box(snapshot.opening_evidence(seat));
                }
                record_value(&mut stages, "profile_read_and_queries", measure(read));
                let profile_decision = decide(
                    Policy::Teacher,
                    teacher,
                    student,
                    config,
                    0,
                    &rebuilt,
                    &rebuilt_history,
                    &full,
                    &snapshot,
                    key,
                );
                record_value(
                    &mut stages,
                    "teacher_end_to_end_with_public_state_and_profile",
                    measure(before),
                );
                scope.1.add((profile_decision.elapsed_us * 1000.) as u64);
                let teacher_base = teacher.planner.base(&rebuilt);
                let simulation = Instant::now();
                let mut audit = ProjectionAudit {
                    timing: true,
                    ..Default::default()
                };
                let projection = teacher.planner.project_audit(
                    &rebuilt,
                    &rebuilt_history,
                    key,
                    teacher_base,
                    &mut audit,
                );
                record_value(
                    &mut stages,
                    "teacher_paired_all_actions_complete",
                    measure(simulation),
                );
                let choosing = Instant::now();
                std::hint::black_box(projection.choose(teacher_base));
                record_value(&mut stages, "teacher_action_selection", measure(choosing));
                by_model
                    .iter_mut()
                    .zip(&audit.model_ns)
                    .for_each(|(count, s)| *count += s.len() as u64);
                for m in 0..2 {
                    for (i, count) in by_action[m].iter_mut().enumerate() {
                        *count += audit.absolute[m][i]
                            .statistics(1.)
                            .map_or(0, |s| u64::from(s.samples));
                    }
                }
                total_actions += audit.sampled_actions;
                append(
                    &mut stages,
                    "hidden_deal_random_permutation_and_holes",
                    audit.hidden_deal_ns,
                );
                append(
                    &mut stages,
                    "future_board_assignment_from_same_permutation",
                    audit.future_board_ns,
                );
                append(
                    &mut stages,
                    "opponent_range_likelihood",
                    audit.range_likelihood_ns,
                );
                append(&mut stages, "single_rollout", audit.end_to_end_rollouts_ns);
                append(
                    &mut stages,
                    "terminal_main_sidepot_and_rake",
                    audit.settlements_ns,
                );
                let [a, b] = audit.model_ns;
                append(&mut stages, "scripted_model_one_draw_all_actions", a);
                append(&mut stages, "mixed_v1_model_one_draw_all_actions", b);
                for tier in 0..4 {
                    let d = decide(
                        Policy::Adaptive,
                        teacher,
                        student,
                        config,
                        tier,
                        &rebuilt,
                        &rebuilt_history,
                        &full,
                        &snapshot,
                        key,
                    );
                    adaptive[tier].add((d.elapsed_us * 1000.) as u64);
                    scope.2[tier].add((d.elapsed_us * 1000.) as u64);
                    timeouts[tier] += u32::from(d.timed_out);
                    draws[tier] += u64::from(d.samples);
                    if !legal(&rebuilt, d.action) {
                        return Err("profiler found illegal action".into());
                    }
                }
                scope.0 += 1;
                processed += 1;
            }
            let action = if actor == i as usize % 8 {
                teacher.planner.base(&hand)
            } else {
                market.action(&hand, pool, key)
            };
            full.push(beliefs::record(&hand, action));
            history.record(&hand, action);
            let kind = match action {
                PlayerAction::Fold => "fold",
                PlayerAction::CheckCall if hand.can_check() => "check",
                PlayerAction::CheckCall => "call",
                PlayerAction::RaiseTo(_) => "raise",
            };
            prefix.push(PublicMove {
                seat: actor,
                kind: kind.into(),
                raise_to_ticks: if let PlayerAction::RaiseTo(n) = action {
                    Some(n)
                } else {
                    None
                },
            });
            hand.apply(action);
        }
    }
    let stages: BTreeMap<_, _> = stages.into_iter().map(|(k, v)| (k, v.finish())).collect();
    let strata: BTreeMap<_, _> = scopes
        .into_iter()
        .filter(|(_, r)| r.0 > 0)
        .map(|(k, (n, t, a))| {
            (
                k,
                serde_json::json!({"n":n,"teacher":t.finish(),"adaptive":a.map(Latency::finish)}),
            )
        })
        .collect();
    Ok(
        serde_json::json!({"format":"zoom8-adaptive-isolated-windows-timing-v1","platform":std::env::consts::OS,
        "release":!cfg!(debug_assertions),"hands":hands,"profiled_decisions":processed,"scope":"local replay of visible state, in-memory decision calls, no concurrent matches or I/O in adaptive times",
        "cpu_us":cpu.zip(cpu_us()).map(|(a,b)|b-a),"wall_us":start_time_us(wall),"peak_working_set_bytes":peak_memory(),
        "timing_stages":stages,"by_scope":strata,"scope_bucket_order":["street","own_initial_depth_bin","2/3/4+ live","pressure"],
        "future_board_note":"Board and opponent cards share a non-replacement permutation; board-assignment time excludes that shared randomness.",
        "teacher_projection_comparison":"paired instrumentation forces old planner on sampled states; the end-to-end row uses its original activation gate",
        "isolated_adaptive_latency":adaptive.map(Latency::finish),"adaptive_timeouts":timeouts,"adaptive_draws":draws,
        "teacher_simulated_actions":total_actions,"teacher_draws_by_model":by_model,"teacher_evaluations_by_model_and_menu_slot":by_action}),
    )
}
