//! Independent synthetic opponents, chronological cohorts, and forecast export.
use super::*;
use public_range::{action_class, Model, Observation, Profiles, ACTION_CLASSES};
use serde_json::{json, Value};
use std::io::{BufWriter, Write};
use std::time::Duration;

pub(super) const SOURCES: [&str; 3] = ["audit_recipes", "rank_price_tree", "categorical_budget"];
pub(super) const STYLES: [&str; 6] = [
    "tight_aggressive",
    "loose_aggressive",
    "loose_passive",
    "tight_weak",
    "mixed",
    "unseen_combination",
];
const STYLE_COUNT: usize = STYLES.len();
const PROFILE_DOMAIN: u64 = 0x8e31_945a_790b_be9d;
const STACK_DOMAIN: u64 = 0x2410_fe72_5ec9_368a;
const PROFILE_HANDS: u64 = 760;
const AUDIT_STYLE: [usize; STYLE_COUNT] = [0, 1, 2, 3, 4, 6];
const TRAIN_DOMAIN: u64 = 0x6e51_a009_d932_3e67;
const VALIDATION_DOMAIN: u64 = 0x3d65_1b42_cbd2_a173;
const SEEN_DOMAIN: u64 = 0x97ea_0c76_a20e_1b94;
const UNSEEN_DOMAIN: u64 = 0xbac2_9487_6fa5_d9b4;
const HELD_SOURCE_DOMAIN: u64 = 0xc128_8e76_4b63_f090;
const SEEN_PLAYERS: u64 = 0xb64f_0c9b_cba6_a541;
const UNSEEN_PLAYERS: u64 = 0x5ac8_7224_31e3_2ba9;
const HELD_PLAYERS: u64 = 0x34fd_55a2_7f99_082d;
const HANDS_PER_SESSION: u64 = 24;
const FIT_STYLES: usize = 5;
const TRAIN_SESSIONS_PER_STYLE: u64 = 84;
const VALIDATION_SESSIONS_PER_STYLE: u64 = 12;
const TEST_SESSIONS_PER_STYLE: u64 = 18;
const REPLAY_PROFILE_SESSIONS: u64 = 8;
const RANGE_SAMPLE_DOMAIN: u64 = 0xdc73_0b52_4ae9_801b;
const RANGE_SAMPLE_DENOMINATOR: u64 = 192;
const FORECAST_DEADLINE_MS: u64 = 150;

fn channel(parts: [u64; 3]) -> u64 {
    let bytes = parts.map(u64::to_le_bytes).concat();
    u64::from_le_bytes(hash(&bytes)[..8].try_into().unwrap())
}

fn decision_draw(key: u64) -> f64 {
    (scramble(key) >> 11) as f64 * (1. / (1u64 << 53) as f64)
}

#[derive(Clone, Copy)]
struct Character {
    entry: i8,
    aggression: u8,
    price: f64,
    chips: f64,
    bluff: f64,
}

fn character(style: usize, seed: u64, seat: usize) -> Character {
    let variant = channel([seed, style as u64, seat as u64]);
    let style = if style == 4 {
        [1, 2, 0, 3, 2, 1, 3, 0][seat]
    } else {
        style
    };
    let (entry, aggression, price, chips, bluff) = match style {
        0 => (1, 3, 0.90, 0.75, 0.067),
        1 => (-1, 4, 1.12, 1.08, 0.142),
        2 => (-2, 1, 1.18, 0.42, 0.013),
        3 => (2, 0, 0.70, 0.38, 0.022),
        _ if variant & 1 == 0 => (2, 4, 1.16, 0.47, 0.156),
        _ => (-2, 2, 0.72, 1.33, 0.039),
    };
    Character {
        entry: entry + ((variant >> 8) % 3) as i8 - 1,
        aggression,
        price: price * (0.93 + decision_draw(variant ^ 21) * 0.14),
        chips: chips * (0.88 + decision_draw(variant ^ 112) * 0.24),
        bluff: bluff * (0.82 + decision_draw(variant ^ 809) * 0.36),
    }
}

#[derive(Clone, Copy)]
struct Spot {
    value: usize,
    draw: bool,
    odds: f64,
    pressure: usize,
    position: usize,
    committed: f64,
}

impl Spot {
    fn new(h: &Hand) -> Self {
        let seat = h.to_act();
        let hole = h.hole(seat);
        let board = h.board();
        let hi = rank(hole[0]).max(rank(hole[1]));
        let lo = rank(hole[0]).min(rank(hole[1]));
        let is_suited = suit(hole[0]) == suit(hole[1]);
        let (value, draw) = if board.is_empty() {
            let tier = if hi == lo {
                6 + usize::from(hi >= 6) + usize::from(hi >= 9) + usize::from(hi >= 11)
            } else if hi == 12 && lo >= 8 {
                7 + usize::from(lo >= 10) + usize::from(is_suited)
            } else if hi >= 10 && lo >= 8 {
                5 + usize::from(lo >= 9) + usize::from(is_suited)
            } else if is_suited && hi.abs_diff(lo) <= 2 && lo >= 4 {
                5
            } else {
                usize::from(hi >= 9) + usize::from(lo >= 7) + 2 * usize::from(is_suited)
            };
            (tier, is_suited && hi.abs_diff(lo) <= 3)
        } else {
            let mut ranks = [0u8; 13];
            let mut suits = [0u8; 4];
            let mut mask = 0u16;
            for &c in board.iter().chain(&hole) {
                let r = rank(c);
                suits[suit(c) as usize] += 1;
                ranks[r as usize] += 1;
                mask |= 1 << r;
            }
            let run = (0..=8)
                .map(|i| ((mask >> i) & 31).count_ones())
                .chain([(mask & 0x100f).count_ones()])
                .max()
                .unwrap();
            let flush = suits.into_iter().max().unwrap();
            let board_top = board.iter().copied().map(rank).max().unwrap();
            let pair = usize::from(ranks[hi as usize] > 1 || ranks[lo as usize] > 1);
            let t = board
                .iter()
                .filter(|&&c| rank(c) == hi || rank(c) == lo)
                .count();
            let distinct_pairs = ranks.iter().filter(|&&n| n >= 2).count();
            let largest = ranks.into_iter().max().unwrap();
            let value = if board.len() == 5 {
                let rank = crate::eval::eval_hole_board(&hole, board);
                let category = crate::eval::category(rank);
                match category {
                    0 => usize::from(hi >= 11),
                    1 if pair == 0 => 2,
                    1 if t > 0 && (hi == board_top || lo == board_top)
                        || hi == lo && hi > board_top =>
                    {
                        6
                    }
                    1 => 4 + usize::from(hi >= 10),
                    2 if pair == 0 => 4,
                    2 => 7,
                    3 => 8,
                    _ => 9,
                }
            } else if largest >= 4 || flush >= 5 || run == 5 || largest == 3 && distinct_pairs > 1 {
                9
            } else if largest == 3 && pair > 0 {
                8
            } else if distinct_pairs >= 2 && pair > 0 {
                7
            } else if t > 0 && (hi == board_top || lo == board_top) || hi == lo && hi > board_top {
                6
            } else if pair > 0 {
                4 + usize::from(hi >= 10)
            } else {
                usize::from(hi >= 10) + usize::from(distinct_pairs > 0)
            };
            (value, board.len() < 5 && (flush == 4 || run == 4))
        };
        let call = h.to_call().min(h.stack(seat));
        let pot = h.pot().saturating_add(call).max(1);
        Self {
            value,
            draw,
            odds: f64::from(call) / f64::from(pot),
            pressure: usize::from(h.n_raises().min(3)),
            position: (seat + 8 - h.button()) % 8,
            committed: f64::from(h.hand_commit(seat))
                / f64::from(h.hand_commit(seat).saturating_add(h.stack(seat)).max(1)),
        }
    }
}

fn concrete(h: &Hand, fraction: f64, jam: bool) -> PlayerAction {
    h.raise_bounds()
        .map_or(PlayerAction::CheckCall, |(lo, hi)| {
            let size = f64::from(h.pot().saturating_add(h.to_call())) * fraction;
            let target = if jam {
                hi
            } else {
                h.current_bet().saturating_add(size.round() as u32)
            };
            PlayerAction::RaiseTo(target.clamp(lo, hi))
        })
}

fn tree_action(h: &Hand, c: Character, key: u64) -> PlayerAction {
    let s = Spot::new(h);
    let late = matches!(s.position, 0 | 7);
    let pre = h.board().is_empty();
    let value = s.value + usize::from(s.draw && s.odds < 0.25);
    let qualifies = if pre {
        let minimum = (4i8 + c.entry + s.pressure as i8 - i8::from(late)).clamp(1, 9);
        value >= minimum as usize
    } else {
        let ceiling = [0., 0.05, 0.10, 0.16, 0.22, 0.27, 0.32, 0.47, 0.60, 1., 1.][value];
        s.odds <= c.price * ceiling
    };
    let raise_at = if pre {
        (8i32 - i32::from(c.aggression) / 2 + s.pressure as i32).min(10)
    } else {
        (9i32 - i32::from(c.aggression) / 2 + s.pressure as i32).min(10)
    };
    let bluff = !pre
        && late
        && s.pressure == 0
        && s.odds < 0.11
        && decision_draw(key ^ 0x04a3_08e3_42fa_f882) < c.bluff;
    if h.raise_bounds().is_some() && ((qualifies && value >= raise_at as usize) || bluff) {
        let jam = value >= 9 && h.stack(h.to_act()) <= h.pot() / 2;
        return concrete(h, c.chips * if value >= 9 { 1.1 } else { 0.72 }, jam);
    }
    if qualifies || h.can_check() {
        PlayerAction::CheckCall
    } else {
        PlayerAction::Fold
    }
}

fn categorical_action(h: &Hand, c: Character, key: u64) -> PlayerAction {
    // The next category is sampled from a card-band × price state table.
    // Position and chips already committed shift table mass; bet sizing
    // independently uses three discrete budget fractions.
    let s = Spot::new(h);
    let lane = (s.value / 2).min(4);
    let odds = s.odds / c.price;
    let price = usize::from(odds > 0.12) + usize::from(odds > 0.25) + usize::from(odds > 0.40);
    let mut fold = [83., 67., 41., 18., 6.][lane] + 12. * price as f64 + 4. * f64::from(c.entry);
    let mut passive = [15., 29., 46., 56., 45.][lane] + 4.5 * f64::from(s.draw);
    let mut raise = [2., 4., 13., 26., 49.][lane] * (0.28 + f64::from(c.aggression) * 0.30);
    raise += 32. * c.bluff * f64::from(matches!(s.position, 0 | 7));
    let band = (2. - s.committed).max(0.2);
    if s.pressure == 0 {
        raise *= band;
    } else {
        raise /= 1. + s.pressure as f64 * 0.45;
    }
    if h.can_check() {
        passive += fold.max(0.);
        fold = 0.;
    }
    if h.raise_bounds().is_none() {
        raise = 0.;
    }
    fold = fold.max(0.);
    let ticket = decision_draw(key ^ 0x2a9b_1738_1b51_d62f) * (fold + passive + raise);
    if ticket < fold {
        return PlayerAction::Fold;
    }
    if ticket < fold + passive {
        return PlayerAction::CheckCall;
    }
    let budget = decision_draw(key ^ 0xe7d2_4678_bc56_990d);
    let jam = lane == 4 && 2 * h.stack(h.to_act()) < 3 * h.pot() && budget > 0.80;
    let fraction = if budget < 0.55 {
        0.42
    } else if budget < 0.85 {
        0.86
    } else {
        1.40
    };
    concrete(h, fraction * c.chips, jam)
}

enum Source {
    Audit(Box<audit_behavior::Population>),
    Tree,
    Categorical,
}

pub(super) struct Population {
    seed: u64,
    source: Source,
    characters: [[Character; 8]; STYLE_COUNT],
    profiles: [opponents::Profile; STYLE_COUNT],
}

impl Population {
    pub(super) fn new(source: usize, seed: u64, fees: &Fees) -> Self {
        let mechanism = match source {
            0 => Source::Audit(Box::new(audit_behavior::Population::new(seed, fees))),
            1 => Source::Tree,
            2 => Source::Categorical,
            _ => panic!("unknown opponent source {source}"),
        };
        let mut value = Self {
            seed,
            source: mechanism,
            characters: std::array::from_fn(|style| {
                std::array::from_fn(|seat| character(style, seed, seat))
            }),
            profiles: std::array::from_fn(|_| opponents::Profile {
                own: Default::default(),
                population: Default::default(),
            }),
        };
        if let Source::Audit(audit) = &value.source {
            value.profiles = AUDIT_STYLE.map(|style| audit.profile(style));
        } else {
            let per_style: Vec<_> = (0..STYLE_COUNT)
                .into_par_iter()
                .map(|style| {
                    let mut counts = opponents::Counts::default();
                    let domain = channel([PROFILE_DOMAIN, seed, style as u64]);
                    for index in 0..PROFILE_HANDS {
                        value.play_deal(style, channel([domain, index, 0]), fees, |h, a| {
                            counts.record(h, a)
                        });
                    }
                    counts
                })
                .collect();
            value.profiles = std::array::from_fn(|style| {
                let mut population = opponents::Counts::default();
                for (index, counts) in per_style.iter().enumerate() {
                    if index != style {
                        population.merge(counts);
                    }
                }
                opponents::Profile {
                    own: per_style[style].clone(),
                    population,
                }
            });
        }
        value
    }

    pub(super) fn profile(&self, style: usize) -> opponents::Profile {
        self.profiles[style].clone()
    }

    pub(super) fn action(&self, h: &Hand, style: usize, key: u64) -> PlayerAction {
        let c = self.characters[style][h.to_act()];
        match &self.source {
            Source::Audit(audit) => audit.action(h, AUDIT_STYLE[style], key),
            Source::Tree => tree_action(h, c, key),
            Source::Categorical => categorical_action(h, c, key),
        }
    }

    pub(super) fn player_id(&self, style: usize, seat: usize) -> u64 {
        channel([self.seed, style as u64, seat as u64])
    }

    fn play_deal(
        &self,
        style: usize,
        deck_key: u64,
        fees: &Fees,
        mut record: impl FnMut(&Hand, PlayerAction),
    ) -> Hand {
        let mut rng = SmallRng::seed_from_u64(channel([deck_key, STACK_DOMAIN, 0]));
        let mut h = initial(deck_key, random_stacks(&mut rng), fees);
        let key = league::policy_seed(deck_key);
        let mut ordinals = Ordinals::default();
        while !h.is_terminal() {
            let action = self.action(&h, style, decision_seed(&h, &mut ordinals, key));
            record(&h, action);
            h.apply(action);
        }
        h
    }
}

#[derive(Clone, Copy)]
struct Session {
    domain: u64,
    source: usize,
    style: usize,
    epoch: u64,
}

impl Session {
    fn id(self) -> u64 {
        channel([
            self.domain,
            (self.source * STYLE_COUNT + self.style) as u64,
            self.epoch,
        ])
    }

    fn play(
        self,
        population: &Population,
        index: u64,
        fees: &Fees,
        callback: impl FnMut(&Hand, PlayerAction),
    ) -> Hand {
        population.play_deal(self.style, channel([self.id(), index, 0]), fees, callback)
    }
}

fn training_population(source: usize, fees: &Fees) -> Population {
    Population::new(source, channel([SEEN_PLAYERS, source as u64, 0]), fees)
}

pub(super) fn train(teacher: &Teacher<'_>) -> Result<(Vec<Observation>, Value), String> {
    let results: Vec<_> = (0..2)
        .into_par_iter()
        .map(|source| {
            let population = training_population(source, teacher.fees);
            (0..FIT_STYLES)
                .into_par_iter()
                .map(|style| {
                    let mut rows = Vec::new();
                    let mut labels = [[0u64; ACTION_CLASSES.len()]; 4];
                    let mut rejected = 0u64;
                    for epoch in 0..TRAIN_SESSIONS_PER_STYLE {
                        let session = Session {
                            domain: TRAIN_DOMAIN,
                            source,
                            style,
                            epoch,
                        };
                        for index in 0..HANDS_PER_SESSION {
                            session.play(&population, index, teacher.fees, |h, action| {
                                let sample = Observation::from_deal(h, action, h.hole(h.to_act()));
                                if let (Some(row), Some(class)) = (sample, action_class(h, action))
                                {
                                    rows.push(row);
                                    labels[h.street() as usize][class] += 1;
                                } else {
                                    rejected += 1;
                                }
                            });
                        }
                    }
                    (
                        rows,
                        json!({
                            "source": SOURCES[source],
                            "style": STYLES[style],
                            "sessions": TRAIN_SESSIONS_PER_STYLE,
                            "hands": TRAIN_SESSIONS_PER_STYLE * HANDS_PER_SESSION,
                            "labels_by_street_class": labels,
                            "rejected": rejected,
                        }),
                        rejected,
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut rows = Vec::new();
    let mut summaries = Vec::new();
    let mut rejected = 0;
    for (mut source_rows, summary, failures) in results.into_iter().flatten() {
        rows.append(&mut source_rows);
        summaries.push(summary);
        rejected += failures;
    }
    if rejected != 0 || rows.is_empty() {
        return Err(format!(
            "synthetic trainer collected {} accepted and {rejected} rejected actions",
            rows.len()
        ));
    }
    let info = json!({
        "format": "zoom8-public-range-training-v1",
        "labels": rows.len(),
        "sessions": 2 * FIT_STYLES as u64 * TRAIN_SESSIONS_PER_STYLE,
        "hands": 2 * FIT_STYLES as u64 * TRAIN_SESSIONS_PER_STYLE * HANDS_PER_SESSION,
        "hands_per_session": HANDS_PER_SESSION,
        "training_domain": format!("{TRAIN_DOMAIN:016x}"),
        "cohorts": summaries,
        "action_classes": ACTION_CLASSES,
        "folded_cards": "known only as synthetic supervision",
        "excluded_from_fit": {"source": SOURCES[2], "style_in_every_source": STYLES[5]},
    });
    Ok((rows, info))
}

fn public_meta(
    session: Session,
    split: &str,
    seen: bool,
    ids: &[u64; 8],
    index: u64,
    decision: usize,
    h: &Hand,
    class: usize,
) -> Value {
    let actor = h.to_act();
    let depth = f64::from(h.hand_commit(actor) + h.stack(actor)) / f64::from(BB);
    let band = if depth < 100. {
        "50-<100"
    } else if depth < 200. {
        "100-<200"
    } else {
        "200-300"
    };
    json!({
        "source": SOURCES[session.source],
        "style": STYLES[session.style],
        "split": split,
        "seen": if seen { "seen" } else { "unseen" },
        "session": format!("{:016x}", session.id()),
        "chronological_session": session.epoch,
        "hand": format!("{:016x}", channel([session.id(), index, 0])),
        "within_session_hand": index,
        "decision": decision,
        "player": format!("{:016x}", ids[actor]),
        "seat": actor,
        "position": (["BTN", "SB", "BB", "UTG", "UTG+1", "LJ", "HJ", "CO"][(actor + 8 - h.button()) % 8]),
        "street": (["preflop", "flop", "turn", "river"][h.street() as usize]),
        "action": ACTION_CLASSES[class],
        "size": if class < 3 { "none" } else { ACTION_CLASSES[class] },
        "depth": band,
        "depth_bb": depth,
    })
}

#[derive(Default, Serialize)]
struct ExportCount {
    terminal_hands: u64,
    all_action_labels: u64,
    public_forecasts: u64,
    ranges: u64,
    showdown_selected: u64,
    failed_forecasts: u64,
}

struct Recorder<'a> {
    fees: &'a Fees,
    model: &'a Model,
    writer: BufWriter<std::fs::File>,
}

impl Recorder<'_> {
    fn write(&mut self, row: Value) -> Result<(), String> {
        serde_json::to_writer(&mut self.writer, &row).map_err(|e| e.to_string())?;
        self.writer.write_all(b"\n").map_err(|e| e.to_string())
    }

    fn cohort(
        &mut self,
        population: &Population,
        split: &str,
        domain: u64,
        source: usize,
        style: usize,
        epochs: std::ops::Range<u64>,
        profiles: &mut Profiles,
    ) -> Result<ExportCount, String> {
        let seen = matches!(split, "validation" | "seen_test");
        let ids = std::array::from_fn(|seat| population.player_id(style, seat));
        let mut totals = ExportCount::default();
        for epoch in epochs {
            let session = Session {
                domain,
                source,
                style,
                epoch,
            };
            for index in 0..HANDS_PER_SESSION {
                let mut prefix = Vec::with_capacity(28);
                let mut items: Vec<(Value, Option<usize>)> = Vec::new();
                let mut errors = None;
                let final_hand = session.play(population, index, self.fees, |h, action| {
                    if errors.is_some() { return; }
                    let actor = h.to_act();
                    let private = h.hole(actor);
                    let decision = prefix.len();
                    let Some(class) = action_class(h, action) else {
                        errors = Some(format!("illegal synthetic action {action:?}"));
                        return;
                    };
                    let mut meta = public_meta(session, split, seen, &ids, index, decision, h, class);
                    let observed = profiles.get(ids[actor]);
                    meta["profile_state"] = if observed.is_some() { "history" } else { "cold" }.into();
                    meta["prior_public_observations"] =
                        json!(observed.map_or(0., |p| p.observations()));
                    let fitted = self.model.predict_action(h, private, observed);
                    let baseline = self.model.predict_action(h, private, None);
                    if let (Some(fitted), Some(baseline)) = (fitted, baseline) {
                        items.push((json!({
                            "kind": "conditional_action",
                            "label": class, "meta": meta,
                            "models": {"candidate": fitted.probabilities, "without_player_profile": baseline.probabilities},
                            "confidence": fitted.confidence,
                        }), None));
                        totals.all_action_labels += 1;
                    } else {
                        errors = Some("model rejected an actual legal actor hole and state".into());
                        return;
                    }
                    let sample_key = channel([session.id() ^ RANGE_SAMPLE_DOMAIN, index, decision as u64]);
                    if sample_key % RANGE_SAMPLE_DENOMINATOR == 0 {
                        let deadline = Instant::now() + Duration::from_millis(FORECAST_DEADLINE_MS);
                        let fitted = self.model.public_forecast(h, &prefix, profiles, &ids, deadline);
                        let pooled = self.model.public_forecast(h, &[], &Profiles::default(), &ids, deadline);
                        if let (Some(fitted), Some(pooled)) = (fitted, pooled) {
                            items.push((json!({
                                "kind": "public_action", "label": class, "meta": meta,
                                "models": {"candidate": fitted.probabilities, "unconditioned_population": pooled.probabilities},
                                "confidence": fitted.confidence,
                                "evidence_events": fitted.evidence_events,
                            }), None));
                            items.push((json!({
                                "kind": "private_combo",
                                "label": crate::search::combo_index(private[0], private[1]),
                                "meta": meta,
                                "board": h.board(),
                                "models": {"candidate": fitted.weights, "board_uniform": pooled.weights},
                            }), Some(actor)));
                            totals.public_forecasts += 1;
                            totals.ranges += 1;
                        } else {
                            totals.failed_forecasts += 1;
                        }
                    }
                    prefix.push((h.clone(), action));
                });
                if let Some(error) = errors {
                    return Err(error);
                }
                totals.terminal_hands += 1;
                for (mut row, actor) in items {
                    if let Some(actor) = actor {
                        let shown = final_hand.live_count() > 1 && !final_hand.folded(actor);
                        row["showdown_selected"] = shown.into();
                        totals.showdown_selected += u64::from(shown);
                    }
                    self.write(row)?;
                }
                for (before, action) in &prefix {
                    profiles.observe(ids[before.to_act()], before, *action);
                }
            }
        }
        Ok(totals)
    }
}

fn replay_public_training(
    population: &Population,
    source: usize,
    style: usize,
    fees: &Fees,
    profiles: &mut Profiles,
) {
    for epoch in (TRAIN_SESSIONS_PER_STYLE - REPLAY_PROFILE_SESSIONS)..TRAIN_SESSIONS_PER_STYLE {
        let session = Session {
            domain: TRAIN_DOMAIN,
            source,
            style,
            epoch,
        };
        for index in 0..HANDS_PER_SESSION {
            session.play(population, index, fees, |h, action| {
                profiles.observe(population.player_id(style, h.to_act()), h, action);
            });
        }
    }
}

pub(super) fn evaluate(
    teacher: &Teacher<'_>,
    model: &Model,
    output: &Path,
) -> Result<Value, String> {
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(|e| e.to_string())?;
    let mut recorder = Recorder {
        fees: teacher.fees,
        model,
        writer: BufWriter::new(file),
    };
    let mut report = Vec::new();
    let mut row_total = 0;
    let mut public_total = 0;
    let mut failed = 0;
    recorder.write(json!({
        "kind": "header", "format": "zoom8-public-range-wire-v1", "action_classes": ACTION_CLASSES,
        "private_combo_truth": "synthetic actual actor hole retained separately as a scoring label",
        "showdown_label": "simulated actor remained live at terminal with at least two live players",
        "showdown_propensity_known": false,
    }))?;
    let mut add = |split: &str, source: usize, style: usize, score: ExportCount| {
        row_total += score.all_action_labels;
        public_total += score.public_forecasts;
        failed += score.failed_forecasts;
        report.push(json!({"split": split, "source": SOURCES[source], "style": STYLES[style], "counts": score}));
    };
    for source in 0..2 {
        let public = training_population(source, teacher.fees);
        for style in 0..FIT_STYLES {
            let mut profiles = Profiles::default();
            replay_public_training(&public, source, style, teacher.fees, &mut profiles);
            let first = TRAIN_SESSIONS_PER_STYLE;
            let last = first + VALIDATION_SESSIONS_PER_STYLE;
            for (split, domain, epochs) in [
                ("validation", VALIDATION_DOMAIN, first..last),
                (
                    "seen_test",
                    SEEN_DOMAIN,
                    last..last + TEST_SESSIONS_PER_STYLE,
                ),
            ] {
                let counts = recorder.cohort(
                    &public,
                    split,
                    domain,
                    source,
                    style,
                    epochs,
                    &mut profiles,
                )?;
                add(split, source, style, counts);
            }
        }
        let cold = Population::new(
            source,
            channel([UNSEEN_PLAYERS, source as u64, 0]),
            teacher.fees,
        );
        for style in 0..STYLE_COUNT {
            let counts = recorder.cohort(
                &cold,
                "unseen_player_test",
                UNSEEN_DOMAIN,
                source,
                style,
                0..TEST_SESSIONS_PER_STYLE,
                &mut Profiles::default(),
            )?;
            add("unseen_player_test", source, style, counts);
        }
    }
    let held_source = 2;
    let held = Population::new(
        held_source,
        channel([HELD_PLAYERS, held_source as u64, 0]),
        teacher.fees,
    );
    for style in 0..STYLE_COUNT {
        let counts = recorder.cohort(
            &held,
            "held_source_test",
            HELD_SOURCE_DOMAIN,
            held_source,
            style,
            0..TEST_SESSIONS_PER_STYLE,
            &mut Profiles::default(),
        )?;
        add("held_source_test", held_source, style, counts);
    }
    recorder.writer.flush().map_err(|e| e.to_string())?;
    Ok(json!({
        "format": "zoom8-public-range-export-v1",
        "wire_path": output,
        "all_action_labels": row_total,
        "public_action_and_range_sample": public_total,
        "failed_or_late_forecasts": failed,
        "cohorts": report,
        "domains": [
            ["training", format!("{TRAIN_DOMAIN:016x}")],
            ["validation", format!("{VALIDATION_DOMAIN:016x}")],
            ["seen_test", format!("{SEEN_DOMAIN:016x}")],
            ["unseen_player_test", format!("{UNSEEN_DOMAIN:016x}")],
            ["held_source_test", format!("{HELD_SOURCE_DOMAIN:016x}")],
        ],
        "showdown": "selection-conditioned diagnostic; no propensity weighting claim",
    }))
}
