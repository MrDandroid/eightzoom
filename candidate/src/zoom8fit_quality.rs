//! Independently versioned practice candidate. No released policy/model is changed.
//! Rollouts are model estimates, not a GTO oracle or evidence of playing strength.
use super::*;
use crate::engine::Street;
use serde_json::{json, Value};
use std::time::Duration;
#[derive(Clone, Default, Serialize, Deserialize)]
pub(crate) struct Profiles(public_range::Profiles);
impl Profiles {
    pub(crate) fn observe(&mut self, id: u64, h: &Hand, a: PlayerAction) {
        self.0.observe(id, h, a);
    }
}
pub(crate) const VERSION: &str = "practice-quality-v1";
pub(crate) const NPC_VERSION: &str = "parameterized-practice-v1";

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Config {
    pub max_ms: u64,
    pub min_samples: u32,
    pub max_samples: u32,
    pub batch_samples: u32,
    pub confidence_z: f64,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            max_ms: 2800,
            min_samples: 32,
            max_samples: 2048,
            batch_samples: 16,
            confidence_z: 1.96,
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub(crate) struct PlayerParameters {
    pub player_id: u64,
    pub style: String,
    pub looseness: f64,
    pub aggression: f64,
    pub bluff: f64,
    pub price_sensitivity: f64,
    pub size_preference: f64,
    pub draw_persistence: f64,
}
fn unit(key: u64) -> f64 {
    (scramble(key) >> 11) as f64 / (1u64 << 53) as f64
}
impl PlayerParameters {
    pub(crate) fn generate(seed: u64, id: u64, style: &str) -> Self {
        let key = scramble(seed ^ id.wrapping_mul(0x9e3779b97f4a7c15));
        let style = if style == "mixed" {
            [
                "tight_aggressive",
                "loose_aggressive",
                "loose_passive",
                "tight_passive",
            ][(key % 4) as usize]
        } else {
            style
        };
        let (loose, agg, bluff, price, size) = match style {
            "tight_aggressive" | "tag" => (-0.12, 0.85, 0.10, 1.15, 0.65),
            "loose_aggressive" | "lag" => (0.12, 1.25, 0.23, 0.8, 0.82),
            "loose_passive" | "lp" => (0.19, -0.6, 0.025, 0.65, 0.43),
            "tight_passive" | "tight_weak" | "tp" => (-0.18, -0.5, 0.035, 1.5, 0.48),
            _ => (0.03, 0.5, 0.15, 1.15, 0.6),
        };
        Self {
            player_id: id,
            style: style.into(),
            looseness: loose + (unit(key ^ 11) - 0.5) * 0.15,
            aggression: agg + (unit(key ^ 23) - 0.5) * 0.7,
            bluff: bluff * (0.65 + unit(key ^ 37) * 0.7),
            price_sensitivity: price * (0.8 + unit(key ^ 41) * 0.4),
            size_preference: size * (0.8 + unit(key ^ 59) * 0.4),
            draw_persistence: 0.6 + unit(key ^ 61) * 0.8,
        }
    }
}
/// Largest live opponent's street reach; previous-street investment never
/// incorrectly truncates a newly contested side pot to the shortest stack.
pub(crate) fn effective_raise_to(h: &Hand) -> Option<u32> {
    let hero = h.to_act();
    let (lo, hi) = h.raise_bounds()?;
    let cover = (0..h.num_players())
        .filter(|&p| p != hero && !h.folded(p))
        .map(|p| h.street_commit(p) + h.stack(p))
        .max().unwrap_or(0);
    if cover <= h.current_bet() { return None; }
    // A deep bettor cannot legally make a short all-in on behalf of another
    // player. Keep the minimum legal bet; its unavoidable excess is refunded.
    Some(hi.min(cover.max(lo)))
}
pub(crate) fn menu(h: &Hand) -> Vec<PlayerAction> {
    if h.is_terminal() {
        return vec![];
    }
    let mut out = Vec::new();
    if !h.can_check() {
        out.push(PlayerAction::Fold);
    }
    out.push(PlayerAction::CheckCall);
    if let (Some((lo, _)), Some(cap)) = (h.raise_bounds(), effective_raise_to(h)) {
        if cap < lo {
            return out;
        }
        let pot = public_pot(h).saturating_add(h.to_call());
        let wager = h.current_bet();
        let amounts = if h.street() == Street::Preflop {
            vec![
                4 * BB,
                5 * BB,
                lo,
                wager.saturating_mul(3),
                wager.saturating_mul(4),
                cap,
            ]
        } else {
            vec![
                wager + pot / 3,
                wager + pot / 2,
                wager + pot * 3 / 4,
                wager + pot,
                lo,
                cap,
            ]
        };
        for amount in amounts {
            let action = PlayerAction::RaiseTo(amount.clamp(lo, cap));
            if !out.contains(&action) {
                out.push(action);
            }
        }
    }
    out
}
fn draw_features(h: &Hand) -> (f64, f64) {
    if h.board().is_empty() || h.board().len() == 5 {
        return (0., 0.);
    }
    let hole = h.hole(h.to_act());
    let mut suits = [0u8; 4];
    let mut mask = 0u16;
    let mut board_suits = [0u8; 4];
    for &c in h.board() {
        board_suits[suit(c) as usize] += 1;
    }
    for &c in h.board().iter().chain(hole.iter()) {
        suits[suit(c) as usize] += 1;
        mask |= 1 << rank(c);
    }
    let run = (0..=8)
        .map(|i| ((mask >> i) & 31).count_ones())
        .chain([(mask & 0x100f).count_ones()])
        .max()
        .unwrap_or(0);
    let flush =
        suits.iter().any(|&n| n == 4) && hole.iter().any(|&c| board_suits[suit(c) as usize] >= 2);
    let draw = 0.12 * f64::from(flush) + if run == 4 { 0.10 } else { 0. };
    let wet = f64::from(board_suits.iter().copied().max().unwrap_or(0) >= 2) * 0.06;
    (draw, wet)
}
/// Contextual multinomial utility model used only for practice/continuations.
/// It sees exactly the acting player's cards and the current public board.
pub(crate) fn probabilities(h: &Hand, p: &PlayerParameters) -> Vec<(PlayerAction, f64)> {
    let actions = menu(h);
    if actions.is_empty() {
        return vec![];
    }
    let hero = h.to_act();
    let pot = f64::from(public_pot(h));
    let cost = f64::from(h.to_call().min(h.stack(hero)));
    let odds = cost / (pot + cost).max(1.);
    let depth = f64::from(h.stack(hero)) / pot.max(1.);
    let position = (hero + 8 - h.button()) % 8;
    let behind = if h.street() == Street::Preflop {
        (11 - position) % 8
    } else {
        (8 - position) % 8
    };
    let power = crate::zoom8policy::visible_strength(h.hole(hero), h.board());
    let (draw, wet) = draw_features(h);
    let multi = f64::from(h.live_count().saturating_sub(2) as u32)
        * if h.street() == Street::Preflop {
            0.35
        } else {
            1.
        };
    let pressure = f64::from(h.n_raises());
    let pre = h.street() == Street::Preflop;
    let investment = f64::from(h.hand_commit(hero)) / (pot + f64::from(h.stack(hero))).max(1.);
    let position_bonus = if position == 0 {
        0.07
    } else {
        0.008 * position as f64
    };
    let value = power + p.looseness + position_bonus - 0.024 * multi - 0.008 * behind as f64;
    let mut weights: Vec<_> = actions
        .into_iter()
        .map(|a| {
            let utility = match a {
                PlayerAction::Fold => 0.,
                PlayerAction::CheckCall if cost == 0. => 0.15,
                PlayerAction::CheckCall => {
                    let future_cost = if h.board().len() == 5 {
                        0.
                    } else {
                        0.055 * depth.min(4.) * (1. - power)
                    };
                    6.*(value+draw*p.draw_persistence-odds*p.price_sensitivity-0.26-future_cost)
                -0.28*pressure+0.15*investment
                // First entry limping has isolation/position and realization costs.
                -if pre&&h.n_raises()==0 {0.5+0.07*behind as f64+p.aggression.max(0.)*0.25}else{0.}
                }
                PlayerAction::RaiseTo(to) => {
                    let sizing =
                        f64::from(to.saturating_sub(h.current_bet())) / (pot + cost).max(1.);
                    let bluff = p.bluff * (1. - power) * (1. + draw * 2.) / (1. + multi);
                    8. * (value - 0.53) + p.aggression + bluff * 5. + draw * 2.
                        - wet
                        - 0.36 * pressure
                        - (sizing - p.size_preference).abs() * 0.7
                        - sizing.max(1.).ln() * ((1. - power) * 1.5 + 0.2 * multi)
                        + if pre && h.n_raises() == 0 { 0.35 } else { 0. }
                }
            };
            (a, utility.clamp(-30., 30.).exp())
        })
        .collect();
    let total = weights.iter().map(|x| x.1).sum::<f64>();
    for row in &mut weights {
        row.1 /= total;
    }
    weights
}
pub(crate) fn npc(h: &Hand, p: &PlayerParameters, seed: u64) -> PlayerAction {
    let mut ticket = unit(seed);
    let dist = probabilities(h, p);
    for &(a, w) in &dist {
        ticket -= w;
        if ticket <= 0. {
            return a;
        }
    }
    dist.last().map_or(PlayerAction::CheckCall, |x| x.0)
}

/// Decision structure is recorded separately from hand strength and chosen action.
pub(crate) fn preflop_structure(h: &Hand, path: &[(Hand, PlayerAction)]) -> &'static str {
    if h.street() != Street::Preflop {
        return "postflop";
    }
    let last_raise = path.iter().rposition(|(before, a)| {
        before.street() == Street::Preflop && matches!(a, PlayerAction::RaiseTo(_))
    });
    if let Some(i) = last_raise {
        let (before, a) = &path[i];
        if let PlayerAction::RaiseTo(to) = a {
            if *to == before.street_commit(before.to_act()) + before.stack(before.to_act()) {
                return "facing_all_in";
            }
        }
    }
    let calls = path
        .iter()
        .skip(last_raise.map_or(0, |i| i + 1))
        .filter(|(before, a)| {
            before.street() == Street::Preflop
                && !before.can_check()
                && *a == PlayerAction::CheckCall
        })
        .count();
    match (h.n_raises(), calls) {
        (0, 0) => "first_entry",
        (0, 1) => "one_limp",
        (0, _) => "multiple_limp",
        (1, 0) => "single_open",
        (1, _) => "open_and_calls",
        (2, _) => "facing_three_bet",
        _ => "facing_four_bet_plus",
    }
}
pub(crate) struct Engine {
    model: public_range::Model,
}
pub(crate) struct Decision {
    pub action: PlayerAction,
    pub diagnostics: Value,
}
#[derive(Default, Clone, Copy)]
struct Moments {
    n: u32,
    sum: f64,
    square: f64,
}
impl Moments {
    fn add(&mut self, x: f64) {
        self.n += 1;
        self.sum += x;
        self.square += x * x;
    }
    fn mean(self) -> f64 {
        self.sum / f64::from(self.n.max(1))
    }
    fn se(self) -> f64 {
        if self.n < 2 {
            return 1e9;
        }
        ((self.square - f64::from(self.n) * self.mean().powi(2)).max(0.)
            / f64::from(self.n - 1)
            / f64::from(self.n))
        .sqrt()
    }
}
impl Engine {
    /// Frozen synthetic population prior, generated independently of evaluation deals.
    /// No per-decision fitting or future observations enter the posterior.
    pub(crate) fn new(fees: &Fees) -> Self {
        let mut rows = Vec::new();
        let styles = [
            "tight_aggressive",
            "loose_aggressive",
            "loose_passive",
            "tight_passive",
            "mixed",
        ];
        for i in 0..128u64 {
            let key = scramble(0x514c54595052494f ^ i);
            let players: [PlayerParameters; 8] = std::array::from_fn(|s| {
                PlayerParameters::generate(key, s as u64, styles[(i as usize + s) % 5])
            });
            let mut h = initial(key, [100 * BB; 8], fees);
            let mut ordinal = 0;
            while !h.is_terminal() {
                let actor = h.to_act();
                let a = npc(&h, &players[actor], scramble(key ^ ordinal));
                if let Some(row) = public_range::Observation::from_deal(&h, a, h.hole(actor)) {
                    rows.push(row);
                }
                h.apply(a);
                ordinal += 1;
            }
        }
        Self {
            model: public_range::Model::fit(&rows, public_range::Config::default()),
        }
    }
    fn endpoint(
        mut h: Hand,
        first: PlayerAction,
        players: &[PlayerParameters; 8],
        model: usize,
        key: u64,
        hero: usize,
        deadline: Instant,
    ) -> Option<f64> {
        h.apply(first);
        let mut n = 0u64;
        while !h.is_terminal() {
            if n % 8 == 0 && Instant::now() >= deadline {
                return None;
            }
            let actor = h.to_act();
            let mut p = players[actor].clone();
            if model == 1 {
                p.aggression += 0.45;
                p.bluff *= 1.6;
                p.price_sensitivity *= 0.85;
            }
            if model == 2 {
                p.aggression -= 0.35;
                p.bluff *= 0.55;
                p.price_sensitivity *= 1.2;
            }
            let a = npc(
                &h,
                &p,
                scramble(key ^ n.wrapping_mul(0x9e3779b97f4a7c15) ^ (actor as u64)),
            );
            h.apply(a);
            n += 1;
        }
        Some(h.utilities()[hero] as f64 / f64::from(BB))
    }
    pub(crate) fn decide(
        &self,
        h: &Hand,
        path: &[(Hand, PlayerAction)],
        profiles: &Profiles,
        ids: &[u64; 8],
        players: &[PlayerParameters; 8],
        seed: u64,
        config: &Config,
    ) -> Decision {
        self.decide_with_baseline(
            h,
            path,
            profiles,
            ids,
            players,
            seed,
            config,
            PlayerAction::CheckCall,
        )
    }
    pub(crate) fn decide_with_baseline(
        &self,
        h: &Hand,
        path: &[(Hand, PlayerAction)],
        profiles: &Profiles,
        ids: &[u64; 8],
        players: &[PlayerParameters; 8],
        seed: u64,
        config: &Config,
        supplied_baseline: PlayerAction,
    ) -> Decision {
        let started = Instant::now();
        let deadline = started + Duration::from_millis(config.max_ms.clamp(1, 3000) * 9 / 10);
        let hero = h.to_act();
        let mut actions = menu(h);
        let fallback = match supplied_baseline {
            PlayerAction::RaiseTo(to) => {
                if let (Some((lo, _)), Some(cap)) = (h.raise_bounds(), effective_raise_to(h)) {
                    if cap >= lo {
                        PlayerAction::RaiseTo(to.clamp(lo, cap))
                    } else {
                        PlayerAction::CheckCall
                    }
                } else {
                    PlayerAction::CheckCall
                }
            }
            PlayerAction::Fold if h.can_check() => PlayerAction::CheckCall,
            a => a,
        };
        if !actions.contains(&fallback) {
            actions.push(fallback);
        }

        let prepared = self
            .model
            .prepare_with_trace(h, path, &profiles.0, ids, deadline);
        let mut stats = vec![[Moments::default(); 3]; actions.len()];
        let mut paired = vec![[Moments::default(); 3]; actions.len()];
        let mut active = vec![true; actions.len()];
        let mut draws = 0;
        let mut rejected = 0;
        let mut reason = None;
        let mut rng = SmallRng::seed_from_u64(seed ^ 0x5155414c495459);
        let baseline = actions.iter().position(|a| *a == fallback).unwrap_or(0);
        if let Some(ref ranges) = prepared {
            'draw: for i in 0..config.max_samples.clamp(1, 100_000) {
                if Instant::now() >= deadline {
                    reason = Some("TIME_BUDGET");
                    break;
                }
                let Some(world) = ranges.world(h, &mut rng) else {
                    rejected += 1;
                    continue;
                };
                let key = scramble(seed ^ u64::from(i));
                let mut values = vec![[0.; 3]; actions.len()];
                for model in 0..3 {
                    for (slot, &action) in actions.iter().enumerate() {
                        if !active[slot] && slot != baseline {
                            continue;
                        }
                        let Some(ev) = Self::endpoint(
                            world.clone(),
                            action,
                            players,
                            model,
                            key,
                            hero,
                            deadline,
                        ) else {
                            reason = Some("TIME_BUDGET");
                            break 'draw;
                        };
                        values[slot][model] = ev;
                    }
                }
                draws += 1;
                for slot in 0..actions.len() {
                    if active[slot] || slot == baseline {
                        for model in 0..3 {
                            stats[slot][model].add(values[slot][model]);
                            paired[slot][model].add(values[slot][model] - values[baseline][model]);
                        }
                    }
                }
                if draws >= config.min_samples.max(16)
                    && draws % config.batch_samples.clamp(1, 1024) == 0
                {
                    let z = if config.confidence_z.is_finite() {
                        config.confidence_z.clamp(1., 4.)
                    } else {
                        1.96
                    };
                    let score =
                        |slot: usize| paired[slot].iter().map(|m| m.mean()).sum::<f64>() / 3.;
                    let best = (0..actions.len())
                        .filter(|&s| active[s])
                        .max_by(|&a, &b| score(a).total_cmp(&score(b)))
                        .unwrap_or(baseline);
                    let best_lower =
                        score(best) - z * paired[best].iter().map(|m| m.se()).fold(0., f64::max);
                    for slot in 0..actions.len() {
                        if slot != best
                            && slot != baseline
                            && active[slot]
                            && score(slot)
                                + z * paired[slot].iter().map(|m| m.se()).fold(0., f64::max)
                                < best_lower
                        {
                            active[slot] = false;
                        }
                    }
                    if active.iter().filter(|&&a| a).count() <= 1 {
                        break;
                    }
                }
            }
        } else {
            reason = Some("RANGE_PREPARATION_TIMEOUT");
        }
        let enough = draws >= config.min_samples.max(16);
        let mut chosen = baseline;
        let mut model_best = [baseline; 3];
        if enough {
            for model in 0..3 {
                model_best[model] = (0..actions.len())
                    .filter(|&s| active[s])
                    .max_by(|&a, &b| stats[a][model].mean().total_cmp(&stats[b][model].mean()))
                    .unwrap_or(baseline);
            }
            chosen = (0..actions.len())
                .filter(|&s| active[s])
                .max_by(|&a, &b| {
                    let score = |s: usize| {
                        paired[s]
                            .iter()
                            .map(|m| m.mean() - 0.5 * m.se())
                            .sum::<f64>()
                            / 3.
                    };
                    score(a).total_cmp(&score(b))
                })
                .unwrap_or(baseline);
        } else if reason.is_none() {
            reason = Some(if config.max_samples < config.min_samples.max(16) {
                "INVALID_SAMPLE_BOUNDS"
            } else {
                "INSUFFICIENT_SAMPLES"
            });
        }
        let sensitive = model_best.iter().any(|&s| s != model_best[0]);
        let z = if config.confidence_z.is_finite() {
            config.confidence_z.clamp(1., 4.)
        } else {
            1.96
        };
        let supported_gain =
            enough && chosen != baseline && paired[chosen].iter().all(|m| m.mean() > z * m.se());
        let low_confidence = !supported_gain
            || prepared
                .as_ref()
                .is_some_and(|p| p.metrics.low_confidence > 0);
        let uncertain_revert = enough && chosen != baseline && !supported_gain;
        if uncertain_revert {
            chosen = baseline;
            reason = Some("UNCERTAIN_ACTION_VALUES");
        }
        let used_fallback = !enough || uncertain_revert;

        let estimates:Vec<Value>=actions.iter().enumerate().map(|(s,a)|json!({"action":format!("{:?}",a),"active":active[s],"models":(0..3).map(|m|json!({"model":m,"samples":stats[s][m].n,"mean_net_bb":stats[s][m].mean(),"sampling_se_bb":(stats[s][m].n>=2).then(||stats[s][m].se()),"paired_delta_bb":paired[s][m].mean()})).collect::<Vec<_>>()})).collect();
        let mut diagnostics = json!({"version":VERSION,"opponent_version":NPC_VERSION,"status":if sensitive{"MODEL_SENSITIVE"}else if low_confidence{"LOW_CONFIDENCE"}else if !enough{"FALLBACK"}else{"ESTIMATED"},
            "fallback":used_fallback,"fallback_reason":if used_fallback{reason}else{None},"model_sensitive":sensitive,"low_confidence":low_confidence,"baseline_action":format!("{:?}",fallback),"budget_stop":reason,"samples":draws,"rejected_worlds":rejected,"elapsed_us":started.elapsed().as_micros() as u64,
            "preflop_structure":preflop_structure(h,path),"visible_state":{"actor":hero,"hole":h.hole(hero),"board":h.board(),"street":h.street() as u8,"pot":h.pot(),"call":h.to_call(),"commits":(0..8).map(|s|h.hand_commit(s)).collect::<Vec<_>>(),"stacks":(0..8).map(|s|h.stack(s)).collect::<Vec<_>>(),"effective_raise_to_ticks":effective_raise_to(h)},
            "range_metrics":prepared.as_ref().map(|p|&p.metrics),"ranges_before_after":prepared.as_ref().map(|p|&p.trace),
            "range_posteriors":prepared.as_ref().map(|p|(0..8).filter(|&s|s!=hero).map(|s|json!({"seat":s,"weights":p.weights(s)})).collect::<Vec<_>>()),
            "action_estimates":estimates,"model_best_indices":model_best,"player_parameters":players,"profile":profiles,"config":config,
            "uncertainty":{"sampling":"Monte Carlo terminal payoff standard errors; repeated adaptive selection intervals are descriptive","ranges":"synthetic prior; shrinkage for sparse personal public observations","continuation":"three parameter perturbations, correlated model assumptions, not exhaustive"}});
        diagnostics["elapsed_us"] = json!(started.elapsed().as_micros() as u64);
        Decision {
            action: actions.get(chosen).copied().unwrap_or(fallback),
            diagnostics,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_short_opponent_can_still_be_put_all_in_by_a_legal_minimum_bet() {
        let mut stacks = [20_000; 8];
        stacks[5] = 500;
        let mut h = crate::zoom8mix::deal(crate::cards::fresh_deck(), &stacks, &Fees::default(), 0);
        while h.board().is_empty() { h.apply(PlayerAction::CheckCall); }
        for seat in 0..8 { if seat != 1 && seat != 5 { h.fold_seat(seat).unwrap(); } }
        assert_eq!(h.to_act(), 1);
        assert_eq!(h.stack(5), 100);
        assert_eq!(h.raise_bounds().unwrap().0, 200);
        assert!(menu(&h).contains(&PlayerAction::RaiseTo(200)));
        let mut wager = h.clone(); wager.apply(PlayerAction::RaiseTo(200));
        wager.apply(PlayerAction::CheckCall);
        assert!(wager.is_terminal());
        assert_eq!(wager.utilities().iter().sum::<i64>(), -(wager.rake_chips() as i64));
    }
    #[test]
    fn nonempty_public_history_ignores_every_opponents_hole_and_future_board() {
        let engine = Engine::new(&Fees::default());
        let mut h = initial(0x98_20261123, [100 * BB; 8], &Fees::default());
        let hero = h.to_act();
        let mut path = Vec::new();
        loop {
            path.push((h.clone(), PlayerAction::CheckCall));
            h.apply(PlayerAction::CheckCall);
            if h.to_act() == hero && h.board().len() >= 3 { break; }
            assert!(!h.is_terminal());
        }
        let ids = std::array::from_fn(|i| i as u64);
        let players = std::array::from_fn(|i| PlayerParameters::generate(88, ids[i], "mixed"));
        let config = Config { max_ms: 3000, min_samples: 16, max_samples: 16, ..Config::default() };
        let original = engine.decide_with_baseline(&h, &path, &Profiles::default(), &ids, &players, 55, &config, PlayerAction::CheckCall);
        let mut rng = SmallRng::seed_from_u64(0xBADCAFE);
        h.resample_hidden(Some(hero), &mut rng);
        for (before, _) in &mut path { before.resample_hidden(Some(hero), &mut rng); }
        let changed = engine.decide_with_baseline(&h, &path, &Profiles::default(), &ids, &players, 55, &config, PlayerAction::CheckCall);
        assert_eq!(original.action, changed.action);
        for field in ["visible_state", "range_metrics", "ranges_before_after", "range_posteriors", "action_estimates"] {
            assert_eq!(original.diagnostics[field], changed.diagnostics[field], "field {field}");
        }
    }
    #[test]
    fn identity_parameters_do_not_depend_on_seat() {
        let a = PlayerParameters::generate(77, 991, "mixed");
        assert_eq!(a, PlayerParameters::generate(77, 991, "mixed"));
        assert_ne!(a, PlayerParameters::generate(77, 992, "mixed"));
    }
    #[test]
    fn menu_caps_to_largest_live_reach_and_preserves_opens() {
        let mut stacks = [200 * BB; 8];
        stacks[5] = 50 * BB;
        let h = initial(19, stacks, &Fees::default());
        let choices = menu(&h);
        assert!(choices.contains(&PlayerAction::RaiseTo(4 * BB)));
        assert!(choices.contains(&PlayerAction::RaiseTo(5 * BB)));
        assert!(effective_raise_to(&h).unwrap() > 50 * BB);
        let mut rng = SmallRng::seed_from_u64(445);
        for _ in 0..32 {
            let mut h = initial(rng.random(), stacks, &Fees::default());
            while !h.is_terminal() {
                let actions = menu(&h);
                for &a in &actions {
                    assert!(adaptive::legal(&h, a));
                    if let PlayerAction::RaiseTo(to) = a {
                        assert!(to <= effective_raise_to(&h).unwrap());
                    }
                }
                let a = actions[rng.random_range(0..actions.len())];
                h.apply(a);
            }
        }
    }
    #[test]
    fn npc_hidden_cards_and_future_runout_invariant() {
        let h = initial(118, [100 * BB; 8], &Fees::default());
        let actor = h.to_act();
        let p = PlayerParameters::generate(89, 111, "mixed");
        let original = probabilities(&h, &p);
        for seed in 0..12 {
            let mut other = h.clone();
            other.resample_hidden(Some(actor), &mut SmallRng::seed_from_u64(seed));
            assert_eq!(original, probabilities(&other, &p));
        }
    }
    #[test]
    fn candidate_private_resampling_invariant() {
        let engine = Engine::new(&Fees::default());
        let h = initial(809, [100 * BB; 8], &Fees::default());
        let ids = std::array::from_fn(|i| i as u64);
        let players = std::array::from_fn(|i| PlayerParameters::generate(88, ids[i], "mixed"));
        let cfg = Config {
            max_ms: 3000,
            min_samples: 16,
            max_samples: 16,
            ..Config::default()
        };
        let a = engine.decide(&h, &[], &Profiles::default(), &ids, &players, 55, &cfg);
        let mut other = h.clone();
        other.resample_hidden(Some(h.to_act()), &mut SmallRng::seed_from_u64(1234));
        let b = engine.decide(&other, &[], &Profiles::default(), &ids, &players, 55, &cfg);
        assert_eq!(a.action, b.action);
        assert_eq!(
            a.diagnostics["action_estimates"],
            b.diagnostics["action_estimates"]
        );
        assert_eq!(
            a.diagnostics["visible_state"],
            b.diagnostics["visible_state"]
        );
    }
    #[test]
    fn public_preflop_structures_and_postflop_sizes_are_explicit() {
        let mut h = initial(95, [200 * BB; 8], &Fees::default());
        let mut path = Vec::new();
        assert_eq!(preflop_structure(&h, &path), "first_entry");
        let mut step = |h: &mut Hand, a: PlayerAction| {
            path.push((h.clone(), a));
            h.apply(a);
        };
        step(&mut h, PlayerAction::CheckCall);
        assert_eq!(preflop_structure(&h, &path), "one_limp");
        path.push((h.clone(), PlayerAction::CheckCall));
        h.apply(PlayerAction::CheckCall);
        assert_eq!(preflop_structure(&h, &path), "multiple_limp");
        path.push((h.clone(), PlayerAction::RaiseTo(5 * BB)));
        h.apply(PlayerAction::RaiseTo(5 * BB));
        assert_eq!(preflop_structure(&h, &path), "single_open");
        path.push((h.clone(), PlayerAction::CheckCall));
        h.apply(PlayerAction::CheckCall);
        assert_eq!(preflop_structure(&h, &path), "open_and_calls");
        for expected in ["facing_three_bet", "facing_four_bet_plus"] {
            let a = PlayerAction::RaiseTo(h.raise_bounds().unwrap().0);
            path.push((h.clone(), a));
            h.apply(a);
            assert_eq!(preflop_structure(&h, &path), expected);
        }
        let mut h = initial(199, [200 * BB; 8], &Fees::default());
        while h.street() == Street::Preflop {
            h.apply(PlayerAction::CheckCall);
        }
        let choices = menu(&h);
        let pot = public_pot(&h);
        for to in [pot / 3, pot / 2, pot * 3 / 4, pot] {
            assert!(choices.contains(&PlayerAction::RaiseTo(to)));
        }
    }
    #[test]
    fn npc_responds_to_price_without_hidden_equity_sampling() {
        let h = initial(19, [200 * BB; 8], &Fees::default());
        let mut cheap = h.clone();
        cheap.apply(PlayerAction::RaiseTo(4 * BB));
        let mut expensive = h;
        expensive.apply(PlayerAction::RaiseTo(25 * BB));
        assert_eq!(
            cheap.hole(cheap.to_act()),
            expensive.hole(expensive.to_act())
        );
        let p = PlayerParameters::generate(24, 77, "tight_passive");
        let fold = |h: &Hand| {
            probabilities(h, &p)
                .iter()
                .find(|x| x.0 == PlayerAction::Fold)
                .unwrap()
                .1
        };
        assert!(fold(&expensive) > fold(&cheap));
    }
    #[test]
    fn controlled_premium_entry_diagnostic() {
        let fees = Fees::default();
        let engine = Engine::new(&fees);
        let ids = std::array::from_fn(|i| i as u64);
        let players = std::array::from_fn(|i| PlayerParameters::generate(88, ids[i], "mixed"));
        for (name, high, low, suited) in [
            ("AKo", 12, 11, false),
            ("AQo", 12, 10, false),
            ("JJ", 9, 9, false),
        ] {
            let seed = (0..20000)
                .find(|&seed| {
                    let h = initial(seed, [100 * BB; 8], &fees);
                    let c = h.hole(h.to_act());
                    rank(c[0]).max(rank(c[1])) == high
                        && rank(c[0]).min(rank(c[1])) == low
                        && (suit(c[0]) == suit(c[1])) == suited
                })
                .unwrap();
            for depth in [50, 150, 300] {
                let h = initial(seed, [depth * BB; 8], &fees);
                let mut fold = 0.;
                let mut limp = 0.;
                let mut raise = 0.;
                for id in 0..100 {
                    let p = PlayerParameters::generate(817, id, "tight_aggressive");
                    for (a, w) in probabilities(&h, &p) {
                        match a {
                            PlayerAction::Fold => fold += w,
                            PlayerAction::CheckCall => limp += w,
                            PlayerAction::RaiseTo(_) => raise += w,
                        }
                    }
                }
                let d = engine.decide(
                    &h,
                    &[],
                    &Profiles::default(),
                    &ids,
                    &players,
                    919,
                    &Config {
                        min_samples: 16,
                        max_samples: 16,
                        ..Config::default()
                    },
                );
                assert_eq!(d.diagnostics["samples"], 16);
                assert!(adaptive::legal(&h, d.action));
                eprintln!("PREMIUM_ENTRY hand={} depth={} seed={} npc_tag_fold={:.4} npc_tag_limp={:.4} npc_tag_raise={:.4} candidate={:?} status={}",name,depth,seed,fold/100.,limp/100.,raise/100.,d.action,d.diagnostics["status"]);
            }
        }
    }
}
