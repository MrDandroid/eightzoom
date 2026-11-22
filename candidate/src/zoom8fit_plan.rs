//! Bounded full-hand rollout planning with public-history-weighted hidden deals.
use super::*;
use crate::zoom8policy::{fast_continuation, visible_strength};
use league::{PublicHistory, SeenAction};
use std::time::Instant;

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long, default_value = "models/zoom8-fit-v1.nrf")]
    champion: PathBuf,
    #[arg(long, value_enum, default_value = "calibration")]
    split: Split,
    #[arg(long, default_value_t = 240, value_parser = clap::value_parser!(u32).range(2..=200000))]
    deals: u32,
    #[arg(long, default_value_t = 12, value_parser = clap::value_parser!(u32).range(8..=128))]
    samples: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Difference {
    samples: u32,
    mass: f64,
    square_mass: f64,
    sum: f64,
    square: f64,
}

impl Difference {
    #[cfg(test)]
    fn add(&mut self, delta: f64) {
        self.add_weighted(delta, 1.);
    }

    pub(super) fn add_weighted(&mut self, delta: f64, weight: f64) {
        self.samples += 1;
        self.mass += weight;
        self.square_mass += weight * weight;
        self.sum += weight * delta;
        self.square += weight * delta * delta;
    }

    pub(super) fn guarded_gain(self) -> f64 {
        if self.mass == 0. {
            return f64::NEG_INFINITY;
        }
        let n = self.mass * self.mass / self.square_mass;
        if n < 6.0 {
            return f64::NEG_INFINITY;
        }
        let mean = self.sum / self.mass;
        let variance = (self.square / self.mass - mean * mean).max(0.0);
        mean - 1.25 * (variance / (n - 1.0)).sqrt()
    }

    pub(super) fn statistics(self, multiplier: f64) -> Option<RolloutEstimate> {
        if self.mass == 0.0 {
            return None;
        }
        let mean = self.sum / self.mass;
        let n = self.mass * self.mass / self.square_mass;
        let variance = (self.square / self.mass - mean * mean).max(0.);
        let interval = (n > 1.0).then(|| 1.96 * (variance / (n - 1.0)).sqrt() * multiplier);
        Some(RolloutEstimate {
            samples: self.samples,
            effective_samples: n,
            mean_bb: mean * multiplier,
            variance_bb2: variance * multiplier * multiplier,
            interval95_bb: interval
                .map(|half| [mean * multiplier - half, mean * multiplier + half]),
        })
    }
}

#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct RolloutEstimate {
    pub(super) samples: u32,
    pub(super) effective_samples: f64,
    pub(super) mean_bb: f64,
    pub(super) variance_bb2: f64,
    pub(super) interval95_bb: Option<[f64; 2]>,
}

#[derive(Default)]
pub(super) struct ProjectionAudit {
    pub(super) timing: bool,
    pub(super) settlements_ns: Vec<u64>,
    pub(super) end_to_end_rollouts_ns: Vec<u64>,
    pub(super) sampled_actions: u64,
    pub(super) absolute: [[Difference; ACTIONS]; 2],
    pub(super) complete_draws: u32,
    pub(super) hidden_deal_ns: Vec<u64>,
    pub(super) future_board_ns: Vec<u64>,
    pub(super) range_likelihood_ns: Vec<u64>,
    pub(super) model_ns: [Vec<u64>; 2],
}

#[derive(Debug, PartialEq)]
pub(super) struct Projection {
    pub(super) moves: Moves,
    pub(super) estimates: [[Difference; ACTIONS]; 2],
}

impl Projection {
    fn new(moves: Moves) -> Self {
        Self {
            moves,
            estimates: Default::default(),
        }
    }

    pub(super) fn choose(&self, base: PlayerAction) -> PlayerAction {
        let mut picked = base;
        let mut best = 0.10;
        for (i, action) in self.moves.iter().enumerate() {
            let Some(action) = *action else { continue };
            let gain = self.estimates[0][i]
                .guarded_gain()
                .min(self.estimates[1][i].guarded_gain());
            if gain > best {
                picked = action;
                best = gain;
            }
        }
        picked
    }

    fn gain(&self, action: PlayerAction) -> f64 {
        self.moves
            .iter()
            .position(|&a| a == Some(action))
            .map_or(f64::NEG_INFINITY, |i| {
                self.estimates[0][i]
                    .guarded_gain()
                    .min(self.estimates[1][i].guarded_gain())
            })
    }
}

fn action_likelihood(move_seen: SeenAction, power: f64, preflop: bool) -> f64 {
    let sigmoid = |x: f64| 1. / (1. + (-x).exp());
    let pressure = f64::from(move_seen.raises.min(3));
    let call_center = if preflop { 0.43 } else { 0.27 };
    let raise_center = if preflop { 0.58 } else { 0.66 };
    let interest = sigmoid(10. * (power - call_center - 0.5 * move_seen.price - 0.035 * pressure));
    let aggression = sigmoid(12. * (power - raise_center - 0.038 * pressure));
    let estimate = match move_seen.action {
        PlayerAction::Fold => 1. - interest,
        PlayerAction::CheckCall if move_seen.facing => interest * (1. - 0.75 * aggression),
        PlayerAction::CheckCall => 1. - 0.80 * aggression,
        PlayerAction::RaiseTo(_) => aggression,
    };
    0.15 + 0.85 * estimate
}

pub(super) fn range_weight(hand: &Hand, history: &PublicHistory) -> f64 {
    let hero = hand.to_act();
    let board = hand.board();
    let mut weight = 1.0;
    for other in (0..8).filter(|&seat| seat != hero && !hand.folded(seat)) {
        let hole = hand.hole(other);
        for (street, moves) in history
            .moves
            .iter()
            .enumerate()
            .take(hand.street() as usize + 1)
        {
            let Some(action) = moves[other] else { continue };
            let board_len = [0, 3, 4, 5][street];
            let power = visible_strength(hole, &board[..board_len]);
            weight *= action_likelihood(action, power, street == 0);
        }
    }
    // Temper the product because actions along a hand are dependent and
    // these are approximate likelihoods, not measured independent facts.
    weight.sqrt().max(0.025)
}

pub(super) struct Planner<'a> {
    pub(super) anchor: &'a StackPolicy,
    pub(super) rounds: &'a [Round],
    pub(super) samples: u32,
}

impl Planner<'_> {
    pub(super) fn base(&self, hand: &Hand) -> PlayerAction {
        decide(hand, self.anchor, self.rounds).0
    }

    fn endpoint(
        &self,
        mut hand: Hand,
        hero: usize,
        first: PlayerAction,
        key: u64,
        model: usize,
        profile: Option<&opponents::Profile>,
        audit: Option<&mut ProjectionAudit>,
    ) -> i64 {
        let start = audit.as_ref().filter(|a| a.timing).map(|_| Instant::now());
        let mut actions = 1;
        hand.apply(first);
        let mut ordinals = Ordinals::default();
        while !hand.is_terminal() {
            let actor = hand.to_act();
            let decision_key = decision_seed(&hand, &mut ordinals, key);
            let style = scramble(key ^ (actor as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let action = if actor == hero {
                self.base(&hand)
            } else if model == 0 {
                fast_continuation(&hand, style, &mut SmallRng::seed_from_u64(decision_key))
            } else {
                // Mostly incumbent continuation plus persistent seat diversity.
                if style % 3 == 0 {
                    fast_continuation(&hand, style, &mut SmallRng::seed_from_u64(decision_key))
                } else {
                    self.base(&hand)
                }
            };
            let action = if actor != hero {
                profile.map_or(action, |profile| profile.shape(&hand, action, decision_key))
            } else {
                action
            };
            hand.apply(action);
            actions += 1;
        }
        let settle = start.map(|_| Instant::now());
        let result = hand.utilities()[hero];
        if let Some(audit) = audit.filter(|a| a.timing) {
            audit.sampled_actions += actions;
            audit
                .settlements_ns
                .push(settle.unwrap().elapsed().as_nanos() as u64);
            audit
                .end_to_end_rollouts_ns
                .push(start.unwrap().elapsed().as_nanos() as u64);
        }
        result
    }

    fn project(
        &self,
        hand: &Hand,
        history: &PublicHistory,
        key: u64,
        base: PlayerAction,
        profile: Option<&opponents::Profile>,
    ) -> Projection {
        self.project_inner(hand, history, key, base, profile, None, None)
    }

    pub(super) fn project_audit(
        &self,
        hand: &Hand,
        history: &PublicHistory,
        key: u64,
        base: PlayerAction,
        audit: &mut ProjectionAudit,
    ) -> Projection {
        self.project_inner(hand, history, key, base, None, Some(audit), None)
    }

    pub(super) fn project_until(
        &self, hand: &Hand, history: &PublicHistory, key: u64, base: PlayerAction,
        audit: &mut ProjectionAudit, deadline: Instant,
    ) -> Projection {
        self.project_inner(hand, history, key, base, None, Some(audit), Some(deadline))
    }

    fn project_inner(
        &self,
        hand: &Hand,
        history: &PublicHistory,
        key: u64,
        base: PlayerAction,
        profile: Option<&opponents::Profile>,
        mut audit: Option<&mut ProjectionAudit>,
        deadline: Option<Instant>,
    ) -> Projection {
        let moves = menu(hand);
        let mut result = Projection::new(moves);
        let hero = hand.to_act();
        let norm = f64::from(public_pot(hand) + hand.to_call().min(hand.stack(hero)));
        let mut rng = SmallRng::seed_from_u64(scramble(key ^ 0x66a4_efbc_80a5_e384));
        for i in 0..self.samples {
            if deadline.is_some_and(|stop| Instant::now() >= stop) { break; }
            let sample_key = scramble(key ^ u64::from(i));
            let mut imagined = hand.clone();
            let measuring = audit.as_ref().is_some_and(|a|a.timing);
            if measuring {
                let [deal,board] = imagined.resample_hidden_profiled(Some(hero),&mut rng);
                let audit=audit.as_deref_mut().unwrap();
                audit.hidden_deal_ns.push(deal);
                audit.future_board_ns.push(board);
            } else {
                imagined.resample_hidden(Some(hero), &mut rng);
            }
            let range_started = measuring.then(Instant::now);
            let weight = range_weight(&imagined, history);
            if let Some(started)=range_started {
                audit.as_deref_mut().unwrap().range_likelihood_ns.push(started.elapsed().as_nanos() as u64);
            }
            for model in 0..2 {
                let model_started = measuring.then(Instant::now);
                let reference = self.endpoint(
                    imagined.clone(),
                    hero,
                    base,
                    sample_key,
                    model,
                    profile,
                    audit.as_deref_mut(),
                );
                for (slot, action) in moves.iter().enumerate() {
                    if let Some(action) = *action {
                        if action == base && audit.is_none() {
                            continue;
                        }
                        let payoff = if action == base {
                            reference
                        } else {
                            self.endpoint(
                                imagined.clone(),
                                hero,
                                action,
                                sample_key,
                                model,
                                profile,
                                audit.as_deref_mut(),
                            )
                        };
                        if let Some(audit) = audit.as_deref_mut() {
                            audit.absolute[model][slot]
                                .add_weighted(payoff as f64 / f64::from(BB), weight);
                        }
                        if action == base {
                            continue;
                        }
                        result.estimates[model][slot]
                            .add_weighted((payoff - reference) as f64 / norm, weight);
                    }
                }
                if let Some(started)=model_started {
                    audit.as_deref_mut().unwrap().model_ns[model].push(started.elapsed().as_nanos() as u64);
                }
            }
            if let Some(audit)=audit.as_deref_mut() {audit.complete_draws+=1;}
        }
        result
    }

    pub(super) fn accepts(&self, hand: &Hand, base: PlayerAction) -> bool {
        menu(hand).iter().flatten().count() > 1
            && (hand.n_raises() != 0
                || hand.live_count() <= 4
                || base != self.anchor.decide(hand).0)
            && crate::exact_river::dominant_action(hand).is_none()
    }

    pub(super) fn action(
        &self,
        hand: &Hand,
        history: &PublicHistory,
        key: u64,
        profile: Option<&opponents::Profile>,
    ) -> PlayerAction {
        self.action_with_proposal(hand, history, key, profile, None)
    }

    pub(super) fn action_with_proposal(
        &self,
        hand: &Hand,
        history: &PublicHistory,
        key: u64,
        profile: Option<&opponents::Profile>,
        proposal: Option<(PlayerAction, bool)>,
    ) -> PlayerAction {
        let base = self.base(hand);
        if !self.accepts(hand, base) {
            return base;
        }
        let projection = self.project(hand, history, key, base, profile);
        let selected = projection.choose(base);
        if let Some((action, wide)) = proposal {
            if selected == base && action != base && (wide || projection.gain(action) > 0.) {
                return action;
            }
        }
        selected
    }
}

pub(super) fn run(
    args: Args,
    anchor: &StackPolicy,
    anchor_hash: [u8; 32],
    fees: &Fees,
) -> Result<(), String> {
    let (champion, champion_hash) = read(&args.champion, anchor_hash, fees)?;
    let planner = Planner {
        anchor,
        rounds: &champion.rounds,
        samples: args.samples,
    };
    let challenger_hash = hash(
        &[
            champion_hash.as_slice(),
            b"zoom8-history-lookahead-v1",
            &args.samples.to_le_bytes(),
        ]
        .concat(),
    );
    let reference =
        |hand: &Hand, _, _: &PublicHistory, _: Option<&opponents::Profile>| planner.base(hand);
    let challenger = |hand: &Hand, key, history: &PublicHistory, _: Option<&opponents::Profile>| {
        planner.action(hand, history, key, None)
    };
    let start = Instant::now();
    let report = league::evaluate(league::Experiment {
        fees,
        candidate: &challenger,
        champion: &reference,
        adaptive_ablation: None,
        candidate_hash: challenger_hash,
        champion_hash,
        anchor_hash,
        suite: league::Suite::Lookahead,
        split: args.split,
        deals: args.deals,
    })?;
    let report = serde_json::json!({
        "evaluation": report,
        "lookahead": "resampled opponent cards and runout, weighted by public action likelihoods; paired full-hand utilities against two continuations",
        "samples_per_decision": args.samples,
        "elapsed_seconds": start.elapsed().as_secs_f64(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(test)]
#[path = "zoom8fit_plan_tests.rs"]
mod tests;
