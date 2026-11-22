//! Offline opponent adaptation from disjoint, public-only action observations.
use super::*;
use league::{PublicHistory, POOLS};
use std::time::Instant;

const SCOPES: usize = 32;
pub(super) const PORTFOLIO_SAMPLES: u32 = 32;
const MIN_SUPPORT: u32 = 24;
const OBSERVATION_DOMAIN: u64 = 0xfe14_2cd7_1189_303a;
const FORECAST_DOMAIN: u64 = 0x895f_32a4_2091_b1bb;

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long, default_value = "models/zoom8-fit-v1.nrf")]
    champion: PathBuf,
    #[arg(long, value_enum, default_value = "calibration")]
    split: Split,
    #[arg(long, value_parser = clap::value_parser!(u32).range(2..=200000), default_value_t = 240)]
    deals: u32,
    #[arg(long, value_parser = clap::value_parser!(u32).range(8..=128), default_value_t = 12)]
    samples: u32,
    #[arg(long, value_parser = clap::value_parser!(u32).range(64..=20000), default_value_t = 1500)]
    observation_hands: u32,
    /// Compare to the fitted champion instead of comparing against fixed lookahead.
    #[arg(long)]
    base_control: bool,
    /// Select fixed lookahead only against consistently aggressive lineups.
    #[arg(long, requires = "base_control")]
    portfolio: bool,
    /// Use the separate integration deck suite for the portfolio.
    #[arg(long, requires = "portfolio", conflicts_with = "cfr")]
    integration: bool,
    #[arg(long)]
    forecast_only: bool,
    #[arg(long, requires_all = ["portfolio", "diverse_cfr"])]
    cfr: Option<PathBuf>,
    #[arg(long, requires = "cfr")]
    diverse_cfr: Option<PathBuf>,
    #[arg(long, requires = "cfr")]
    against_portfolio: bool,
    /// Permit the regret proposal if the default planner defers to the base policy.
    #[arg(long, requires = "cfr")]
    wide_cfr: bool,
    /// Use the same observation warmup and population prior as local practice.
    #[arg(long, requires = "portfolio", conflicts_with_all = ["integration", "cfr"])]
    practice_profiles: bool,
}

fn category(action: PlayerAction) -> usize {
    match action {
        PlayerAction::Fold => 0,
        PlayerAction::CheckCall => 1,
        PlayerAction::RaiseTo(_) => 2,
    }
}

fn scope(hand: &Hand) -> (usize, bool, bool) {
    let street = hand.street() as usize;
    let facing = !hand.can_check();
    let raise = hand.raise_bounds().is_some();
    let opening = if !facing {
        3
    } else if street == 0 {
        usize::from(hand.n_raises().min(2))
    } else {
        usize::from(hand.n_raises() >= 2)
    };
    (
        (street * 4 + opening) * 2 + usize::from(raise),
        facing,
        raise,
    )
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub(super) struct Counts {
    seats: [[[u32; 3]; SCOPES]; 8],
}

impl Counts {
    pub(super) fn record(&mut self, hand: &Hand, action: PlayerAction) {
        let (slot, _, _) = scope(hand);
        let value = &mut self.seats[hand.to_act()][slot][category(action)];
        *value = value.saturating_add(1);
    }

    pub(super) fn merge(&mut self, other: &Self) {
        for (player, other) in self.seats.iter_mut().zip(&other.seats) {
            for (spot, other) in player.iter_mut().zip(other) {
                for (event, other) in spot.iter_mut().zip(other) {
                    *event = event.saturating_add(*other);
                }
            }
        }
    }

    pub(super) fn observations(&self) -> u64 {
        self.seats
            .iter()
            .flatten()
            .flatten()
            .map(|&n| u64::from(n))
            .sum()
    }
}

#[derive(Clone, Copy)]
struct Prediction {
    personal: [f64; 3],
    population: [f64; 3],
    samples: u32,
}

fn posterior(own: [u32; 3], pool: [u32; 3], facing: bool, raise: bool) -> Prediction {
    let allowed = [facing, true, raise];
    let total: f64 = pool
        .iter()
        .zip(allowed)
        .filter_map(|(n, allow)| allow.then_some(f64::from(*n) + 1.))
        .sum();
    let population = std::array::from_fn(|i| {
        if allowed[i] {
            (f64::from(pool[i]) + 1.) / total
        } else {
            0.
        }
    });
    let supported: u32 = own
        .iter()
        .zip(allowed)
        .filter_map(|(n, allow)| allow.then_some(*n))
        .sum();
    let personal = if supported < MIN_SUPPORT {
        population
    } else {
        std::array::from_fn(|i| {
            if allowed[i] {
                (f64::from(own[i]) + 16. * population[i]) / (f64::from(supported) + 16.)
            } else {
                0.
            }
        })
    };
    Prediction {
        personal,
        population,
        samples: supported,
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Profile {
    pub(super) own: Counts,
    pub(super) population: Counts,
}

impl Profile {
    pub(super) fn from_btn_relative(mut self, button: usize) -> Self {
        self.own.seats.rotate_right(button);
        self.population.seats.rotate_right(button);
        self
    }

    pub(super) fn opening_evidence(&self, seat: usize) -> ([u32; 3], [u32; 3], bool) {
        (
            self.own.seats[seat][1],
            self.population.seats[seat][1],
            self.pressure_player(seat),
        )
    }

    pub(super) fn from_store(path: &Path, players: Vec<String>) -> Result<Self, String> {
        use crate::learning::{LearningStore, ObservedAction};
        let players: [String; 8] = players
            .try_into()
            .map_err(|_| "supply eight BTN-first player IDs")?;
        if players.iter().any(|player| player.trim().is_empty())
            || (0..8).any(|i| players[..i].contains(&players[i]))
        {
            return Err("profile player IDs must be nonempty and distinct".into());
        }
        let store = LearningStore::load(path)?;
        let mut own = Counts::default();
        let mut population = Counts::default();
        for event in store
            .observations()
            .filter(|e| e.street == 0 && e.context == "unopened")
        {
            let pos = event.position as usize;
            let action = match event.action {
                ObservedAction::Fold => 0,
                ObservedAction::Call => 1,
                ObservedAction::Raise => 2,
                ObservedAction::Check => continue,
            };
            let target = if event.player == players[pos] {
                &mut own
            } else {
                &mut population
            };
            target.seats[pos][1][action] += 1;
        }
        Ok(Self { own, population })
    }

    fn predict(&self, hand: &Hand) -> Prediction {
        let actor = hand.to_act();
        let (spot, facing, raise) = scope(hand);
        posterior(
            self.own.seats[actor][spot],
            self.population.seats[actor][spot],
            facing,
            raise,
        )
    }

    fn opening_raises(&self) -> [f64; 8] {
        std::array::from_fn(|seat| {
            let count = self.own.seats[seat][1];
            f64::from(count[2]) / f64::from(count.iter().sum::<u32>().max(1))
        })
    }

    fn pressure_player(&self, seat: usize) -> bool {
        let own = self.own.seats[seat][1];
        let background = self.population.seats[seat][1];
        let samples = f64::from(own.iter().sum::<u32>());
        let personal = (f64::from(own[2]) + 1.0) / (samples + 2.0);
        let population =
            (f64::from(background[2]) + 1.0) / (f64::from(background.iter().sum::<u32>()) + 2.0);
        let lower = personal - 1.96 * (personal * (1.0 - personal) / (samples + 3.0)).sqrt();
        samples >= 80.0 && lower > (population + 0.045).max(0.12)
    }

    pub(super) fn prefer_lookahead(&self, hand: &Hand) -> bool {
        let hero = hand.to_act();
        let pressure = (0..8)
            .filter(|&seat| seat != hero && !hand.folded(seat) && self.pressure_player(seat))
            .count();
        pressure * 3 >= (hand.live_count() - 1) * 2
    }

    pub(super) fn action(
        &self,
        planner: &planning::Planner<'_>,
        hand: &Hand,
        history: &PublicHistory,
        key: u64,
        base: PlayerAction,
    ) -> PlayerAction {
        if self.prefer_lookahead(hand) {
            planner.action(hand, history, key, None)
        } else {
            base
        }
    }

    pub(super) fn shape(&self, hand: &Hand, base: PlayerAction, key: u64) -> PlayerAction {
        let p = self.predict(hand);
        if p.samples < MIN_SUPPORT || p.personal == p.population {
            return base;
        }
        let base_cat = category(base);
        // Rescale a hand-conditioned continuation by measured player-vs-pool
        // propensities. Keep most mass on the hand-conditioned action.
        let mut weights = std::array::from_fn::<_, 3, _>(|i| {
            if p.population[i] > 0. {
                let ratio = ((0.04 + p.personal[i]) / (0.04 + p.population[i])).clamp(0.25, 4.0);
                ratio * if i == base_cat { 0.80 } else { 0.10 }
            } else {
                0.
            }
        });
        if let PlayerAction::RaiseTo(_) = base {
            weights[2] = weights[2].max(0.10);
        }
        let mut rng = SmallRng::seed_from_u64(scramble(key ^ 0x8c74_d9b2_0c9e_8c6f));
        let mut draw = rng.random::<f64>() * weights.iter().sum::<f64>();
        for (i, weight) in weights.into_iter().enumerate() {
            if draw < weight {
                return match i {
                    0 => PlayerAction::Fold,
                    1 => PlayerAction::CheckCall,
                    _ if base_cat == 2 => base,
                    _ => menu(hand)[2].unwrap_or(PlayerAction::CheckCall),
                };
            }
            draw -= weight;
        }
        base
    }
}

pub(super) struct LocalCoach<'a> {
    planner: planning::Planner<'a>,
    profile: Profile,
    history: PublicHistory,
    ordinals: Ordinals,
    seed: u64,
    hand_key: u64,
}

impl<'a> LocalCoach<'a> {
    pub(super) fn new(
        anchor: &'a StackPolicy,
        rounds: &'a [Round],
        profile: Profile,
        seed: u64,
    ) -> Self {
        Self {
            planner: planning::Planner {
                anchor,
                rounds,
                samples: PORTFOLIO_SAMPLES,
            },
            profile,
            history: PublicHistory::default(),
            ordinals: Ordinals::default(),
            seed,
            hand_key: 0,
        }
    }
}

impl crate::zoom8mix::LocalPolicy for LocalCoach<'_> {
    fn begin_hand(&mut self, index: u64) {
        self.history = PublicHistory::default();
        self.ordinals = Ordinals::default();
        self.hand_key = scramble(self.seed ^ 0xc80d_e811_8eba_78d3 ^ index);
    }

    fn recommend(&mut self, hand: &Hand) -> (PlayerAction, usize) {
        let (base, source) = decide(hand, self.planner.anchor, self.planner.rounds);
        let key = decision_seed(hand, &mut self.ordinals, self.hand_key);
        let action = self
            .profile
            .action(&self.planner, hand, &self.history, key, base);
        if action != base {
            return (action, 5);
        }
        (base, source)
    }

    fn observe(&mut self, hand: &Hand, action: PlayerAction) {
        self.history.record(hand, action);
    }
}

pub(super) fn play_observed(
    pool: usize,
    key: u64,
    anchor: &StackPolicy,
    rounds: &[Round],
    fees: &Fees,
    mut record: impl FnMut(&Hand, PlayerAction),
) {
    let mut rng = SmallRng::seed_from_u64(key);
    let mut deck = fresh_deck();
    deck.shuffle(&mut rng);
    let stacks = random_stacks(&mut rng);
    let mut hand = deal(deck, &stacks, fees, 0);
    let mut ordinals = Ordinals::default();
    let action_key = league::policy_seed(key);
    while !hand.is_terminal() {
        let action_seed = decision_seed(&hand, &mut ordinals, action_key);
        let action = league::pool_action(&hand, pool, action_seed, anchor, rounds);
        record(&hand, action);
        hand.apply(action);
    }
}

fn learn(
    studies: u32,
    anchor: &StackPolicy,
    rounds: &[Round],
    fees: &Fees,
) -> [Profile; POOLS.len()] {
    let tables: [Counts; POOLS.len()] = std::array::from_fn(|pool| {
        (0..studies)
            .into_par_iter()
            .map(|deal_index| {
                let key =
                    scramble(OBSERVATION_DOMAIN ^ ((pool as u64) << 40) ^ u64::from(deal_index));
                let mut actions = Counts::default();
                play_observed(pool, key, anchor, rounds, fees, |hand, action| {
                    actions.record(hand, action)
                });
                actions
            })
            .reduce(Counts::default, |mut left, right| {
                left.merge(&right);
                left
            })
    });
    std::array::from_fn(|player_pool| {
        let mut background = Counts::default();
        for (index, observed) in tables.iter().enumerate() {
            if index != player_pool {
                background.merge(observed);
            }
        }
        Profile {
            own: tables[player_pool].clone(),
            population: background,
        }
    })
}

#[derive(Default, Clone, Copy)]
struct ForecastTotal {
    n: u64,
    supported: u64,
    sums: [f64; 2],
}

#[derive(Serialize)]
struct Forecast {
    pool: &'static str,
    heldout_hands: u32,
    decisions: u64,
    supported_decisions: u64,
    population_log_loss: f64,
    personal_log_loss: f64,
}

fn forecasts(
    profiles: &[Profile; POOLS.len()],
    trials: u32,
    split: Split,
    anchor: &StackPolicy,
    rounds: &[Round],
    fees: &Fees,
) -> [Forecast; POOLS.len()] {
    std::array::from_fn(|pool| {
        let domain = FORECAST_DOMAIN
            ^ ((pool as u64) << 40)
            ^ if split == Split::Final { 1 << 61 } else { 0 };
        let rows: Vec<_> = (0..trials)
            .into_par_iter()
            .map(|i| {
                let mut total = ForecastTotal::default();
                let key = scramble(domain ^ u64::from(i));
                play_observed(pool, key, anchor, rounds, fees, |hand, action| {
                    let p = profiles[pool].predict(hand);
                    let outcome = category(action);
                    total.n += 1;
                    total.supported += u64::from(p.samples >= MIN_SUPPORT);
                    total.sums[0] -= p.population[outcome].max(1e-9).ln();
                    total.sums[1] -= p.personal[outcome].max(1e-9).ln();
                });
                total
            })
            .collect();
        let mut total = ForecastTotal::default();
        for row in rows {
            total.n += row.n;
            total.supported += row.supported;
            total.sums[0] += row.sums[0];
            total.sums[1] += row.sums[1];
        }
        Forecast {
            pool: POOLS[pool],
            heldout_hands: trials,
            decisions: total.n,
            supported_decisions: total.supported,
            population_log_loss: total.sums[0] / total.n as f64,
            personal_log_loss: total.sums[1] / total.n as f64,
        }
    })
}

pub(super) fn run(
    args: Args,
    anchor: &StackPolicy,
    anchor_hash: [u8; 32],
    fees: &Fees,
) -> Result<(), String> {
    let (champion, champion_hash) = read(&args.champion, anchor_hash, fees)?;
    let advice = args
        .cfr
        .as_ref()
        .zip(args.diverse_cfr.as_ref())
        .map(|(first, second)| {
            neural_cfr::Advice::load(first, second, anchor_hash, champion_hash, fees)
        })
        .transpose()?;
    let profiles = if args.practice_profiles {
        practice::study_profiles(args.observation_hands, anchor, &champion.rounds, fees)
    } else {
        learn(args.observation_hands, anchor, &champion.rounds, fees)
    };
    let profile_bytes = bincode::serialize(&profiles).map_err(|e| e.to_string())?;
    let profile_hash = hash(&profile_bytes);
    let measured = forecasts(
        &profiles,
        args.deals.max(240),
        args.split,
        anchor,
        &champion.rounds,
        fees,
    );
    let start = Instant::now();
    let mut evaluation = None;
    if !args.forecast_only {
        let planner = planning::Planner {
            anchor,
            rounds: &champion.rounds,
            samples: args.samples,
        };
        let fixed = |hand: &Hand, _, _: &PublicHistory, _: Option<&Profile>| planner.base(hand);
        let reference = |hand: &Hand, key, history: &PublicHistory, profile: Option<&Profile>| {
            if args.against_portfolio {
                let base = planner.base(hand);
                profile.map_or(base, |p| p.action(&planner, hand, history, key, base))
            } else if args.base_control {
                planner.base(hand)
            } else {
                planner.action(hand, history, key, None)
            }
        };
        let challenger = |hand: &Hand, key, history: &PublicHistory, profile: Option<&Profile>| {
            if args.portfolio {
                let base = planner.base(hand);
                profile.map_or(base, |profile| {
                    if let Some(advice) = advice.as_ref().filter(|_| profile.prefer_lookahead(hand))
                    {
                        let proposal = advice.action(hand, base, 0.12);
                        planner.action_with_proposal(
                            hand,
                            history,
                            key,
                            None,
                            Some((proposal, args.wide_cfr)),
                        )
                    } else {
                        profile.action(&planner, hand, history, key, base)
                    }
                })
            } else {
                planner.action(hand, history, key, profile)
            }
        };
        let portfolio_hash = hash(
            &[
                champion_hash.as_slice(),
                profile_hash.as_slice(),
                b"zoom8-opponent-adapt-v1",
                &args.samples.to_le_bytes(),
                &[u8::from(args.portfolio)],
            ]
            .concat(),
        );
        let candidate_hash = if let Some(advice) = &advice {
            hash(
                &[
                    portfolio_hash.as_slice(),
                    advice.identity.as_slice(),
                    &[u8::from(args.wide_cfr)],
                ]
                .concat(),
            )
        } else {
            portfolio_hash
        };
        let reference_policy_hash = if args.against_portfolio {
            portfolio_hash
        } else if args.base_control {
            champion_hash
        } else {
            hash(
                &[
                    champion_hash.as_slice(),
                    b"zoom8-history-lookahead-v1",
                    &args.samples.to_le_bytes(),
                ]
                .concat(),
            )
        };
        evaluation = Some(league::evaluate(league::Experiment {
            fees,
            candidate: &challenger,
            champion: &reference,
            candidate_hash,
            adaptive_ablation: Some(league::AdaptiveAblation {
                profiles: &profiles,
                fixed_opponent: &fixed,
                is_base_control: args.base_control && !args.against_portfolio,
                reference_policy_hash,
                profile_reference: args.against_portfolio,
            }),
            champion_hash,
            anchor_hash,
            suite: if args.integration {
                league::Suite::Integration
            } else if args.practice_profiles {
                league::Suite::Practice
            } else if advice.is_some() {
                league::Suite::RegretAssisted
            } else {
                league::Suite::Adaptation
            },
            split: args.split,
            deals: args.deals,
        })?);
    }
    let report = serde_json::json!({
        "synthetic_public_action_model": true,
        "split": args.split,
        "samples_per_decision": args.samples,
        "elapsed_seconds": start.elapsed().as_secs_f64(),
        "observation_hands_per_table": args.observation_hands,
        "profile_sha256": hex(&profile_hash),
        "opening_raise_rates": profiles.each_ref().map(Profile::opening_raises),
        "pressure_flags": profiles.each_ref().map(|p| std::array::from_fn::<_, 8, _>(|seat| p.pressure_player(seat))),
        "portfolio": args.portfolio,
        "mccfr_advice_sha256": advice.as_ref().map(|m| hex(&m.identity)),
        "wide_cfr": args.wide_cfr,
        "practice_profiles": args.practice_profiles,
        "forecast": measured,
        "control": if args.against_portfolio { "selective-lookahead" } else if args.base_control { "fitted-without-planner" } else { "lookahead-without-personal-profiles" },
        "evaluation": evaluation,
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
    );
    Ok(())
}

#[cfg(test)]
#[path = "zoom8fit_adapt_tests.rs"]
mod tests;
