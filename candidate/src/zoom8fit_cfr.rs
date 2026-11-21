//! Mixed-stack external-sampling MCCFR with fitted regret and average heads.
//! The current strategy retains a fixed fitted-policy prior; neural
//! generalization and multiplayer sampled averaging are empirical.
use super::*;
use std::time::Instant;

const MAGIC: &[u8; 8] = b"NR8NCR02";
const FEATURES: usize = INPUTS + ACTIONS;
const OUTPUTS: usize = 2 * ACTIONS;
const NETWORK: &[usize] = &[FEATURES, 40, 24, OUTPUTS];
const ANCHOR_MASS: f64 = 0.80;
const MIN_DEPLOY_SAMPLES: u64 = 64;
type Distribution = [f64; ACTIONS];

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long, default_value = "models/zoom8-fit-v1.nrf")]
    champion: PathBuf,
    #[command(subcommand)]
    mode: Mode,
}

#[derive(Subcommand)]
enum Mode {
    Train {
        #[arg(long)]
        save: PathBuf,
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long, value_parser = clap::value_parser!(u32).range(8..=200000))]
        traversals: u32,
        #[arg(long, value_parser = clap::value_parser!(u32).range(128..=100000), default_value_t = 24000)]
        memory_per_street: u32,
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..=40), default_value_t = 8)]
        epochs: u32,
    },
    Bench {
        #[arg(long)]
        load: PathBuf,
        #[arg(long, value_enum, default_value = "calibration")]
        split: Split,
        #[arg(long, value_parser = clap::value_parser!(u32).range(2..=200000), default_value_t = 1200)]
        deals: u32,
        /// Use the learned head for this share of sampled actions.
        #[arg(long, value_parser = clap::value_parser!(u32).range(1..=100), default_value_t = 100)]
        percent: u32,
    },
}

#[derive(Default, Serialize, Deserialize)]
struct Buffer {
    seen: u64,
    samples: Vec<Example>,
}

impl Buffer {
    fn record(&mut self, example: Example, cap: u32, rng: &mut SmallRng) {
        self.seen += 1;
        if self.samples.len() < cap as usize {
            self.samples.push(example);
        } else {
            let slot = rng.random_range(0..self.seen);
            if slot < u64::from(cap) {
                self.samples[slot as usize] = example;
            }
        }
    }
}

#[derive(Default, Serialize, Deserialize)]
struct StreetData {
    regrets: Buffer,
    averages: Buffer,
}

#[derive(Serialize, Deserialize)]
struct Model {
    anchor_hash: [u8; 32],
    champion_hash: [u8; 32],
    fees: Fees,
    seed: u64,
    cap: u32,
    epochs: u32,
    iteration: u32,
    traversals: u64,
    data: [StreetData; 4],
    nets: Option<[Mlp; 4]>,
}

impl Model {
    fn validate(&self, anchor: [u8; 32], champion: [u8; 32], fees: &Fees) -> Result<(), String> {
        if self.anchor_hash != anchor || self.champion_hash != champion || self.fees != *fees {
            return Err("neural MCCFR checkpoint prior or fees differ".into());
        }
        if self
            .nets
            .as_ref()
            .is_none_or(|nets| nets.iter().any(|net| !valid_network(net, NETWORK)))
            || self.data.iter().any(|street| {
                [&street.regrets, &street.averages].iter().any(|buffer| {
                    buffer.samples.len() > self.cap as usize
                        || buffer.samples.len() as u64 > buffer.seen
                        || buffer.samples.iter().any(|(x, y, w)| {
                            x.len() != FEATURES
                                || y.len() != OUTPUTS
                                || w.len() != OUTPUTS
                                || x.iter().chain(y).chain(w).any(|v| !v.is_finite())
                        })
                })
            })
        {
            return Err("invalid neural MCCFR checkpoint".into());
        }
        Ok(())
    }

    fn observations(&self) -> [[u64; 2]; 4] {
        std::array::from_fn(|s| [self.data[s].regrets.seen, self.data[s].averages.seen])
    }
}

fn legal_weights(moves: Moves, raw: &[f32]) -> Distribution {
    let mut weights = std::array::from_fn(|i| {
        if moves[i].is_some() {
            f64::from(raw[i]).max(0.)
        } else {
            0.
        }
    });
    let sum: f64 = weights.iter().sum();
    let legal = moves.iter().flatten().count() as f64;
    for (value, action) in weights.iter_mut().zip(moves) {
        *value = if sum > 0.0 {
            *value / sum
        } else {
            f64::from(action.is_some()) / legal
        };
    }
    weights
}

fn sample_action(moves: Moves, sigma: Distribution, rng: &mut SmallRng) -> PlayerAction {
    let mut draw = rng.random::<f64>();
    let mut last = PlayerAction::CheckCall;
    for (action, probability) in moves.into_iter().zip(sigma) {
        if let Some(action) = action.filter(|_| probability > 0.0) {
            last = action;
            if draw < probability {
                return action;
            }
            draw -= probability;
        }
    }
    last
}

fn distribution(moves: Moves, anchor: PlayerAction, raw: &[f32]) -> Distribution {
    let mut sigma = legal_weights(moves, raw);
    if let Some(index) = moves.iter().position(|a| *a == Some(anchor)) {
        for value in &mut sigma {
            *value *= 1.0 - ANCHOR_MASS;
        }
        sigma[index] += ANCHOR_MASS;
    }
    sigma
}

fn constrained_average(moves: Moves, anchor: PlayerAction, raw: &[f32]) -> Distribution {
    let mut sigma = legal_weights(moves, raw);
    if let Some(i) = moves.iter().position(|a| *a == Some(anchor)) {
        if sigma[i] < ANCHOR_MASS {
            let scale = (1.0 - ANCHOR_MASS) / (1.0 - sigma[i]);
            for value in &mut sigma {
                *value *= scale;
            }
            sigma[i] = ANCHOR_MASS;
        }
    }
    sigma
}

fn advantages(values: Distribution, sigma: Distribution) -> (f64, Distribution) {
    let average = values.iter().zip(sigma).map(|(v, p)| v * p).sum::<f64>();
    (average, values.map(|v| v - average))
}

fn inputs(hand: &Hand, base: PlayerAction, moves: Moves) -> Vec<f32> {
    let mut x = features(hand, base);
    let pot = public_pot(hand).max(1) as f32;
    x.extend(moves.map(|action| match action {
        None => -1.0,
        Some(PlayerAction::RaiseTo(size)) => {
            ((size - hand.street_commit(hand.to_act())) as f32 / pot).ln_1p()
        }
        _ => 0.0,
    }));
    x
}

struct Sample {
    street: usize,
    reg: bool,
    example: Example,
}

struct Walker<'a> {
    anchor: &'a StackPolicy,
    prior: &'a [Round],
    model: &'a Model,
}

impl Walker<'_> {
    fn walk(
        &self,
        hand: &Hand,
        traverser: usize,
        rng: &mut SmallRng,
        samples: &mut Vec<Sample>,
    ) -> f64 {
        if hand.is_terminal() {
            return hand.utilities()[traverser] as f64 / f64::from(BB * 50);
        }
        let street = hand.street() as usize;
        let moves = menu(hand);
        let (base, source) = decide(hand, self.anchor, self.prior);
        let fixed = moves.iter().flatten().count() == 1;
        if fixed || source == 3 {
            let mut child = hand.clone();
            child.apply(base);
            return self.walk(&child, traverser, rng, samples);
        }
        let x = inputs(hand, base, moves);
        let prediction = self
            .model
            .nets
            .as_ref()
            .map(|nets| nets[street].forward(&x));
        let raw = prediction.as_deref().unwrap_or(&[0.; OUTPUTS]);
        let sigma = distribution(moves, base, raw);
        let reg = hand.to_act() == traverser;
        let (value, label) = if reg {
            let mut values = [0.; ACTIONS];
            for (i, action) in moves.into_iter().enumerate() {
                if let Some(action) = action {
                    let mut child = hand.clone();
                    child.apply(action);
                    values[i] = self.walk(&child, traverser, rng, samples);
                }
            }
            advantages(values, sigma)
        } else {
            let action = sample_action(moves, sigma, rng);
            let mut child = hand.clone();
            child.apply(action);
            (self.walk(&child, traverser, rng, samples), sigma)
        };
        let mut target = vec![0.; OUTPUTS];
        let mut weight = vec![0.; OUTPUTS];
        let offset = if reg { 0 } else { ACTIONS };
        for (i, action) in moves.into_iter().enumerate() {
            if action.is_some() {
                target[offset + i] = label[i] as f32;
                weight[offset + i] = 1.;
            }
        }
        samples.push(Sample {
            street,
            reg,
            example: (x, target, weight),
        });
        value
    }

    fn deal(&self, ordinal: u64) -> Vec<Sample> {
        let mut rng = SmallRng::seed_from_u64(scramble(self.model.seed ^ ordinal));
        let mut deck = fresh_deck();
        deck.shuffle(&mut rng);
        let hand = deal(deck, &random_stacks(&mut rng), &self.model.fees, 0);
        let mut samples = Vec::new();
        self.walk(&hand, (ordinal % 8) as usize, &mut rng, &mut samples);
        samples
    }
}

fn train(model: &mut Model, anchor: &StackPolicy, prior: &[Round], traversals: u32) {
    let start = Instant::now();
    let offset = model.traversals;
    let rng_seed = scramble(model.seed ^ 0x17ab_34fa_b641_a971 ^ u64::from(model.iteration));
    let mut memory_rng = SmallRng::seed_from_u64(rng_seed);
    for from in (0..traversals).step_by(256) {
        let to = (from + 256).min(traversals);
        let walker = Walker {
            anchor,
            prior,
            model,
        };
        let batch: Vec<_> = (from..to)
            .into_par_iter()
            .map(|i| walker.deal(offset + u64::from(i)))
            .collect();
        for sample in batch.into_iter().flatten() {
            let street = &mut model.data[sample.street];
            let buffer = if sample.reg {
                &mut street.regrets
            } else {
                &mut street.averages
            };
            buffer.record(sample.example, model.cap, &mut memory_rng);
        }
        if from % 4096 == 0 || to == traversals {
            eprintln!(
                "cfr iteration={} traversals={to}/{traversals} elapsed={:.2}s",
                model.iteration + 1,
                start.elapsed().as_secs_f64()
            );
        }
    }
    model.nets = Some(std::array::from_fn(|s| {
        let street = &model.data[s];
        let mut examples = street.regrets.samples.clone();
        examples.extend(street.averages.samples.iter().cloned());
        let seed = scramble(rng_seed ^ ((s as u64) << 40));
        let mut net = model
            .nets
            .as_ref()
            .map_or_else(|| Mlp::new(NETWORK, seed), |n| n[s].clone());
        if !examples.is_empty() {
            let mut opt = Adam::new(&net, 0.001);
            let mut rng = SmallRng::seed_from_u64(scramble(seed));
            for _ in 0..model.epochs {
                train_epoch(&mut net, &mut opt, &examples, 512, &mut rng);
            }
        }
        net
    }));
    model.traversals += u64::from(traversals);
    model.iteration += 1;
}

fn action(model: &Model, hand: &Hand, prior: PlayerAction, key: u64, percent: u32) -> PlayerAction {
    let street = hand.street() as usize;
    let mut rng = SmallRng::seed_from_u64(key);
    let moves = menu(hand);
    if model.data[street].averages.seen < MIN_DEPLOY_SAMPLES
        || moves.iter().flatten().count() <= 1
        || rng.random_range(0..100) >= percent
    {
        return prior;
    }
    if let Some(exact) = crate::exact_river::dominant_action(hand) {
        return exact;
    }
    let raw = model.nets.as_ref().unwrap()[street].forward(&inputs(hand, prior, moves));
    let sigma = constrained_average(moves, prior, &raw[ACTIONS..]);
    sample_action(moves, sigma, &mut rng)
}

pub(super) fn run(
    args: Args,
    anchor: &StackPolicy,
    anchor_hash: [u8; 32],
    fees: &Fees,
) -> Result<(), String> {
    let (champion, champion_hash) = read(&args.champion, anchor_hash, fees)?;
    match args.mode {
        Mode::Train {
            save,
            resume,
            seed,
            traversals,
            memory_per_street,
            epochs,
        } => {
            if save.exists() {
                return Err("MCCFR output already exists".into());
            }
            let mut model = if let Some(path) = resume {
                let (model, _): (Model, _) = read_envelope(&path, MAGIC)?;
                model.validate(anchor_hash, champion_hash, fees)?;
                if seed.is_some_and(|s| s != model.seed)
                    || model.cap != memory_per_street
                    || model.epochs != epochs
                {
                    return Err("resume seed or training configuration differs".into());
                }
                model
            } else {
                Model {
                    anchor_hash,
                    champion_hash,
                    fees: fees.clone(),
                    seed: seed.unwrap_or(537_900),
                    cap: memory_per_street,
                    epochs,
                    iteration: 0,
                    traversals: 0,
                    data: Default::default(),
                    nets: None,
                }
            };
            train(&mut model, anchor, &champion.rounds, traversals);
            model.validate(anchor_hash, champion_hash, fees)?;
            write_envelope(&save, MAGIC, &model)?;
            println!(
                "{}",
                serde_json::json!({
                    "iterations": model.iteration, "traversals": model.traversals,
                    "seen_regrets_and_averages": model.observations(), "memory_per_street_per_head": model.cap,
                    "checkpoint": save,
                })
            );
        }
        Mode::Bench {
            load,
            split,
            deals,
            percent,
        } => {
            let (model, checkpoint_hash): (Model, _) = read_envelope(&load, MAGIC)?;
            model.validate(anchor_hash, champion_hash, fees)?;
            let challenger_hash =
                hash(&[checkpoint_hash.as_slice(), &percent.to_le_bytes()].concat());
            let policy =
                |hand: &Hand, _, _: &league::PublicHistory, _: Option<&opponents::Profile>| {
                    decide(hand, anchor, &champion.rounds).0
                };
            let candidate = |hand: &Hand,
                             key,
                             history: &league::PublicHistory,
                             _: Option<&opponents::Profile>| {
                action(&model, hand, policy(hand, key, history, None), key, percent)
            };
            let report = league::evaluate(league::Experiment {
                fees,
                candidate: &candidate,
                champion: &policy,
                adaptive_ablation: None,
                candidate_hash: challenger_hash,
                champion_hash,
                anchor_hash,
                suite: league::Suite::Cfr,
                split,
                deals,
            })?;
            let report = serde_json::json!({
                "evaluation": report, "checkpoint_sha256": hex(&checkpoint_hash), "sample_percent": percent,
                "iterations": model.iteration, "traversals": model.traversals,
                "seen_regrets_and_averages": model.observations(), "memory_per_street_per_head": model.cap,
            });
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
            );
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "zoom8fit_cfr_tests.rs"]
mod tests;
