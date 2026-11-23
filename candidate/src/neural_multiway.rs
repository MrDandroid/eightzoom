//! Independent NFSP environment, exact public observations, and exported GRU inference.
//! No strategy or labels from the frozen agents enter this module.
use crate::blueprint::Profile;
use crate::cards::fresh_deck;
use crate::engine::{Hand, PlayerAction, Street};
use clap::{Args as ClapArgs, Subcommand};
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    time::Instant,
};

pub(crate) const ACTIONS: usize = 13;
pub(crate) const CARD_DIM: usize = 208;
pub(crate) const SEAT_DIM: usize = 22;
pub(crate) const GLOBAL_DIM: usize = 46;
pub(crate) const TOKEN_DIM: usize = 20;
pub(crate) const HIDDEN: usize = 32;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub(crate) struct Observation {
    pub cards: Vec<f32>,
    pub seats: Vec<f32>,
    pub global: Vec<f32>,
    pub history: Vec<Vec<f32>>,
}
#[derive(Clone, Debug)]
pub(crate) struct Event {
    actor: usize,
    street: usize,
    action: usize,
    scalars: [f32; 5],
}
pub(crate) fn record(
    history: &mut Vec<Event>,
    hand: &Hand,
    action: PlayerAction,
) -> Result<(), String> {
    if history.len() >= 4096 {
        return Err("public history exceeds explicit 4096-event safety bound".into());
    }
    let actor = hand.to_act();
    let bb = hand.big_blind() as f32;
    let call = hand.to_call().min(hand.stack(actor));
    let (kind, paid, raise) = match action {
        PlayerAction::Fold => (0, 0, 0),
        PlayerAction::CheckCall => (1, call, 0),
        PlayerAction::RaiseTo(n) => (
            2,
            n.saturating_sub(hand.street_commit(actor)),
            n.saturating_sub(hand.current_bet()),
        ),
    };
    history.push(Event {
        actor,
        street: hand.street() as usize,
        action: kind,
        scalars: [
            paid as f32 / bb / 100.,
            call as f32 / bb / 100.,
            hand.pot() as f32 / bb / 100.,
            raise as f32 / (hand.pot() + call).max(1) as f32,
            hand.current_bet() as f32 / bb / 100.,
        ],
    });
    Ok(())
}

/// Stable semantic IDs; deduplication follows the shared configurable finite menu.
pub(crate) fn menu(profile: &Profile, hand: &Hand) -> Vec<(usize, PlayerAction)> {
    let concrete = profile.menu(hand);
    let mut result = Vec::new();
    let mut candidates = vec![(0, PlayerAction::Fold), (1, PlayerAction::CheckCall)];
    if let Some((lo, hi)) = hand.raise_bounds() {
        candidates.push((2, PlayerAction::RaiseTo(lo)));
        candidates.push((3, PlayerAction::RaiseTo(hi)));
        let current = hand.current_bet() as u64;
        let fraction = |x: u64, [n, d]: [u32; 2]| x * n as u64 / d as u64;
        if hand.street() == Street::Preflop && hand.n_raises() == 0 {
            for (i, n) in profile.preflop_open_bb.iter().enumerate() {
                candidates.push((
                    4 + i,
                    PlayerAction::RaiseTo((n * hand.big_blind()).clamp(lo, hi)),
                ));
            }
        } else if hand.street() == Street::Preflop {
            for (i, &f) in profile.preflop_raise_multipliers.iter().enumerate() {
                candidates.push((
                    6 + i,
                    PlayerAction::RaiseTo(fraction(current, f).clamp(lo as u64, hi as u64) as u32),
                ));
            }
        } else {
            let pot = (hand.pot() + hand.to_call().min(hand.stack(hand.to_act()))) as u64;
            for (i, &f) in profile.postflop_fractions.iter().enumerate() {
                candidates.push((
                    9 + i,
                    PlayerAction::RaiseTo(
                        (current + fraction(pot, f)).clamp(lo as u64, hi as u64) as u32
                    ),
                ));
            }
        }
    }
    // Choose sizing IDs before min-raise, matching profile.menu's duplicate policy.
    for action in concrete {
        let id = match action {
            PlayerAction::Fold => 0,
            PlayerAction::CheckCall => 1,
            PlayerAction::RaiseTo(n) if hand.raise_bounds().map(|x| x.1) == Some(n) => 3,
            _ => candidates
                .iter()
                .filter(|(id, a)| *id >= 4 && *a == action)
                .map(|x| x.0)
                .next()
                .unwrap_or(2),
        };
        result.push((id, action));
    }
    result.sort_by_key(|x| x.0);
    result
}

pub(crate) fn observe(profile: &Profile, hand: &Hand, history: &[Event]) -> Observation {
    let actor = hand.to_act();
    let bb = hand.big_blind() as f32;
    let scale = |n: u32| n as f32 / bb / 100.;
    let mut cards = vec![0.; CARD_DIM];
    for c in hand.hole(actor) {
        cards[c as usize] = 1.;
    }
    for (i, &c) in hand.board().iter().enumerate() {
        cards[(if i < 3 { 1 } else { i - 1 }) * 52 + c as usize] = 1.;
    }
    let mut seats = vec![0.; 8 * SEAT_DIM];
    for rel in 0..8 {
        let seat = (actor + rel) % 8;
        let p = (seat + 8 - hand.button()) % 8;
        let x = &mut seats[rel * 22..(rel + 1) * 22];
        x[0] = scale(hand.stack(seat));
        x[1] = scale(hand.street_commit(seat));
        x[2] = scale(hand.hand_commit(seat));
        x[3] = hand.folded(seat) as u8 as f32;
        x[4] = hand.all_in(seat) as u8 as f32;
        x[5] = (rel == 0) as u8 as f32;
        for (i, pos) in [0, 1, 2, 3].iter().enumerate() {
            x[6 + i] = (p == *pos) as u8 as f32;
        }
        x[10] = ((hand.raise_rights_mask() >> seat) & 1) as f32;
        x[11] = (!hand.folded(seat)) as u8 as f32;
        x[12 + p] = 1.;
        x[20] = (hand.stack(seat) as f32 / hand.pot().max(1) as f32).min(100.) / 100.;
        x[21] = hand.hand_commit(seat) as f32
            / (hand.stack(seat) + hand.hand_commit(seat)).max(1) as f32;
    }
    let mut global = vec![0.; GLOBAL_DIM];
    global[hand.street() as usize] = 1.;
    global[4] = scale(hand.pot());
    global[5] = scale(hand.to_call());
    global[6] = scale(hand.current_bet());
    if let Some((lo, hi)) = hand.raise_bounds() {
        global[7] = scale(lo);
        global[8] = scale(hi);
    }
    global[9] = hand.n_raises() as f32 / 8.;
    global[10] = hand.live_count() as f32 / 8.;
    global[11] = (0..8)
        .filter(|&s| !hand.folded(s) && !hand.all_in(s))
        .count() as f32
        / 8.;
    global[12] = profile.rake_bps as f32 / 10000.;
    global[13] = profile.cap_bb as f32 / 100.;
    global[14] = profile.sb as f32 / bb;
    global[15] = 2.;
    global[16] = scale(hand.stack(actor) + hand.hand_commit(actor));
    global[17] = hand.can_check() as u8 as f32;
    global[18] = ((actor + 8 - hand.button()) % 8) as f32 / 7.;
    global[19] = history.len() as f32 / 256.;
    for (id, a) in menu(profile, hand) {
        global[20 + id] = 1.;
        global[33 + id] = match a {
            PlayerAction::RaiseTo(n) => scale(n),
            PlayerAction::CheckCall => scale(hand.to_call().min(hand.stack(actor))),
            _ => 0.,
        };
    }
    let history = history
        .iter()
        .map(|e| {
            let mut t = vec![0.; 20];
            t[(e.actor + 8 - actor) % 8] = 1.;
            t[8 + e.street] = 1.;
            t[12 + e.action] = 1.;
            t[15..].copy_from_slice(&e.scalars);
            t
        })
        .collect();
    Observation {
        cards,
        seats,
        global,
        history,
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Dense {
    pub input: usize,
    pub output: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}
impl Dense {
    fn valid(&self, input: usize, output: usize) -> bool {
        self.input == input
            && self.output == output
            && self.weight.len() == input * output
            && self.bias.len() == output
            && self.weight.iter().chain(&self.bias).all(|x| x.is_finite())
    }
    fn run(&self, x: &[f32], relu: bool) -> Vec<f32> {
        (0..self.output)
            .map(|r| {
                let v = self.bias[r]
                    + self.weight[r * self.input..(r + 1) * self.input]
                        .iter()
                        .zip(x)
                        .map(|(a, b)| a * b)
                        .sum::<f32>();
                if relu {
                    v.max(0.)
                } else {
                    v
                }
            })
            .collect()
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Gru {
    pub weight_ih: Vec<f32>,
    pub weight_hh: Vec<f32>,
    pub bias_ih: Vec<f32>,
    pub bias_hh: Vec<f32>,
}
impl Gru {
    fn run(&self, tokens: &[Vec<f32>]) -> Vec<f32> {
        let mut h = vec![0.; 32];
        for x in tokens {
            let mut i = [0.; 96];
            let mut v = [0.; 96];
            for r in 0..96 {
                i[r] = self.bias_ih[r]
                    + self.weight_ih[r * 20..(r + 1) * 20]
                        .iter()
                        .zip(x)
                        .map(|(a, b)| a * b)
                        .sum::<f32>();
                v[r] = self.bias_hh[r]
                    + self.weight_hh[r * 32..(r + 1) * 32]
                        .iter()
                        .zip(&h)
                        .map(|(a, b)| a * b)
                        .sum::<f32>();
            }
            for j in 0..32 {
                let r = 1. / (1. + (-(i[j] + v[j])).exp());
                let z = 1. / (1. + (-(i[32 + j] + v[32 + j])).exp());
                let n = (i[64 + j] + r * v[64 + j]).tanh();
                h[j] = (1. - z) * n + z * h[j];
            }
        }
        h
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Network {
    pub card: Vec<Dense>,
    pub seat: Vec<Dense>,
    pub gru: Gru,
    pub head: Vec<Dense>,
}
impl Network {
    pub(crate) fn validate(&self) -> Result<(), String> {
        let layers = |ls: &[Dense], dims: &[(usize, usize)]| {
            ls.len() == dims.len() && ls.iter().zip(dims).all(|(l, &(i, o))| l.valid(i, o))
        };
        if !layers(&self.card, &[(208, 64), (64, 32)])
            || !layers(&self.seat, &[(22, 32), (32, 16)])
            || !layers(&self.head, &[(238, 256), (256, 128), (128, 13)])
        {
            return Err("network dense dimensions or finite weights invalid".into());
        }
        let g = &self.gru;
        if g.weight_ih.len() != 96 * 20
            || g.weight_hh.len() != 96 * 32
            || g.bias_ih.len() != 96
            || g.bias_hh.len() != 96
            || !g
                .weight_ih
                .iter()
                .chain(&g.weight_hh)
                .chain(&g.bias_ih)
                .chain(&g.bias_hh)
                .all(|v| v.is_finite())
        {
            return Err("network GRU dimensions or finite weights invalid".into());
        }
        Ok(())
    }
    pub(crate) fn forward(&self, o: &Observation) -> Vec<f32> {
        let mut x = self.card[1].run(&self.card[0].run(&o.cards, true), true);
        for seat in o.seats.chunks_exact(22) {
            x.extend(self.seat[1].run(&self.seat[0].run(seat, true), true));
        }
        x.extend(self.gru.run(&o.history));
        x.extend(&o.global);
        for (i, l) in self.head.iter().enumerate() {
            x = l.run(&x, i + 1 != self.head.len());
        }
        x
    }
}
#[derive(Serialize, Deserialize)]
pub(crate) struct Checkpoint {
    pub version: u32,
    pub profile: Profile,
    pub q: Network,
    pub avg: Network,
}
impl Checkpoint {
    pub(crate) fn load(path: &Path) -> Result<Self, String> {
        let c: Self = serde_json::from_reader(BufReader::new(File::open(path).map_err(|e| e.to_string())?))
            .map_err(|e| e.to_string())?;
        if c.version != 1 {
            return Err("unsupported neural checkpoint version".into());
        }
        c.profile.validate()?;
        c.q.validate()?;
        c.avg.validate()?;
        Ok(c)
    }
}

pub(crate) fn probabilities(
    logits: &[f32],
    legal: &[(usize, PlayerAction)],
    br: bool,
    epsilon: f32,
) -> Vec<(usize, f32)> {
    if br {
        let best = legal
            .iter()
            .max_by(|a, b| {
                logits[a.0]
                    .total_cmp(&logits[b.0])
                    .then_with(|| b.0.cmp(&a.0))
            })
            .unwrap()
            .0;
        legal
            .iter()
            .map(|&(id, _)| {
                (
                    id,
                    epsilon / legal.len() as f32 + if id == best { 1. - epsilon } else { 0. },
                )
            })
            .collect()
    } else {
        let max = legal
            .iter()
            .map(|x| logits[x.0])
            .fold(f32::NEG_INFINITY, f32::max);
        let total = legal.iter().map(|x| (logits[x.0] - max).exp()).sum::<f32>();
        legal
            .iter()
            .map(|x| (x.0, (logits[x.0] - max).exp() / total))
            .collect()
    }
}
#[derive(Serialize)]
struct Transition {
    hand: u64,
    seat: usize,
    state: Observation,
    action: usize,
    reward: f32,
    next: Option<Observation>,
    br: bool,
}
struct Pending {
    state: Observation,
    action: usize,
}
pub(crate) fn rollout(
    profile: &Profile,
    checkpoint: Option<&Checkpoint>,
    hands: u64,
    transitions: Option<u64>,
    seed: u64,
    eta: f32,
    epsilon: f32,
    output: &Path,
) -> Result<serde_json::Value, String> {
    profile.validate()?;
    if !eta.is_finite()
        || !epsilon.is_finite()
        || !(0.0..=1.0).contains(&eta)
        || !(0.0..=1.0).contains(&epsilon)
    {
        return Err("eta and epsilon must be in [0,1]".into());
    }
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut out = BufWriter::new(File::create(output).map_err(|e| e.to_string())?);
    let start = Instant::now();
    let mut decisions = 0u64;
    let mut br_actions = 0u64;
    let mut total_rake = 0u64;
    let mut completed = 0u64;
    for hand_id in 0..hands {
        if transitions.is_some_and(|n| decisions >= n) {
            break;
        }
        let mut deck = fresh_deck();
        deck.shuffle(&mut rng);
        let mut hand = profile.deal(deck, rng.random_range(0..8));
        let br: [bool; 8] = std::array::from_fn(|_| rng.random::<f32>() < eta);
        let mut pending: [Option<Pending>; 8] = std::array::from_fn(|_| None);
        let mut history = Vec::new();
        while !hand.is_terminal() {
            let seat = hand.to_act();
            let state = observe(profile, &hand, &history);
            if let Some(p) = pending[seat].take() {
                serde_json::to_writer(
                    &mut out,
                    &Transition {
                        hand: hand_id,
                        seat,
                        state: p.state,
                        action: p.action,
                        reward: 0.,
                        next: Some(state.clone()),
                        br: br[seat],
                    },
                )
                .map_err(|e| e.to_string())?;
                out.write_all(b"\n").map_err(|e| e.to_string())?;
            }
            let legal = menu(profile, &hand);
            let distribution = if let Some(c) = checkpoint {
                probabilities(
                    &if br[seat] {
                        c.q.forward(&state)
                    } else {
                        c.avg.forward(&state)
                    },
                    &legal,
                    br[seat],
                    epsilon,
                )
            } else {
                legal
                    .iter()
                    .map(|x| (x.0, 1. / legal.len() as f32))
                    .collect()
            };
            let mut roll = rng.random::<f32>();
            let mut id = distribution.last().unwrap().0;
            for &(a, p) in &distribution {
                roll -= p;
                if roll <= 0. {
                    id = a;
                    break;
                }
            }
            let action = legal.iter().find(|x| x.0 == id).unwrap().1;
            pending[seat] = Some(Pending { state, action: id });
            record(&mut history, &hand, action)?;
            hand.apply(action);
            decisions += 1;
            br_actions += br[seat] as u64;
        }
        let utilities = hand.utilities();
        total_rake += hand.rake_chips();
        for seat in 0..8 {
            if let Some(p) = pending[seat].take() {
                serde_json::to_writer(
                    &mut out,
                    &Transition {
                        hand: hand_id,
                        seat,
                        state: p.state,
                        action: p.action,
                        reward: utilities[seat] as f32 / profile.bb as f32,
                        next: None,
                        br: br[seat],
                    },
                )
                .map_err(|e| e.to_string())?;
                out.write_all(b"\n").map_err(|e| e.to_string())?;
            }
        }
        completed += 1;
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok(
        serde_json::json!({"version":1,"hands":completed,"requested_hands":hands,"requested_transitions":transitions,"decisions":decisions,"br_actions":br_actions,"seed":seed,"eta":eta,"epsilon":epsilon,"seconds":start.elapsed().as_secs_f64(),"rake_bb":total_rake as f64/profile.bb as f64,"initial_uniform_baseline":checkpoint.is_none(),"profile":profile}),
    )
}

#[derive(ClapArgs)]
pub struct Args {
    #[command(subcommand)]
    operation: Operation,
}
#[derive(Subcommand)]
enum Operation {
    /// Emit real visible states for numerical inference parity testing.
    Fixtures {
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 10)]
        count: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
    },
    /// Read one observation per JSONL line, return both network logits per line.
    Infer {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        observation: PathBuf,
    },
    Profile {
        #[arg(long)]
        output: PathBuf,
    },
    Rollout {
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        #[arg(long)]
        profile: Option<PathBuf>,
        #[arg(long, default_value_t = 100)]
        hands: u64,
        /// Stop after a complete hand once this many transitions have been generated.
        #[arg(long)]
        transitions: Option<u64>,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 0.1)]
        eta: f32,
        #[arg(long, default_value_t = 0.06)]
        epsilon: f32,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        report: Option<PathBuf>,
    },
    Decide {
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        replay: PathBuf,
        #[arg(long, default_value_t = false)]
        br: bool,
        #[arg(long, default_value_t = 0.)]
        epsilon: f32,
    },
}
#[derive(Deserialize)]
struct Replay {
    deck: Vec<u8>,
    button: usize,
    actions: Vec<usize>,
}
pub fn run(args: Args) -> Result<(), String> {
    match args.operation {
        Operation::Fixtures {
            output,
            count,
            seed,
        } => {
            let p = Profile::default();
            let mut rng = SmallRng::seed_from_u64(seed);
            let mut out = BufWriter::new(File::create(output).map_err(|e| e.to_string())?);
            let mut emitted = 0;
            while emitted < count {
                let mut deck = fresh_deck();
                deck.shuffle(&mut rng);
                let mut h = p.deal(deck, rng.random_range(0..8));
                let mut hist = Vec::new();
                while !h.is_terminal() && emitted < count {
                    if hist.len() % 3 == 0 {
                        serde_json::to_writer(&mut out, &observe(&p, &h, &hist))
                            .map_err(|e| e.to_string())?;
                        out.write_all(b"\n").map_err(|e| e.to_string())?;
                        emitted += 1;
                    }
                    record(&mut hist, &h, PlayerAction::CheckCall)?;
                    h.apply(PlayerAction::CheckCall);
                }
            }
            out.flush().map_err(|e| e.to_string())
        }
        Operation::Infer {
            checkpoint,
            observation,
        } => {
            let c = Checkpoint::load(&checkpoint)?;
            let raw = fs::read_to_string(observation).map_err(|e| e.to_string())?;
            for line in raw.lines().filter(|l| !l.trim().is_empty()) {
                let o: Observation = serde_json::from_str(line).map_err(|e| e.to_string())?;
                if o.cards.len() != 208
                    || o.seats.len() != 176
                    || o.global.len() != 46
                    || o.history.len() > 4096
                    || o.history.iter().any(|t| t.len() != 20)
                    || !o
                        .cards
                        .iter()
                        .chain(&o.seats)
                        .chain(&o.global)
                        .chain(o.history.iter().flatten())
                        .all(|x| x.is_finite())
                {
                    return Err(
                        "invalid observation dimensions, history size or numeric values".into(),
                    );
                }
                let legal: Vec<_> = (0..13)
                    .filter(|i| o.global[20 + i] > 0.5)
                    .map(|i| (i, PlayerAction::CheckCall))
                    .collect();
                if legal.is_empty() {
                    return Err("observation has no legal action".into());
                }
                let q = c.q.forward(&o);
                let avg = c.avg.forward(&o);
                println!(
                    "{}",
                    serde_json::json!({"q":q,"avg":avg,"avg_probabilities":probabilities(&avg,&legal,false,0.),"br_probabilities":probabilities(&q,&legal,true,0.)})
                );
            }
            Ok(())
        }
        Operation::Profile { output } => fs::write(
            output,
            serde_json::to_vec_pretty(&Profile::default()).unwrap(),
        )
        .map_err(|e| e.to_string()),
        Operation::Rollout {
            checkpoint,
            profile,
            hands,
            transitions,
            seed,
            eta,
            epsilon,
            output,
            report,
        } => {
            let c = checkpoint.as_deref().map(Checkpoint::load).transpose()?;
            let p = if let Some(path) = profile {
                serde_json::from_slice::<Profile>(&fs::read(path).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?
            } else {
                c.as_ref().map(|c| c.profile.clone()).unwrap_or_default()
            };
            if let Some(c) = &c {
                if c.profile != p {
                    return Err("checkpoint profile mismatch".into());
                }
            }
            let r = rollout(
                &p,
                c.as_ref(),
                hands,
                transitions,
                seed,
                eta,
                epsilon,
                &output,
            )?;
            if let Some(path) = report {
                fs::write(path, serde_json::to_vec_pretty(&r).unwrap())
                    .map_err(|e| e.to_string())?;
            }
            println!("{}", r);
            Ok(())
        }
        Operation::Decide {
            checkpoint,
            replay,
            br,
            epsilon,
        } => {
            let c = Checkpoint::load(&checkpoint)?;
            let r: Replay = serde_json::from_slice(&fs::read(replay).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            if r.button >= 8 || r.deck.len() != 52 || {
                let mut d = r.deck.clone();
                d.sort();
                d != (0..52).collect::<Vec<_>>()
            } {
                return Err("replay requires a full unique deck 0..51 and button 0..7".into());
            }
            let mut h = c.profile.deal(r.deck.try_into().unwrap(), r.button);
            let mut hist = Vec::new();
            for id in r.actions {
                if h.is_terminal() {
                    return Err("actions after terminal".into());
                }
                let a = menu(&c.profile, &h)
                    .iter()
                    .find(|x| x.0 == id)
                    .ok_or("illegal replay action")?
                    .1;
                record(&mut hist, &h, a)?;
                h.apply(a);
            }
            if h.is_terminal() {
                return Err("terminal replay has no decision".into());
            }
            let o = observe(&c.profile, &h, &hist);
            let logits = if br {
                c.q.forward(&o)
            } else {
                c.avg.forward(&o)
            };
            println!(
                "{}",
                serde_json::json!({"seat":h.to_act(),"observation":o,"logits":logits,"probabilities":probabilities(&logits,&menu(&c.profile,&h),br,epsilon)})
            );
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn masked_policy_ties_match_pytorch_argmax() {
        let mut logits = vec![0.; 13];
        logits[12] = 1000.;
        let legal = vec![
            (1, PlayerAction::CheckCall),
            (3, PlayerAction::RaiseTo(20000)),
        ];
        assert_eq!(
            probabilities(&logits, &legal, true, 0.),
            vec![(1, 1.), (3, 0.)]
        );
        assert_eq!(
            probabilities(&logits, &legal, false, 0.),
            vec![(1, 0.5), (3, 0.5)]
        );
    }
    #[test]
    fn trajectories_end_full_hands_and_preserve_episode_policy() {
        let path = std::env::temp_dir().join(format!("z8-neural-{}.jsonl", std::process::id()));
        let report = rollout(
            &Profile::default(),
            None,
            100,
            Some(1),
            19,
            0.5,
            0.06,
            &path,
        )
        .unwrap();
        assert_eq!(report["hands"], 1);
        let text = fs::read_to_string(&path).unwrap();
        let rows: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(rows.len() as u64, report["decisions"].as_u64().unwrap());
        let mut br = [None; 8];
        let mut terminal = [0; 8];
        let mut sum = 0.;
        for row in &rows {
            let seat = row["seat"].as_u64().unwrap() as usize;
            let mode = row["br"].as_bool().unwrap();
            if let Some(previous) = br[seat] {
                assert_eq!(previous, mode);
            }
            br[seat] = Some(mode);
            let action = row["action"].as_u64().unwrap() as usize;
            assert_eq!(row["state"]["global"][20 + action], 1.);
            if row["next"].is_null() {
                terminal[seat] += 1;
            } else {
                assert_eq!(row["reward"], 0.);
            }
            sum += row["reward"].as_f64().unwrap();
        }
        for seat in 0..8 {
            if br[seat].is_some() {
                assert_eq!(terminal[seat], 1);
            }
        }
        assert!((sum + report["rake_bb"].as_f64().unwrap()).abs() < 1e-4);
        fs::remove_file(path).unwrap();
    }
    #[test]
    fn units_and_visibility() {
        let p = Profile::default();
        let h = p.deal(fresh_deck(), 0);
        assert_eq!(p.bb, 200);
        assert_eq!(p.sb, 100);
        assert_eq!(h.current_bet(), 400);
        assert_eq!(h.stack(0) + h.hand_commit(0), 20000);
        let a = observe(&p, &h, &[]);
        let mut changed = h.clone();
        changed.resample_hidden(Some(h.to_act()), &mut SmallRng::seed_from_u64(7));
        assert_eq!(a, observe(&p, &changed, &[]));
        assert_eq!(a.cards.iter().sum::<f32>(), 2.);
        assert_eq!(a.seats.len(), 176);
    }
    #[test]
    fn masks_match_engine_and_conserve() {
        let p = Profile::default();
        let mut rng = SmallRng::seed_from_u64(8);
        for _ in 0..50 {
            let mut d = fresh_deck();
            d.shuffle(&mut rng);
            let mut h = p.deal(d, 0);
            let mut history = Vec::new();
            while !h.is_terminal() {
                let m = menu(&p, &h);
                let o = observe(&p, &h, &history);
                assert_eq!(m.len(), p.menu(&h).len());
                for &(id, a) in &m {
                    assert_eq!(o.global[20 + id], 1.);
                    assert!(p.menu(&h).contains(&a));
                }
                let a = m[rng.random_range(0..m.len())].1;
                record(&mut history, &h, a).unwrap();
                h.apply(a);
            }
            assert_eq!(h.utilities().iter().sum::<i64>(), -(h.rake_chips() as i64));
        }
    }
    #[test]
    fn gru_pytorch_gate_order() {
        let mut g = Gru {
            weight_ih: vec![0.; 1920],
            weight_hh: vec![0.; 3072],
            bias_ih: vec![0.; 96],
            bias_hh: vec![0.; 96],
        };
        g.bias_ih[64] = 1.;
        let v = g.run(&[vec![0.; 20]]);
        assert!((v[0] - 0.5f32 * 1f32.tanh()).abs() < 1e-6);
        assert_eq!(v[1], 0.);
    }
    #[test]
    fn seat_rotation_preserves_observation() {
        let p = Profile::default();
        let deck = fresh_deck();
        let mut rotated = deck;
        for seat in 0..8 {
            for c in 0..2 {
                rotated[2 * ((seat + 3) % 8) + c] = deck[2 * seat + c];
            }
        }
        let mut a = p.deal(deck, 0);
        let mut b = p.deal(rotated, 3);
        let mut ah = Vec::new();
        let mut bh = Vec::new();
        for _ in 0..12 {
            assert_eq!(observe(&p, &a, &ah), observe(&p, &b, &bh));
            record(&mut ah, &a, PlayerAction::CheckCall).unwrap();
            record(&mut bh, &b, PlayerAction::CheckCall).unwrap();
            a.apply(PlayerAction::CheckCall);
            b.apply(PlayerAction::CheckCall);
        }
    }
    #[test]
    fn complete_history_distinguishes_prefixes() {
        let p = Profile::default();
        let h = p.deal(fresh_deck(), 0);
        let mut hist = Vec::new();
        for _ in 0..300 {
            record(&mut hist, &h, PlayerAction::CheckCall).unwrap();
        }
        let a = observe(&p, &h, &hist);
        assert_eq!(a.history.len(), 300);
        let mut changed = hist.clone();
        changed[0].scalars[0] += 0.1;
        assert_ne!(a, observe(&p, &h, &changed));
    }
    #[test]
    fn rejects_bad_checkpoint_shapes() {
        let zero = |i, o| Dense {
            input: i,
            output: o,
            weight: vec![0.; i * o],
            bias: vec![0.; o],
        };
        let mut n = Network {
            card: vec![zero(208, 64), zero(64, 32)],
            seat: vec![zero(22, 32), zero(32, 16)],
            gru: Gru {
                weight_ih: vec![0.; 1920],
                weight_hh: vec![0.; 3072],
                bias_ih: vec![0.; 96],
                bias_hh: vec![0.; 96],
            },
            head: vec![zero(238, 256), zero(256, 128), zero(128, 13)],
        };
        n.validate().unwrap();
        let n2: Network = serde_json::from_str(&serde_json::to_string(&n).unwrap()).unwrap();
        n2.validate().unwrap();
        assert_eq!(
            n2.forward(&observe(
                &Profile::default(),
                &Profile::default().deal(fresh_deck(), 0),
                &[]
            )),
            vec![0.; 13]
        );
        n.gru.bias_ih[0] = f32::NAN;
        assert!(n.validate().is_err());
    }
}
