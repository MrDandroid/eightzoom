use super::*;
use crate::abstraction::Abstraction;
use crate::cfr::{sample_index, TrainConfig, Trainer};
use rand::{rngs::SmallRng, seq::SliceRandom, SeedableRng};
use std::{
    collections::HashMap,
    sync::Arc,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub(super) enum Mode {
    Off,
    TurnRiver,
    Postflop,
}
const PARTICLES: usize = 32;
const TRAVERSALS: usize = 384;
pub(super) const RANGE_FRAMES: usize = 8;
const CLOCK: &str = "decision deadline";

pub(super) fn native(a: PlayerAction) -> Action {
    match a {
        PlayerAction::Fold => Action::Fold,
        PlayerAction::CheckCall => Action::CheckCall,
        PlayerAction::RaiseTo(t) => Action::RaiseTo(t),
    }
}
fn actions(s: &State, z: &BetSizing) -> ActionList {
    let mut m = ActionList::new();
    abstract_actions(s, z, &mut m);
    m
}
fn board_len(street: usize) -> usize {
    [0, 3, 4, 5][street]
}

#[derive(Clone)]
struct Observation {
    actor: usize,
    street: usize,
    key: u64,
    path: Vec<usize>,
    n: usize,
    index: usize,
}
pub(super) struct Position {
    pub(super) real: State,
    pub(super) shadow: Option<State>,
    key: HistKey,
    path: Vec<usize>,
    observations: Vec<Observation>,
    pub(super) translated: usize,
}

/// Translate raise increments relative to the called pot. An actual all-in
/// stays an all-in; a harmless size translation never changes real commitments.
fn translate(a: Action, from: &State, to: &State, menu: &[Action]) -> Option<usize> {
    let Action::RaiseTo(amount) = a else {
        return menu.iter().position(|x| *x == a);
    };
    let src = from.hand();
    let dst = to.hand();
    if src.raise_bounds().is_some_and(|(_, hi)| hi == amount) {
        let (_, hi) = dst.raise_bounds()?;
        return menu.iter().position(|x| *x == Action::RaiseTo(hi));
    }
    let fraction = |raise: u32, bet: u32, pot: u32, call: u32| {
        f64::from(raise.saturating_sub(bet)) / f64::from((pot + call).max(1))
    };
    let f = fraction(
        amount,
        src.current_bet(),
        src.pot(),
        src.to_call().min(src.stack(src.to_act())),
    );
    menu.iter()
        .enumerate()
        .filter_map(|(i, a)| match a {
            Action::RaiseTo(t) => Some((
                i,
                (fraction(
                    *t,
                    dst.current_bet(),
                    dst.pot(),
                    dst.to_call().min(dst.stack(dst.to_act())),
                ) / f)
                    .ln()
                    .abs(),
            )),
            _ => None,
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|v| v.0)
}

impl Position {
    pub(super) fn replay(
        game: &GameConfig,
        sizing: &BetSizing,
        history: &[PlayerAction],
    ) -> Result<Self, String> {
        let mut p = Self {
            real: State::new(game),
            shadow: Some(State::new(game)),
            key: HistKey::new(),
            path: vec![],
            observations: vec![],
            translated: 0,
        };
        for &a in history {
            p.observe(native(a), sizing)?;
        }
        Ok(p)
    }
    fn observe(&mut self, a: Action, z: &BetSizing) -> Result<(), String> {
        let actor = self.real.to_act().ok_or("action after terminal")?;
        let h = self.real.hand();
        if match a {
            Action::Fold => h.can_check(),
            Action::CheckCall => false,
            Action::RaiseTo(t) => !h.raise_bounds().is_some_and(|(l, u)| l <= t && t <= u),
        } {
            return Err(format!("illegal public action {a:?}"));
        }
        if let Some(sh) = &mut self.shadow {
            let m = actions(sh, z);
            if let Some(i) = translate(a, &self.real, sh, m.as_slice()) {
                let street = sh.street().idx();
                self.observations.push(Observation {
                    actor,
                    street,
                    key: self.key.key(),
                    path: if street == 0 {
                        self.path.clone()
                    } else {
                        vec![]
                    },
                    n: m.len(),
                    index: i,
                });
                self.translated += usize::from(a != m.get(i));
                self.key = self.key.pushed(i);
                self.path.push(i);
                sh.apply(m.get(i));
            } else {
                self.shadow = None;
                self.translated += 1;
            }
        }
        self.real.apply(a);
        if self.shadow.as_ref().is_some_and(|s| {
            s.to_act() != self.real.to_act()
                || s.street() != self.real.street()
                || (0..8).any(|i| {
                    s.hand().all_in(i) != self.real.hand().all_in(i)
                        || s.is_folded(i) != self.real.is_folded(i)
                })
        }) {
            self.shadow = None;
        }
        Ok(())
    }
    fn prior(
        &self,
        model: &Checkpoint,
        bucket: u32,
        deadline: Instant,
    ) -> Result<(Vec<f64>, &'static str), String> {
        let menu = actions(&self.real, &model.sizing);
        let n = menu.len();
        let uniform = || vec![1. / n as f64; n];
        let Some(sh) = &self.shadow else {
            return Ok((uniform(), "shadow_unavailable"));
        };
        let m = actions(sh, &model.sizing);
        let (p, src) = if self.real.street().idx() == 0 {
            let q = model.lazy.query_frames(
                &self.path,
                sh.to_act().unwrap(),
                bucket as u8,
                usize::MAX,
                Some(deadline),
            )?;
            (
                q.probabilities.into_iter().map(|p| p as f32).collect(),
                if q.informed_weight_sum > 0. && q.own_reach_sum > 0. {
                    "matched"
                } else {
                    "empty_uniform"
                },
            )
        } else {
            post_policy(model, self.key.key(), bucket, m.len())?
        };
        if p.len() != m.len() {
            return Err("prior has wrong menu".into());
        }
        let mut out = vec![0.; n];
        for (i, &val) in p.iter().enumerate() {
            let Some(j) = translate(m.get(i), sh, &self.real, menu.as_slice()) else {
                return Ok((uniform(), "shadow_unavailable"));
            };
            out[j] += val as f64;
        }
        Ok((out, src))
    }
}

fn post_policy(
    model: &Checkpoint,
    key: u64,
    bucket: u32,
    n: usize,
) -> Result<(Vec<f32>, &'static str), String> {
    let mut p = vec![1. / n as f32; n];
    let Some(slot) = model.store.lookup(key, bucket) else {
        return Ok((p, "missing_uniform"));
    };
    if slot.n_actions as usize != n {
        return Err("postflop checkpoint shape mismatch".into());
    }
    model.store.strategy(slot, &mut p);
    let empty = model
        .store
        .regrets(slot)
        .iter()
        .all(|v| v.load(Relaxed) == 0);
    Ok((p, if empty { "empty_uniform" } else { "matched" }))
}

type Holes = [[u8; 2]; 8];
struct Pool {
    deals: Vec<Holes>,
    mass: Vec<f64>,
    ess: f64,
}
impl Pool {
    fn draw(&self, rng: &mut SmallRng) -> Holes {
        self.deals[sample_index(&self.mass, rng)]
    }
}
fn pool(
    model: &Checkpoint,
    pos: &Position,
    board: &[u8],
    fixed: Option<(usize, [u8; 2])>,
    rng: &mut SmallRng,
    cache: &mut HashMap<(usize, u32), f64>,
    deadline: Instant,
) -> Result<Pool, String> {
    let mut proposals = vec![];
    let mut log_weights = vec![];
    let available = (0u8..52)
        .filter(|c| !board.contains(c) && !fixed.is_some_and(|(_, h)| h.contains(c)))
        .collect::<Vec<_>>();
    for _ in 0..PARTICLES {
        let mut deck = available.clone();
        deck.shuffle(rng);
        let mut it = deck.into_iter();
        let mut holes = [[0u8; 2]; 8];
        for (seat, h) in holes.iter_mut().enumerate() {
            *h = match fixed {
                Some((p, v)) if seat == p => v,
                _ => [it.next().unwrap(), it.next().unwrap()],
            };
        }
        let mut weight = 0.;
        for (j, o) in pos.observations.iter().enumerate() {
            if Instant::now() >= deadline {
                return Err(CLOCK.into());
            }
            let bucket = model
                .tables
                .bucket(holes[o.actor], &board[..board_len(o.street)]);
            let like = if let Some(&v) = cache.get(&(j, bucket)) {
                v
            } else {
                let v = if o.street == 0 {
                    model
                        .lazy
                        .query_frames(&o.path, o.actor, bucket as u8, RANGE_FRAMES, Some(deadline))?
                        .probabilities[o.index]
                } else {
                    post_policy(model, o.key, bucket, o.n)?.0[o.index] as f64
                };
                // A small uniform mixture keeps unexpected legal actions possible.
                let v = (0.98 * v + 0.02 / o.n as f64).ln();
                cache.insert((j, bucket), v);
                v
            };
            weight += like;
        }
        proposals.push(holes);
        log_weights.push(weight);
    }
    let max = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut mass: Vec<_> = log_weights.iter().map(|w| (w - max).exp()).collect();
    let total: f64 = mass.iter().sum();
    for w in &mut mass {
        *w /= total;
    }
    let ess = 1. / mass.iter().map(|v| v * v).sum::<f64>();
    Ok(Pool {
        deals: proposals,
        mass,
        ess,
    })
}

pub(super) fn make_hand(game: &GameConfig, deck: [u8; 52], history: &[PlayerAction]) -> Hand {
    let mut h = Hand::new_zoom8(
        &HandConfig {
            num_players: 8,
            stack: game.stacks[0],
            sb: game.sb,
            bb: game.bb,
        },
        7,
        deck,
        &game.stacks,
        &ZoomRules {
            rake_bps: game.rake_bps,
            cap_bb: game.cap_bb,
            rake_preflop: game.rake_preflop,
        },
    );
    for &a in history {
        h.apply(a);
    }
    h
}
struct Solved {
    p: Vec<f64>,
    traversals: usize,
    public_ess: f64,
    hero_ess: f64,
}
fn solve(
    model: &Checkpoint,
    pos: &Position,
    hand: &Hand,
    hero: usize,
    deadline: Instant,
    seed: u64,
) -> Result<Solved, String> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut cache = HashMap::new();
    let public = pool(
        model,
        pos,
        hand.board(),
        None,
        &mut rng,
        &mut cache,
        deadline,
    )?;
    let private = pool(
        model,
        pos,
        hand.board(),
        Some((hero, hand.hole(hero))),
        &mut rng,
        &mut cache,
        deadline,
    )?;
    let abs = Arc::new(Abstraction::from_checkpoint(
        model.tables.clone(),
        &model.sizing,
    )?);
    let menu = actions(&pos.real, &model.sizing);
    let concrete_menu: Vec<_> = abs
        .abstract_actions(hand)
        .into_iter()
        .map(|a| abs.concrete(hand, a))
        .collect();
    if !menu
        .as_slice()
        .iter()
        .copied()
        .map(concrete)
        .eq(concrete_menu)
    {
        return Err("root search/checkpoint menu mismatch".into());
    }
    let config = TrainConfig {
        hand: HandConfig {
            num_players: 8,
            stack: model.game.stacks[0],
            sb: model.game.sb,
            bb: model.game.bb,
        },
        ..Default::default()
    };
    let mut solver = Trainer::new(abs, config).with_plus(true);
    let bucket = model.tables.bucket(hand.hole(hero), hand.board()) as u16;
    let mut priors = vec![];
    for b in 0..model.tables.buckets[hand.street() as usize - 1] {
        priors.push((b, pos.prior(model, b as u32, deadline)?.0));
    }
    solver.start_local(deadline, priors);
    let seats: Vec<_> = (0..8)
        .filter(|&s| !hand.folded(s) && !hand.all_in(s))
        .collect();
    let mut average = vec![0.; menu.len()];
    let mut updates = 0;
    for t in 0..TRAVERSALS {
        if Instant::now() >= deadline {
            return Err(CLOCK.into());
        }
        let seat = seats[t % seats.len()];
        // Opponents' regrets always see public draws. Half of Hero's sweeps
        // target the actual private hand; only those update the reported mean.
        let target = seat == hero && (t / seats.len()) % 2 == 0;
        let holes = if target {
            private.draw(&mut rng)
        } else {
            public.draw(&mut rng)
        };
        let mut h = hand.clone();
        h.resample_hidden_with(&holes.map(Some), &mut rng);
        if target {
            let p = solver.local_root(bucket).ok_or("missing seeded root")?;
            for (sum, v) in average.iter_mut().zip(p) {
                *sum += v;
            }
            updates += 1;
        }
        if !solver.local_step(&h, seat, 1., &mut rng) {
            return Err(CLOCK.into());
        }
    }
    for p in &mut average {
        *p /= updates as f64;
    }
    Ok(Solved {
        p: average,
        traversals: TRAVERSALS,
        public_ess: public.ess,
        hero_ess: private.ess,
    })
}

pub(super) fn handle(
    model: &Checkpoint,
    req: Request,
    mode: Mode,
    start: Instant,
) -> Result<Value, String> {
    let Request::Decide {
        hero,
        hole,
        board,
        history,
        draw,
    } = req
    else {
        if let Request::Settlement { deck, history } = req {
            Position::replay(&model.game, &model.sizing, &history)?;
            check_cards(deck.iter().copied())?;
            let h = make_hand(
                &model.game,
                deck.try_into().map_err(|_| "bad settlement deck")?,
                &history,
            );
            if !h.is_terminal() {
                return Err("premature settlement".into());
            }
            return Ok(json!({"payoffs":h.utilities(),"rake":h.rake_chips()}));
        }
        unreachable!()
    };
    if !(0.0..1.).contains(&draw) {
        return Err("invalid draw".into());
    }
    let deadline = start + Duration::from_millis(2800);
    let deck = visible_deck(hero, hole, &board)?;
    let pos = Position::replay(&model.game, &model.sizing, &history)?;
    let hand = make_hand(&model.game, deck, &history);
    if hand.is_terminal() || hand.to_act() != hero || hand.board() != board {
        return Err("public state mismatch".into());
    }
    let bucket = model.tables.bucket(hole, &board);
    let menu = actions(&pos.real, &model.sizing);
    let street = hand.street() as usize;
    let eligible = street > 0 && (mode == Mode::Postflop || mode == Mode::TurnRiver && street >= 2);
    let mut fallback = false;
    let (mut p, source) = match pos.prior(model, bucket, deadline) {
        Ok(v) => v,
        Err(e) if e == CLOCK => {
            let mut p = vec![0.; menu.len()];
            p[0] = 1.;
            fallback = true;
            (p, "deadline_fold_check")
        }
        Err(e) => return Err(e),
    };
    let mut solved = None;
    if eligible && !fallback {
        // The solver seed is independent of the variate used to pick our action.
        let seed = pos.key.key() ^ ((bucket as u64) << 32) ^ 0x7e39d91;
        match solve(model, &pos, &hand, hero, deadline, seed) {
            Ok(s) => {
                p.clone_from(&s.p);
                solved = Some(s);
            }
            Err(e) if e == CLOCK => {
                fallback = true;
            }
            Err(e) => return Err(e),
        }
    }
    let index = if solved.is_none() && source == "missing_uniform" && pos.translated == 0 {
        (draw * menu.len() as f64) as usize
    } else {
        sample(&p.iter().map(|v| *v as f32).collect::<Vec<_>>(), draw)
    };
    Ok(
        json!({"hero":hero,"street":street,"action":menu.get(index),"menu":menu.as_slice(),"probabilities":p,"source":source,
        "pot":hand.pot(),"to_call":hand.to_call(),"search_enabled":eligible,"searched":solved.is_some(),"timeout":fallback,
        "translated":pos.translated,"shadow_available":pos.shadow.is_some(),"traversals":solved.as_ref().map_or(0,|s|s.traversals),
        "public_range_ess":solved.as_ref().map(|s|s.public_ess),"hero_conditioned_ess":solved.as_ref().map(|s|s.hero_ess),
        "elapsed_us":start.elapsed().as_micros()}),
    )
}
