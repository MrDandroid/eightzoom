//! Paired turn lookahead. The only cards accepted by choose are Hero's two and four community cards.
use std::{
    collections::HashMap,
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};
use zoom8_mccfr::{
    game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State},
    mixed::price_history_key,
    sha_abstraction::tables::BucketTables,
    sha_cards::{bit, evaluate, mask_of},
    store::Store,
    synthetic::mix,
};

const MAX: usize = 5;
const BLOCKS: usize = 16;
const STRATA: usize = 8;
const CUTOFF: Duration = Duration::from_millis(9750);
type P = [f64; MAX];

#[derive(Debug)]
pub struct Decision {
    pub index: usize,
    pub status: &'static str,
    pub pairs: u32,
    pub ess: f64,
    pub elapsed_us: u64,
    pub paired_ev_bb: [Vec<f64>; 2],
    pub paired_se_bb: [Vec<f64>; 2],
    pub history_rows: [u32; 3],
    pub hero_rows: [u32; 3],
    pub opponent_rows: [u32; 3],
}
impl Decision {
    fn direct(i: usize) -> Self {
        Self {
            index: i,
            status: "DIRECT",
            pairs: 0,
            ess: 0.,
            elapsed_us: 0,
            paired_ev_bb: [vec![], vec![]],
            paired_se_bb: [vec![], vec![]],
            history_rows: [0; 3],
            hero_rows: [0; 3],
            opponent_rows: [0; 3],
        }
    }
    fn finish(mut self, status: &'static str, t: Instant) -> Self {
        self.status = status;
        self.elapsed_us = t.elapsed().as_micros() as u64;
        self
    }
}
pub fn eligible(s: &State) -> bool {
    !s.is_terminal()
        && s.street().idx() == 2
        && s.hand().live_count() == 2
        && (0..8)
            .filter(|&p| !s.is_folded(p))
            .all(|p| s.hand().stack(p) > 0 && !s.hand().all_in(p))
}
struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        mix(self.0)
    }
    fn prob(&mut self) -> f64 {
        unit(self.next())
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
}
fn unit(x: u64) -> f64 {
    ((x >> 11) as f64) * (1. / 9_007_199_254_740_992.)
}
fn deal(
    hero: usize,
    hole: [u8; 2],
    board: [u8; 4],
    extra: Option<(usize, [u8; 2], u8)>,
) -> Result<Deal, String> {
    if hero >= 8 {
        return Err("invalid hero seat".into());
    }
    let mut deck = [255; 52];
    let mut dead = [false; 52];
    let mut place = |i: usize, c: u8| -> Result<(), String> {
        if c >= 52 || dead[c as usize] || deck[i] != 255 {
            return Err("conflicting visible or sampled card".into());
        }
        dead[c as usize] = true;
        deck[i] = c;
        Ok(())
    };
    place(2 * hero, hole[0])?;
    place(2 * hero + 1, hole[1])?;
    for (i, c) in board.into_iter().enumerate() {
        place(16 + i, c)?;
    }
    if let Some((opp, h, river)) = extra {
        if opp >= 8 || opp == hero {
            return Err("bad opponent seat".into());
        }
        place(2 * opp, h[0])?;
        place(2 * opp + 1, h[1])?;
        place(20, river)?;
    }
    let mut remaining = (0..52u8).filter(|&i| !dead[i as usize]);
    for x in &mut deck {
        if *x == 255 {
            *x = remaining.next().unwrap();
        }
    }
    Ok(Deal {
        holes: std::array::from_fn(|p| [deck[2 * p], deck[2 * p + 1]]),
        board: deck[16..21].try_into().unwrap(),
        deck,
    })
}
struct Row {
    actor: usize,
    street: usize,
    key: u64,
    n: usize,
    i: usize,
}
fn replay(
    cfg: &GameConfig,
    sizing: &BetSizing,
    d: &Deal,
    path: &[usize],
) -> Result<(State, HistKey, Vec<Row>), String> {
    let mut s = State::from_deal(cfg, d);
    let mut h = HistKey::new();
    let mut obs = Vec::with_capacity(path.len());
    for &i in path {
        let actor = s.to_act().ok_or("path after terminal")?;
        let mut m = ActionList::new();
        abstract_actions(&s, sizing, &mut m);
        let a = *m.as_slice().get(i).ok_or("illegal public action")?;
        obs.push(Row {
            actor,
            street: s.street().idx(),
            key: price_history_key(&s, &h, sizing),
            n: m.len(),
            i,
        });
        s.apply(a);
        h = h.pushed(i);
    }
    Ok((s, h, obs))
}
struct Cache<'a> {
    store: &'a Store,
    entries: HashMap<(u64, u32, usize), P>,
    stats: [u32; 3],
}
impl<'a> Cache<'a> {
    fn new(store: &'a Store) -> Self {
        Self {
            store,
            entries: HashMap::new(),
            stats: [0; 3],
        }
    }
    fn get(&mut self, key: u64, b: u32, n: usize) -> Result<P, String> {
        if !(1..=MAX).contains(&n) {
            return Err("invalid action count".into());
        }
        let tag = (key, b, n);
        if let Some(p) = self.entries.get(&tag) {
            return Ok(*p);
        }
        let mut p = [0.; MAX];
        p[..n].fill(1. / n as f64);
        let class = if let Some(slot) = self.store.lookup(key, b) {
            if usize::from(slot.n_actions) != n {
                return Err("V3 row/action mismatch".into());
            }
            let w = self.store.regrets(slot);
            if w.iter().any(|v| v.load(Relaxed) < 0) {
                return Err("negative exported weight".into());
            }
            if w.iter().any(|v| v.load(Relaxed) > 0) {
                let mut v = [0f32; MAX];
                self.store.strategy(slot, &mut v[..n]);
                let z: f64 = v[..n].iter().map(|&x| f64::from(x)).sum();
                if !z.is_finite() || (z - 1.).abs() > 1e-5 {
                    return Err("invalid average strategy".into());
                }
                for i in 0..n {
                    p[i] = f64::from(v[i]) / z;
                }
                0
            } else {
                1
            }
        } else {
            2
        };
        self.stats[class] += 1;
        self.entries.insert(tag, p);
        Ok(p)
    }
}
struct Combos {
    holes: Vec<[u8; 2]>,
    turn_buckets: Vec<u32>,
    cdf: [Vec<f64>; 2],
    ess: f64,
}
fn posterior(
    obs: &[Row],
    opp: usize,
    hole: [u8; 2],
    board: [u8; 4],
    tables: &BucketTables,
    cache: &mut Cache,
) -> Result<Combos, String> {
    let visible = mask_of(&hole) | mask_of(&board);
    let cards: Vec<_> = (0..52u8).filter(|c| bit(*c) & visible == 0).collect();
    let observations: Vec<_> = obs.iter().filter(|r| r.actor == opp).collect();
    let mut holes = vec![];
    let mut turn_buckets = vec![];
    let mut cdf: [Vec<f64>; 2] = [vec![], vec![]];
    let mut sum = [0.; 2];
    let mut sq = [0.; 2];
    for (i, &a) in cards.iter().enumerate() {
        for &b in &cards[i + 1..] {
            let h = [a, b];
            let buckets = [
                tables.bucket(h, &[]),
                tables.bucket(h, &board[..3]),
                tables.bucket(h, &board),
            ];
            let mut likelihood = 1.;
            for r in &observations {
                let p = cache.get(r.key, buckets[r.street], r.n)?[r.i];
                likelihood *= 0.9 * p + 0.1 / r.n as f64;
            }
            for (m, w) in [likelihood, likelihood.sqrt()].into_iter().enumerate() {
                sum[m] += w;
                sq[m] += w * w;
                cdf[m].push(sum[m]);
            }
            holes.push(h);
            turn_buckets.push(buckets[2]);
        }
    }
    if holes.len() != 1035 || sum.iter().any(|x| !x.is_finite() || *x <= 0.) {
        return Err("invalid blocked turn posterior".into());
    }
    for m in 0..2 {
        for q in &mut cdf[m] {
            *q /= sum[m];
        }
        *cdf[m].last_mut().unwrap() = 1.;
    }
    Ok(Combos {
        holes,
        turn_buckets,
        cdf,
        ess: (sum[0] * sum[0] / sq[0]).min(sum[1] * sum[1] / sq[1]),
    })
}

/// A stress-policy strength input computed from this actor's own observations alone.
/// On a turn the trial river is freshly sampled inside this function, never the rollout's river.
fn response_equity(hole: [u8; 2], board: &[u8]) -> f64 {
    let hand = mask_of(&hole);
    let public = mask_of(board);
    let dead = hand | public;
    let mut pool: Vec<u8> = (0..52u8).filter(|i| dead & bit(*i) == 0).collect();
    let mut rng = Random(mix(hand ^ public.rotate_left(19) ^ 0x912cdc73160cb64a));
    let mut score = 0.;
    for _ in 0..24 {
        for i in 0..if board.len() == 4 { 3 } else { 2 } {
            let j = i + rng.below(pool.len() - i);
            pool.swap(i, j);
        }
        let shared = if board.len() == 4 {
            public | bit(pool[2])
        } else {
            public
        };
        let a = evaluate(shared | hand);
        let b = evaluate(shared | bit(pool[0]) | bit(pool[1]));
        score += if a > b {
            1.
        } else if a == b {
            0.5
        } else {
            0.
        };
    }
    score / 24.
}
fn alternative(menu: &[Action], equity: f64, price: f64, base: P) -> P {
    let fold = if menu.contains(&Action::Fold) {
        1. / (1. + ((equity - price) * 10.).exp())
    } else {
        0.
    };
    let raises = menu
        .iter()
        .filter(|x| matches!(x, Action::RaiseTo(_)))
        .count();
    let raise = if raises > 0 {
        (1. - fold) * (0.04 + 0.60 * equity.powi(4))
    } else {
        0.
    };
    let mut p = [0.; MAX];
    for (i, a) in menu.iter().enumerate() {
        p[i] = 0.5 * base[i]
            + 0.5
                * match a {
                    Action::Fold => fold,
                    Action::CheckCall => 1. - fold - raise,
                    Action::RaiseTo(_) => raise / raises as f64,
                };
    }
    p
}
fn sample(p: P, n: usize, u: f64) -> usize {
    let mut total = 0.;
    for (i, &q) in p[..n].iter().enumerate() {
        total += q;
        if u < total {
            return i;
        }
    }
    n - 1
}

struct World {
    deal: Deal,
    buckets: [[u32; 2]; 2],
    result: usize,
    equity: [f64; 2],
    coins: u64,
}
struct Node {
    state: State,
    h: HistKey,
    key: u64,
    menu: ActionList,
    price: f64,
    next: [Option<Box<Node>>; MAX],
    paid: [Option<f64>; 3],
}
impl Node {
    fn new(s: State, h: HistKey, sizing: &BetSizing) -> Result<Self, String> {
        let mut menu = ActionList::new();
        let mut key = 0;
        let mut price = 0.;
        if !s.is_terminal() {
            abstract_actions(&s, sizing, &mut menu);
            if !(1..=MAX).contains(&menu.len()) {
                return Err("invalid continuation menu".into());
            }
            key = price_history_key(&s, &h, sizing);
            let hand = s.hand();
            let cost = hand.to_call().min(hand.stack(hand.to_act())) as f64;
            price = cost / (f64::from(hand.pot()) + cost).max(1.);
        }
        Ok(Self {
            state: s,
            h,
            key,
            menu,
            price,
            next: std::array::from_fn(|_| None),
            paid: [None; 3],
        })
    }
    fn child(&mut self, i: usize, sizing: &BetSizing) -> Result<&mut Node, String> {
        if self.next[i].is_none() {
            let mut state = self.state.clone();
            state.apply(self.menu.get(i));
            self.next[i] = Some(Box::new(Self::new(state, self.h.pushed(i), sizing)?));
        }
        Ok(self.next[i].as_deref_mut().unwrap())
    }
    fn rollout(
        &mut self,
        w: &World,
        m: usize,
        hero: usize,
        sizing: &BetSizing,
        bb: f64,
        caches: &mut [Cache; 2],
    ) -> Result<f64, String> {
        let mut node = self;
        let mut ordinal = [[0u64; 2]; 2];
        for _ in 0..32 {
            if node.state.is_terminal() {
                let v = node.paid[w.result]
                    .get_or_insert_with(|| node.state.payoffs(&w.deal)[hero] as f64 / bb);
                return Ok(*v);
            }
            let seat = node.state.hand().to_act();
            let role = usize::from(seat != hero);
            let street = node
                .state
                .street()
                .idx()
                .checked_sub(2)
                .ok_or("pre-turn continuation")?;
            let menu = node.menu.as_slice();
            let mut p = caches[role].get(node.key, w.buckets[role][street], menu.len())?;
            if m == 1 && role == 1 {
                p = alternative(menu, w.equity[street], node.price, p);
            }
            let ordinal = &mut ordinal[role][street];
            let ticket = (seat as u64) << 32 | (street as u64) << 20 | *ordinal;
            let u = unit(mix(w.coins ^ mix(ticket)));
            *ordinal += 1;
            node = node.child(sample(p, menu.len(), u), sizing)?;
        }
        Err("turn rollout did not terminate".into())
    }
}

fn robust(
    values: &[Vec<f64>; 2],
    se: &[Vec<f64>; 2],
    direct: usize,
    pot: f64,
) -> (usize, &'static str) {
    let mut best = direct;
    let mut best_lower = 0.;
    for i in 0..values[0].len() {
        let lo = (0..2)
            .map(|m| values[m][i] - values[m][direct] - 3. * se[m][i])
            .fold(f64::INFINITY, f64::min);
        if lo > best_lower {
            best_lower = lo;
            best = i;
        }
    }
    if best_lower >= (0.01 * pot).max(0.05) {
        return (best, "ROBUST_SWITCH");
    }
    let top = |m: usize| {
        (0..values[m].len())
            .max_by(|&a, &b| values[m][a].total_cmp(&values[m][b]))
            .unwrap()
    };
    (
        direct,
        if top(0) != top(1) {
            "MODEL_SENSITIVE_DIRECT"
        } else if top(0) != direct {
            "UNCERTAIN_DIRECT"
        } else {
            "DIRECT"
        },
    )
}
#[allow(clippy::too_many_arguments)]
pub fn choose(
    cfg: &GameConfig,
    sizing: &BetSizing,
    tables: &BucketTables,
    hero_store: &Store,
    opp_store: &Store,
    hero: usize,
    hole: [u8; 2],
    board: [u8; 4],
    path: &[usize],
    direct: usize,
    seed: u64,
    started: Instant,
) -> Result<Decision, String> {
    let mut d = Decision::direct(direct);
    if started.elapsed() >= CUTOFF {
        return Ok(d.finish("TIMEOUT_DIRECT", started));
    }
    let visible = deal(hero, hole, board, None)?;
    let (s, h, history) = replay(cfg, sizing, &visible, path)?;
    if !eligible(&s) || s.to_act() != Some(hero) || s.hand().board() != board {
        return Err("invalid public HU turn".into());
    }
    let opp = (0..8).find(|&i| i != hero && !s.is_folded(i)).unwrap();
    let pot = f64::from(s.hand().pot()) / f64::from(cfg.bb);
    let mut history_cache = Cache::new(opp_store);
    let range = posterior(&history, opp, hole, board, tables, &mut history_cache)?;
    d.history_rows = history_cache.stats;
    d.ess = range.ess;
    if d.ess < 16. {
        return Ok(d.finish("LOW_RANGE_ESS_DIRECT", started));
    }
    let mut root = Node::new(s, h, sizing)?;
    let n = root.menu.len();
    if direct >= n {
        return Err("invalid direct action".into());
    }
    let base_seed = mix(seed ^ mask_of(&hole) ^ mask_of(&board).rotate_left(17) ^ h.key());
    let hero_turn = tables.bucket(hole, &board);
    let mut equity_cache: HashMap<(u64, u64), f64> = HashMap::new();
    let mut caches = [Cache::new(hero_store), Cache::new(opp_store)];
    let mut sums = [[0.; MAX]; 2];
    let mut squared = [[0.; MAX]; 2];
    for block in 0..BLOCKS {
        let mut rng = Random(mix(base_seed ^ mix(block as u64)));
        let mut perm: [usize; STRATA] = std::array::from_fn(|i| i);
        for i in 0..STRATA - 1 {
            let j = i + rng.below(STRATA - i);
            perm.swap(i, j);
        }
        let mut totals = [[0.; MAX]; 2];
        for (i, &river_bin) in perm.iter().enumerate() {
            if started.elapsed() >= CUTOFF {
                return Ok(d.finish("TIMEOUT_DIRECT", started));
            }
            let q = (i as f64 + rng.prob()) / STRATA as f64;
            // Floating-point addition of a last-stratum boundary can round to one.
            let river_index =
                (((river_bin as f64 + rng.prob()) * 44. / STRATA as f64) as usize).min(43);
            let coins = rng.next();
            for m in 0..2 {
                let idx = range.cdf[m]
                    .partition_point(|&p| p <= q)
                    .min(range.holes.len() - 1);
                let opponent = range.holes[idx];
                let dead = mask_of(&board) | mask_of(&hole) | mask_of(&opponent);
                let river = (0..52u8)
                    .filter(|c| dead & bit(*c) == 0)
                    .nth(river_index)
                    .ok_or("invalid river stratum")?;
                let sample = deal(hero, hole, board, Some((opp, opponent, river)))?;
                let full = mask_of(&sample.board);
                let a = evaluate(full | mask_of(&hole));
                let b = evaluate(full | mask_of(&opponent));
                let result = if a > b {
                    2
                } else if a == b {
                    1
                } else {
                    0
                };
                let get_equity = |board: &[u8], cache: &mut HashMap<_, _>| {
                    *cache
                        .entry((mask_of(&opponent), mask_of(board)))
                        .or_insert_with(|| response_equity(opponent, board))
                };
                let equity = if m == 1 {
                    [
                        get_equity(&board, &mut equity_cache),
                        get_equity(&sample.board, &mut equity_cache),
                    ]
                } else {
                    [0.; 2]
                };
                let buckets = [
                    [hero_turn, tables.bucket(hole, &sample.board)],
                    [
                        range.turn_buckets[idx],
                        tables.bucket(opponent, &sample.board),
                    ],
                ];
                let world = World {
                    deal: sample,
                    buckets,
                    result,
                    equity,
                    coins,
                };
                for j in 0..n {
                    totals[m][j] += root.child(j, sizing)?.rollout(
                        &world,
                        m,
                        hero,
                        sizing,
                        f64::from(cfg.bb),
                        &mut caches,
                    )?;
                }
            }
            d.pairs += 1;
        }
        for m in 0..2 {
            for i in 0..n {
                sums[m][i] += totals[m][i] / STRATA as f64;
                let delta = (totals[m][i] - totals[m][direct]) / STRATA as f64;
                squared[m][i] += delta * delta;
            }
        }
    }
    d.paired_ev_bb =
        std::array::from_fn(|m| sums[m][..n].iter().map(|x| x / BLOCKS as f64).collect());
    d.paired_se_bb = std::array::from_fn(|m| {
        (0..n)
            .map(|i| {
                let mean = d.paired_ev_bb[m][i] - d.paired_ev_bb[m][direct];
                ((squared[m][i] - BLOCKS as f64 * mean * mean).max(0.)
                    / (BLOCKS * (BLOCKS - 1)) as f64)
                    .sqrt()
            })
            .collect()
    });
    d.hero_rows = caches[0].stats;
    d.opponent_rows = caches[1].stats;
    if started.elapsed() >= CUTOFF {
        return Ok(d.finish("TIMEOUT_DIRECT", started));
    }
    let (idx, status) = robust(&d.paired_ev_bb, &d.paired_se_bb, direct, pot);
    d.index = idx;
    Ok(d.finish(status, started))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tables() -> BucketTables {
        let freeze = std::path::Path::new(file!())
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("zoom8-mixed-bank-judge-v3/receipts/freeze.json");
        let m: serde_json::Value = serde_json::from_slice(&std::fs::read(freeze).unwrap()).unwrap();
        BucketTables::load(std::path::Path::new(m["buckets"].as_str().unwrap())).unwrap()
    }
    fn to_turn(cfg: &GameConfig, sizing: &BetSizing, d: &Deal) -> (State, Vec<usize>) {
        let mut s = State::from_deal(cfg, d);
        let mut path = vec![];
        while s.street().idx() != 2 {
            let actor = s.to_act().unwrap();
            let a = if s.street().idx() == 0 && actor != 2 && actor != 3 {
                Action::Fold
            } else {
                Action::CheckCall
            };
            let mut m = ActionList::new();
            abstract_actions(&s, sizing, &mut m);
            path.push(m.as_slice().iter().position(|&x| x == a).unwrap());
            s.apply(a);
        }
        (s, path)
    }
    #[test]
    fn all_45540_joint_worlds_obey_original_card_ids_and_engine_bit_layout() {
        let t = tables();
        let empty = Store::new(64);
        let mut cache = Cache::new(&empty);
        let h = [49, 2];
        let board = [37, 6, 47, 12];
        let visible = [h[0], h[1], board[0], board[1], board[2], board[3]];
        let r = posterior(&[], 1, h, board, &t, &mut cache).unwrap();
        let mut freq = [0usize; 52];
        for combo in r.holes {
            assert!(!visible.iter().any(|c| combo.contains(c)) && combo[0] != combo[1]);
            let dead = mask_of(&visible) | mask_of(&combo);
            let runouts = (0..52u8)
                .filter(|&c| dead & bit(c) == 0)
                .collect::<Vec<_>>();
            let enumerated = (0..52u8)
                .filter(|c| !visible.contains(c) && !combo.contains(c))
                .collect::<Vec<_>>();
            assert_eq!(runouts, enumerated);
            assert_eq!(runouts.len(), 44);
            for river in runouts {
                freq[river as usize] += 1;
            }
        }
        assert_eq!(freq.iter().sum::<usize>(), 45540);
        for i in 0..52 {
            assert_eq!(freq[i], if visible.contains(&(i as u8)) { 0 } else { 990 });
        }
    }
    #[test]
    fn real_deal_opponent_and_future_river_are_invisible() {
        let cfg = GameConfig {
            cap_bb: 10,
            ..GameConfig::default()
        };
        let sizing = BetSizing::default();
        let full = Deal::random(&mut zoom8_mccfr::sha_cards::Rng::new(147270));
        let t = tables();
        let store = Store::new(64);
        let (s, path) = to_turn(&cfg, &sizing, &full);
        let hero = s.to_act().unwrap();
        let opp = (0..8).find(|&p| p != hero && !s.is_folded(p)).unwrap();
        let hidden = deal(
            hero,
            full.holes[hero],
            full.board[..4].try_into().unwrap(),
            Some((opp, [full.deck[22], full.deck[37]], full.deck[39])),
        )
        .unwrap();
        assert_ne!(hidden.board[4], full.board[4]);
        assert_ne!(hidden.holes[opp], full.holes[opp]);
        let run = |d: &Deal| {
            let (s, got) = to_turn(&cfg, &sizing, d);
            assert_eq!(got, path);
            choose(
                &cfg,
                &sizing,
                &t,
                &store,
                &store,
                hero,
                s.hand().hole(hero),
                s.hand().board().try_into().unwrap(),
                &got,
                1,
                910,
                Instant::now(),
            )
            .unwrap()
        };
        let a = run(&full);
        let b = run(&hidden);
        assert_eq!(a.pairs, 128);
        assert!((a.ess - 1035.).abs() < 1e-8);
        assert_eq!(
            (a.index, a.status, a.paired_ev_bb, a.paired_se_bb),
            (b.index, b.status, b.paired_ev_bb, b.paired_se_bb)
        );
        let invalid = deal(
            hero,
            full.holes[hero],
            full.board[..4].try_into().unwrap(),
            Some((opp, full.holes[hero], full.board[4])),
        );
        assert!(invalid.is_err());
        let expired = choose(
            &cfg,
            &sizing,
            &t,
            &store,
            &store,
            hero,
            full.holes[hero],
            full.board[..4].try_into().unwrap(),
            &path,
            1,
            910,
            Instant::now() - Duration::from_secs(10),
        )
        .unwrap();
        assert_eq!((expired.index, expired.status), (1, "TIMEOUT_DIRECT"));
    }
    #[test]
    fn turn_call_and_fold_use_full_hand_native_rake_and_river_showdown() {
        let cfg = GameConfig {
            cap_bb: 10,
            ..GameConfig::default()
        };
        let sizing = BetSizing::default();
        let full = Deal::random(&mut zoom8_mccfr::sha_cards::Rng::new(185));
        let (mut root, mut path) = to_turn(&cfg, &sizing, &full);
        for _ in 0..2 {
            let mut menu = ActionList::new();
            abstract_actions(&root, &sizing, &mut menu);
            let i = menu
                .as_slice()
                .iter()
                .position(|a| matches!(a, Action::RaiseTo(_)))
                .unwrap();
            root.apply(menu.get(i));
            path.push(i);
        }
        let hero = root.to_act().unwrap();
        let opp = (0..8).find(|&p| p != hero && !root.is_folded(p)).unwrap();
        let hole = full.holes[hero];
        let board: [u8; 4] = full.board[..4].try_into().unwrap();
        let placeholder = deal(hero, hole, board, None).unwrap();
        let (redacted, h, _) = replay(&cfg, &sizing, &placeholder, &path).unwrap();
        let mut tree = Node::new(redacted, h, &sizing).unwrap();
        assert_eq!(tree.menu.as_slice(), [Action::Fold, Action::CheckCall]);
        let t = tables();
        let store = Store::new(65536);
        let mut caches = [Cache::new(&store), Cache::new(&store)];
        let available: Vec<_> = (0..52u8)
            .filter(|c| (mask_of(&hole) | mask_of(&board)) & bit(*c) == 0)
            .collect();
        let mut seen = [false; 3];
        for i in 0..44 {
            let other = [available[(i + 1) % 46], available[(i + 2) % 46]];
            let d = deal(hero, hole, board, Some((opp, other, available[i]))).unwrap();
            let rank = |cards: &[u8]| evaluate(mask_of(&d.board) | mask_of(cards));
            let result = if rank(&hole) > rank(&other) {
                2
            } else if rank(&hole) == rank(&other) {
                1
            } else {
                0
            };
            seen[result] = true;
            let w = World {
                deal: d,
                buckets: [
                    [t.bucket(hole, &board), t.bucket(hole, &d.board)],
                    [t.bucket(other, &board), t.bucket(other, &d.board)],
                ],
                result,
                equity: [0.5; 2],
                coins: 91,
            };
            // Compare with a separately dealt production engine; force a checkdown on the river.
            for act in 0..2 {
                let (mut native, mut key, _) = replay(&cfg, &sizing, &d, &path).unwrap();
                native.apply(tree.menu.get(act));
                key = key.pushed(act);
                while !native.is_terminal() {
                    let mut list = ActionList::new();
                    abstract_actions(&native, &sizing, &mut list);
                    let idx = list
                        .as_slice()
                        .iter()
                        .position(|a| *a == Action::CheckCall)
                        .unwrap();
                    let slot = store.infoset(
                        price_history_key(&native, &key, &sizing),
                        t.bucket(d.holes[native.to_act().unwrap()], &d.board),
                        list.len(),
                        200,
                        false,
                    );
                    store.regrets(slot)[idx].store(100, Relaxed);
                    native.apply(list.get(idx));
                    key = key.pushed(idx);
                }
                let expected = native.hand().utilities()[hero] as f64 / cfg.bb as f64;
                let observed = tree
                    .child(act, &sizing)
                    .unwrap()
                    .rollout(&w, 0, hero, &sizing, f64::from(cfg.bb), &mut caches)
                    .unwrap();
                assert_eq!(observed, expected);
            }
        }
        assert!(seen[0] && seen[2]);
    }
    #[test]
    fn changes_only_when_both_paired_error_margins_clear_the_threshold() {
        let p = [vec![0., 2.], vec![0., 1.]];
        assert_eq!(
            robust(&p, &[vec![0., 0.1], vec![0., 0.1]], 0, 10.),
            (1, "ROBUST_SWITCH")
        );
        assert_eq!(robust(&p, &[vec![0., 0.1], vec![0., 0.4]], 0, 10.).0, 0);
        assert_eq!(
            robust(
                &[vec![0., 2.], vec![1., 0.]],
                &[vec![0.; 2], vec![0.; 2]],
                0,
                10.
            ),
            (0, "MODEL_SENSITIVE_DIRECT")
        );
    }
}
