//! One-decision river lookahead. Only the caller's visible cards and public actions cross the boundary.
use serde::Serialize;
use std::{
    cmp::Ordering,
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};
use zoom8_mccfr::{
    game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State},
    mixed::price_history_key,
    sha_abstraction::tables::BucketTables,
    sha_cards::{evaluate, mask_of},
    store::Store,
};

const MAX_MENU: usize = 5; // fold, check/call, two fractions and jam
const MIN_ESS: f64 = 16.;
const STOP_COMPUTING: Duration = Duration::from_millis(4750);
type Prob = [f64; MAX_MENU];

#[derive(Serialize, Debug)]
pub struct Decision {
    pub index: usize,
    pub status: &'static str,
    pub pairs: u32,
    pub ess: f64,
    pub elapsed_us: u64,
    pub paired_ev_bb: [Vec<f64>; 2],
    /// Evaluated table rows, ordered supported / zero / absent, each counted on first lookup
    /// per public node and private bucket. Includes all actions considered by lookahead.
    pub history_rows: [u32; 3],
    pub hero_rows: [u32; 3],
    pub opponent_rows: [u32; 3],
}
impl Decision {
    fn new(direct: usize) -> Self {
        Self {
            index: direct,
            status: "DIRECT",
            pairs: 0,
            ess: 0.,
            elapsed_us: 0,
            paired_ev_bb: [vec![], vec![]],
            history_rows: [0; 3],
            hero_rows: [0; 3],
            opponent_rows: [0; 3],
        }
    }
    fn finish(mut self, status: &'static str, started: Instant) -> Self {
        self.status = status;
        self.elapsed_us = started.elapsed().as_micros() as u64;
        self
    }
}

pub fn eligible(s: &State) -> bool {
    let h = s.hand();
    !s.is_terminal()
        && s.street().idx() == 3
        && h.live_count() == 2
        && (0..8)
            .filter(|&p| !h.folded(p))
            .all(|p| !h.all_in(p) && h.stack(p) > 0)
}

/// Restore the public betting tree with arbitrary legal filler for the six folded seats.
/// Filler never conditions the range, any policy input, or the alternative payoff ranks.
fn visible_deal(hero: usize, hole: [u8; 2], board: [u8; 5]) -> Result<Deal, String> {
    if hero >= 8 {
        return Err("invalid hero".into());
    }
    let mut deck = [u8::MAX; 52];
    let mut occupied = [false; 52];
    for (index, card) in [2 * hero, 2 * hero + 1, 16, 17, 18, 19, 20]
        .into_iter()
        .zip(hole.into_iter().chain(board))
    {
        if card >= 52 || occupied[card as usize] {
            return Err("duplicate or invalid visible card".into());
        }
        occupied[card as usize] = true;
        deck[index] = card;
    }
    let mut remaining = (0..52).filter(|&c| !occupied[c]).map(|c| c as u8);
    for v in &mut deck {
        if *v == u8::MAX {
            *v = remaining.next().unwrap();
        }
    }
    Ok(Deal {
        holes: std::array::from_fn(|p| [deck[2 * p], deck[2 * p + 1]]),
        board,
        deck,
    })
}

struct Observation {
    actor: usize,
    street: usize,
    key: u64,
    action: usize,
    n: usize,
}
fn replay(
    cfg: &GameConfig,
    sizing: &BetSizing,
    visible: &Deal,
    path: &[usize],
) -> Result<(State, HistKey, Vec<Observation>), String> {
    let mut s = State::from_deal(cfg, visible);
    let mut h = HistKey::new();
    let mut obs = Vec::with_capacity(path.len());
    for &index in path {
        let actor = s.to_act().ok_or("public actions continue past terminal")?;
        let mut menu = ActionList::new();
        abstract_actions(&s, sizing, &mut menu);
        let action = *menu
            .as_slice()
            .get(index)
            .ok_or("public action outside legal menu")?;
        obs.push(Observation {
            actor,
            street: s.street().idx(),
            key: price_history_key(&s, &h, sizing),
            action: index,
            n: menu.len(),
        });
        s.apply(action);
        h = h.pushed(index);
    }
    Ok((s, h, obs))
}

/// The deployed V3 average export holds nonnegative weights in the Store's regret slots.
fn deployed(
    store: &Store,
    key: u64,
    bucket: u32,
    n: usize,
    counts: &mut [u32; 3],
) -> Result<Prob, String> {
    if !(1..=MAX_MENU).contains(&n) {
        return Err("invalid river action menu".into());
    }
    let mut probabilities = [0.; MAX_MENU];
    probabilities[..n].fill(1. / n as f64);
    let Some(slot) = store.lookup(key, bucket) else {
        counts[2] += 1;
        return Ok(probabilities);
    };
    if slot.n_actions as usize != n {
        return Err("V3 row/legal action mismatch".into());
    }
    let weights = store.regrets(slot);
    if weights.iter().any(|w| w.load(Relaxed) < 0) {
        return Err("negative V3 exported weight".into());
    }
    if weights.iter().all(|w| w.load(Relaxed) == 0) {
        counts[1] += 1;
        return Ok(probabilities);
    }
    let mut raw = [0f32; MAX_MENU];
    store.strategy(slot, &mut raw[..n]);
    let total: f64 = raw[..n].iter().map(|&x| x as f64).sum();
    if !total.is_finite() || (total - 1.).abs() > 1e-5 {
        return Err("invalid V3 row".into());
    }
    for (v, q) in probabilities[..n].iter_mut().zip(raw) {
        *v = q as f64 / total;
    }
    counts[0] += 1;
    Ok(probabilities)
}

struct HistoryLikelihood {
    street: usize,
    key: u64,
    action: usize,
    n: usize,
    lookup: Vec<Option<[f64; 2]>>,
}
impl HistoryLikelihood {
    fn likelihood(
        &mut self,
        b: u32,
        store: &Store,
        counts: &mut [u32; 3],
    ) -> Result<[f64; 2], String> {
        let cell = self
            .lookup
            .get_mut(b as usize)
            .ok_or("private bucket outside V3 table")?;
        if let Some(value) = cell {
            return Ok(*value);
        }
        let p = deployed(store, self.key, b, self.n, counts)?[self.action];
        let flat = 1. / self.n as f64;
        // Nominal policy includes a 10% tremble for publicly observed off-policy actions.
        // Stress model gives the public history half weight on the log-likelihood scale.
        let ordinary = 0.9 * p + 0.1 * flat;
        let value = [ordinary, ordinary.sqrt()];
        *cell = Some(value);
        Ok(value)
    }
}

/// Hero's two cards are invisible to the response model. Its equity against a uniform
/// hidden caller uses all hands compatible with the board and the simulated opponent.
struct RiverRanks {
    combos: Vec<([u8; 2], u32)>,
    all: Vec<u32>,
    containing: [Vec<u32>; 52],
}
impl RiverRanks {
    fn new(board: [u8; 5]) -> Self {
        let board_mask = mask_of(&board);
        let mut combos = Vec::with_capacity(1081);
        let mut all = Vec::with_capacity(1081);
        let mut containing: [Vec<u32>; 52] = std::array::from_fn(|_| Vec::with_capacity(46));
        for i in 0..52u8 {
            for j in i + 1..52 {
                let hole = [i, j];
                let mask = mask_of(&hole);
                if board_mask & mask != 0 {
                    continue;
                }
                let rank = evaluate(board_mask | mask);
                combos.push((hole, rank));
                all.push(rank);
                containing[i as usize].push(rank);
                containing[j as usize].push(rank);
            }
        }
        all.sort_unstable();
        for a in &mut containing {
            a.sort_unstable();
        }
        Self {
            combos,
            all,
            containing,
        }
    }
    fn equity(&self, hole: [u8; 2], rank: u32) -> f64 {
        // Twice wins plus ties allows exact inclusion/exclusion, including the hand itself.
        fn twice(a: &[u32], r: u32) -> i32 {
            (a.partition_point(|&x| x < r) + a.partition_point(|&x| x <= r)) as i32
        }
        let total = twice(&self.all, rank)
            - twice(&self.containing[hole[0] as usize], rank)
            - twice(&self.containing[hole[1] as usize], rank)
            + 1;
        f64::from(total) / 1980.
    }
}

// This independent sensitivity model uses only the responding player's own rank equity
// and publicly offered price. It never invokes the frozen judge's opponent implementations.
fn alternative_response(menu: &[Action], equity: f64, price: f64, v3: &Prob) -> Prob {
    let fold = if menu.contains(&Action::Fold) {
        1. / (1. + ((equity - price) * 10.).exp())
    } else {
        0.
    };
    let raises = menu
        .iter()
        .filter(|a| matches!(a, Action::RaiseTo(_)))
        .count();
    let raise = if raises > 0 {
        (1. - fold) * (0.04 + 0.60 * equity.powi(4))
    } else {
        0.
    };
    let mut output = [0.; MAX_MENU];
    for (i, a) in menu.iter().enumerate() {
        let alternative = match a {
            Action::Fold => fold,
            Action::CheckCall => 1. - fold - raise,
            Action::RaiseTo(_) => raise / raises as f64,
        };
        output[i] = 0.5 * v3[i] + 0.5 * alternative;
    }
    output
}

#[derive(Clone, Copy)]
struct Private {
    bucket: u32,
    result: usize,
    equity: f64,
    weight: [f64; 2],
}
enum Node {
    Payoff([f64; 3]),
    Act {
        hero: bool,
        key: u64,
        menu: Vec<Action>,
        price: f64,
        lookup: Vec<Option<Prob>>,
        children: Vec<Node>,
    },
}
struct TreeContext<'a> {
    sizing: &'a BetSizing,
    hero: usize,
    bb: f64,
    representatives: [Option<Deal>; 3],
    buckets: usize,
}
fn tree(s: State, h: HistKey, c: &TreeContext, depth: usize) -> Result<Node, String> {
    if depth > 16 {
        return Err("unexpected river tree depth".into());
    }
    if s.is_terminal() {
        let values = std::array::from_fn(|i| {
            c.representatives[i]
                .as_ref()
                .map_or(0., |d| s.payoffs(d)[c.hero] as f64 / c.bb)
        });
        return Ok(Node::Payoff(values));
    }
    let is_hero = s.to_act() == Some(c.hero);
    let mut menu = ActionList::new();
    abstract_actions(&s, c.sizing, &mut menu);
    let m = menu.as_slice();
    let key = price_history_key(&s, &h, c.sizing);
    let to_call = s.hand().to_call().min(s.hand().stack(s.hand().to_act())) as f64;
    let price = to_call / (s.hand().pot() as f64 + to_call).max(1.);
    let mut children = Vec::with_capacity(m.len());
    for (i, &a) in m.iter().enumerate() {
        let mut next = s.clone();
        next.apply(a);
        children.push(tree(next, h.pushed(i), c, depth + 1)?);
    }
    Ok(Node::Act {
        hero: is_hero,
        key,
        menu: m.to_vec(),
        price,
        lookup: vec![None; if is_hero { 1 } else { c.buckets }],
        children,
    })
}
struct Continuation<'a> {
    hero_store: &'a Store,
    opp_store: &'a Store,
    hero_bucket: u32,
    hero_rows: [u32; 3],
    opponent_rows: [u32; 3],
}
impl Node {
    fn value(&mut self, p: Private, c: &mut Continuation) -> Result<[f64; 2], String> {
        match self {
            Self::Payoff(v) => Ok([v[p.result]; 2]),
            Self::Act {
                hero,
                key,
                menu,
                price,
                lookup,
                children,
            } => {
                let (store, bucket, counter) = if *hero {
                    (c.hero_store, c.hero_bucket, &mut c.hero_rows)
                } else {
                    (c.opp_store, p.bucket, &mut c.opponent_rows)
                };
                let cell = if *hero {
                    &mut lookup[0]
                } else {
                    lookup
                        .get_mut(bucket as usize)
                        .ok_or("invalid river bucket")?
                };
                let base = if let Some(q) = cell {
                    *q
                } else {
                    let q = deployed(store, *key, bucket, menu.len(), counter)?;
                    *cell = Some(q);
                    q
                };
                let stress = if *hero {
                    base
                } else {
                    alternative_response(menu, p.equity, *price, &base)
                };
                let mut out = [0.; 2];
                for (i, next) in children.iter_mut().enumerate() {
                    if base[i] == 0. && stress[i] == 0. {
                        continue;
                    }
                    let v = next.value(p, c)?;
                    out[0] += base[i] * v[0];
                    out[1] += stress[i] * v[1];
                }
                Ok(out)
            }
        }
    }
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
    board: [u8; 5],
    path: &[usize],
    direct: usize,
    _seed: u64,
    started: Instant,
) -> Result<Decision, String> {
    let mut d = Decision::new(direct);
    if started.elapsed() >= STOP_COMPUTING {
        return Ok(d.finish("TIMEOUT_DIRECT", started));
    }
    let visible = visible_deal(hero, hole, board)?;
    let (s, h, obs) = replay(cfg, sizing, &visible, path)?;
    if !eligible(&s) || s.to_act() != Some(hero) || s.hand().board() != board {
        return Err("invalid public HU river replay".into());
    }
    let mut menu = ActionList::new();
    abstract_actions(&s, sizing, &mut menu);
    if direct >= menu.len() {
        return Err("invalid direct action".into());
    }
    let pot = s.hand().pot() as f64 / cfg.bb as f64;
    let opponent = (0..8)
        .find(|&p| p != hero && !s.hand().folded(p))
        .ok_or("opponent absent")?;
    let buckets = [
        169,
        usize::from(tables.buckets[0]),
        usize::from(tables.buckets[1]),
        usize::from(tables.buckets[2]),
    ];
    let mut history: Vec<_> = obs
        .iter()
        .filter(|x| x.actor == opponent)
        .map(|x| HistoryLikelihood {
            street: x.street,
            key: x.key,
            action: x.action,
            n: x.n,
            lookup: vec![None; buckets[x.street]],
        })
        .collect();
    let ranks = RiverRanks::new(board);
    let hero_mask = mask_of(&hole);
    let hero_rank = evaluate(mask_of(&board) | hero_mask);
    let mut choices = Vec::with_capacity(990);
    let mut representatives = [None; 3];
    let mut totals = [0.; 2];
    let mut squares = [0.; 2];
    for &(cards, rank) in &ranks.combos {
        if mask_of(&cards) & hero_mask != 0 {
            continue;
        }
        if choices.len() % 32 == 0 && started.elapsed() >= STOP_COMPUTING {
            return Ok(d.finish("TIMEOUT_DIRECT", started));
        }
        let b = [
            tables.bucket(cards, &[]),
            tables.bucket(cards, &board[..3]),
            tables.bucket(cards, &board[..4]),
            tables.bucket(cards, &board),
        ];
        let mut w = [1.; 2];
        for row in &mut history {
            let value = row.likelihood(b[row.street], opp_store, &mut d.history_rows)?;
            w[0] *= value[0];
            w[1] *= value[1];
        }
        let result = match hero_rank.cmp(&rank) {
            Ordering::Less => 0,
            Ordering::Equal => 1,
            Ordering::Greater => 2,
        };
        if representatives[result].is_none() {
            // State::payoffs reads only board and holes of the two live seats from this Deal.
            // Keep the *entire* representative deck consistent, even for folded seats.
            let mut example = visible;
            for (k, target) in cards.iter().enumerate() {
                let slot = example.deck.iter().position(|v| v == target).unwrap();
                example.deck.swap(2 * opponent + k, slot);
            }
            example.holes = std::array::from_fn(|p| [example.deck[2 * p], example.deck[2 * p + 1]]);
            representatives[result] = Some(example);
        }
        let p = Private {
            bucket: b[3],
            result,
            equity: ranks.equity(cards, rank),
            weight: w,
        };
        for m in 0..2 {
            totals[m] += w[m];
            squares[m] += w[m] * w[m];
        }
        choices.push(p);
    }
    if choices.len() != 990 {
        return Err("river range cardinality".into());
    }
    d.ess = (totals[0] * totals[0] / squares[0]).min(totals[1] * totals[1] / squares[1]);
    if !d.ess.is_finite() {
        return Err("invalid range normalization".into());
    }
    if d.ess < MIN_ESS {
        return Ok(d.finish("LOW_RANGE_ESS_DIRECT", started));
    }
    let ctxt = TreeContext {
        sizing,
        hero,
        bb: cfg.bb as f64,
        representatives,
        buckets: buckets[3],
    };
    let Node::Act { mut children, .. } = tree(s, h, &ctxt, 0)? else {
        return Err("empty root".into());
    };
    let mut continuation = Continuation {
        hero_store,
        opp_store,
        hero_bucket: tables.bucket(hole, &board),
        hero_rows: [0; 3],
        opponent_rows: [0; 3],
    };
    d.paired_ev_bb = [vec![0.; menu.len()], vec![0.; menu.len()]];
    for p in choices {
        if d.pairs % 16 == 0 && started.elapsed() >= STOP_COMPUTING {
            d.paired_ev_bb = [vec![], vec![]];
            d.hero_rows = continuation.hero_rows;
            d.opponent_rows = continuation.opponent_rows;
            return Ok(d.finish("TIMEOUT_DIRECT", started));
        }
        for (i, action) in children.iter_mut().enumerate() {
            let q = action.value(p, &mut continuation)?;
            for m in 0..2 {
                d.paired_ev_bb[m][i] += q[m] * (p.weight[m] / totals[m]);
            }
        }
        d.pairs += 1;
    }
    d.hero_rows = continuation.hero_rows;
    d.opponent_rows = continuation.opponent_rows;
    if started.elapsed() >= STOP_COMPUTING {
        return Ok(d.finish("TIMEOUT_DIRECT", started));
    }
    let (chosen, status) = robust_action(&d.paired_ev_bb, direct, pot)?;
    d.index = chosen;
    Ok(d.finish(status, started))
}

fn robust_action(
    values: &[Vec<f64>; 2],
    direct: usize,
    pot_bb: f64,
) -> Result<(usize, &'static str), String> {
    if values[0].len() != values[1].len()
        || direct >= values[0].len()
        || values.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("invalid conditional action values".into());
    }
    let mut best = direct;
    let mut best_gain = 0.;
    let mut separately = [direct; 2];
    for i in 0..values[0].len() {
        let gain = (values[0][i] - values[0][direct]).min(values[1][i] - values[1][direct]);
        if gain > best_gain {
            best = i;
            best_gain = gain;
        }
        for m in 0..2 {
            if values[m][i] > values[m][separately[m]] {
                separately[m] = i;
            }
        }
    }
    if best_gain >= (0.01 * pot_bb).max(0.05) {
        Ok((best, "ROBUST_SWITCH"))
    } else if separately[0] != separately[1] {
        Ok((direct, "MODEL_SENSITIVE_DIRECT"))
    } else {
        Ok((direct, "DIRECT"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn natural_limp_river(
        cfg: &GameConfig,
        deal: &Deal,
        sizing: &BetSizing,
    ) -> (State, Vec<usize>) {
        let mut s = State::from_deal(cfg, deal);
        let mut path = vec![];
        while s.street().idx() != 3 {
            let actor = s.to_act().unwrap();
            let action = if s.street().idx() == 0 && actor != 2 && actor != 3 {
                Action::Fold
            } else {
                Action::CheckCall
            };
            let mut menu = ActionList::new();
            abstract_actions(&s, sizing, &mut menu);
            let index = menu.as_slice().iter().position(|&a| a == action).unwrap();
            path.push(index);
            s.apply(action);
        }
        (s, path)
    }
    #[test]
    fn blocked_equity_matches_independent_double_loop() {
        let board = [0, 4, 8, 12, 19];
        let all = RiverRanks::new(board);
        assert_eq!(all.combos.len(), 1081);
        for &(hole, rank) in all.combos.iter().step_by(31) {
            let mask = mask_of(&hole);
            let mut twice = 0;
            let mut count = 0;
            for &(other, other_rank) in &all.combos {
                if mask & mask_of(&other) != 0 {
                    continue;
                }
                count += 1;
                twice += if rank > other_rank {
                    2
                } else if rank == other_rank {
                    1
                } else {
                    0
                };
            }
            assert_eq!(count, 990);
            assert_eq!(all.equity(hole, rank), twice as f64 / 1980.);
        }
    }
    #[test]
    fn reconstructs_river_with_only_visible_cards_and_stops_after_shove() {
        let cfg = GameConfig {
            cap_bb: 10,
            ..GameConfig::default()
        };
        let sizing = BetSizing::default();
        let full = Deal::random(&mut zoom8_mccfr::sha_cards::Rng::new(42));
        let (mut real, path) = natural_limp_river(&cfg, &full, &sizing);
        let hero = real.to_act().unwrap();
        let visible = visible_deal(hero, full.holes[hero], full.board).unwrap();
        assert_ne!(visible.holes[(hero + 1) % 8], full.holes[(hero + 1) % 8]);
        assert_eq!(mask_of(&visible.deck).count_ones(), 52);
        assert_eq!(visible.holes[hero], full.holes[hero]);
        assert_eq!(visible.deck[16..21], full.board);
        assert!(eligible(&real));
        let (mut restored, h, _) = replay(&cfg, &sizing, &visible, &path).unwrap();
        assert_eq!(
            price_history_key(&real, &h, &sizing),
            price_history_key(&restored, &h, &sizing)
        );
        assert_eq!(real.hand().pot(), restored.hand().pot());
        let mut menus = ActionList::new();
        abstract_actions(&real, &sizing, &mut menus);
        let jam = *menus.as_slice().last().unwrap();
        real.apply(jam);
        restored.apply(jam);
        assert!(!eligible(&restored));
        real.apply(Action::CheckCall);
        restored.apply(Action::CheckCall);
        assert_eq!(real.payoffs(&full), restored.payoffs(&full));
        assert_eq!(restored.payoffs(&full), real.hand().utilities());
    }
    #[test]
    fn uniform_empty_missing_and_deployed_weights_are_distinct() {
        let store = Store::new(64);
        let mut counts = [0; 3];
        let mut p = deployed(&store, 0x178, 12, 2, &mut counts).unwrap();
        assert_eq!(&p[..2], &[0.5, 0.5]);
        let slot = store.infoset(0x178, 12, 2, 169, false);
        p = deployed(&store, 0x178, 12, 2, &mut counts).unwrap();
        assert_eq!(&p[..2], &[0.5, 0.5]);
        store.regrets(slot)[0].store(1, Relaxed);
        store.regrets(slot)[1].store(3, Relaxed);
        p = deployed(&store, 0x178, 12, 2, &mut counts).unwrap();
        assert_eq!(&p[..2], &[0.25, 0.75]);
        assert_eq!(counts, [1, 1, 1]);
        assert!(deployed(&store, 0x178, 12, 3, &mut counts).is_err());
    }
    #[test]
    fn conditional_ev_requires_gain_under_both_models() {
        assert_eq!(
            robust_action(&[vec![2., 5.], vec![4., 1.]], 0, 60.).unwrap(),
            (0, "MODEL_SENSITIVE_DIRECT")
        );
        assert_eq!(
            robust_action(&[vec![2., 5.], vec![1., 1.4]], 0, 60.).unwrap(),
            (0, "DIRECT")
        );
        assert_eq!(
            robust_action(&[vec![2., 5.], vec![1., 2.]], 0, 60.).unwrap(),
            (1, "ROBUST_SWITCH")
        );
        let menu = [Action::Fold, Action::CheckCall, Action::RaiseTo(1000)];
        for equity in [0., 0.3, 0.7, 1.] {
            let v = alternative_response(&menu, equity, 0.35, &[0.125, 0.375, 0.5, 0., 0.]);
            assert!(v.iter().all(|q| q.is_finite() && *q >= 0.));
            assert!((v.iter().sum::<f64>() - 1.).abs() < 1e-10);
        }
    }

    #[test]
    fn final_river_call_ev_matches_990_complete_native_deals() {
        let freeze = std::path::Path::new(file!())
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("zoom8-mixed-bank-judge-v3/receipts/freeze.json");
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(freeze).unwrap()).unwrap();
        let tables =
            BucketTables::load(std::path::Path::new(meta["buckets"].as_str().unwrap())).unwrap();
        let cfg = GameConfig {
            cap_bb: 10,
            ..GameConfig::default()
        };
        let sizing = BetSizing::default();
        let full = Deal::random(&mut zoom8_mccfr::sha_cards::Rng::new(9897));
        let (mut root, mut path) = natural_limp_river(&cfg, &full, &sizing);
        for _ in 0..2 {
            let mut menu = ActionList::new();
            abstract_actions(&root, &sizing, &mut menu);
            let i = menu
                .as_slice()
                .iter()
                .position(|a| matches!(a, Action::RaiseTo(_)))
                .unwrap();
            path.push(i);
            root.apply(menu.get(i));
        }
        let hero = root.to_act().unwrap();
        let opp = (0..8).find(|&p| p != hero && !root.is_folded(p)).unwrap();
        let mut menu = ActionList::new();
        abstract_actions(&root, &sizing, &mut menu);
        assert_eq!(menu.as_slice(), &[Action::Fold, Action::CheckCall]);
        let empty = Store::new(32);
        let hole = full.holes[hero];
        let board = full.board;
        let d = choose(
            &cfg,
            &sizing,
            &tables,
            &empty,
            &empty,
            hero,
            hole,
            board,
            &path,
            0,
            7,
            Instant::now(),
        )
        .unwrap();
        assert_eq!(d.pairs, 990);
        assert!((d.ess - 990.).abs() < 1e-6);
        let dead = mask_of(&board) | mask_of(&hole);
        let mut sums = [0i64; 2];
        let mut n = 0;
        for i in 0..52u8 {
            for j in i + 1..52 {
                if mask_of(&[i, j]) & dead != 0 {
                    continue;
                }
                let mut actual = full;
                for (pos, card) in [(2 * opp, i), (2 * opp + 1, j)] {
                    let at = actual.deck.iter().position(|&c| c == card).unwrap();
                    actual.deck.swap(pos, at);
                }
                actual.holes =
                    std::array::from_fn(|p| [actual.deck[p * 2], actual.deck[p * 2 + 1]]);
                let mut s = State::from_deal(&cfg, &actual);
                for &ix in &path {
                    let mut a = ActionList::new();
                    abstract_actions(&s, &sizing, &mut a);
                    s.apply(a.get(ix));
                }
                for (ix, &a) in menu.as_slice().iter().enumerate() {
                    let mut next = s.clone();
                    next.apply(a);
                    assert!(next.is_terminal());
                    sums[ix] += next.hand().utilities()[hero];
                }
                n += 1;
            }
        }
        assert_eq!(n, 990);
        for m in 0..2 {
            for ix in 0..2 {
                let expected = sums[ix] as f64 / n as f64 / cfg.bb as f64;
                assert!((expected - d.paired_ev_bb[m][ix]).abs() < 1e-9);
            }
        }
        let expired = Instant::now() - Duration::from_secs(6);
        let late = choose(
            &cfg, &sizing, &tables, &empty, &empty, hero, hole, board, &path, 1, 7, expired,
        )
        .unwrap();
        assert_eq!(
            (late.index, late.status, late.pairs),
            (1, "TIMEOUT_DIRECT", 0)
        );
    }
}
