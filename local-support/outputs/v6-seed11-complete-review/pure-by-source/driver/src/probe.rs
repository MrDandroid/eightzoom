use rayon::prelude::*;
use zoom8_mccfr::game::MAX_ACTIONS;

const HERO_SEED: u64 = 11;
const MODEL_SEEDS: [u64; 3] = [HERO_SEED, 22, 33];
const MODEL_STAGES: [u64; 3] = [300_000_000, 150_000_000, 150_000_000];
const HANDS_PER_CLUSTER: u64 = 5 * 8;
const FIELDS: [&str; 5] = [
    "rank_price_tree",
    "categorical_budget",
    "stochastic_aggression",
    "foreign_seeds_layout_0",
    "foreign_seeds_layout_1",
];
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
type PathId = (u64, u64);
const NODE_BYTES: usize = 60;

#[derive(Clone)]
struct PathState {
    state: State,
    hist: HistKey,
    ordinal: [[u64; 4]; 8],
    steps: usize,
}
impl PathState {
    fn new(game: &GameConfig, deal: &Deal) -> Self {
        Self {
            state: State::from_deal(game, deal),
            hist: HistKey::new(),
            ordinal: [[0; 4]; 8],
            steps: 0,
        }
    }
    fn apply(&mut self, menu: &[Action], index: usize) {
        let action = menu[index];
        let hand = self.state.hand();
        match action {
            Action::RaiseTo(amount) => {
                let (lo, hi) = hand.raise_bounds().expect("illegal raise");
                assert!((lo..=hi).contains(&amount));
            }
            Action::Fold => assert!(!hand.can_check()),
            Action::CheckCall => {}
        }
        self.hist = self.hist.pushed(index);
        self.state.apply(action);
        self.steps += 1;
        assert!(self.steps < 4096);
    }
}

struct Deck<'a> {
    cfg: &'a Config,
    stores: &'a [Store],
    tables: &'a BucketTables,
    game: GameConfig,
    deal: Deal,
    seed: u64,
    cluster: u64,
    bucket_cache: [[Option<u32>; 4]; 8],
}

#[derive(Clone, Copy)]
struct Seats {
    hero: usize,
    hero_model: usize,
    field: usize,
}
impl Seats {
    fn foreign_model(self, actor: usize) -> usize {
        assert!(self.field >= 3 && actor != self.hero);
        assert_eq!(self.hero_model, 0);
        let others = [1, 2];
        others[((actor + 8 - self.hero) - 1 + self.field - 3) % 2]
    }
}
struct Decision {
    index: usize,
    positive: bool,
    key: u64,
    bucket: u32,
}
impl Deck<'_> {
    fn choice(&mut self, n: &mut PathState, seats: Seats, menu: &[Action]) -> Decision {
        let a = n.state.to_act().unwrap();
        let s = n.state.street().idx();
        let ordinal = n.ordinal[a][s];
        n.ordinal[a][s] += 1;
        let u = action_uniform(
            self.seed,
            self.cluster,
            seats.field,
            seats.hero,
            a,
            s,
            ordinal,
        );
        if a != seats.hero && seats.field < 3 {
            return Decision {
                index: opponent_index(seats.field, &n.state, menu, u),
                key: 0,
                bucket: 0,
                positive: false,
            };
        }
        let model = if a == seats.hero {
            seats.hero_model
        } else {
            seats.foreign_model(a)
        };
        let hand = n.state.hand();
        let bucket = *self.bucket_cache[a][s]
            .get_or_insert_with(|| self.tables.bucket(hand.hole(a), hand.board()));
        let key = self.cfg.key(&n.state, &n.hist);
        let store = &self.stores[model];
        let Some(slot) = store.lookup(key, bucket) else {
            return Decision {
                index: (u * menu.len() as f64) as usize,
                positive: false,
                key,
                bucket,
            };
        };
        assert_eq!(slot.n_actions as usize, menu.len());
        let mut weights = [0f32; MAX_ACTIONS];
        let mut sum = 0f32;
        for (w, r) in weights[..menu.len()].iter_mut().zip(store.regrets(slot)) {
            let v = r.load(Relaxed);
            assert!(v >= 0);
            *w = v as f32;
            sum += *w;
        }
        if sum > 0.0 {
            for w in &mut weights[..menu.len()] {
                *w /= sum;
            }
        } else {
            weights[..menu.len()].fill(1.0 / menu.len() as f32);
        }
        Decision {
            index: sample(&weights[..menu.len()], u),
            positive: sum > 0.,
            key,
            bucket,
        }
    }
    fn payoff(&self, state: &State, hero: usize) -> [i32; 2] {
        let pay = state.payoffs(&self.deal);
        let rake = state.hand().rake_chips() as i64;
        assert_eq!(pay.iter().sum::<i64>(), -rake);
        assert!((0..=1000).contains(&rake));
        for (seat, &p) in pay.iter().enumerate() {
            assert!(p >= -i64::from(self.game.stacks[seat]));
        }
        [pay[hero].try_into().unwrap(), rake.try_into().unwrap()]
    }
    fn finish(&mut self, n: &PathState, seats: Seats, menu: &[Action], index: usize) -> i32 {
        let mut n = n.clone();
        n.apply(menu, index);
        while !n.state.is_terminal() {
            let mut m = ActionList::new();
            abstract_actions(&n.state, &self.cfg.sizing, &mut m);
            let d = self.choice(&mut n, seats, m.as_slice());
            n.apply(m.as_slice(), d.index);
        }
        self.payoff(&n.state, seats.hero)[0]
    }
}
// Public-only abstract action role. This mirrors the V6 frozen formal menu and tags all
// proposal origins when legal min/max clamping coalesces multiple sizes into one action.
fn action_role(state: &State, action: Action, sizing: &BetSizing) -> u16 {
    let h = state.hand();
    let actor = h.to_act();
    let amount = match action {
        Action::Fold => return 1,
        Action::CheckCall if h.can_check() => return 2,
        Action::CheckCall if h.to_call() >= h.stack(actor) => return 5,
        Action::CheckCall => return 3,
        Action::RaiseTo(amount) => amount,
    };
    let (lo, hi) = h.raise_bounds().expect("unavailable raise");
    let mut role = 4 | if amount == lo { 8 } else { 0 } | if amount == hi { 16 } else { 0 };
    let mut found = amount == hi;
    let mut absorb = |raw: u64, bit: u16| {
        if raw.clamp(u64::from(lo), u64::from(hi)) == u64::from(amount) {
            role |= bit;
            found = true;
        }
    };
    let base = u64::from(h.pot()) + u64::from(h.to_call().min(h.stack(actor)));
    let sized = |n, d| u64::from(h.current_bet()) + (base * n + d / 2) / d;
    let pre = state.street() == Street::Preflop;
    let depth = h.n_raises();
    let menu = sizing.formal_menu.as_ref().unwrap();
    if pre && depth == 0 {
        absorb(u64::from(lo), 32);
        if let zoom8_mccfr::game::FormalOpen::MinAndPotPercent(steps) = &menu.open {
            for (i, &n) in steps.iter().enumerate() {
                absorb(sized(u64::from(n), 100), 64 << i);
            }
        } else {
            panic!("unexpected menu profile");
        }
    } else if depth == 0 || pre && depth == 1 {
        let steps: &[u16] = if pre {
            &menu.preflop_three_bet_pct
        } else {
            &menu.postflop_first_bet_pct
        };
        for (i, &n) in steps.iter().enumerate() {
            absorb(sized(u64::from(n), 100), 32 << i);
        }
    } else if !pre || depth < sizing.max_raises[0] {
        for (i, &[n, d]) in sizing.fractions.iter().enumerate() {
            absorb(sized(u64::from(n), u64::from(d)), 32 << i);
        }
    }
    assert!(found, "unknown native raise identity");
    role
}

fn append_token(
    path: &mut Vec<u8>,
    state: &State,
    menu: &[Action],
    index: usize,
    sizing: &BetSizing,
) {
    let hand = state.hand();
    let seat = (hand.to_act() + 8 - hand.button()) % 8;
    let role = action_role(state, menu[index], sizing);
    path.extend_from_slice(&[
        state.street().idx() as u8,
        seat as u8,
        index.try_into().unwrap(),
    ]);
    path.extend_from_slice(&role.to_le_bytes());
}

fn path_id(path: &[u8]) -> PathId {
    let h = ring::digest::digest(&ring::digest::SHA256, path);
    (
        u64::from_be_bytes(h.as_ref()[..8].try_into().unwrap()),
        u64::from_be_bytes(h.as_ref()[8..16].try_into().unwrap()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_old_opponent_layouts_rotate_around_seed_11() {
        assert_eq!(MODEL_SEEDS, [11, 22, 33]);
        assert_eq!(MODEL_STAGES, [300_000_000, 150_000_000, 150_000_000]);
        for hero in 0..8 {
            for layout in 0..2 {
                let seats = Seats {
                    hero,
                    hero_model: 0,
                    field: 3 + layout,
                };
                for distance in 1..8 {
                    let actor = (hero + distance) % 8;
                    let model = seats.foreign_model(actor);
                    assert_eq!(MODEL_SEEDS[model], [22, 33][(distance - 1 + layout) % 2]);
                    assert_eq!(MODEL_STAGES[model], 150_000_000);
                }
            }
        }
    }

    fn menu(state: &State) -> ActionList {
        let mut m = ActionList::new();
        abstract_actions(state, &BetSizing::formal_v5(), &mut m);
        m
    }

    #[test]
    fn ordered_history_changes_when_public_actions_change_order() {
        let state = State::new(&GameConfig::default());
        let sizing = BetSizing::formal_v5();
        let m = menu(&state);
        let mut fold = Vec::new();
        let mut call = Vec::new();
        append_token(&mut fold, &state, m.as_slice(), 0, &sizing);
        append_token(&mut call, &state, m.as_slice(), 1, &sizing);
        let actor = (state.hand().to_act() + 8 - state.hand().button()) % 8;
        assert_eq!(fold, [0, actor as u8, 0, 1, 0]);
        assert_eq!(call, [0, actor as u8, 1, 3, 0]);
        let first = [fold.as_slice(), call.as_slice()].concat();
        let second = [call.as_slice(), fold.as_slice()].concat();
        assert_ne!(path_id(&first), path_id(&second));
        let public_clone = state.clone();
        let mut again = Vec::new();
        append_token(&mut again, &public_clone, m.as_slice(), 1, &sizing);
        assert_eq!(again, call);
    }

    #[test]
    fn positive_paid_all_in_call_and_fold_settles_while_other_seats_continue() {
        let mut game = GameConfig::default();
        game.stacks[1] = 800;
        let deal = Deal::random(&mut Rng::new(4));
        let mut n = PathState::new(&game, &deal);
        let positive = Decision {
            key: 7,
            bucket: 4,
            positive: true,
            index: 0,
        };
        let pre_actor = n.state.to_act().unwrap();
        let pre_seats = Seats {
            hero: pre_actor,
            hero_model: 0,
            field: 0,
        };
        assert!(choices(
            &n.state,
            menu(&n.state).as_slice(),
            pre_seats,
            pre_actor,
            &positive
        )
        .is_none());
        while n.state.street() == Street::Preflop {
            let m = menu(&n.state);
            let check_call = m
                .as_slice()
                .iter()
                .position(|a| *a == Action::CheckCall)
                .unwrap();
            n.apply(m.as_slice(), check_call);
        }
        let bettor = n.state.to_act().unwrap();
        let m = menu(&n.state);
        assert!(choices(
            &n.state,
            m.as_slice(),
            Seats {
                hero: bettor,
                ..pre_seats
            },
            bettor,
            &positive
        )
        .is_none());
        let bet = m
            .as_slice()
            .iter()
            .position(|a| matches!(a, Action::RaiseTo(_)))
            .unwrap();
        n.apply(m.as_slice(), bet);
        let actor = n.state.to_act().unwrap();
        assert_eq!(actor, 1);
        let m = menu(&n.state);
        let seats = Seats {
            hero: actor,
            ..pre_seats
        };
        let [fold, call] = choices(&n.state, m.as_slice(), seats, actor, &positive).unwrap();
        assert!(!n.state.hand().can_check());
        assert!(n.state.hand().to_call() >= n.state.hand().stack(actor));
        assert_eq!(
            action_role(&n.state, m.as_slice()[call], &BetSizing::formal_v5()),
            5
        );
        assert!(choices(
            &n.state,
            m.as_slice(),
            seats,
            actor,
            &Decision {
                positive: false,
                ..positive
            }
        )
        .is_none());
        assert!(choices(&n.state, m.as_slice(), pre_seats, actor, &positive).is_none());
        let cost = n.state.contributed(actor);
        n.apply(m.as_slice(), fold);
        assert!(!n.state.is_terminal() && n.state.is_folded(actor));
        while !n.state.is_terminal() {
            let m = menu(&n.state);
            let i = m
                .as_slice()
                .iter()
                .position(|a| *a == Action::CheckCall)
                .unwrap();
            n.apply(m.as_slice(), i);
        }
        let net = n.state.payoffs(&deal);
        assert_eq!(net[actor], -cost);
        assert_eq!(
            net.iter().sum::<i64>(),
            -i64::try_from(n.state.hand().rake_chips()).unwrap()
        );
    }

    #[test]
    fn a_and_b_exact_lookup_require_a_supported_parent() {
        let mut rules = Rules::default();
        let p = (0, 11, 9);
        let h1 = (21, 27);
        let h2 = (27, 21);
        assert_eq!(rules.lookup(p.0, p.1, p.2, h1), None);
        rules.child.insert((p.0, p.1, p.2, h1), 1);
        assert_eq!(rules.lookup(p.0, p.1, p.2, h1), None);
        rules.parent.insert(p, 0);
        assert_eq!(rules.lookup(p.0, p.1, p.2, h1), Some((0, Some(1))));
        assert_eq!(rules.lookup(p.0, p.1, p.2, h2), Some((0, None)));
        assert_eq!(rules.lookup(1, p.1, p.2, h1), None);
        assert_eq!(rules.lookup(p.0, p.1, 10, h1), None);
    }
}

fn choices(
    state: &State,
    actions: &[Action],
    seats: Seats,
    actor: usize,
    d: &Decision,
) -> Option<[usize; 2]> {
    if actor != seats.hero
        || !d.positive
        || state.street() == Street::Preflop
        || state.hand().can_check()
    {
        return None;
    }
    let hand = state.hand();
    assert!(hand.to_call() > 0 && hand.stack(actor) > 0);
    Some([
        actions
            .iter()
            .position(|a| *a == Action::Fold)
            .expect("paid fold"),
        actions
            .iter()
            .position(|a| *a == Action::CheckCall)
            .expect("paid call"),
    ])
}

#[derive(Default)]
struct Rules {
    parent: HashMap<(usize, u64, u32), usize>,
    child: HashMap<(usize, u64, u32, PathId), usize>,
}
impl Rules {
    fn lookup(
        &self,
        seed: usize,
        key: u64,
        bucket: u32,
        history: PathId,
    ) -> Option<(usize, Option<usize>)> {
        let parent = *self.parent.get(&(seed, key, bucket))?;
        Some((
            parent,
            self.child.get(&(seed, key, bucket, history)).copied(),
        ))
    }
    fn load(path: &Path) -> std::io::Result<Self> {
        let mut result = Self::default();
        let mut lines = BufReader::new(File::open(path)?).lines();
        assert_eq!(
            lines.next().expect("empty TSV")?,
            "seed\tkey\tbucket\thistory\taction"
        );
        for line in lines {
            let line = line?;
            let cells: Vec<&str> = line.split('\t').collect();
            assert_eq!(cells.len(), 5);
            let seed = cells[0].parse::<u64>().unwrap();
            assert_eq!(seed, HERO_SEED, "unexpected selector seed");
            let s = 0;
            let k = cells[1].parse::<u64>().unwrap();
            let b = cells[2].parse::<u32>().unwrap();
            let action = cells[4].parse::<usize>().unwrap();
            assert!(action < 2);
            if cells[3] == "*" {
                assert!(
                    result.parent.insert((s, k, b), action).is_none(),
                    "duplicate A"
                );
            } else {
                let word = cells[3];
                assert_eq!(word.len(), 32);
                let h = (
                    u64::from_str_radix(&word[..16], 16).unwrap(),
                    u64::from_str_radix(&word[16..], 16).unwrap(),
                );
                assert!(
                    result.child.insert((s, k, b, h), action).is_none(),
                    "duplicate B"
                );
            }
        }
        assert!(result
            .child
            .keys()
            .all(|&(s, k, b, _)| result.parent.contains_key(&(s, k, b))));
        Ok(result)
    }
}

struct ClusterOutput {
    rows: Vec<u8>,
    dictionary: Vec<(PathId, Vec<u8>)>,
    nodes: [u64; 4],
    terminals: u64,
}
impl ClusterOutput {
    fn new() -> Self {
        Self {
            rows: Vec::new(),
            dictionary: Vec::new(),
            nodes: [0; 4],
            terminals: 0,
        }
    }
    fn witness(&mut self, path: &[u8]) -> PathId {
        let h = path_id(path);
        self.dictionary.push((h, path.to_vec()));
        h
    }
}

impl Deck<'_> {
    fn nodes(&mut self, seats: Seats, o: &mut ClusterOutput) {
        let mut n = PathState::new(&self.game, &self.deal);
        let mut path = Vec::new();
        let mut offsets = Vec::new();
        while let Some(a) = n.state.to_act() {
            let mut list = ActionList::new();
            abstract_actions(&n.state, &self.cfg.sizing, &mut list);
            let menu = list.as_slice();
            let d = self.choice(&mut n, seats, menu);
            if let Some([fold, call]) = choices(&n.state, menu, seats, a, &d) {
                assert_eq!(path.len(), n.steps * 5);
                let h = o.witness(&path);
                let steps = u16::try_from(n.steps).unwrap();
                let street = n.state.street().idx();
                let base = if d.index == fold {
                    0
                } else if d.index == call {
                    1
                } else {
                    2
                };
                let price = n.state.hand().to_call().min(n.state.hand().stack(a));
                let f = self.finish(&n, seats, menu, fold);
                assert_eq!(i64::from(f), -n.state.contributed(a), "fold whole-hand net");
                let c = self.finish(&n, seats, menu, call);
                o.terminals += 2;
                o.nodes[street] += 1;
                o.rows.extend_from_slice(&self.cluster.to_le_bytes());
                o.rows.extend_from_slice(&d.key.to_le_bytes());
                o.rows.extend_from_slice(&h.0.to_le_bytes());
                o.rows.extend_from_slice(&h.1.to_le_bytes());
                o.rows.extend_from_slice(&d.bucket.to_le_bytes());
                o.rows.extend_from_slice(&steps.to_le_bytes());
                o.rows.extend_from_slice(&[
                    seats.hero_model as u8,
                    seats.field as u8,
                    seats.hero as u8,
                    street as u8,
                    base,
                    0,
                ]);
                offsets.push((o.rows.len(), base, f, c));
                for value in [0, f, c, price.try_into().unwrap()] {
                    o.rows.extend_from_slice(&value.to_le_bytes());
                }
            }
            append_token(&mut path, &n.state, menu, d.index, &self.cfg.sizing);
            n.apply(menu, d.index);
        }
        let net = self.payoff(&n.state, seats.hero)[0];
        o.terminals += 1;
        for (offset, base, f, c) in offsets {
            if base == 0 {
                assert_eq!(net, f);
            } else if base == 1 {
                assert_eq!(net, c);
            }
            o.rows[offset..offset + 4].copy_from_slice(&net.to_le_bytes());
        }
    }
    fn replay(&mut self, seats: Seats, rules: &Rules, o: &mut ClusterOutput) {
        let mut row = [0i32; 14];
        for arm in 0..3 {
            let mut n = PathState::new(&self.game, &self.deal);
            let mut path = Vec::new();
            while let Some(a) = n.state.to_act() {
                let mut list = ActionList::new();
                abstract_actions(&n.state, &self.cfg.sizing, &mut list);
                let menu = list.as_slice();
                let d = self.choice(&mut n, seats, menu);
                let mut index = d.index;
                if let Some(options) = choices(&n.state, menu, seats, a, &d) {
                    let h = o.witness(&path);
                    row[6 + arm] += 1;
                    o.nodes[n.state.street().idx()] += 1;
                    if arm > 0 {
                        if let Some((plain, specific)) =
                            rules.lookup(seats.hero_model, d.key, d.bucket, h)
                        {
                            let contextual = specific.unwrap_or(plain);
                            row[8 + arm] += 1;
                            if arm == 1 && row[13] == 0 && contextual != plain {
                                row[13] = n.state.street().idx() as i32;
                            }
                            if arm == 2 {
                                row[11] += i32::from(specific.is_some());
                                row[12] += i32::from(contextual != plain);
                            }
                            index = options[if arm == 2 { contextual } else { plain }];
                        }
                    }
                }
                append_token(&mut path, &n.state, menu, index, &self.cfg.sizing);
                n.apply(menu, index);
            }
            let [net, rake] = self.payoff(&n.state, seats.hero);
            row[arm] = net;
            row[3 + arm] = rake;
            o.terminals += 1;
        }
        assert_eq!(row[13] != 0, row[12] > 0);
        if row[13] == 0 {
            assert_eq!((row[1], row[4], row[7]), (row[2], row[5], row[8]));
        }
        for val in row {
            o.rows.extend_from_slice(&val.to_le_bytes());
        }
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    assert!(
        args.len() >= 2,
        "usage: nodes|replay input.json clusters deck_seed outdir threads [rules.tsv]"
    );
    let replay = match args[1].as_str() {
        "nodes" => false,
        "replay" => true,
        _ => panic!("unknown mode"),
    };
    assert_eq!(args.len(), if replay { 8 } else { 7 });
    let input: Value = serde_json::from_reader(File::open(&args[2])?)?;
    let hero_stage=input["hero_stage"].as_u64().expect("explicit hero stage required");
    assert!(matches!(hero_stage, 150_000_000 | 300_000_000));
    let model_stages=[hero_stage,150_000_000,150_000_000];
    let clusters: u64 = args[3].parse()?;
    let seed: u64 = args[4].parse()?;
    let out = Path::new(&args[5]);
    let threads: usize = args[6].parse()?;
    assert!(
        clusters > 0 && threads > 0 && out.is_dir() && std::fs::read_dir(out)?.next().is_none()
    );
    let rules = if replay {
        Some(Rules::load(Path::new(&args[7]))?)
    } else {
        None
    };
    let rules_sha = if replay {
        Some(file_hash(Path::new(&args[7]))?)
    } else {
        None
    };
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let config: Config = serde_json::from_reader(File::open(input["config"].as_str().unwrap())?)?;
    let directory = Path::new(input["buckets"].as_str().unwrap());
    config.check_inputs(directory)?;
    assert_eq!(config.format, mixed::FORMAT_V6);
    assert_eq!(
        config
            .sizing
            .formal_menu
            .as_ref()
            .unwrap()
            .postflop_first_bet_pct,
        [33, 50, 75, 120]
    );
    let tables = BucketTables::load(directory)?;
    let mut stores = vec![];
    let mut hashes = vec![];
    for (j, item) in input["models"].as_array().unwrap().iter().enumerate() {
        let path = Path::new(item["path"].as_str().unwrap());
        let hash = file_hash(path)?;
        assert_eq!(hash, item["sha256"].as_str().unwrap());
        config.check_export(path, &hash)?;
        let meta: Value =
            serde_json::from_reader(File::open(format!("{}.export.json", path.display()))?)?;
        assert_eq!(meta["seed"], MODEL_SEEDS[j]);
        assert_eq!(item["seed"], MODEL_SEEDS[j]);
        assert_eq!(meta["iteration"], model_stages[j]);
        assert_eq!(item["stage"], model_stages[j]);
        assert_ne!(meta["diagnostic_only"], true);
        stores.push(model_io::load(path, 0, 0)?);
        hashes.push(hash);
    }
    assert_eq!(stores.len(), 3);

    let mut data = BufWriter::new(File::create_new(out.join("data.bin"))?);
    let mut witness = BufWriter::new(File::create_new(out.join("histories.bin"))?);
    let mut paths: HashMap<PathId, Box<[u8]>> = HashMap::new();
    let mut totals = [0u64; 4];
    let mut terminal_count = 0u64;
    let start = Instant::now();
    // Ordered file output follows increasing cluster ids, invariant to Rayon scheduling.
    for first in (0..clusters).step_by(128) {
        let end = (first + 128).min(clusters);
        let block: Vec<_> = (first..end)
            .into_par_iter()
            .map(|cluster| {
                let mut ctx = Deck {
                    seed,
                    cluster,
                    game: config.game_for_cluster(seed, cluster),
                    deal: Deal::random(&mut Rng::new(mix(seed ^ mix(cluster)))),
                    cfg: &config,
                    stores: &stores,
                    tables: &tables,
                    bucket_cache: [[None; 4]; 8],
                };
                let mut o = ClusterOutput::new();
                for field in 0..5 {
                    for hero in 0..8 {
                        let matchup = Seats {
                            hero_model: 0,
                            field,
                            hero,
                        };
                        if let Some(r) = &rules {
                            ctx.replay(matchup, r, &mut o);
                        } else {
                            ctx.nodes(matchup, &mut o);
                        }
                    }
                }
                o
            })
            .collect();
        for result in block {
            assert_eq!(
                result.rows.len(),
                if replay {
                    HANDS_PER_CLUSTER as usize * 56
                } else {
                    NODE_BYTES * result.nodes.iter().sum::<u64>() as usize
                }
            );
            data.write_all(&result.rows)?;
            for (i, count) in result.nodes.iter().enumerate() {
                totals[i] += count;
            }
            terminal_count += result.terminals;
            for (id, path) in result.dictionary {
                use std::collections::hash_map::Entry;
                match paths.entry(id) {
                    Entry::Occupied(e) => assert_eq!(
                        e.get().as_ref(),
                        path.as_slice(),
                        "history digest collision"
                    ),
                    Entry::Vacant(e) => {
                        assert_eq!(path.len() % 5, 0);
                        let len = u16::try_from(path.len() / 5)?;
                        witness.write_all(&id.0.to_le_bytes())?;
                        witness.write_all(&id.1.to_le_bytes())?;
                        witness.write_all(&len.to_le_bytes())?;
                        witness.write_all(&path)?;
                        e.insert(path.into_boxed_slice());
                    }
                }
            }
        }
        if end % 8192 == 0 || end == clusters {
            eprintln!(
                "{end}/{clusters} clusters, {} distinct paths in {:.1}s",
                paths.len(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    data.flush()?;
    data.get_ref().sync_all()?;
    witness.flush()?;
    witness.get_ref().sync_all()?;
    drop(data);
    drop(witness);
    let eligible = totals.iter().sum::<u64>();
    assert_eq!(
        terminal_count,
        if replay {
            clusters * HANDS_PER_CLUSTER * 3
        } else {
            clusters * HANDS_PER_CLUSTER + 2 * eligible
        }
    );
    let meta = json!({"mode":args[1],"clusters":clusters,"deck_seed":seed,"inputs":input,"hashes":hashes,
        "seeds":[HERO_SEED],"model_seeds":MODEL_SEEDS,"model_stages":model_stages,"fields":FIELDS,"matchup_shape":[clusters,1,5,8],"bb_ticks":200,
        "eligible":"all V6-positive postflop Hero decisions facing a payable bet with fold and call in native menu",
        "hands":clusters*HANDS_PER_CLUSTER,"eligible_nodes":eligible,"eligible_by_street":totals,"checked_terminal_outcomes":terminal_count,
        "record_bytes":if replay{56}else{NODE_BYTES},
        "format_nodes":"<QQQQIHBBBBBBiiii: cluster,key,path_hi,path_lo,bucket,steps,seed_ix,field,hero,street,base(0=fold 1=call 2=other),zero,V6_net,fold_net,call_net,payable_call_ticks",
        "format_replay":"<14i4: V6,A,B net; V6,A,B rake; V6,A,B eligible node count; supported A parents along A path, supported B parents along B path, B exact children along B path, B choices different from A along B path, first A/B divergence street (0 if none)",
        "history_format":"entries <QQH history id high/low, steps, followed by steps * 5 bytes (street,relative-to-button clockwise acting seat,abstract slot,u16LE native semantic action origin mask). Digest first 16 raw bytes of SHA-256 over ordered token bytes, converted as two big-endian u64. Equal id / different full bytes fails closed.",
        "distinct_ordered_histories":paths.len(),"field_description":"0/1/2 frozen corrected synthetic scripts; 3/4 fixed 150M policies from seeds 22 and 33 in alternating 4:3 / 3:4 seat orientations against designated seed-11 checkpoint",
        "rules_sha256":rules_sha,"illegal_actions":0,"settlement_errors":0,"synthetic_price_version":zoom8_mccfr::synthetic::PRICE_VERSION,
        "seconds_without_setup":start.elapsed().as_secs_f64(),"threads":threads,"data_sha256":file_hash(&out.join("data.bin"))?,
        "histories_sha256":file_hash(&out.join("histories.bin"))?});
    let mut file = File::create_new(out.join("run.json"))?;
    serde_json::to_writer_pretty(&mut file, &meta)?;
    file.sync_all()?;
    Ok(())
}
