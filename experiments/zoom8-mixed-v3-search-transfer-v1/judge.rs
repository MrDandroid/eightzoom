//! Frozen A/B/C policy deployment against external visible-information opponents.
mod opponents;
#[path = "../zoom8-mixed-v3-river-search-5s-v1/river_search.rs"]
mod river_search;
#[path = "../zoom8-mixed-v3-turn-search-10s-v1/turn_search.rs"]
mod turn_search;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::{
    error::Error,
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
    sync::atomic::Ordering::Relaxed,
    time::Instant,
};
use zoom8_mccfr::{
    game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State},
    io, mixed,
    sha_abstraction::tables::BucketTables,
    sha_cards::Rng,
    store::Store,
    synthetic::{action_uniform, mix, opponent_index, sample},
};
type Res<T> = Result<T, Box<dyn Error + Send + Sync>>;
const LEGACY: [&str; 3] = [
    "rank_price_tree",
    "categorical_spend_budget",
    "synthetic_stochastic_lag",
];
const SUPPORT: [&str; 3] = ["HIT", "EMPTY", "MISSING"];

fn read(path: &Path) -> Res<Value> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}
fn sha(path: &Path) -> Res<String> {
    let mut d = ring::digest::Context::new(&ring::digest::SHA256);
    let mut f = File::open(path)?;
    let mut buf = [0u8; 65536];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        d.update(&buf[..n]);
    }
    Ok(d.finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}
fn new_output(path: &Path) -> Res<BufWriter<File>> {
    Ok(BufWriter::new(
        OpenOptions::new().write(true).create_new(true).open(path)?,
    ))
}
fn write_line(w: &mut BufWriter<File>, item: &Value) -> Res<()> {
    serde_json::to_writer(&mut *w, item)?;
    w.write_all(b"\n")?;
    Ok(())
}
struct Policy {
    store: Store,
    tables: BucketTables,
    sizing: BetSizing,
}
impl Policy {
    fn direct(&self, s: &State, hist: &HistKey, menu: &[Action], u: f64) -> Res<(usize, usize)> {
        let h = s.hand();
        let b = self.tables.bucket(h.hole(h.to_act()), h.board());
        let key = mixed::price_history_key(s, hist, &self.sizing);
        let uniform = (u * menu.len() as f64) as usize;
        let Some(slot) = self.store.lookup(key, b) else {
            return Ok((uniform, 2));
        };
        if usize::from(slot.n_actions) != menu.len() {
            return Err("export menu length mismatch".into());
        }
        let weights = self.store.regrets(slot);
        if weights.iter().any(|w| w.load(Relaxed) < 0) {
            return Err("negative exported average weight".into());
        }
        if weights.iter().all(|w| w.load(Relaxed) == 0) {
            return Ok((uniform, 1));
        }
        let mut p = vec![0.; menu.len()];
        self.store.strategy(slot, &mut p);
        if p.iter().any(|w| !w.is_finite() || *w < 0.) || (p.iter().sum::<f32>() - 1.).abs() > 1e-5
        {
            return Err("invalid exported average".into());
        }
        Ok((sample(&p, u), 0))
    }
}
fn legal(s: &State, action: Action) -> bool {
    let h = s.hand();
    match action {
        Action::Fold => h.to_call() > 0,
        Action::CheckCall => true,
        Action::RaiseTo(to) => h
            .raise_bounds()
            .is_some_and(|(lo, hi)| (lo..=hi).contains(&to)),
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm {
    Direct,
    River,
    TurnRiver,
}
impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Direct => "a",
            Self::River => "b",
            Self::TurnRiver => "c",
        }
    }
    fn uses(self, street: usize) -> bool {
        (street == 3 && self != Self::Direct) || (street == 2 && self == Self::TurnRiver)
    }
}

#[derive(Default)]
struct Count {
    calls: u64,
    switches: u64,
    timeouts: u64,
    max_us: u64,
}
struct End {
    net: i64,
    rake: u64,
    path: Vec<usize>,
    support: [[u32; 3]; 4],
    searches: [Count; 2],
}
struct Table<'a> {
    policy: &'a Policy,
    deal: &'a Deal,
    cfg: &'a GameConfig,
    deck_seed: u64,
    cluster: usize,
    model_seed: u64,
    field: usize,
    hero: usize,
    legacy: bool,
}
struct Triple {
    hand: Value,
    decisions: Vec<Value>,
}
impl Table<'_> {
    fn source(&self) -> &'static str {
        if self.legacy {
            LEGACY[self.field]
        } else {
            opponents::SOURCES[self.field]
        }
    }
    fn play(
        &self,
        arm: Arm,
        external_cache: &mut HashMap<Vec<usize>, usize>,
        decisions: &mut Vec<Value>,
    ) -> Res<End> {
        let p = self.policy;
        let mut s = State::from_deal(self.cfg, self.deal);
        let mut h = HistKey::new();
        let mut path = Vec::new();
        let mut ord = [[0u64; 4]; 8];
        let mut support = [[0u32; 3]; 4];
        let mut searches = [Count::default(), Count::default()];
        while !s.is_terminal() {
            if path.len() >= 4096 {
                return Err("hand failed to terminate".into());
            }
            let started = Instant::now();
            let actor = s.to_act().ok_or("no actor")?;
            let st = s.street().idx();
            let mut actions = ActionList::new();
            abstract_actions(&s, &p.sizing, &mut actions);
            let menu = actions.as_slice();
            let ticket = action_uniform(
                self.deck_seed,
                self.cluster as u64,
                self.field,
                self.hero,
                actor,
                st,
                ord[actor][st],
            );
            ord[actor][st] += 1;
            let index = if actor != self.hero {
                // A full public path in this one deal uniquely identifies the actor, board,
                // private cards and ticket. Caching does not share responses across paths or deals.
                if let Some(&i) = external_cache.get(&path) {
                    i
                } else {
                    let i = if self.legacy {
                        opponent_index(self.field, &s, menu, ticket)
                    } else {
                        opponents::choose(self.field, &s, menu, ticket)
                    };
                    external_cache.insert(path.clone(), i);
                    i
                }
            } else {
                let (direct, source) = p.direct(&s, &h, menu, ticket)?;
                support[st][source] += 1;
                let eligible = arm.uses(st)
                    && menu.len() > 1
                    && match st {
                        2 => turn_search::eligible(&s),
                        3 => river_search::eligible(&s),
                        _ => false,
                    };
                if !eligible {
                    direct
                } else {
                    let hole = s.hand().hole(actor);
                    let board = s.hand().board();
                    let (found, status, pairs, ess) = if st == 2 {
                        let seed = mix(0xa74f23591c0bd864 ^ h.key() ^ self.model_seed);
                        let d = turn_search::choose(
                            self.cfg,
                            &p.sizing,
                            &p.tables,
                            &p.store,
                            &p.store,
                            actor,
                            hole,
                            board.try_into()?,
                            &path,
                            direct,
                            seed,
                            started,
                        )?;
                        (d.index, d.status, d.pairs, d.ess)
                    } else {
                        let seed = mix(0xa72c6f149b5e6d31 ^ h.key() ^ self.model_seed);
                        let d = river_search::choose(
                            self.cfg,
                            &p.sizing,
                            &p.tables,
                            &p.store,
                            &p.store,
                            actor,
                            hole,
                            board.try_into()?,
                            &path,
                            direct,
                            seed,
                            started,
                        )?;
                        (d.index, d.status, d.pairs, d.ess)
                    };
                    if !menu.get(found).is_some_and(|a| legal(&s, *a)) {
                        return Err("illegal search decision".into());
                    }
                    let elapsed = started.elapsed().as_micros() as u64;
                    let (chosen, status) = if elapsed > if st == 2 { 10_000_000 } else { 5_000_000 }
                    {
                        (direct, "DEADLINE_FALLBACK")
                    } else {
                        (found, status)
                    };
                    let c = &mut searches[st - 2];
                    c.calls += 1;
                    c.switches += u64::from(chosen != direct);
                    c.timeouts +=
                        u64::from(status.contains("TIMEOUT") || status == "DEADLINE_FALLBACK");
                    c.max_us = c.max_us.max(elapsed);
                    decisions.push(json!({"cluster":self.cluster,"seed":self.model_seed,"source":self.source(),"hero":actor,
                        "arm":arm.name(),"street":if st==2 {"turn"} else {"river"},"ordinal":c.calls,"direct":direct,
                        "chosen":chosen,"base_source":SUPPORT[source],"status":status,"elapsed_us":elapsed,"pairs":pairs,
                        "ess":ess,"public_path":path,"key":mixed::price_history_key(&s,&h,&p.sizing),
                        "bucket":p.tables.bucket(hole,board),"menu":menu,"board":board,"hole":hole}));
                    chosen
                }
            };
            let action = *menu.get(index).ok_or("out-of-menu action")?;
            if !legal(&s, action) {
                return Err("illegal action amount".into());
            }
            h = h.pushed(index);
            path.push(index);
            s.apply(action);
        }
        let net = s.payoffs(self.deal);
        let rake = s.hand().rake_chips();
        if net != s.hand().utilities()
            || net.iter().sum::<i64>() + rake as i64 != 0
            || net
                .iter()
                .zip(self.cfg.stacks)
                .any(|(&v, stack)| v < -i64::from(stack))
        {
            return Err("settlement mismatch".into());
        }
        Ok(End {
            net: net[self.hero],
            rake,
            path,
            support,
            searches,
        })
    }
    fn triple(&self) -> Res<Triple> {
        let mut hand = json!({"cluster":self.cluster,"seed":self.model_seed,"source":self.source(),"hero":self.hero});
        let mut decisions = Vec::new();
        let mut cache = HashMap::new();
        let mut previous = Vec::new();
        for arm in [Arm::Direct, Arm::River, Arm::TurnRiver] {
            let end = self.play(arm, &mut cache, &mut decisions)?;
            let a = arm.name();
            if arm != Arm::Direct && previous != end.path {
                let i = previous
                    .iter()
                    .zip(&end.path)
                    .position(|(x, y)| x != y)
                    .ok_or("one terminal path is a strict prefix")?;
                let street = if arm == Arm::River { "river" } else { "turn" };
                if !decisions.iter().any(|d| {
                    d["arm"] == a
                        && d["street"] == street
                        && d["direct"] == previous[i]
                        && d["chosen"] == end.path[i]
                        && d["public_path"] == json!(&end.path[..i])
                }) {
                    return Err(
                        "first policy divergence is outside the registered intervention".into(),
                    );
                }
            }
            hand[format!("{a}_ticks")] = json!(end.net);
            hand[format!("{a}_rake_ticks")] = json!(end.rake);
            hand[format!("{a}_support")] = json!(end.support);
            if self.cluster < 32 {
                hand[format!("audit_{a}_path")] = json!(end.path);
            }
            previous = end.path;
            for (street, c) in ["turn", "river"].into_iter().zip(end.searches) {
                hand[format!("{a}_{street}_count")] = json!(c.calls);
                hand[format!("{a}_{street}_switch")] = json!(c.switches);
                hand[format!("{a}_{street}_timeout")] = json!(c.timeouts);
                hand[format!("{a}_{street}_max_us")] = json!(c.max_us);
            }
        }
        Ok(Triple { hand, decisions })
    }
}

fn main() -> Res<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 7 {
        return Err(
            "usage: judge MODEL_SPEC SCHEDULE COUNT SEED WORKERS OUTPUT_DIR transfer|legacy".into(),
        );
    }
    let legacy = match args[6].as_str() {
        "transfer" => false,
        "legacy" => true,
        _ => return Err("unknown field suite".into()),
    };
    let start = Instant::now();
    let meta = read(Path::new(&args[0]))?;
    let spec_hash = sha(Path::new(&args[0]))?;
    let schedule = read(Path::new(&args[1]))?;
    let schedule_hash = sha(Path::new(&args[1]))?;
    let n: usize = args[2].parse()?;
    let model_seed: u64 = args[3].parse()?;
    let workers: usize = args[4].parse()?;
    let out = Path::new(&args[5]);
    std::fs::create_dir_all(out)?;
    let mut hands = new_output(&out.join("hands.jsonl"))?;
    let mut decisions = new_output(&out.join("decisions.jsonl"))?;
    let path = Path::new(meta["file"].as_str().ok_or("model path")?);
    let side = path.with_file_name(format!(
        "{}.export.json",
        path.file_name().unwrap().to_str().unwrap()
    ));
    if sha(path)? != meta["sha256"].as_str().ok_or("model digest")?
        || sha(&side)?
            != meta["export_sidecar_sha256"]
                .as_str()
                .ok_or("sidecar digest")?
    {
        return Err("model provenance mismatch".into());
    }
    let manifest = read(&side)?;
    if manifest["rules"] != mixed::FORMAT_V3
        || manifest["mode"] != "average_or_uniform"
        || manifest["iteration"] != 16_711_680
        || manifest["seed"] != model_seed
        || manifest["policy_sha256"] != meta["sha256"]
    {
        return Err("wrong policy".into());
    }
    let buckets = Path::new(meta["buckets"].as_str().ok_or("bucket path")?);
    for (file, digest) in meta["bucket_hashes"].as_object().ok_or("bucket hashes")? {
        if sha(&buckets.join(file))? != digest.as_str().ok_or("bucket digest")? {
            return Err("bucket digest mismatch".into());
        }
    }
    let cfg: GameConfig = serde_json::from_value(meta["game"].clone())?;
    if (
        cfg.players,
        cfg.bb,
        cfg.sb,
        cfg.rake_bps,
        cfg.cap_bb,
        cfg.rake_preflop,
    ) != (8, 200, 100, 500, 10, false)
    {
        return Err("wrong game".into());
    }
    let policy = Policy {
        store: io::load(path, 0, 0).map_err(|e| e.to_string())?,
        tables: BucketTables::load(buckets).map_err(|e| e.to_string())?,
        sizing: serde_json::from_value(meta["sizing"].clone())?,
    };
    let stacks: Vec<[u32; 8]> = serde_json::from_value(schedule["stacks"].clone())?;
    if n == 0
        || n > stacks.len()
        || stacks
            .iter()
            .take(n)
            .flatten()
            .any(|x| !(10_000..=60_000).contains(x))
    {
        return Err("invalid layouts".into());
    }
    let deck_seed = schedule["deck_seed"].as_u64().ok_or("deck seed")?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let ready = start.elapsed().as_secs_f64();
    for block in (0..n).step_by(32) {
        let rows: Vec<Res<Vec<Triple>>> = pool.install(|| {
            (block..(block + 32).min(n))
                .into_par_iter()
                .map(|cluster| {
                    let mut game = cfg.clone();
                    game.stacks = stacks[cluster];
                    let deal = Deal::random(&mut Rng::new(mix(deck_seed ^ mix(cluster as u64))));
                    let mut pairs = Vec::with_capacity(24);
                    for field in 0..3 {
                        for hero in 0..8 {
                            pairs.push(
                                Table {
                                    policy: &policy,
                                    deal: &deal,
                                    cfg: &game,
                                    deck_seed,
                                    cluster,
                                    model_seed,
                                    field,
                                    hero,
                                    legacy,
                                }
                                .triple()?,
                            );
                        }
                    }
                    Ok(pairs)
                })
                .collect()
        });
        for result in rows {
            for t in result? {
                write_line(&mut hands, &t.hand)?;
                for decision in t.decisions {
                    write_line(&mut decisions, &decision)?;
                }
            }
        }
        hands.flush()?;
        decisions.flush()?;
        eprintln!("seed {model_seed}: {}/{} clusters", (block + 32).min(n), n);
    }
    let mut summary = new_output(&out.join("summary.json"))?;
    write_line(
        &mut summary,
        &json!({"seed":model_seed,"clusters":n,"hands":n*24,
        "suite":args[6],"illegal":0,"settlement_errors":0,"workers":workers,
        "load_seconds":ready,"wall_seconds":start.elapsed().as_secs_f64(),"model_sha256":meta["sha256"],
        "model_spec_sha256":spec_hash,"schedule_sha256":schedule_hash,"executable_sha256":sha(&std::env::current_exe()?)?}),
    )?;
    summary.flush()?;
    Ok(())
}

#[cfg(test)]
mod transfer_tests {
    use super::Arm;
    #[test]
    fn registered_interventions_only() {
        let stages = |arm: Arm| (0..4).filter(|&s| arm.uses(s)).collect::<Vec<_>>();
        assert!(stages(Arm::Direct).is_empty());
        assert_eq!(stages(Arm::River), [3]);
        assert_eq!(stages(Arm::TurnRiver), [2, 3]);
    }
}
