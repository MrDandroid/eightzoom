//! Change the focal player's actionable HU turn only. Both arms share the frozen river policy.
#[path = "../zoom8-mixed-v3-river-search-5s-v1/river_search.rs"]
mod river_search;
mod turn_search;
use rayon::prelude::*;
use serde_json::{json, Value};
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
const SOURCES: [&str; 3] = [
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
#[derive(Clone)]
struct Cursor {
    state: State,
    history: HistKey,
    path: Vec<usize>,
    ord: [[u64; 4]; 8],
    visits: [[u32; 3]; 4],
    eligible: usize,
}
#[derive(Clone, Default)]
struct River {
    calls: usize,
    switched: usize,
    timeouts: usize,
    max_us: u64,
    trace: Vec<Value>,
}
struct End {
    path: Vec<usize>,
    net: i64,
    rake: u64,
    visits: [[u32; 3]; 4],
    nturn: usize,
    river: River,
}
struct Pair {
    hand: Value,
    decisions: Vec<Value>,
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
impl Table<'_> {
    fn river_action(
        &self,
        c: &Cursor,
        menu: &[Action],
        direct: usize,
        source: usize,
        started: Instant,
        river: &mut River,
    ) -> Res<usize> {
        let p = self.policy;
        let h = c.state.hand();
        let hole = h.hole(self.hero);
        let board: [u8; 5] = h.board().try_into()?;
        let seed = mix(0xa72c6f149b5e6d31 ^ c.history.key() ^ self.model_seed);
        let found = river_search::choose(
            self.cfg, &p.sizing, &p.tables, &p.store, &p.store, self.hero, hole, board, &c.path,
            direct, seed, started,
        )?;
        if !menu.get(found.index).is_some_and(|a| legal(&c.state, *a)) {
            return Err("river returned an illegal action".into());
        }
        let elapsed = started.elapsed().as_micros() as u64;
        let (chosen, status) = if elapsed > 5_000_000 {
            (direct, "DEADLINE_FALLBACK")
        } else {
            (found.index, found.status)
        };
        river.calls += 1;
        river.switched += usize::from(chosen != direct);
        river.timeouts += usize::from(status.contains("TIMEOUT") || status == "DEADLINE_FALLBACK");
        river.max_us = river.max_us.max(elapsed);
        if self.cluster < 128 {
            river.trace.push(json!({"public_path":c.path, "ordinal":river.calls,"base_source":SUPPORT[source],
                "key":mixed::price_history_key(&c.state,&c.history,&p.sizing),"bucket":p.tables.bucket(hole,h.board()),
                "board":board,"hole":hole,"menu":menu,"direct":direct,"chosen":chosen,"status":status,
                "paired_ev_bb":found.paired_ev_bb,"pairs":found.pairs}));
        }
        Ok(chosen)
    }
    fn play(
        &self,
        mut c: Cursor,
        branch: bool,
        decisions: &mut Vec<Value>,
        a: &mut Option<End>,
    ) -> Res<End> {
        let policy = self.policy;
        // A fork can occur only on the turn. Neither branch has a prior river visit.
        let mut river = River::default();
        while !c.state.is_terminal() {
            if c.path.len() >= 4096 {
                return Err("hand did not terminate".into());
            }
            let decision_start = Instant::now();
            let s = &c.state;
            let h = s.hand();
            let actor = s.to_act().ok_or("no actor")?;
            let st = s.street().idx();
            let mut actions = ActionList::new();
            abstract_actions(s, &policy.sizing, &mut actions);
            let menu = actions.as_slice();
            let eligibility = actor == self.hero && menu.len() > 1 && turn_search::eligible(s);
            if branch && eligibility && a.is_none() {
                // Prefix and random-ticket counters are identical. Exclude the judge's
                // separate direct continuation from the candidate's 10-second clock.
                *a = Some(self.play(c.clone(), false, &mut Vec::new(), &mut None)?);
                continue;
            }
            let u = action_uniform(
                self.deck_seed,
                self.cluster as u64,
                self.field,
                self.hero,
                actor,
                st,
                c.ord[actor][st],
            );
            c.ord[actor][st] += 1;
            let index = if actor != self.hero {
                opponent_index(self.field, s, menu, u)
            } else {
                let (direct, source) = policy.direct(s, &c.history, menu, u)?;
                c.visits[st][source] += 1;
                if eligibility {
                    c.eligible += 1;
                }
                if branch && eligibility {
                    if !menu.get(direct).is_some_and(|a| legal(s, *a)) {
                        return Err("invalid direct index".into());
                    }
                    let direct_elapsed = decision_start.elapsed().as_micros() as u64;
                    let board: [u8; 4] = h.board().try_into()?;
                    let hole = h.hole(actor);
                    // Independent constant, never the frozen evaluator's deck RNG.
                    let search_seed = mix(0xa74f23591c0bd864 ^ c.history.key() ^ self.model_seed);
                    let found = turn_search::choose(
                        self.cfg,
                        &policy.sizing,
                        &policy.tables,
                        &policy.store,
                        &policy.store,
                        actor,
                        hole,
                        board,
                        &c.path,
                        direct,
                        search_seed,
                        decision_start,
                    )?;
                    if !menu.get(found.index).is_some_and(|a| legal(s, *a)) {
                        return Err("invalid search action".into());
                    }
                    let elapsed = decision_start.elapsed().as_micros() as u64;
                    let (chosen, status) = if elapsed > 10_000_000 {
                        (direct, "DEADLINE_FALLBACK")
                    } else {
                        (found.index, found.status)
                    };
                    let key = mixed::price_history_key(s, &c.history, &policy.sizing);
                    let bucket = policy.tables.bucket(hole, h.board());
                    decisions.push(json!({"cluster":self.cluster,"seed":self.model_seed,"source":SOURCES[self.field],
                        "hero":actor,"ordinal":c.eligible,"base_source":SUPPORT[source],"direct":direct,"chosen":chosen,
                        "status":status,"pairs":found.pairs,"ess":found.ess,"elapsed_us":elapsed,
                        "direct_elapsed_us":direct_elapsed,"solver_elapsed_us":found.elapsed_us,
                        "public_path":c.path,"hole":hole,"board":board,"key":key,"bucket":bucket,
                        "menu":menu,"pot_ticks":h.pot(),"call_ticks":h.to_call(),"stacks":self.cfg.stacks,
                        "paired_ev_bb":found.paired_ev_bb,"paired_se_bb":found.paired_se_bb,"history_rows":found.history_rows,
                        "hero_rows":found.hero_rows,"opponent_rows":found.opponent_rows}));
                    chosen
                } else if menu.len() > 1 && river_search::eligible(s) {
                    self.river_action(&c, menu, direct, source, decision_start, &mut river)?
                } else {
                    direct
                }
            };
            let action = *menu.get(index).ok_or("illegal action index")?;
            if !legal(s, action) {
                return Err("illegal action amount".into());
            }
            c.path.push(index);
            c.history = c.history.pushed(index);
            c.state.apply(action);
        }
        let paid = c.state.payoffs(self.deal);
        let rake = c.state.hand().rake_chips();
        if paid != c.state.hand().utilities()
            || paid.iter().sum::<i64>() + rake as i64 != 0
            || paid
                .iter()
                .zip(self.cfg.stacks)
                .any(|(&n, stack)| n < -i64::from(stack))
        {
            return Err("terminal settlement mismatch".into());
        }
        Ok(End {
            path: c.path,
            net: paid[self.hero],
            rake,
            visits: c.visits,
            nturn: c.eligible,
            river,
        })
    }
    fn pair(&self) -> Res<Pair> {
        let cur = Cursor {
            state: State::from_deal(self.cfg, self.deal),
            history: HistKey::new(),
            path: Vec::new(),
            ord: [[0; 4]; 8],
            visits: [[0; 3]; 4],
            eligible: 0,
        };
        let mut decisions = Vec::new();
        let mut a = None;
        let b = self.play(cur, true, &mut decisions, &mut a)?;
        let a = a.as_ref().unwrap_or(&b);
        let mut hand = json!({"cluster":self.cluster,"seed":self.model_seed,"source":SOURCES[self.field],
            "hero":self.hero,"a_ticks":a.net,"b_ticks":b.net,"a_rake_ticks":a.rake,"b_rake_ticks":b.rake,
            "triggered":!decisions.is_empty(),"first_source":decisions.first().map(|d| &d["base_source"]),
            "a_count":a.nturn,"b_count":b.nturn,"a_support":a.visits,"b_support":b.visits,
            "a_river_count":a.river.calls,"b_river_count":b.river.calls,
            "a_river_switch":a.river.switched,"b_river_switch":b.river.switched,
            "a_river_timeout":a.river.timeouts,"b_river_timeout":b.river.timeouts,
            "a_river_max_us":a.river.max_us,"b_river_max_us":b.river.max_us});
        if self.cluster < 128 && !decisions.is_empty() {
            hand["audit_a_path"] = json!(a.path);
            hand["audit_b_path"] = json!(b.path);
        }
        if self.cluster < 16 || (self.cluster < 128 && !decisions.is_empty()) {
            hand["audit_a_river"] = json!(a.river.trace);
            hand["audit_b_river"] = json!(b.river.trace);
        }
        Ok(Pair { hand, decisions })
    }
}
fn main() -> Res<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 6 {
        return Err("usage: judge MODEL_SPEC SCHEDULE COUNT SEED WORKERS OUTPUT_DIR".into());
    }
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
    let mut triggered = 0usize;
    let mut calls = 0usize;
    let mut changed = 0usize;
    let mut high_us = 0u64;
    let mut riv = [[0u64; 4]; 2];
    for block in (0..n).step_by(32) {
        let rows: Vec<Res<Vec<Pair>>> = pool.install(|| {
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
                                }
                                .pair()?,
                            );
                        }
                    }
                    Ok(pairs)
                })
                .collect()
        });
        for result in rows {
            for p in result? {
                write_line(&mut hands, &p.hand)?;
                for (i, arm) in ["a", "b"].iter().enumerate() {
                    for (j, key) in ["count", "switch", "timeout", "max_us"].iter().enumerate() {
                        let value = p.hand[format!("{arm}_river_{key}")]
                            .as_u64()
                            .ok_or("river counter")?;
                        if j == 3 {
                            riv[i][j] = riv[i][j].max(value);
                        } else {
                            riv[i][j] += value;
                        }
                    }
                }
                triggered += usize::from(!p.decisions.is_empty());
                for d in p.decisions {
                    calls += 1;
                    changed += usize::from(d["chosen"] != d["direct"]);
                    high_us = high_us.max(d["elapsed_us"].as_u64().ok_or("latency")?);
                    write_line(&mut decisions, &d)?;
                }
            }
        }
        hands.flush()?;
        decisions.flush()?;
        eprintln!(
            "seed {model_seed}: {}/{} clusters; {calls} searched",
            (block + 32).min(n),
            n
        );
    }
    let mut w = new_output(&out.join("summary.json"))?;
    write_line(
        &mut w,
        &json!({"seed":model_seed,"clusters":n,"hands":n*24,"triggered":triggered,
        "search_calls":calls,"changed":changed,"max_us":high_us,"illegal":0,"settlement_errors":0,"workers":workers,
        "a_river_calls":riv[0][0],"a_river_switch":riv[0][1],"a_river_timeout":riv[0][2],"a_river_max_us":riv[0][3],
        "b_river_calls":riv[1][0],"b_river_switch":riv[1][1],"b_river_timeout":riv[1][2],"b_river_max_us":riv[1][3],
        "wall_seconds":start.elapsed().as_secs_f64(),"load_seconds":ready,"model_sha256":meta["sha256"],
        "model_spec_sha256":spec_hash,"schedule_sha256":schedule_hash,"executable_sha256":sha(&std::env::current_exe()?)?}),
    )?;
    w.flush()?;
    Ok(())
}
