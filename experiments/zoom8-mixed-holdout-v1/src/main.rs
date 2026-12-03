//! Read-only, full-hand synthetic judge. No training observations are produced.
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    error::Error,
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
    sync::atomic::Ordering::Relaxed,
};
use zoom8_mccfr::{
    game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State},
    io, mixed,
    sha_abstraction::tables::BucketTables,
    sha_cards::Rng,
    store::Store,
    synthetic::{action_uniform, fold_or_check, mix, opponent_index, sample},
};
type ResultBox<T> = Result<T, Box<dyn Error>>;

fn read(path: &Path) -> ResultBox<Value> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}
fn sha(path: &Path) -> ResultBox<String> {
    let mut digest = ring::digest::Context::new(&ring::digest::SHA256);
    let mut f = File::open(path)?;
    let mut buf = [0u8; 65536];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        digest.update(&buf[..n]);
    }
    Ok(digest
        .finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}
fn output(path: &Path) -> ResultBox<BufWriter<File>> {
    Ok(BufWriter::new(
        OpenOptions::new().create_new(true).write(true).open(path)?,
    ))
}
fn emit(w: &mut BufWriter<File>, row: Value) -> ResultBox<()> {
    serde_json::to_writer(&mut *w, &row)?;
    w.write_all(b"\n")?;
    Ok(())
}
fn layouts(doc: &Value) -> ResultBox<Vec<[u32; 8]>> {
    let rows: Vec<[u32; 8]> = serde_json::from_value(doc["stacks"].clone())?;
    if rows.is_empty() || rows.iter().flatten().any(|x| !(10000..=60000).contains(x)) {
        return Err("invalid layout".into());
    }
    Ok(rows)
}
fn orbit(mut stacks: [u32; 8]) -> [u32; 8] {
    stacks.sort_unstable();
    stacks
}

fn exclusions(f: &Value, base: &Path, out: &Path) -> ResultBox<()> {
    let mut vectors = HashSet::new();
    let mut orbits = HashSet::new();
    let mut checks = 0u64;
    for p in ["dev", "confirm"] {
        let path = base.join(format!("{p}.json"));
        if sha(&path)?
            != f["layouts_sha256"][p]
                .as_str()
                .ok_or("layout checksum absent")?
        {
            return Err("layout checksum mismatch".into());
        }
        for v in layouts(&read(&path)?)? {
            if !vectors.insert(v) || !orbits.insert(orbit(v)) {
                return Err("dev/confirm layout or permutation repeated".into());
            }
        }
    }
    for seed in f["seeds"].as_array().ok_or("seeds")? {
        let seed = seed.as_u64().ok_or("invalid model seed")?;
        for iteration in 0..f["late_iteration"].as_u64().ok_or("training horizon")? {
            let v = mixed::sample_stacks(seed, iteration);
            if vectors.contains(&v) || orbits.contains(&orbit(v)) {
                return Err(format!("seen holdout orbit at {seed}/{iteration}").into());
            }
            checks += 1;
        }
    }
    let mut w = output(out)?;
    emit(
        &mut w,
        json!({"accepted":true,"training_layouts_scanned":checks,"heldout_distinct_vectors":vectors.len(),
        "heldout_distinct_multisets":orbits.len(),"layouts_sha256":f["layouts_sha256"]}),
    )?;
    w.flush()?;
    Ok(())
}

fn learned(
    store: &Store,
    tables: &BucketTables,
    s: &State,
    hist: &HistKey,
    sizing: &BetSizing,
    menu: &[Action],
    u: f64,
    public_key: fn(&State, &HistKey, &BetSizing) -> u64,
) -> ResultBox<(usize, usize)> {
    let hand = s.hand();
    let b = tables.bucket(hand.hole(hand.to_act()), hand.board());
    let key = public_key(s, hist, sizing);
    let uniform = (u * menu.len() as f64) as usize;
    let Some(slot) = store.lookup(key, b) else {
        return Ok((uniform, 2));
    };
    if usize::from(slot.n_actions) != menu.len() {
        return Err("export/legal menu shape mismatch".into());
    }
    let weights = store.regrets(slot);
    if weights.iter().any(|w| w.load(Relaxed) < 0) {
        return Err("negative average export weight".into());
    }
    if weights.iter().all(|w| w.load(Relaxed) == 0) {
        return Ok((uniform, 1));
    }
    let mut p = vec![0.; menu.len()];
    store.strategy(slot, &mut p);
    if p.iter().any(|w| !w.is_finite() || *w < 0.) || (p.iter().sum::<f32>() - 1.).abs() > 1e-5 {
        return Err("bad average distribution".into());
    }
    Ok((sample(&p, u), 0))
}
struct Policy<'a> {
    store: Option<Store>,
    tables: BucketTables,
    arm: &'a str,
    sizing: BetSizing,
    public_key: fn(&State, &HistKey, &BetSizing) -> u64,
}
fn hand(
    deal: &Deal,
    cfg: &GameConfig,
    seed: u64,
    c: u64,
    field: usize,
    hero: usize,
    policy: &Policy,
    trace: bool,
) -> ResultBox<(i64, u64, [[u32; 3]; 4], Value)> {
    let mut s = State::from_deal(cfg, deal);
    let mut history = HistKey::new();
    let mut ord = [[0u64; 4]; 8];
    let mut visits = [[0u32; 3]; 4];
    let mut path = Vec::new();
    let mut evidence = Vec::new();
    let mut steps = 0;
    while !s.is_terminal() {
        steps += 1;
        if steps > 4096 {
            return Err("hand did not terminate".into());
        }
        let a = s.to_act().ok_or("absent actor")?;
        let st = s.street().idx();
        let mut list = ActionList::new();
        abstract_actions(&s, &policy.sizing, &mut list);
        let menu = list.as_slice();
        let u = action_uniform(seed, c, field, hero, a, st, ord[a][st]);
        ord[a][st] += 1;
        let index = if hero != a {
            opponent_index(field, &s, menu, u)
        } else if let Some(store) = &policy.store {
            let (index, src) = learned(
                store,
                &policy.tables,
                &s,
                &history,
                &policy.sizing,
                menu,
                u,
                policy.public_key,
            )?;
            visits[st][src] += 1;
            if trace {
                let key = (policy.public_key)(&s, &history, &policy.sizing);
                let b = policy.tables.bucket(s.hand().hole(hero), s.hand().board());
                let weights = store.lookup(key, b).map(|slot| {
                    store
                        .regrets(slot)
                        .iter()
                        .map(|w| w.load(Relaxed))
                        .collect::<Vec<_>>()
                });
                evidence.push(
                    json!({"step":steps-1,"source":src,"key":key,"bucket":b,"weights":weights}),
                );
            }
            index
        } else if policy.arm == "fold" {
            fold_or_check(menu)
        } else {
            (u * menu.len() as f64) as usize
        };
        let act = *menu.get(index).ok_or("index out of bounds")?;
        let h = s.hand();
        if !match act {
            Action::Fold => h.to_call() > 0,
            Action::CheckCall => true,
            Action::RaiseTo(to) => h
                .raise_bounds()
                .is_some_and(|(lo, hi)| (lo..=hi).contains(&to)),
        } {
            return Err("illegal action".into());
        }
        if trace {
            path.push(index);
        }
        s.apply(act);
        history = history.pushed(index);
    }
    let paid = s.payoffs(deal);
    let rake = s.hand().rake_chips();
    if paid != s.hand().utilities()
        || paid.iter().sum::<i64>() + rake as i64 != 0
        || paid
            .iter()
            .zip(cfg.stacks)
            .any(|(&u, stack)| u < -i64::from(stack))
    {
        return Err("terminal error".into());
    }
    let sample = if trace {
        json!({"path":path,"net_all":paid,"hero":evidence})
    } else {
        Value::Null
    };
    Ok((paid[hero], rake, visits, sample))
}
fn evaluate(
    f: &Value,
    base: &Path,
    phase: &str,
    n: usize,
    arm: &str,
    dest: &Path,
) -> ResultBox<()> {
    let schedule_path = base.join(format!("{phase}.json"));
    if sha(&schedule_path)?
        != f["layouts_sha256"][phase]
            .as_str()
            .ok_or("phase not registered")?
    {
        return Err("schedule checksum".into());
    }
    let schedule = read(&schedule_path)?;
    let schedule_hash = sha(&schedule_path)?;
    let layouts = layouts(&schedule)?;
    if n == 0 || n > layouts.len() {
        return Err("phase size exceeds precommitted layouts".into());
    }
    let seed = schedule["deck_seed"].as_u64().ok_or("deck seed")?;
    let meta = &f["models"][arm];
    let tables = Path::new(f["buckets"].as_str().ok_or("bucket directory")?);
    for (filename, h) in f["bucket_hashes"].as_object().ok_or("bucket hashes")? {
        if sha(&tables.join(filename))? != h.as_str().ok_or("bucket sha256")? {
            return Err("bucket hash mismatch".into());
        }
    }
    let mut public_key: fn(&State, &HistKey, &BetSizing) -> u64 = mixed::history_key;
    let store = if arm == "fold" || arm == "uniform" {
        None
    } else {
        let path = Path::new(meta["file"].as_str().ok_or("unknown arm")?);
        if sha(path)? != meta["sha256"].as_str().ok_or("missing model binding")? {
            return Err("export digest mismatch".into());
        }
        let mut side_name = path.as_os_str().to_owned();
        side_name.push(".export.json");
        let side_path = Path::new(&side_name);
        if let Some(wanted) = meta["export_sidecar_sha256"].as_str() {
            if sha(side_path)? != wanted {
                return Err("export provenance hash differs".into());
            }
        }
        let side = read(side_path)?;
        if side["policy_sha256"] != meta["sha256"]
            || side["mode"] != "average_or_uniform"
            || meta.get("rules").is_some_and(|v| v != &side["rules"])
        {
            return Err("export version or average binding differs".into());
        }
        public_key = match side["rules"].as_str() {
            Some(mixed::FORMAT) => mixed::history_key,
            Some(mixed::FORMAT_V2) => mixed::coarse_history_key,
            _ => return Err("unrecognized public-state representation".into()),
        };
        Some(io::load(path, 0, 0)?)
    };
    let policy = Policy {
        store,
        tables: BucketTables::load(tables)?,
        arm,
        sizing: serde_json::from_value(f["sizing"].clone())?,
        public_key,
    };
    let mut cfg: GameConfig = serde_json::from_value(f["game"].clone())?;
    let mut out = output(dest)?;
    emit(
        &mut out,
        json!({"type":"header","arm":arm,"model_sha256":meta.get("sha256"),"phase":phase,
        "deals":n,"deck_seed":seed,"schedule_sha256":schedule_hash,"game":cfg,"sizing":policy.sizing}),
    )?;
    for (i, layout) in layouts.into_iter().take(n).enumerate() {
        cfg.stacks = layout;
        let c = i as u64;
        let deal = Deal::random(&mut Rng::new(mix(seed ^ mix(c))));
        for field in 0..3 {
            let mut net = [0i64; 8];
            let mut rake = [0u64; 8];
            let mut support = [[0u32; 3]; 4];
            let mut audit = Vec::new();
            for hero in 0..8 {
                let (u, r, visits, sample) =
                    hand(&deal, &cfg, seed, c, field, hero, &policy, i < 16)?;
                net[hero] = u;
                rake[hero] = r;
                for st in 0..4 {
                    for src in 0..3 {
                        support[st][src] += visits[st][src];
                    }
                }
                if i < 16 {
                    audit.push(sample);
                }
            }
            let mut row = json!({"type":"cluster","cluster":c,"field":field,"stacks":layout,"net":net,"rake":rake,"support":support});
            if i < 16 {
                row["audit"] = json!(audit);
                row["deck"] = json!(deal.deck.as_slice());
            }
            emit(&mut out, row)?;
        }
    }
    emit(
        &mut out,
        json!({"type":"summary","complete_hands":n*24,"illegal":0,"settlement_errors":0}),
    )?;
    out.flush()?;
    out.get_ref().sync_all()?;
    Ok(())
}
fn main() -> ResultBox<()> {
    let a: Vec<_> = std::env::args().skip(1).collect();
    if a.len() < 3 {
        return Err("exclusions FREEZE OUTPUT | eval FREEZE PHASE COUNT ARM OUTPUT".into());
    }
    let p = Path::new(&a[1]);
    let f = read(p)?;
    let root = p.parent().ok_or("freeze directory")?;
    match a[0].as_str() {
        "exclusions" if a.len() == 3 => exclusions(&f, root, Path::new(&a[2])),
        "eval" if a.len() == 6 => evaluate(&f, root, &a[2], a[3].parse()?, &a[4], Path::new(&a[5])),
        _ => Err("wrong command".into()),
    }
}
