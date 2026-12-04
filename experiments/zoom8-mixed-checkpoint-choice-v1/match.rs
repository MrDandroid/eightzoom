// Compiled below the same mixed-judge learned() function used by the local migration pilot.
use rayon::prelude::*;

const FINAL_ITERATION: u64 = 4_194_304;
const TRACE_DEALS: usize = 16;
type Counts = [[[u64; 3]; 4]; 2];
type KeyFn = fn(&State, &HistKey, &BetSizing) -> u64;

struct Agent {
    store: Store,
    key: KeyFn,
}

impl Agent {
    fn load(spec: &Value) -> ResultBox<Self> {
        let path = Path::new(spec["file"].as_str().ok_or("export path")?);
        let side_path = format!("{}.export.json", path.display());
        let side = read(Path::new(&side_path))?;
        let version = spec["version"].as_str().ok_or("model version")?;
        let (format, key): (&str, KeyFn) = match version {
            "v2" => (mixed::FORMAT_V2, mixed::coarse_history_key),
            "v3" => (mixed::FORMAT_V3, mixed::price_history_key),
            _ => return Err("unrecognized mixed abstraction".into()),
        };
        if side["mode"] != "average_or_uniform" || spec["rules"] != format || side["rules"] != format
            || side["iteration"] != FINAL_ITERATION || side["seed"] != spec["seed"]
            || side["policy_sha256"] != spec["sha256"] || sha(path)? != spec["sha256"]
            || sha(Path::new(&side_path))? != spec["export_sidecar_sha256"] {
            return Err("model identity or export mode mismatch".into());
        }
        Ok(Self { store: io::load(path, 0, 0)?, key })
    }
}

struct Table {
    hero: Agent,
    opponents: Agent,
    buckets: BucketTables,
    game: GameConfig,
    sizing: BetSizing,
}

struct Cluster {
    net: [[i32; 8]; 8],
    rake: [i32; 8],
    support: Counts,
    evidence: Option<Value>,
}

impl Table {
    fn play(&self, deck_seed: u64, c: usize, stacks: [u32; 8]) -> ResultBox<Cluster> {
        let game = GameConfig { stacks, ..self.game.clone() };
        let total: i64 = stacks.iter().map(|&v| i64::from(v)).sum();
        let deal = Deal::random(&mut Rng::new(mix(deck_seed ^ mix(c as u64))));
        let mut net = [[0;8];8];
        let mut rake = [0;8];
        let mut support: Counts = [[[0;3];4];2];
        let mut paths = Vec::new();
        for hero in 0..8 {
            let mut state = State::from_deal(&game, &deal);
            let mut hist = HistKey::new();
            let mut ord = [[0;4];8];
            let mut trace = Vec::new();
            let mut steps = 0;
            while !state.is_terminal() {
                let actor = state.to_act().ok_or("nonterminal hand without acting seat")?;
                let street = state.street().idx();
                let u = action_uniform(deck_seed,c as u64,0,0,actor,street,ord[actor][street]);
                ord[actor][street] += 1;
                let mut list = ActionList::new();
                abstract_actions(&state, &self.sizing, &mut list);
                let menu = list.as_slice();
                if menu.is_empty() || steps >= 4096 { return Err("invalid hand or menu".into()); }
                let role = usize::from(actor == hero);
                let agent = if role == 1 { &self.hero } else { &self.opponents };
                let (pick, source) = learned(&agent.store, &self.buckets, &state, &hist,
                                             &self.sizing, menu, u, agent.key)?;
                let action = *menu.get(pick).ok_or("action outside menu")?;
                let h = state.hand();
                if !match action {
                    Action::Fold => h.to_call() > 0,
                    Action::CheckCall => true,
                    Action::RaiseTo(to) => h.raise_bounds().is_some_and(|(lo,hi)| (lo..=hi).contains(&to)),
                } {
                    return Err("illegal action".into());
                }
                support[role][street][source] += 1;
                if c < TRACE_DEALS { trace.push([actor, street, pick, source]); }
                hist = hist.pushed(pick);
                state.apply(action);
                steps += 1;
            }
            let payoffs = state.payoffs(&deal);
            let collected = state.hand().rake_chips();
            if payoffs != state.hand().utilities() || payoffs.iter().sum::<i64>() + i64::try_from(collected)? != 0
                || collected > 2000 || payoffs.iter().zip(stacks).any(|(&p,s)| p < -i64::from(s) || p > total-i64::from(s)) {
                return Err("invalid per-seat settlement/rake".into());
            }
            for (target,value) in net[hero].iter_mut().zip(payoffs) { *target = value.try_into()?; }
            rake[hero] = collected.try_into()?;
            if c < TRACE_DEALS { paths.push(trace); }
        }
        let evidence = (c < TRACE_DEALS).then(|| json!({
            "type":"cluster","cluster":c,"stacks":stacks,"deck":deal.deck.as_slice(),
            "trace":paths,"net":net,"rake":rake
        }));
        Ok(Cluster { net,rake,support,evidence })
    }
}

fn main() -> ResultBox<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 6 { return Err("HERO_SPEC OPPONENT_SPEC PROTOCOL SCHEDULE TRACE LEDGER".into()); }
    let hero = read(Path::new(&args[0]))?;
    let opponent = read(Path::new(&args[1]))?;
    let protocol_path = Path::new(&args[2]);
    let p = read(protocol_path)?;
    let schedule_path = Path::new(&args[3]);
    let schedule = read(schedule_path)?;
    if hero["seed"] == opponent["seed"]
        || ["game","sizing","buckets","bucket_hashes"].iter().any(|k| hero[*k] != opponent[*k]) {
        return Err("opponent seed or policy configuration mismatch".into());
    }
    let game: GameConfig = serde_json::from_value(hero["game"].clone())?;
    if game.players != 8 || game.sb != 100 || game.bb != 200 || game.cap_bb != 10 || game.rake_bps != 500 || game.rake_preflop {
        return Err("incorrect mixed-depth rule profile".into());
    }
    let table = Table {
        hero: Agent::load(&hero)?, opponents: Agent::load(&opponent)?,
        buckets: BucketTables::load(Path::new(hero["buckets"].as_str().ok_or("buckets")?))?,
        game, sizing: serde_json::from_value(hero["sizing"].clone())?,
    };
    let deck_seed = p["evaluation"]["deck_seed"].as_u64().ok_or("deck seed")?;
    let stacks = layouts(&schedule)?;
    if p["evaluation"]["clusters"] != stacks.len() || schedule["deck_seed"] != deck_seed {
        return Err("scheduled deals disagree with protocol".into());
    }
    let mut ledger = output(Path::new(&args[5]))?;
    let mut evidence = vec![json!({
        "type":"header","hero_seed":hero["seed"],"opponent_seed":opponent["seed"],
        "hero_version":hero["version"],"opponent_version":opponent["version"],
        "hero_sha256":hero["sha256"],"opponent_sha256":opponent["sha256"],"iteration":FINAL_ITERATION,
        "game":table.game,"sizing":table.sizing,"deck_seed":deck_seed,"clusters":stacks.len(),
        "protocol_sha256":sha(protocol_path)?,"schedule_sha256":sha(schedule_path)?
    })];
    let mut support: Counts = [[[0;3];4];2];
    for start in (0..stacks.len()).step_by(1024) {
        let end = (start+1024).min(stacks.len());
        let batch: Vec<_> = (start..end).into_par_iter()
            .map(|c| table.play(deck_seed,c,stacks[c]).map_err(|e| e.to_string())).collect();
        for block in batch {
            let block = block?;
            for rotation in 0..8 {
                for pay in block.net[rotation] { ledger.write_all(&pay.to_le_bytes())?; }
                ledger.write_all(&block.rake[rotation].to_le_bytes())?;
            }
            for (dest, src) in support.iter_mut().zip(block.support) {
                for (d, s) in dest.iter_mut().zip(src) {
                    for (a,b) in d.iter_mut().zip(s) { *a += b; }
                }
            }
            if let Some(row) = block.evidence { evidence.push(row); }
        }
    }
    ledger.flush()?;
    ledger.get_ref().sync_all()?;
    evidence.push(json!({"type":"summary","complete_hands":stacks.len()*8,"illegal":0,
                         "settlement_errors":0,"support":support}));
    let staged = Path::new(&args[5]).with_extension("trace.tmp");
    let mut sidecar = output(&staged)?;
    for record in evidence { emit(&mut sidecar,record)?; }
    sidecar.flush()?;
    sidecar.get_ref().sync_all()?;
    drop(sidecar);
    let trace = Path::new(&args[4]);
    if trace.exists() {
        if sha(trace)? != sha(&staged)? { return Err("existing sidecar differs".into()); }
        std::fs::remove_file(staged)?;
    } else { std::fs::rename(staged, trace)?; }
    Ok(())
}
