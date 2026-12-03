mod batch;
use std::collections::BTreeMap;
use std::error::Error;
use std::io::BufReader;
use zoom8_average_v2::checkpoint_reader::{load_for_play, Checkpoint};
use zoom8_mccfr::store::infoset_key;

type Res<T> = Result<T, Box<dyn Error>>;
const FROZEN: [&str; 2] = [
    "52d7520cde83379525300f2f8ca73693df34d25cc0608aece20ceb50af8ca920",
    "d5eaebdb84f7b00c2d5c3bb1a57ecd77ed3eea1e3066c149f4757aa216b89436",
];
const POSITIONS: [&str; 8] = ["SB", "BB", "UTG_STRADDLE", "UTG+1", "LJ", "HJ", "CO", "BTN"];
const GROUPS: [&str; 4] = ["unopened", "limped", "single_raise", "reraised"];

#[derive(Default)]
struct Voluntary { raises: usize, limped: bool }
impl Voluntary {
    fn observe(&mut self, action: Action, price: u32) {
        match action {
            Action::RaiseTo(_) => self.raises += 1,
            Action::CheckCall if price > 0 => self.limped = true,
            _ => {}
        }
    }
    fn group(&self) -> &'static str {
        match (self.raises, self.limped) { (0, false) => GROUPS[0], (0, true) => GROUPS[1],
            (1, _) => GROUPS[2], _ => GROUPS[3] }
    }
}

struct Policy { manifest: String, checkpoint: Checkpoint, pre: batch::Cache }
impl Policy {
    fn open(manifest: &str, buckets: &Path, late: bool) -> Res<Self> {
        eprintln!("Loading and checking {manifest}");
        let checkpoint = load_for_play(Path::new(manifest), buckets, late)?;
        if checkpoint.consumed.get(manifest).map(String::as_str) != Some(FROZEN[usize::from(late)]) {
            return Err("unexpected checkpoint identity".into());
        }
        Ok(Self { manifest: manifest.into(), checkpoint, pre: batch::Cache::new(manifest)? })
    }
    fn pre_action(&self, node: &Walk, hero: usize, u: f64, n: usize) -> Res<(usize, &batch::Response, u8)> {
        let h = node.state.hand();
        let bucket = u8::try_from(self.checkpoint.tables.bucket(h.hole(hero), h.board()))?;
        let q = self.pre.get(&node.path, hero, bucket)?;
        if q.probabilities.len() != n || q.probabilities.iter().any(|p| !p.is_finite() || *p < 0.0)
            || (q.probabilities.iter().sum::<f64>()-1.0).abs() > 1e-5 {
            return Err("invalid preflop distribution".into());
        }
        let p: Vec<f32> = q.probabilities.iter().map(|v| *v as f32).collect();
        Ok((sample(&p, u), q, bucket))
    }
}

#[derive(Clone)]
struct Walk { state: State, hist: HistKey, path: Vec<usize>, ord: [[u64; 4]; 8], steps: usize }
struct HandId { seed: u64, cluster: u64, field: usize, hero: usize }
struct Turn { actor: usize, u: f64, menu: ActionList }
impl Walk {
    fn turn(&mut self, id: &HandId, model: &Policy) -> Res<Turn> {
        if self.steps >= 4096 { return Err("hand length limit".into()); }
        let actor = self.state.to_act().ok_or("missing actor")?;
        let street = self.state.street().idx();
        let ordinal = &mut self.ord[actor][street];
        let u = action_uniform(id.seed, id.cluster, id.field, id.hero, actor, street, *ordinal);
        *ordinal += 1;
        let mut menu = ActionList::new();
        abstract_actions(&self.state, &model.checkpoint.sizing, &mut menu);
        if menu.is_empty() { return Err("empty menu".into()); }
        Ok(Turn { actor, u, menu })
    }
    fn advance(&mut self, turn: &Turn, chosen: usize) -> Res<()> {
        let act = *turn.menu.as_slice().get(chosen).ok_or("invalid menu index")?;
        let h = self.state.hand();
        let legal = match act {
            Action::Fold => h.to_call() > 0, Action::CheckCall => true,
            Action::RaiseTo(to) => h.raise_bounds().is_some_and(|(lo,hi)| (lo..=hi).contains(&to)),
        };
        if !legal { return Err("illegal action".into()); }
        if self.state.street() == Street::Preflop { self.path.push(chosen); }
        self.state.apply(act);
        self.hist = self.hist.pushed(chosen);
        self.steps += 1;
        Ok(())
    }
    fn late_choice(&self, id: &HandId, model: &Policy, t: &Turn) -> Res<usize> {
        if t.actor != id.hero { return Ok(opponent_index(id.field, &self.state, t.menu.as_slice(), t.u)); }
        let n = t.menu.len();
        if self.state.street() == Street::Preflop {
            return Ok(model.pre_action(self, id.hero, t.u, n)?.0);
        }
        let h = self.state.hand();
        let bucket = model.checkpoint.tables.bucket(h.hole(id.hero), h.board());
        Ok(post_choice(&model.checkpoint.store, self.hist.key(), bucket, n, t.u)?.0)
    }
    fn finish(mut self, id: &HandId, model: &Policy, deal: &Deal) -> Res<(i64, u64)> {
        while !self.state.is_terminal() {
            let turn = self.turn(id, model)?;
            let chosen = self.late_choice(id, model, &turn)?;
            self.advance(&turn, chosen)?;
        }
        let payoffs = self.state.payoffs(deal);
        let rake = self.state.hand().rake_chips();
        if payoffs.iter().sum::<i64>() != -(rake as i64) { return Err("settlement conservation failure".into()); }
        Ok((payoffs[id.hero], rake))
    }
}

fn action_name(action: Action, price: u32) -> String {
    match action { Action::Fold => "fold".into(), Action::CheckCall if price == 0 => "check".into(),
        Action::CheckCall => "call".into(), Action::RaiseTo(to) => format!("raise_to_{to}") }
}
fn paid(action: Action, state: &State, hero: usize) -> u32 {
    let h = state.hand();
    match action { Action::Fold => 0, Action::CheckCall => h.to_call().min(h.stack(hero)),
        Action::RaiseTo(to) => to - h.street_commit(hero) }
}

fn hand(id: &HandId, deal: &Deal, early: &Policy, late: &Policy, selected: Option<&str>) -> Res<(Value, bool, bool)> {
    let mut node = Walk { state: State::from_deal(&late.checkpoint.game, deal), hist: HistKey::new(),
        path: vec![], ord: [[0; 4]; 8], steps: 0 };
    let forced = node.state.contributed(2);
    let mut voluntary = Voluntary::default();
    let mut history = Vec::new();
    let mut prior_hero = Vec::new();
    let mut divergence = Value::Null;
    let mut group = None;
    let mut counterfactual = None;
    while !node.state.is_terminal() && node.state.street() == Street::Preflop {
        let t = node.turn(id, late)?;
        let h = node.state.hand();
        let price = h.to_call();
        let choice = if t.actor != id.hero {
            opponent_index(id.field, &node.state, t.menu.as_slice(), t.u)
        } else {
            let (ea, eq, eb) = early.pre_action(&node, id.hero, t.u, t.menu.len())?;
            let (la, lq, lb) = late.pre_action(&node, id.hero, t.u, t.menu.len())?;
            if eb != lb { return Err("inconsistent preflop buckets".into()); }
            if ea != la {
                group = Some(voluntary.group());
                let bounds = h.raise_bounds();
                divergence = json!({
                    "position":POSITIONS[id.hero], "hero_hole":h.hole(id.hero), "preflop_bucket":lb,
                    "hist_key":node.hist.key(), "infoset_key":infoset_key(node.hist.key(),u32::from(lb)),
                    "history":history, "prior_hero":prior_hero, "early_index":ea, "late_index":la,
                    "early_action":action_name(t.menu.get(ea),price), "late_action":action_name(t.menu.get(la),price),
                    "early_paid_ticks":paid(t.menu.get(ea),&node.state,id.hero),
                    "late_paid_ticks":paid(t.menu.get(la),&node.state,id.hero),
                    "early_probs":eq.probabilities, "late_probs":lq.probabilities, "u":t.u,
                    "early_own_reach":eq.own_reach_sum,"late_own_reach":lq.own_reach_sum,
                    "early_informed_weight":eq.informed_weight_sum,"late_informed_weight":lq.informed_weight_sum,
                    "menu":t.menu.as_slice().iter().map(|a|action_name(*a,price)).collect::<Vec<_>>(),
                    "to_call_ticks":price, "pot_ticks":h.pot(), "stack_ticks":h.stack(id.hero),
                    "current_bet_ticks":h.current_bet(), "min_raise_to_ticks":bounds.map(|b|b.0),
                    "max_raise_to_ticks":bounds.map(|b|b.1), "forced_straddle_ticks":forced,
                    "hero_contributed_ticks":node.state.contributed(id.hero)
                });
                if selected.is_none() || selected == group {
                    let mut swapped = node.clone();  // Including the already-consumed fork draw.
                    swapped.advance(&t, ea)?;
                    counterfactual = Some(swapped.finish(id, late, deal)?);
                }
                node.advance(&t, la)?;
                break;
            }
            prior_hero.push(json!({"step":node.steps,"u":t.u,"early_probs":eq.probabilities,
                "late_probs":lq.probabilities,"early_index":ea,"late_index":la}));
            la
        };
        let action = t.menu.get(choice);
        history.push(json!({"seat":t.actor,"index":choice,"action":action_name(action,price),"to_call_ticks":price}));
        voluntary.observe(action, price);
        node.advance(&t, choice)?;
    }
    let (late_ticks, late_rake) = node.finish(id, late, deal)?;
    let applied = counterfactual.is_some();
    let (early_ticks, early_rake) = counterfactual.unwrap_or((late_ticks, late_rake));
    Ok((json!({"hero":id.hero,"late_ticks":late_ticks,"early_ticks":early_ticks,
        "late_rake_ticks":late_rake,"early_rake_ticks":early_rake,"group":group,"applied":applied,
        "divergence":divergence}), group.is_some(), applied))
}

fn create(path: &Path) -> Res<BufWriter<File>> {
    Ok(BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?))
}
fn durable(out: &mut BufWriter<File>) -> Res<()> {
    out.flush()?;
    out.get_ref().sync_all()?;
    Ok(())
}
fn write_json(path: &Path, data: Value) -> Res<()> {
    let mut out = create(path)?;
    row(&mut out, data)?;
    durable(&mut out)
}

struct Phase<'a> { name: &'a str, clusters: u64, seed: u64, selected: Option<&'a str> }
fn evaluate(p: &Phase, directory: &Path, consumed: &BTreeMap<String,String>,
            early: &mut Policy, late: &mut Policy) -> Res<()> {
    for model in [&mut *early, &mut *late] {
        model.pre.prepare(&model.checkpoint, p.clusters, p.seed, None, None)?;
    }
    late.pre.prepare(&late.checkpoint,p.clusters,p.seed,Some(&early.pre),p.selected)?;
    let mut out = create(&directory.join(format!("{}.jsonl", p.name)))?;
    row(&mut out, json!({"type":"protocol","version":"zoom8-preflop-divergence-v1","phase":p.name,
        "clusters":p.clusters,"deck_seed":p.seed,"selected_group":p.selected,"early_manifest":early.manifest,
        "late_manifest":late.manifest,"consumed_sha256":consumed,"fields":FIELDS,"hero_rotations":8,
        "game":late.checkpoint.game,"sizing":late.checkpoint.sizing}))?;
    let start = Instant::now();
    let mut divergences = 0u64;
    let mut interventions = 0u64;
    for field in 0..FIELDS.len() {
        for cluster in 0..p.clusters {
            let deal = Deal::random(&mut Rng::new(mix(p.seed ^ mix(cluster))));
            let mut hands = Vec::with_capacity(8);
            for hero in 0..8 {
                let id = HandId { seed:p.seed,cluster,field,hero };
                let (record, diverged, applied) = hand(&id,&deal,early,late,p.selected)?;
                hands.push(record);
                divergences += u64::from(diverged);
                interventions += u64::from(applied);
            }
            row(&mut out,json!({"type":"cluster","field":field,"cluster":cluster,"hands":hands}))?;
        }
        out.flush()?;
        eprintln!("{} completed source {}", p.name, FIELDS[field]);
    }
    row(&mut out,json!({"type":"summary","clusters":p.clusters,"fields":3,"hands":p.clusters*24,
        "divergences":divergences,"applied":interventions,"illegal_count":0,"conservation_failures":0,
        "replay_seconds":start.elapsed().as_secs_f64()}))?;
    durable(&mut out)?;
    write_json(&directory.join(format!("{}.ready",p.name)),json!({"phase":p.name,"finished":true}))
}

fn main() -> Res<()> {
    let a:Vec<_> = std::env::args().collect();
    if a.len()!=9 { return Err("EARLY_MANIFEST LATE_MANIFEST BUCKETS DISC_N DISC_SEED CONF_N CONF_SEED NEW_OUT_DIR".into()); }
    let directory=Path::new(&a[8]);
    let discovery=Phase { name:"discovery",clusters:a[4].parse()?,seed:a[5].parse()?,selected:None };
    let n:u64=a[6].parse()?;
    let seed:u64=a[7].parse()?;
    if n==0 || discovery.clusters==0 || seed==discovery.seed { return Err("distinct seeds and positive counts required".into()); }
    std::fs::create_dir(directory)?;
    let mut early=Policy::open(&a[1],Path::new(&a[3]),false)?;
    let mut late=Policy::open(&a[2],Path::new(&a[3]),true)?;
    if early.checkpoint.game!=late.checkpoint.game || early.checkpoint.sizing!=late.checkpoint.sizing {
        return Err("model configurations differ".into());
    }
    let mut consumed=early.checkpoint.consumed.clone();
    for (path, hash) in &late.checkpoint.consumed {
        if consumed.insert(path.clone(),hash.clone()).is_some_and(|old|old!=*hash) {
            return Err("digest conflict".into());
        }
    }
    evaluate(&discovery,directory,&consumed,&mut early,&mut late)?;
    let selection_path=directory.join("selection.json");
    eprintln!("Waiting for verified discovery and frozen selection");
    while !selection_path.exists() { std::thread::sleep(std::time::Duration::from_secs(1)); }
    let selection:Value=serde_json::from_reader(BufReader::new(File::open(selection_path)?))?;
    match selection.get("selected").ok_or("selection missing")? {
        Value::Null => eprintln!("No discovery selection"),
        Value::String(group) if GROUPS.contains(&group.as_str()) => {
            let confirm=Phase { name:"confirmation",clusters:n,seed,selected:Some(group) };
            evaluate(&confirm,directory,&consumed,&mut early,&mut late)?;
        },
        _ => return Err("unknown selection".into()),
    }
    eprintln!("Rechecking all consumed inputs");
    early.checkpoint.verify_inputs()?;
    late.checkpoint.verify_inputs()?;
    write_json(&directory.join("integrity.json"),json!({"unchanged_after_evaluation":true,"consumed_sha256":consumed}))
}
