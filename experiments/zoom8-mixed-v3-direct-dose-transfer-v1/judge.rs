//! Paired direct-policy checkpoint evaluation using the frozen external opponent implementations.
#[path = "../zoom8-mixed-v3-search-transfer-v1/opponents.rs"]
mod opponents;

use rayon::prelude::*;
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    error::Error,
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
    sync::atomic::Ordering::Relaxed,
};
use zoom8_mccfr::{
    game::{
        abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State,
        MAX_ACTIONS,
    },
    io, mixed,
    sha_abstraction::tables::BucketTables,
    sha_cards::Rng,
    store::Store,
    synthetic::{action_uniform, mix, sample},
};

type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;
const SEEDS: [u64; 3] = [11, 22, 33];
const STAGES: [u64; 2] = [4_194_304, 16_711_680];
// Exact six input specs from the archived 16M selfmatch lock. Each binds the export,
// sidecar, buckets, game and sizing. An alternative model or export mode cannot be substituted.
const SPEC_HASHES: [[&str; 2]; 3] = [
    [
        "bfdac782660ad740df09cef1ecc38823a11b14cafc2ccb244eb1a1595713381d",
        "ba1ff82bb35c0750bdfd19e790a39edff0113198f5b4da89aaf49a8771ef9903",
    ],
    [
        "2dce553bb9a92585e2b27e0ac17fb57af9ee877ae37d8c1b9f3101ab9911d718",
        "dff77c70f877280a3435af824abfd9abf1ec48dfc3ca2387d6ffa2a40c7bedaf",
    ],
    [
        "02ed5b92136629abceca1c76c611c82801513f133b188c653030011a4920d342",
        "c3810c96093427741b38aa5fbab2e849ce0760a2b8e23eb3ed4148c6290bc482",
    ],
];

fn sha(path: &Path) -> Result<String> {
    let mut h = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = [0; 65536];
    let mut stream = File::open(path)?;
    loop {
        let len = stream.read(&mut buf)?;
        if len == 0 {
            break;
        }
        h.update(&buf[..len]);
    }
    Ok(h.finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn read(path: &Path) -> Result<Value> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}

fn output(path: &Path) -> Result<BufWriter<File>> {
    Ok(BufWriter::new(
        OpenOptions::new().write(true).create_new(true).open(path)?,
    ))
}

struct Policy {
    store: Store,
    spec: Value,
    spec_hash: String,
}

impl Policy {
    fn load(path: &Path, seed_idx: usize, stage_idx: usize) -> Result<Self> {
        let spec_hash = sha(path)?;
        if spec_hash != SPEC_HASHES[seed_idx][stage_idx] {
            return Err("unregistered model spec".into());
        }
        let spec = read(path)?;
        let model = Path::new(spec["file"].as_str().ok_or("missing model path")?);
        let sidecar = model.with_extension("bin.export.json");
        let manifest = read(&sidecar)?;
        if spec["seed"] != SEEDS[seed_idx]
            || spec["stage"] != STAGES[stage_idx]
            || spec["rules"] != mixed::FORMAT_V3
            || sha(model)? != spec["sha256"]
            || sha(&sidecar)? != spec["export_sidecar_sha256"]
            || manifest["mode"] != "average_or_uniform"
            || manifest["seed"] != spec["seed"]
            || manifest["iteration"] != spec["stage"]
            || manifest["rules"] != spec["rules"]
            || manifest["policy_sha256"] != spec["sha256"]
            || manifest["bucket_hashes"] != spec["bucket_hashes"]
        {
            return Err("model provenance mismatch".into());
        }
        let store = io::load(model, 0, 0).map_err(|e| e.to_string())?;
        Ok(Self {
            store,
            spec,
            spec_hash,
        })
    }

    fn choose(&self, key: u64, bucket: u32, count: usize, ticket: f64) -> Result<(usize, usize)> {
        let uniform = (ticket * count as f64) as usize;
        let Some(slot) = self.store.lookup(key, bucket) else {
            return Ok((uniform, 2));
        };
        if usize::from(slot.n_actions) != count {
            return Err("exported menu length mismatch".into());
        }
        let weights = self.store.regrets(slot);
        if weights.iter().any(|w| w.load(Relaxed) < 0) {
            return Err("negative exported average weight".into());
        }
        if weights.iter().all(|w| w.load(Relaxed) == 0) {
            return Ok((uniform, 1));
        }
        let mut p = [0.; MAX_ACTIONS];
        let p = &mut p[..count];
        self.store.strategy(slot, p);
        if p.iter().any(|w| !w.is_finite() || *w < 0.) || (p.iter().sum::<f32>() - 1.).abs() > 1e-5
        {
            return Err("invalid exported average strategy".into());
        }
        Ok((sample(p, ticket), 0))
    }
}

fn legal(s: &State, a: Action) -> bool {
    match a {
        Action::CheckCall => true,
        Action::Fold => s.hand().to_call() > 0,
        Action::RaiseTo(x) => s
            .hand()
            .raise_bounds()
            .is_some_and(|(l, h)| (l..=h).contains(&x)),
    }
}

type Support = [[u32; 3]; 4];
type HeroVisit = (usize, u64, u32, usize);

struct End {
    net_all: [i64; 8],
    ticks: i64,
    rake: u64,
    support: Support,
    path: Vec<usize>,
    hero_visits: Vec<HeroVisit>,
}

#[derive(Serialize)]
struct Pair {
    cluster: usize,
    source: &'static str,
    seed: u64,
    hero: usize,
    early_ticks: i64,
    late_ticks: i64,
    early_rake_ticks: u64,
    late_rake_ticks: u64,
    early_support: Support,
    late_support: Support,
    #[serde(skip_serializing_if = "Option::is_none")]
    audit_early_path: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audit_late_path: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audit_early_hero: Option<Vec<HeroVisit>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audit_late_hero: Option<Vec<HeroVisit>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audit_early_net_all: Option<[i64; 8]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    audit_late_net_all: Option<[i64; 8]>,
}

struct Table<'a> {
    deal: &'a Deal,
    game: &'a GameConfig,
    sizing: &'a BetSizing,
    tables: &'a BucketTables,
    deck_seed: u64,
    cluster: usize,
    field: usize,
    hero: usize,
    audit: bool,
}

impl Table<'_> {
    fn play(&self, policy: &Policy, mut common: Option<&[usize]>) -> Result<End> {
        let mut s = State::from_deal(self.game, self.deal);
        let mut hist = HistKey::new();
        let mut path = Vec::with_capacity(32);
        let mut ord = [[0; 4]; 8];
        let mut support = Support::default();
        let mut hero_visits = Vec::new();
        let mut actions = ActionList::new();
        while !s.is_terminal() {
            let step = path.len();
            if step >= 4096 {
                return Err("hand failed to terminate".into());
            }
            let actor = s.to_act().ok_or("missing actor")?;
            let street = s.street().idx();
            let ordinal = &mut ord[actor][street];
            let ticket = action_uniform(
                self.deck_seed,
                self.cluster as u64,
                self.field,
                self.hero,
                actor,
                street,
                *ordinal,
            );
            *ordinal += 1;
            abstract_actions(&s, self.sizing, &mut actions);
            let menu = actions.as_slice();
            // The cached path belongs to the early arm of this very same seat/source/deal.
            // Equal prefixes imply identical state and ticket. After divergence recompute every action.
            let previous = common.and_then(|p| p.get(step).copied());
            let index = if actor == self.hero {
                let key = mixed::price_history_key(&s, &hist, self.sizing);
                let bucket = self.tables.bucket(s.hand().hole(actor), s.hand().board());
                let (choice, status) = policy.choose(key, bucket, menu.len(), ticket)?;
                support[street][status] += 1;
                if self.audit {
                    hero_visits.push((step, key, bucket, status));
                }
                choice
            } else if let Some(choice) = previous {
                choice
            } else {
                opponents::choose(self.field, &s, menu, ticket)
            };
            if previous != Some(index) {
                common = None;
            }
            let action = *menu.get(index).ok_or("out-of-menu action")?;
            if !legal(&s, action) {
                return Err("illegal action amount".into());
            }
            path.push(index);
            hist = hist.pushed(index);
            s.apply(action);
        }
        let net = s.payoffs(self.deal);
        let rake = s.hand().rake_chips();
        if s.hand().utilities() != net
            || net.iter().sum::<i64>() + rake as i64 != 0
            || net
                .iter()
                .zip(self.game.stacks)
                .any(|(&x, stack)| x < -i64::from(stack))
        {
            return Err("settlement mismatch".into());
        }
        Ok(End {
            net_all: net,
            ticks: net[self.hero],
            rake,
            support,
            path,
            hero_visits,
        })
    }

    fn pair(&self, seed: u64, early: &Policy, late: &Policy) -> Result<Pair> {
        let e = self.play(early, None)?;
        let l = self.play(late, Some(&e.path))?;
        Ok(Pair {
            cluster: self.cluster,
            source: opponents::SOURCES[self.field],
            seed,
            hero: self.hero,
            early_ticks: e.ticks,
            late_ticks: l.ticks,
            early_rake_ticks: e.rake,
            late_rake_ticks: l.rake,
            early_support: e.support,
            late_support: l.support,
            audit_early_path: self.audit.then_some(e.path),
            audit_late_path: self.audit.then_some(l.path),
            audit_early_hero: self.audit.then_some(e.hero_visits),
            audit_late_hero: self.audit.then_some(l.hero_visits),
            audit_early_net_all: self.audit.then_some(e.net_all),
            audit_late_net_all: self.audit.then_some(l.net_all),
        })
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(7..=8).contains(&args.len()) {
        return Err("usage: dose-judge EARLY_SPEC LATE_SPEC SCHEDULE COUNT SEED WORKERS OUTPUT_DIR [AUDIT_CLUSTERS=32]".into());
    }
    let count: usize = args[3].parse()?;
    let seed: u64 = args[4].parse()?;
    let seed_idx = SEEDS
        .iter()
        .position(|s| *s == seed)
        .ok_or("unregistered training seed")?;
    let workers: usize = args[5].parse()?;
    if workers == 0 {
        return Err("workers must be positive".into());
    }
    let dir = Path::new(&args[6]);
    let audit: usize = args.get(7).map_or(Ok(32), |v| v.parse())?;
    let schedule = read(Path::new(&args[2]))?;
    let schedule_sha256 = sha(Path::new(&args[2]))?;
    let stacks: Vec<[u32; 8]> = serde_json::from_value(schedule["stacks"].clone())?;
    let deck_seed = schedule["deck_seed"].as_u64().ok_or("missing deck seed")?;
    if count == 0
        || count > stacks.len()
        || stacks[..count]
            .iter()
            .flatten()
            .any(|s| !(10000..=60000).contains(s))
    {
        return Err("invalid schedule size or stack depth".into());
    }
    let early = Policy::load(Path::new(&args[0]), seed_idx, 0)?;
    let late = Policy::load(Path::new(&args[1]), seed_idx, 1)?;
    for field in ["game", "sizing", "buckets", "bucket_hashes"] {
        if early.spec[field] != late.spec[field] {
            return Err("early/late configuration mismatch".into());
        }
    }
    let game: GameConfig = serde_json::from_value(early.spec["game"].clone())?;
    let sizing: BetSizing = serde_json::from_value(early.spec["sizing"].clone())?;
    game.validate()?;
    if (game.rake_bps, game.cap_bb, game.rake_preflop) != (500, 10, false)
        || sizing != BetSizing::default()
    {
        return Err("unregistered game or action sizes".into());
    }
    let buckets = Path::new(
        early.spec["buckets"]
            .as_str()
            .ok_or("missing bucket path")?,
    );
    for (file, digest) in early.spec["bucket_hashes"]
        .as_object()
        .ok_or("missing bucket hashes")?
    {
        if sha(&buckets.join(file))? != *digest {
            return Err("bucket table digest mismatch".into());
        }
    }
    let tables = BucketTables::load(buckets).map_err(|e| e.to_string())?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    std::fs::create_dir_all(dir)?;
    let mut hands = output(&dir.join("hands.jsonl"))?;
    let mut action_visits = 0u64;
    let mut pairs = 0usize;
    for start in (0..count).step_by(256) {
        let end = (start + 256).min(count);
        let blocks: Vec<Result<Vec<Pair>>> = pool.install(|| {
            (start..end)
                .into_par_iter()
                .map(|cluster| {
                    let mut game = game.clone();
                    game.stacks = stacks[cluster];
                    let deal = Deal::random(&mut Rng::new(mix(deck_seed ^ mix(cluster as u64))));
                    let mut rows = Vec::with_capacity(24);
                    for field in 0..opponents::SOURCES.len() {
                        for hero in 0..8 {
                            let table = Table {
                                deal: &deal,
                                game: &game,
                                sizing: &sizing,
                                tables: &tables,
                                deck_seed,
                                cluster,
                                field,
                                hero,
                                audit: cluster < audit,
                            };
                            rows.push(table.pair(seed, &early, &late)?);
                        }
                    }
                    Ok(rows)
                })
                .collect()
        });
        for block in blocks {
            for pair in block? {
                action_visits += pair
                    .early_support
                    .iter()
                    .chain(&pair.late_support)
                    .flatten()
                    .map(|&v| u64::from(v))
                    .sum::<u64>();
                serde_json::to_writer(&mut hands, &pair)?;
                hands.write_all(b"\n")?;
                pairs += 1;
            }
        }
        hands.flush()?;
        if end % 4096 == 0 || end == count {
            eprintln!("seed {seed}: {end}/{count} clusters");
        }
    }
    if pairs != count * 24 {
        return Err("incomplete grid".into());
    }
    let summary = json!({
        "seed":seed,"clusters":count,"hands":pairs,"completed_arms":pairs*2,"hero_decisions":action_visits,
        "audit_clusters":audit.min(count),"illegal":0,"settlement_errors":0,
        "early_model_sha256":early.spec["sha256"],"late_model_sha256":late.spec["sha256"],
        "early_model_spec_sha256":early.spec_hash,"late_model_spec_sha256":late.spec_hash,
        "early_export_sidecar_sha256":early.spec["export_sidecar_sha256"],"late_export_sidecar_sha256":late.spec["export_sidecar_sha256"],
        "schedule_sha256":schedule_sha256,"executable_sha256":sha(&std::env::current_exe()?)?
    });
    let mut receipt = output(&dir.join("summary.json"))?;
    serde_json::to_writer(&mut receipt, &summary)?;
    receipt.write_all(b"\n")?;
    receipt.flush()?;
    Ok(())
}
