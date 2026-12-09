//! Frozen V7 generalization pilot. Never writes to a V7 generation.
use abstraction::tables::BucketTables;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use sha_cards::{category, evaluate, mask_of, rank_of, suit_of, Rng};
use std::{
    collections::{BTreeMap, HashSet},
    fs::{self, File},
    io::{BufWriter, Read, Write},
    path::Path,
    time::Instant,
};
use zoom8_mccfr::{
    game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State},
    mixed,
    public_state::{history_key, InformationMode},
    store::infoset_key,
    synthetic::{mix, opponent_index},
};
#[path = "v8_pilot/league.rs"]
mod league;
#[path = "v8_pilot/oracle.rs"]
mod oracle;
#[allow(dead_code)]
#[path = "support/v7_singleton_reader.rs"]
mod reader;
#[allow(dead_code)]
mod conf {
    use super::*;
    include!("support/formal_config.rs");
    pub(super) fn load(path: &Path, root: &Path, bt: &Path) -> (GameConfig, BetSizing) {
        let c: Config = serde_json::from_reader(File::open(path).unwrap()).unwrap();
        assert_eq!(c.format, mixed::FORMAT_V7);
        c.check_inputs(bt).unwrap();
        let m: Value =
            serde_json::from_reader(File::open(root.join("state.json")).unwrap()).unwrap();
        assert_eq!(
            m["source_marker"]["config_sha256"],
            file_hash(path).unwrap()
        );
        (c.game, c.sizing)
    }
}
const D: usize = 448;
struct Context {
    game: GameConfig,
    sz: BetSizing,
    tb: BucketTables,
    reader: reader::Reader,
}
struct Decision {
    p: [f32; 8],
    key: u64,
    bucket: u32,
    split: u8,
    known: bool,
}
fn partition(route: u64) -> u8 {
    match mix(route ^ 0x8008beef) % 10 {
        0 | 1 => 2,
        2 => 1,
        _ => 0,
    }
}
fn normalize(mut p: [f32; 8], n: usize) -> ([f32; 8], bool) {
    let sum: f32 = p[..n].iter().sum();
    if sum > 0. {
        for v in &mut p[..n] {
            *v /= sum
        }
    } else {
        p[..n].fill(1. / n as f32)
    }
    (p, sum > 0.)
}
impl Context {
    fn lookup(&self, s: &State, _d: &Deal, h: HistKey, m: &ActionList) -> Decision {
        let hand = s.hand();
        let bucket = self.tb.bucket(hand.hole(hand.to_act()), hand.board());
        let history = mixed::history_key_v7_from_menu(s, &h, &self.sz, m);
        debug_assert_eq!(history, mixed::history_key_v7(s, &h, &self.sz));
        let row = self
            .reader
            .lookup(history, bucket, s.street().idx(), m.len())
            .unwrap();
        let (p, known) = normalize(
            row.map_or([0.; 8], |r| r.regret.map(|v| v.max(0) as f32)),
            m.len(),
        );
        Decision {
            p,
            key: infoset_key(history, bucket),
            bucket,
            known,
            split: partition(h.key()),
        }
    }
}

// Features from the acting seat only. No lookup keys, opponent cards or deck seed.
// 120..248 is the only history block. Ordered events include prior actors.
// Amounts are normalized by the configured unit or the live pot, never a model ID.
fn features(
    s: &State,
    m: &ActionList,
    path: &[usize],
    cfg: &GameConfig,
    sz: &BetSizing,
    bucket: u32,
) -> [f32; D] {
    let mut x = [0.; D];
    let h = s.hand();
    let a = h.to_act();
    let bb = cfg.bb as f32;
    let call = h.to_call().min(h.stack(a));
    let pot = h.pot() as f32;
    let ceiling = h.hand_commit(a) + call;
    let eligible: u32 = (0..8).map(|i| h.hand_commit(i).min(ceiling)).sum();
    let scale = |v: u32| (v as f32 / bb).ln_1p() / 6.;
    x[s.street().idx() - 1] = 1.;
    x[3] = (!h.can_check()) as u8 as f32;
    x[4] = scale(call);
    x[5] = scale(h.pot());
    x[6] = scale(h.stack(a));
    x[7] = scale(eligible);
    x[8] = call as f32 / (eligible + call).max(1) as f32;
    x[9] = h.live_count() as f32 / 8.;
    x[10] = scale(h.hand_commit(a));
    x[11] = m.len() as f32 / 8.;
    x[12 + a] = 1.;
    for i in 0..8 {
        let k = 20 + 4 * i;
        x[k] = scale(h.stack(i));
        x[k + 1] = scale(h.hand_commit(i));
        x[k + 2] = scale(h.street_commit(i));
        x[k + 3] = s.is_folded(i) as u8 as f32;
    }
    let hole = h.hole(a);
    let mut cards = h.board().to_vec();
    cards.extend(hole);
    x[52 + category(evaluate(mask_of(&cards))) as usize] = 1.;
    let mut suits = [0u32; 4];
    for &c in h.board() {
        x[61 + rank_of(c) as usize] += 1.;
        suits[suit_of(c) as usize] += 1;
    }
    x[87] = *suits.iter().max().unwrap() as f32 / 5.;
    for c in hole {
        x[74 + rank_of(c) as usize] += 1.;
        suits[suit_of(c) as usize] += 1;
    }
    x[88] = *suits.iter().max().unwrap() as f32 / 5.;
    x[89] = (suit_of(hole[0]) == suit_of(hole[1])) as u8 as f32;
    x[90] = h.n_raises() as f32 / 5.;
    x[91] = (h.stack(a) as f32 / pot.max(1.)).ln_1p() / 5.;
    for (j, action) in m.as_slice().iter().enumerate() {
        let k = 92 + j * 3;
        let cost = match action {
            Action::Fold => {
                x[k] = -1.;
                0
            }
            Action::CheckCall => {
                x[k] = 0.5;
                call
            }
            Action::RaiseTo(v) => {
                x[k] = 1.;
                *v - h.street_commit(a)
            }
        };
        x[k + 1] = scale(cost);
        x[k + 2] = (cost as f32 / pot.max(1.)).ln_1p() / 5.;
    }
    x[116] = scale(h.current_bet());
    x[117] = (call == h.stack(a)) as u8 as f32;
    let mut replay = State::new(cfg);
    let mut menu = ActionList::new();
    for (i, &slot) in path.iter().enumerate() {
        abstract_actions(&replay, sz, &mut menu);
        let act = menu.get(slot);
        let actor = replay.to_act().unwrap();
        let st = replay.street().idx();
        let kind = match act {
            Action::Fold => 0,
            Action::CheckCall if replay.hand().can_check() => 1,
            Action::CheckCall => 2,
            Action::RaiseTo(_) => 3,
        };
        if i < 24 {
            let k = 120 + i * 4;
            x[k] = (actor + 1) as f32 / 8.;
            x[k + 1] = (st + 1) as f32 / 4.;
            x[k + 2] = (kind + 1) as f32 / 4.;
            x[k + 3] = (slot + 1) as f32 / 8.;
        }
        let token = mix((i * 4096 + actor * 256 + st * 64 + kind * 8 + slot) as u64);
        x[216 + (token % 32) as usize] += if token >> 63 == 0 { 1. } else { -1. };
        replay.apply(act);
    }
    assert_eq!(replay.to_act(), Some(a));
    assert_eq!(replay.hand().pot(), h.pot());
    x[248 + bucket as usize] = 1.;
    x
}

struct Case {
    cfg: GameConfig,
    d: Deal,
    path: Vec<usize>,
    dec: Decision,
    route: u64,
    id: u64,
    st: usize,
    a: usize,
    n: usize,
    x: [f32; D],
}
fn generate(ctx: &Context, domain: u64, id: u64, split: u8) -> Option<Case> {
    let cfg = GameConfig {
        stacks: mixed::sample_stacks(domain ^ 0x5354_414b_4553, id),
        ..ctx.game.clone()
    };
    let d = Deal::random(&mut Rng::new(mix(domain ^ mix(id))));
    let mut s = State::from_deal(&cfg, &d);
    let mut h = HistKey::new();
    let mut path = vec![];
    let mut m = ActionList::new();
    let mut rng = Rng::new(mix(domain ^ mix(id) ^ 0x560cba));
    let field = id as usize % 5;
    let mut saved = None;
    let mut seen = 0;
    while let Some(a) = s.to_act() {
        abstract_actions(&s, &ctx.sz, &mut m);
        let st = s.street().idx();
        if st > 0 && m.len() > 1 && partition(h.key()) == split {
            let dec = ctx.lookup(&s, &d, h, &m);
            if dec.known {
                seen += 1;
                if mix(domain ^ 0x12ab34 ^ mix(id) ^ mix(path.len() as u64)) % seen == 0 {
                    let x = features(&s, &m, &path, &cfg, &ctx.sz, dec.bucket);
                    saved = Some(Case {
                        cfg: cfg.clone(),
                        d,
                        path: path.clone(),
                        dec,
                        route: h.key(),
                        id,
                        st,
                        a,
                        n: m.len(),
                        x,
                    });
                }
            }
        }
        let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let j = match field {
            0..=2 => opponent_index(field, &s, m.as_slice(), u),
            3 if u < 0.85 => m
                .as_slice()
                .iter()
                .position(|a| *a == Action::CheckCall)
                .unwrap(),
            3 => (((u - 0.85) / 0.15 * m.len() as f64) as usize).min(m.len() - 1),
            _ => (u * m.len() as f64) as usize,
        };
        h = mixed::advance_menu_history(mixed::FORMAT_V7, &s, h, &m, j);
        path.push(j);
        s.apply(m.get(j));
    }
    saved
}
fn collect(ctx: &Context, out: &Path, protocol: &Value) {
    for (split, name) in ["train", "dev", "test"].iter().enumerate() {
        let get = |k: &str| protocol[k][split].as_u64().unwrap();
        let domain = get("data_domains");
        let target = get("row_targets") as usize;
        let worlds = get("worlds") as usize;
        let limit = protocol["max_deals_per_split"].as_u64().unwrap();
        let start = Instant::now();
        let mut keys = HashSet::new();
        let mut routes = HashSet::new();
        let mut rows = [0usize; 4];
        let mut attempts = 0;
        let mut writer = BufWriter::new(File::create_new(out.join(format!("{name}.bin"))).unwrap());
        for base in (0..limit).step_by(8192) {
            let end = (base + 8192).min(limit);
            let batch: Vec<_> = (base..end)
                .into_par_iter()
                .map(|id| generate(ctx, domain, id, split as u8))
                .collect();
            let mut keep = vec![];
            for c in batch.into_iter().flatten() {
                if keys.insert(c.dec.key) {
                    routes.insert(c.route);
                    rows[c.st] += 1;
                    keep.push(c);
                    if keys.len() == target {
                        break;
                    }
                }
            }
            let values: Vec<_> = keep
                .par_iter()
                .map(|c| {
                    oracle::estimate(
                        &c.cfg,
                        &c.d,
                        &c.path,
                        &ctx.sz,
                        mix(domain ^ 0xa14f2 ^ mix(c.id)),
                        worlds,
                    )
                })
                .collect();
            for (c, v) in keep.into_iter().zip(values) {
                for u in [c.dec.key, c.route, c.id] {
                    writer.write_all(&u.to_le_bytes()).unwrap();
                }
                for f in [c.st as f32, c.a as f32, c.n as f32, c.x[3]]
                    .into_iter()
                    .chain(c.dec.p)
                    .chain(v)
                    .chain(c.x)
                {
                    assert!(f.is_finite());
                    writer.write_all(&f.to_le_bytes()).unwrap();
                }
            }
            attempts = end;
            if keys.len() >= target {
                break;
            }
        }
        writer.flush().unwrap();
        let info = json!({"name":name,"deals_generated":attempts,"rows":keys.len(),"routes":routes.len(),"street":rows,"seconds":start.elapsed().as_secs_f64(),"worlds":worlds});
        println!("{info}");
        fs::write(out.join(format!("{name}.json")), info.to_string()).unwrap();
    }
}
include!("v8_pilot/model.rs");
fn main() {
    let a: Vec<_> = std::env::args().collect();
    assert_eq!(a.len(), 6, "collect|league CONFIG STATE BUCKETS OUT");
    let root = Path::new(&a[3]);
    let bt = Path::new(&a[4]);
    let out = Path::new(&a[5]);
    let (game, sz) = conf::load(Path::new(&a[2]), root, bt);
    let ctx = Context {
        game,
        sz,
        reader: reader::Reader::open(root).unwrap(),
        tb: BucketTables::load(bt).unwrap(),
    };
    let spec: Value = serde_json::from_str(include_str!("../../v8_pilot/protocol.json")).unwrap();
    match a[1].as_str() {
        "collect" => collect(&ctx, out, &spec),
        "league" => {
            let model = Model::load(out, ctx.sz.clone());
            league::run(
                &ctx,
                &model,
                out,
                spec["league_seed"].as_u64().unwrap(),
                spec["clusters"].as_u64().unwrap() as usize,
            )
        }
        _ => panic!("unknown mode"),
    }
}
