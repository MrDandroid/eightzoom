//! Read-only intersection of new legal decision probes with a frozen V7 PLBP4 checkpoint.
//! Arguments: config.json checkpoint-directory output.json hands-per-condition.
use serde_json::{json, Value};
use std::{
    collections::{HashMap, HashSet},
    fs::{self, File},
    io::{BufReader, Read},
    path::Path,
};
use zoom8_mccfr::{
    game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State},
    mixed,
    sha_abstraction::tables::BucketTables,
    sha_cards::Rng,
    store::infoset_key,
};

#[derive(Clone, Copy)]
enum Policy {
    Uniform,
    Call70,
    Template,
}

fn choice(mode: Policy, rng: &mut Rng, state: &State, menu: &ActionList, hand: u64) -> usize {
    let actions = menu.as_slice();
    let call = actions
        .iter()
        .position(|a| *a == Action::CheckCall)
        .unwrap();
    match mode {
        Policy::Uniform => rng.below(actions.len() as u32) as usize,
        Policy::Call70 => {
            if rng.below(10) < 7 {
                call
            } else {
                rng.below(actions.len() as u32) as usize
            }
        }
        Policy::Template => {
            let h = state.hand();
            let pos = (state.to_act().unwrap() + 8 - h.button()) % 8;
            let street = state.street().idx();
            let opener = 4 + (hand % 4) as usize;
            let opponent = (hand / 4 % 4) as usize;
            if street == 0 && pos != opener && pos != opponent {
                return actions
                    .iter()
                    .position(|a| *a == Action::Fold)
                    .unwrap_or(call);
            }
            let aggression = if street == 0 {
                hand / 16 % 3 != 0 && pos == opener
            } else {
                hand / (16 << street) % 3 != 0
                    && pos
                        == if (hand >> (street + 5)) & 1 == 0 {
                            opener
                        } else {
                            opponent
                        }
            };
            if aggression && h.n_raises() == 0 {
                let raises: Vec<_> = actions
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| matches!(a, Action::RaiseTo(_)))
                    .collect();
                if !raises.is_empty() {
                    return raises[(hand as usize / 128 % 3).min(raises.len() - 1)].0;
                }
            }
            call
        }
    }
}

// Recover the exact public token from the production history encoder to avoid duplicating the menu generator.
fn tokens(s: &State, m: &ActionList) -> Vec<usize> {
    (0..m.len())
        .map(|i| {
            let y = mixed::advance_menu_history(mixed::FORMAT_V7, s, HistKey(0), m, i).key();
            let pre_mix = y ^ (y >> 29) ^ (y >> 58);
            let token = pre_mix.wrapping_mul(0xf1de83e19937733d).wrapping_sub(1) as usize;
            assert_eq!(HistKey(0).pushed(token).key(), y);
            assert_eq!((token >> 16) & 255, i);
            token
        })
        .collect()
}

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
struct Row {
    native: u64,
    path: u64,
    slots_path: u64,
    normal_path: u64,
    public: u64,
    bucket: u32,
    menu: u32,
    money: u16,
    street: usize,
    arity: usize,
}
#[derive(Clone, Copy)]
struct Entry {
    row: Row,
    visits: u32,
    flags: Option<u8>,
}

fn money(s: &State) -> u16 {
    let h = s.hand();
    let p = h.to_act();
    let pot = u64::from(h.pot());
    let cost = u64::from(h.to_call().min(h.stack(p)));
    let price = if cost == 0 {
        0
    } else {
        let capped = (0..8)
            .map(|seat| u64::from(h.hand_commit(seat)).min(u64::from(h.hand_commit(p)) + cost))
            .sum::<u64>();
        1 + 20 * cost / (capped + cost)
    };
    let largest = (0..8)
        .filter(|&q| q != p && !h.folded(q))
        .map(|q| h.stack(q))
        .max()
        .unwrap();
    let effective = u64::from(h.stack(p).min(largest));
    let spr = if effective <= pot {
        0
    } else if effective <= 4 * pot {
        1
    } else {
        2
    };
    (price * 4 + spr) as u16
}

fn make_probes(
    g: &GameConfig,
    z: &BetSizing,
    b: &BucketTables,
    mode: Policy,
    fixed: bool,
    n: u64,
) -> HashMap<u64, Entry> {
    let mut entries = HashMap::<u64, Entry>::new();
    let mut menus = HashMap::<Vec<u16>, u32>::new();
    for t in 0..n {
        let deal = Deal::random(&mut Rng::new(
            0x3c1697ba0f04b1d9 ^ t.wrapping_mul(0x9e3779b97f4a7c15),
        ));
        let stacks = if fixed {
            [200 * g.bb; 8]
        } else {
            mixed::sample_stacks(0xda7eaa80f096e092, t)
        };
        let mut s = State::from_deal(
            &GameConfig {
                stacks,
                ..g.clone()
            },
            &deal,
        );
        let mut rng = Rng::new(0x31cf6d9fb5236131 ^ t.wrapping_mul(0xd1b54a32d192ed03));
        let (mut path, mut slots, mut normalized) =
            (HistKey::new(), HistKey::new(), HistKey::new());
        while let Some(actor) = s.to_act() {
            let mut m = ActionList::new();
            abstract_actions(&s, z, &mut m);
            let token = tokens(&s, &m);
            let street = s.street().idx();
            if street > 0 {
                let bucket = b.bucket(deal.holes[actor], s.hand().board());
                let native = infoset_key(mixed::history_key_v7(&s, &path, z), bucket);
                let roles: Vec<_> = token.iter().map(|t| *t as u16).collect();
                let next = menus.len() as u32;
                let menu = *menus.entry(roles).or_insert(next);
                let row = Row {
                    native,
                    path: path.key(),
                    slots_path: slots.key(),
                    normal_path: normalized.key(),
                    public: mixed::history_key_v5(&s, &path, z),
                    bucket,
                    menu,
                    money: money(&s),
                    street,
                    arity: m.len(),
                };
                let entry = entries.entry(native).or_insert(Entry {
                    row,
                    visits: 0,
                    flags: None,
                });
                assert!(
                    entry.row == row,
                    "unexpected native key alias / illegal projection"
                );
                entry.visits += 1;
            }
            let i = choice(mode, &mut rng, &s, &m, t);
            let selected = token[i];
            path = path.pushed(selected);
            slots = slots.pushed(i);
            let role = selected & 65535;
            let public_role = if matches!(m.get(i), Action::RaiseTo(_)) && role & 24 != 0 {
                role & 31
            } else {
                role
            };
            normalized = normalized.pushed((selected & !0x00ff_ffff) | public_role);
            s.apply(m.get(i));
        }
    }
    entries
}

fn load_flags(ck: &Path, used: u64) -> Vec<u8> {
    let mut r = BufReader::new(File::open(ck.join("v7-street-stats.bin")).unwrap());
    let mut head = [0; 176];
    r.read_exact(&mut head).unwrap();
    assert_eq!(&head[..8], b"V7STAT01");
    assert_eq!(u64::from_le_bytes(head[40..48].try_into().unwrap()), used);
    let mut data = vec![0; used.div_ceil(32) as usize * 8];
    for page in data.chunks_mut(8192) {
        let mut tag = [0];
        r.read_exact(&mut tag).unwrap();
        assert!(tag[0] < 2);
        if tag[0] == 1 {
            r.read_exact(page).unwrap();
        }
    }
    assert_eq!(r.read(&mut [0; 1]).unwrap(), 0);
    data
}

fn match_rows(entries: &mut HashMap<u64, Entry>, ck: &Path, flags: &[u8]) {
    let mut f = BufReader::with_capacity(1 << 21, File::open(ck.join("blueprint.bin")).unwrap());
    let mut header = [0; 24];
    f.read_exact(&mut header).unwrap();
    assert_eq!(&header[..8], b"PLBP4\0\0\0");
    let mut rem = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let mut chunk = vec![0; 18 * (1 << 18)];
    // Fixed 64M-bit membership prefilter. Every positive is confirmed using the complete key.
    let mut bloom = vec![0u64; 1 << 20];
    let bits = |k: u64| (k >> 2) as usize & ((1 << 26) - 1);
    for k in entries.keys() {
        let b = bits(*k);
        bloom[b / 64] |= 1 << (b % 64);
    }
    while rem > 0 {
        let count = rem.min(1 << 18) as usize;
        f.read_exact(&mut chunk[..18 * count]).unwrap();
        rem -= count as u64;
        for rec in chunk[..18 * count].chunks_exact(18) {
            if rec[17] != 0 {
                continue;
            }
            let key = u64::from_le_bytes(rec[..8].try_into().unwrap());
            let b = bits(key);
            if bloom[b / 64] & (1 << (b % 64)) == 0 {
                continue;
            }
            if let Some(entry) = entries.get_mut(&key) {
                let ofs = u64::from_le_bytes(rec[8..16].try_into().unwrap()) as usize;
                assert_eq!(usize::from(rec[16]), entry.row.arity);
                assert!(entry.flags.is_none());
                entry.flags = Some((flags[ofs / 4] >> (2 * (ofs % 4))) & 3);
            }
        }
    }
}

fn group_stats(entries: &[&Entry]) -> Value {
    let mut pure = HashMap::new();
    let mut menu = HashSet::new();
    let mut money = HashSet::new();
    let mut normalized = HashSet::new();
    let mut only_history_index = HashSet::new();
    let mut paths = HashSet::new();
    let mut public_only = HashSet::new();
    for e in entries {
        let r = e.row;
        *pure.entry((r.path, r.bucket)).or_insert(0usize) += 1;
        menu.insert((r.path, r.bucket, r.menu));
        money.insert((r.path, r.bucket, r.menu, r.money));
        normalized.insert((r.normal_path, r.bucket, r.public));
        only_history_index.insert((r.slots_path, r.bucket));
        paths.insert(r.path);
        public_only.insert((r.public, r.bucket));
    }
    assert!(pure.len() <= menu.len() && menu.len() <= money.len() && money.len() <= entries.len());
    json!({"visits":entries.iter().map(|e|u64::from(e.visits)).sum::<u64>(),"native_rows":entries.len(),
        "semantic_paths_without_cards":paths.len(),"path_bucket":pure.len(),"path_bucket_menu":menu.len(),
        "path_bucket_groups_with_multiple_native_rows":pure.values().filter(|n|**n>1).count(),
        "native_rows_in_split_groups":pure.values().filter(|n|**n>1).sum::<usize>(),
        "max_native_rows_per_path_bucket":pure.values().copied().max().unwrap_or(0),
        "path_bucket_menu_and_spr_eligible_price":money.len(),"slots_only_bucket":only_history_index.len(),
        "public_bucket_without_history":public_only.len(),"normalized_semantic_path_and_all_current_fields":normalized.len()})
}

// Hold the public route, menu, and current economic state fixed and look for each
// real bucket label. Only an exact stored row is evidence that training visited it.
fn expand_public_variants(entries: &HashMap<u64, Entry>) -> (usize, HashMap<u64, Entry>) {
    let mut public = HashMap::new();
    for entry in entries.values() {
        let row = *public
            .entry((entry.row.path, entry.row.public))
            .or_insert(entry.row);
        assert!(
            Row {
                native: entry.row.native,
                bucket: entry.row.bucket,
                ..row
            } == entry.row
        );
    }
    let count = public.len();
    let mut expanded = HashMap::with_capacity(count * 200);
    for r in public.into_values() {
        let history =
            zoom8_mccfr::synthetic::mix(r.public ^ r.path.rotate_left(17) ^ 0x3a66_2644_ea8d_77b1);
        assert_eq!(infoset_key(history, r.bucket), r.native);
        for bucket in 0..200 {
            let row = Row {
                native: infoset_key(history, bucket),
                bucket,
                ..r
            };
            assert!(expanded
                .insert(
                    row.native,
                    Entry {
                        row,
                        visits: 0,
                        flags: None
                    }
                )
                .is_none());
        }
    }
    (count, expanded)
}

fn describe(entries: HashMap<u64, Entry>) -> Value {
    let mut result = Vec::new();
    for s in 1..=3 {
        let all: Vec<_> = entries.values().filter(|e| e.row.street == s).collect();
        let hit: Vec<_> = all.iter().copied().filter(|e| e.flags.is_some()).collect();
        let once: Vec<_> = hit
            .iter()
            .copied()
            .filter(|e| e.flags.unwrap() & 1 == 0)
            .collect();
        let updated = hit.iter().filter(|e| e.flags.unwrap() & 2 != 0).count();
        let street = ["preflop", "flop", "turn", "river"][s];
        result.push(json!({"street":street,"all_probe_rows":group_stats(&all),
            "matched_stored_rows":group_stats(&hit),"matched_historically_once":group_stats(&once),"matched_updated_rows":updated}));
    }
    json!(result)
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 5);
    let c: Value = serde_json::from_slice(&fs::read(&args[1]).unwrap()).unwrap();
    let g: GameConfig = serde_json::from_value(c["game"].clone()).unwrap();
    let z: BetSizing = serde_json::from_value(c["sizing"].clone()).unwrap();
    let tables = BucketTables::load(Path::new(c["buckets"].as_str().unwrap())).unwrap();
    let ck = Path::new(&args[2]);
    let mark: Value = serde_json::from_slice(&fs::read(ck.join("complete.json")).unwrap()).unwrap();
    assert_eq!(mark["seed"], 11);
    assert_eq!(mark["iteration"], 760237);
    assert_eq!(mark["rules"], mixed::FORMAT_V7);
    let flags = load_flags(ck, mark["slots"].as_u64().unwrap());
    let n = args[4].parse().unwrap();
    let mut results = Vec::new();
    let mut all_buckets = Value::Null;
    for (mode, label) in [
        (Policy::Uniform, "uniform"),
        (Policy::Call70, "70pct_check_call"),
        (Policy::Template, "targeted_recurrent_routes"),
    ] {
        for fixed in [false, true] {
            let mut entries = make_probes(&g, &z, &tables, mode, fixed, n);
            if !fixed {
                match_rows(&mut entries, ck, &flags);
            }
            if !fixed && matches!(mode, Policy::Template) {
                let (public_variants, mut expanded) = expand_public_variants(&entries);
                match_rows(&mut expanded, ck, &flags);
                all_buckets = json!({"public_variants":public_variants,"native_queries":expanded.len(),
                    "scope":"All 200 bucket labels on targeted mixed-stack public variants. Only confirmed archive hits prove reachability; these counts do not measure frequency or population-wide coverage.",
                    "streets":describe(expanded)});
            }
            let result = describe(entries);
            results.push(
                json!({"policy":label,"stack":if fixed{"equal_200bb"}else{"mixed_50_300bb"},
                "checkpoint_intersected":!fixed,"hands":n,"streets":result}),
            );
        }
    }
    let out = json!({"checkpoint_sha256":mark["checkpoint_sha256"],"schema":2,"results":results,
      "targeted_public_variants_all_200_buckets":all_buckets,
      "scope":"New shared decks; scripted actions independent of the checkpoint; fixed-stack controls are not checkpoint queries. Conditional distinct counts describe observed probes/matched rows only."});
    let p = Path::new(&args[3]);
    assert!(!p.exists());
    fs::write(p, serde_json::to_vec_pretty(&out).unwrap()).unwrap();
}
