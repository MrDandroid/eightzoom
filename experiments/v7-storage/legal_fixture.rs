//! Reconstruct the archived 60k uniform-legal paths. No trainer, callbacks or solver.
//! Raw i32 payloads are deliberately borrowed by offset from an unrelated V6 checkpoint.
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    env,
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};
use zoom8_mccfr::{
    game::{abstract_actions, ActionList, BetSizing, Deal, GameConfig, HistKey, State, Street},
    mixed,
    sha_abstraction::tables::BucketTables,
    sha_cards::Rng,
    store::infoset_key,
};

fn main() {
    let args: Vec<_> = env::args_os().collect();
    assert_eq!(
        args.len(),
        4,
        "legal_fixture V7_CONFIG V6_RAW_VALUES OUTPUT"
    );
    let cfg: Value = serde_json::from_reader(File::open(&args[1]).unwrap()).unwrap();
    assert_eq!(cfg["format"], mixed::FORMAT_V7);
    let game: GameConfig = serde_json::from_value(cfg["game"].clone()).unwrap();
    let sizing: BetSizing = serde_json::from_value(cfg["sizing"].clone()).unwrap();
    let buckets = BucketTables::load(Path::new(cfg["buckets"].as_str().unwrap())).unwrap();
    let mut rows = Vec::new();
    let mut known = HashSet::new();
    let mut cells = 0u64;
    let mut visits = 0;
    for t in 0..60_000u64 {
        let mut chance = Rng::new(0xc7c1a8db73d831f9 ^ t.wrapping_mul(0x9e3779b97f4a7c15));
        let mut actions = Rng::new(0x3b3dd518bbf23465 ^ t.wrapping_mul(0xd1b54a32d192ed03));
        let deal = Deal::random(&mut chance);
        let stacks = mixed::sample_stacks(0x5a1183, t);
        let mut s = State::from_deal(
            &GameConfig {
                stacks,
                ..game.clone()
            },
            &deal,
        );
        let mut history = HistKey::new();
        while let Some(p) = s.to_act() {
            let mut menu = ActionList::new();
            abstract_actions(&s, &sizing, &mut menu);
            let bucket = buckets.bucket(deal.holes[p], s.hand().board());
            let key = infoset_key(mixed::history_key_v7(&s, &history, &sizing), bucket);
            if known.insert(key) {
                let n = u8::try_from(menu.len()).unwrap();
                let avg = u8::from(s.street() == Street::Preflop);
                rows.push((key, cells, n, avg));
                cells += u64::from(n) * (1 + u64::from(avg));
            }
            let i = actions.below(menu.len() as u32) as usize;
            history = mixed::advance_menu_history(mixed::FORMAT_V7, &s, history, &menu, i);
            s.apply(menu.get(i));
            visits += 1;
        }
    }
    // Frozen counts from the independent, already archived legal-path audit.
    assert_eq!((visits, rows.len()), (693066, 533294));
    let mut source = File::open(&args[2]).unwrap();
    let mut header = [0u8; 24];
    source.read_exact(&mut header).unwrap();
    assert_eq!(&header[..8], b"PLBP4\0\0\0");
    let source_rows = u64::from_le_bytes(header[8..16].try_into().unwrap());
    let source_cells = u64::from_le_bytes(header[16..24].try_into().unwrap());
    assert!(cells <= source_cells);
    source.seek(SeekFrom::Start(24 + 18 * source_rows)).unwrap();
    let mut out = BufWriter::new(File::create_new(&args[3]).unwrap());
    out.write_all(b"PLBP4\0\0\0").unwrap();
    out.write_all(&(rows.len() as u64).to_le_bytes()).unwrap();
    out.write_all(&cells.to_le_bytes()).unwrap();
    for &(key, offset, n, avg) in &rows {
        out.write_all(&key.to_le_bytes()).unwrap();
        out.write_all(&offset.to_le_bytes()).unwrap();
        out.write_all(&[n, avg]).unwrap();
    }
    assert_eq!(
        std::io::copy(&mut source.take(cells * 4), &mut out).unwrap(),
        cells * 4
    );
    out.flush().unwrap();
    println!(
        "{}",
        json!({"scope":"V7 legal paths, unrelated V6 int32 payload by sequential offset. No training or learned V7 weights.",
                         "deals":60000,"layout_seed":0x5a1183,"visits":visits,"rows":rows.len(),"cells":cells})
    );
}
