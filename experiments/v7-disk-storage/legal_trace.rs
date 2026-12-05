//! Emit the exact action ordering of the existing 60,000 legal-path fixture.
//! No call to a training algorithm. All inputs and outputs are disjoint.
//! Compile against the project's Release deps using `rustc --edition=2021
//! -C opt-level=3 -C lto=fat -C embed-bitcode=yes -C codegen-units=1
//! -L dependency=DEPS --extern zoom8_mccfr=ZOOM_RLIB --extern serde_json=JSON_RLIB
//! legal_trace.rs -o legal_trace.exe`. Run `legal_trace.exe CONFIG FIXTURE OUTPUT`.
use serde_json::Value;
use std::{
    collections::HashSet,
    env,
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};
use zoom8_mccfr::{
    game::{abstract_actions, ActionList, BetSizing, Deal, GameConfig, HistKey, State, Street},
    mixed, sha_abstraction::tables::BucketTables, sha_cards::Rng, store::infoset_key,
};

const WORKERS: usize = 20;
const HANDS: u64 = 60_000;
const VISITS: u64 = 693_066;

fn main() {
    let args: Vec<_> = env::args_os().collect();
    assert_eq!(args.len(), 4, "legal_trace CONFIG PLBP4 OUTPUT");
    let cfg: Value = serde_json::from_reader(File::open(&args[1]).unwrap()).unwrap();
    assert_eq!(cfg["format"], mixed::FORMAT_V7);
    let game: GameConfig = serde_json::from_value(cfg["game"].clone()).unwrap();
    let sizing: BetSizing = serde_json::from_value(cfg["sizing"].clone()).unwrap();
    let buckets = BucketTables::load(Path::new(cfg["buckets"].as_str().unwrap())).unwrap();
    let mut fixture = Vec::new();
    File::open(&args[2]).unwrap().read_to_end(&mut fixture).unwrap();
    assert_eq!(&fixture[..8], b"PLBP4\0\0\0");
    let rows = u64::from_le_bytes(fixture[8..16].try_into().unwrap()) as usize;
    assert_eq!(rows, 533_294);
    let mut file = BufWriter::new(File::create_new(&args[3]).unwrap());
    file.write_all(b"V7TRACE1").unwrap();
    // Prefix boundaries for 20 contiguous partitions; each contains 3,000 whole hands.
    let mut bounds = [0u64; WORKERS + 1];
    file.write_all(&[0; 8 * (WORKERS + 1)]).unwrap();
    let mut visits = 0;
    let mut keys = HashSet::with_capacity(rows);
    for hand in 0..HANDS {
        if hand % (HANDS / WORKERS as u64) == 0 {
            bounds[(hand / (HANDS / WORKERS as u64)) as usize] = visits;
        }
        let mut chance = Rng::new(0xc7c1a8db73d831f9 ^ hand.wrapping_mul(0x9e3779b97f4a7c15));
        let mut actions = Rng::new(0x3b3dd518bbf23465 ^ hand.wrapping_mul(0xd1b54a32d192ed03));
        let deal = Deal::random(&mut chance);
        let stacks = mixed::sample_stacks(0x5a1183, hand);
        let mut state = State::from_deal(&GameConfig { stacks, ..game.clone() }, &deal);
        let mut history = HistKey::new();
        while let Some(actor) = state.to_act() {
            let mut menu = ActionList::new();
            abstract_actions(&state, &sizing, &mut menu);
            let bucket = buckets.bucket(deal.holes[actor], state.hand().board());
            let key = infoset_key(mixed::history_key_v7(&state, &history, &sizing), bucket);
            let n = u8::try_from(menu.len()).unwrap();
            let avg = u8::from(state.street() == Street::Preflop);
            if keys.insert(key) {
                let start = 24 + 18 * (keys.len() - 1);
                assert_eq!(u64::from_le_bytes(fixture[start..start+8].try_into().unwrap()), key);
                assert_eq!(&fixture[start+16..start+18], &[n, avg]);
            }
            let index = actions.below(menu.len() as u32) as usize;
            file.write_all(&key.to_le_bytes()).unwrap();
            file.write_all(&(hand as u32).to_le_bytes()).unwrap();
            file.write_all(&[n, avg, index as u8, state.street() as u8]).unwrap();
            visits += 1;
            history = mixed::advance_menu_history(mixed::FORMAT_V7, &state, history, &menu, index);
            state.apply(menu.get(index));
        }
    }
    assert_eq!((visits,keys.len()),(VISITS,rows));
    bounds[WORKERS] = visits;
    file.seek(SeekFrom::Start(8)).unwrap();
    for offset in bounds { file.write_all(&offset.to_le_bytes()).unwrap(); }
    file.flush().unwrap();
    println!("60000 legal paths; {visits} visits; {rows} exact fixture keys; 0 training iterations");
}
