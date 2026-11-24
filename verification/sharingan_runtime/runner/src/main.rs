//! Isolated compatibility probe. No training, search, HTTP service, or real weights required.
mod metrics;
mod large;
mod overram;

use abstraction::tables::BucketTables;
use blueprint::compact::{Compact, Mmap};
use cards::Rng;
use iso::HandIndexer;
use nlhe::abstraction::{abstract_actions, ActionList, HistKey};
use nlhe::{Action, Deal, GameConfig, State};
use serde_json::{json, Value};
use std::{fs::File, hint::black_box, io::{self, Read}, path::Path, time::Instant};
#[cfg(windows)]
use blueprint::windows_compat::FileExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

const SEED: u64 = 0x5348_4152_494e_4700;

fn action_json(a: Action) -> Value {
    match a {
        Action::Fold => json!({"kind":"fold"}),
        Action::Check => json!({"kind":"check"}),
        Action::Call => json!({"kind":"call"}),
        Action::RaiseTo(to) => json!({"kind":"raise","to":to}),
    }
}

fn contexts(dir: &Path, policy: Option<&Compact>) -> io::Result<Value> {
    let tables = BucketTables::load(dir)?;
    let indexers = [HandIndexer::new(&[2,3]), HandIndexer::new(&[2,4]), HandIndexer::new(&[2,5])];
    let sizing = runtime_bench::bp::sizing_by_name("medium").expect("upstream medium sizing");
    let cfg = GameConfig::new(6);
    let mut rows = Vec::new();
    for hand in 0..4u64 {
        let seed = SEED + hand;
        let deal = Deal::random(&mut Rng::new(seed));
        let mut state = State::new(&cfg);
        let mut history = HistKey::new();
        let mut ply = 0;
        while !state.is_terminal() && rows.len() < 96 {
            let seat = state.to_act().expect("nonterminal acting seat");
            let street = state.street();
            let board = &deal.board[..street.board_len()];
            let hole = deal.holes[seat];
            let bucket = tables.bucket(hole, board);
            let mut cards = hole.to_vec();
            cards.extend_from_slice(board);
            let bucket_index = if street.idx() == 0 { None } else { Some(indexers[street.idx()-1].index_last(&cards)) };
            let mut actions = ActionList::new();
            abstract_actions(&state, &sizing, &mut actions);
            let passive = if state.legal().can_check { Action::Check } else { Action::Call };
            let action_index = actions.as_slice().iter().position(|&a| a == passive).expect("passive action in abstract menu");
            let hist = history.key();
            let key = blueprint::store::infoset_key(hist, bucket);
            let mut row = json!({
                "hand":hand,"seed":seed,"ply":ply,"seat":seat,"history":hist,
                "bucket":bucket,"key":key,"street":street as u8,"hole":hole,"board":board,
                "bucket_index":bucket_index,"actions":actions.as_slice().iter().copied().map(action_json).collect::<Vec<_>>(),
                "action_index":action_index,"passive_action":action_json(passive)
            });
            if let Some(c) = policy {
                let index = c.find(key);
                let raw = index.map(|i| c.entry(i).to_vec());
                let sentinel = f32::from_bits(0x42f6_e979);
                let mut probabilities = vec![sentinel; actions.len()];
                let found = c.probs(hist, bucket, &mut probabilities);
                let mut mismatch = vec![sentinel; raw.as_ref().map_or(actions.len(), |q| q.len()) + 1];
                let mismatch_found = c.probs(hist, bucket, &mut mismatch);
                row["index"] = json!(index);
                row["raw_q"] = json!(raw);
                row["probs_found"] = json!(found);
                row["probs"] = json!(probabilities);
                row["f32_bits"] = json!(probabilities.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
                row["norm"] = if found { json!(probabilities.iter().map(|&x| x as f64).sum::<f64>()) } else { Value::Null };
                row["mismatch_probs_found"] = json!(mismatch_found);
                row["mismatch_probs_unchanged"] = json!(mismatch.iter().all(|x| x.to_bits() == sentinel.to_bits()));
            }
            rows.push(row);
            history = history.pushed(action_index);
            state.apply(passive);
            ply += 1;
        }
    }
    let mut result = json!({"contexts":rows,"sizing":"medium","players":6,"stack_bb":100,"context_seed_base":SEED});
    if let Some(c) = policy {
        let mut missing_hist = 0xdead_beef_u64;
        while c.lookup(missing_hist, 0).is_some() { missing_hist = missing_hist.wrapping_add(1); }
        let mut out = [123.25f32; 3];
        let found = c.probs(missing_hist, 0, &mut out);
        result["absent_check"] = json!({"history":missing_hist,"bucket":0,"key":blueprint::store::infoset_key(missing_hist,0),"find":c.find(blueprint::store::infoset_key(missing_hist,0)),"probs_found":found,"out_unchanged":out == [123.25;3]});
    }
    Ok(result)
}

fn stage(name: &str, pass: usize, mut samples: Vec<u64>, bytes: u64, address_span: u64, elapsed: std::time::Duration, checksum: u64) -> Value {
    samples.sort_unstable();
    let percentile = |p: usize| samples.get((samples.len().saturating_sub(1) * p + 99) / 100).copied();
    json!({"stage":name,"pass":pass,"operations":samples.len(),"p50_ns":percentile(50),"p95_ns":percentile(95),"p99_ns":percentile(99),"max_ns":samples.last(),"actual_bytes_consumed":bytes,"page_address_span_bytes":address_span,"elapsed_ns":elapsed.as_nanos(),"actual_bytes_per_second":bytes as f64 / elapsed.as_secs_f64().max(1e-12),"checksum":checksum})
}

fn consume(bytes: &[u8]) -> u64 {
    let mut sum = 0u64;
    for chunk in bytes.chunks_exact(8) {
        sum = sum.wrapping_add(u64::from_le_bytes(chunk.try_into().unwrap()));
    }
    for &b in bytes.chunks_exact(8).remainder() { sum = sum.wrapping_add(b as u64); }
    black_box(sum)
}

fn bench(path: &Path) -> io::Result<Value> {
    let file_len = std::fs::metadata(path)?.len();
    if file_len < 4096 { return Err(io::Error::new(io::ErrorKind::InvalidInput,"bench requires at least one 4096-byte page")); }
    let mut memory = vec![metrics::snapshot("before_map")];
    let map = Mmap::open(path)?;
    memory.push(metrics::snapshot("after_map"));
    let mut stages = Vec::new();
    let mut buffer = vec![0u8; 1 << 20];
    for pass in 0..2 {
        let mut file = File::open(path)?;
        let mut remaining = file_len;
        let mut samples = Vec::new();
        let mut checksum = 0u64;
        let begin = Instant::now();
        while remaining > 0 {
            let n = remaining.min(buffer.len() as u64) as usize;
            let op = Instant::now();
            file.read_exact(&mut buffer[..n])?;
            checksum = checksum.wrapping_add(consume(black_box(&buffer[..n])));
            samples.push(op.elapsed().as_nanos() as u64);
            remaining -= n as u64;
        }
        stages.push(stage("sequential_read_1mib",pass,samples,file_len,file_len,begin.elapsed(),checksum));
        memory.push(metrics::snapshot(&format!("after_sequential_{pass}")));
    }
    let pages = file_len / 4096;
    let mut rng = Rng::new(SEED);
    let random_offsets: Vec<u64> = (0..8192).map(|_| (((rng.next_u64() as u128 * pages as u128) >> 64) as u64) * 4096).collect();
    let file = File::open(path)?;
    for pass in 0..2 {
        let mut samples = Vec::with_capacity(random_offsets.len());
        let mut checksum = 0u64;
        let begin = Instant::now();
        for &offset in &random_offsets {
            let op = Instant::now();
            file.read_exact_at(&mut buffer[..4096],offset)?;
            checksum = checksum.wrapping_add(consume(black_box(&buffer[..4096])));
            samples.push(op.elapsed().as_nanos() as u64);
        }
        stages.push(stage("positioned_random_read_4kib",pass,samples,8192*4096,8192*4096,begin.elapsed(),checksum));
    }
    let mut rng = Rng::new(SEED ^ 0x4d4d_4150);
    let mmap_offsets: Vec<usize> = (0..131072).map(|_| ((((rng.next_u64() as u128 * pages as u128) >> 64) as u64) * 4096) as usize).collect();
    for pass in 0..2 {
        let mut samples = Vec::with_capacity(mmap_offsets.len());
        let mut checksum = 0u64;
        let begin = Instant::now();
        for &offset in &mmap_offsets {
            let op = Instant::now();
            checksum = checksum.wrapping_add(black_box(map.bytes()[black_box(offset)]) as u64);
            samples.push(op.elapsed().as_nanos() as u64);
        }
        stages.push(stage("mmap_random_page_one_byte",pass,samples,131072,131072*4096,begin.elapsed(),checksum));
        memory.push(metrics::snapshot(&format!("after_mmap_random_{pass}")));
    }
    for pass in 0..2 {
        let mut samples = Vec::with_capacity(65536);
        let mut checksum = 0u64;
        let begin = Instant::now();
        for _ in 0..65536 {
            let op = Instant::now();
            checksum = checksum.wrapping_add(black_box(map.bytes()[black_box(mmap_offsets[0])]) as u64);
            samples.push(op.elapsed().as_nanos() as u64);
        }
        stages.push(stage("mmap_same_page_one_byte",pass,samples,65536,4096,begin.elapsed(),checksum));
    }
    memory.push(metrics::snapshot("after_touch"));
    drop(map);
    memory.push(metrics::snapshot("after_drop"));
    let compact = Compact::open(path)?;
    memory.push(metrics::snapshot("after_compact_open"));
    let lookup_status;
    if compact.len() >= (1usize << 26) {
        let mut rng = Rng::new(SEED ^ 0x4c4f_4f4b);
        let indices: Vec<usize> = (0..20000).map(|_| ((rng.next_u64() as u128 * compact.len() as u128) >> 64) as usize).collect();
        // Key selection is deliberately outside timed lookup; both passes use identical keys.
        let keys: Vec<u64> = indices.iter().map(|&i| compact.key_at(i)).collect();
        memory.push(metrics::snapshot("after_lookup_key_selection"));
        for pass in 0..2 {
            let mut samples = Vec::with_capacity(keys.len());
            let mut checksum = 0u64;
            let mut bytes = 0u64;
            let begin = Instant::now();
            for &key in &keys {
                let op = Instant::now();
                let index = compact.find(black_box(key)).expect("key_at key must be found");
                let q = compact.entry(index);
                checksum = checksum.wrapping_add(index as u64).wrapping_add(consume(black_box(q)));
                bytes += q.len() as u64;
                samples.push(op.elapsed().as_nanos() as u64);
            }
            stages.push(stage("compact_uniform_row_find_entry",pass,samples,bytes,0,begin.elapsed(),checksum));
            memory.push(metrics::snapshot(&format!("after_compact_lookup_{pass}")));
        }
        lookup_status = "executed";
    } else { lookup_status = "skipped_n_less_than_2_pow_26"; }
    let infosets = compact.len();
    drop(compact);
    memory.push(metrics::snapshot("after_compact_drop"));
    Ok(json!({"file":path.to_string_lossy(),"file_bytes":file_len,"infosets":infosets,"cache_condition":"cache_first_touch_not_disk_cold; sequential reads precede random and mmap probes; no cache purge", "lookup_status":lookup_status,"random_seed":SEED,"mmap_seed":SEED ^ 0x4d4d_4150,"lookup_seed":SEED ^ 0x4c4f_4f4b,"latency_scope":"operation includes reading and checksum; instrumentation and checksum affect timings","memory":memory,"stages":stages}))
}

fn run() -> io::Result<Value> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    match args.first().and_then(|s| s.to_str()) {
        Some("contexts") if args.len() == 2 => contexts(Path::new(&args[1]),None),
        Some("query") if args.len() == 3 => {
            let compact = Compact::open(Path::new(&args[1]))?;
            contexts(Path::new(&args[2]),Some(&compact))
        }
        Some("bench") if args.len() == 2 => bench(Path::new(&args[1])),
        Some("large-generate") if args.len() == 2 => large::generate(Path::new(&args[1])),
        Some("large-probe") if args.len() == 2 => large::probe(Path::new(&args[1])),
        Some("overram-probe") if args.len() == 2 => overram::probe(Path::new(&args[1])),
        _ => Err(io::Error::new(io::ErrorKind::InvalidInput,"usage: contexts BUCKETDIR | query POLICY BUCKETDIR | bench POLICY | large-generate PLANJSON | large-probe PLANJSON | overram-probe PLANJSON")),
    }
}

fn main() {
    match run() {
        Ok(value) => println!("{value}"),
        Err(error) => { println!("{}",json!({"error":error.to_string(),"kind":format!("{:?}",error.kind())})); std::process::exit(1); }
    }
}
