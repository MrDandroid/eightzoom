//! Real upstream Compact queries only. No fallback, training, search, or network.
use abstraction::tables::BucketTables;
use blueprint::compact::Compact;
use cards::Rng;
use nlhe::abstraction::{abstract_actions, ActionList, HistKey};
use nlhe::{Action, Deal, GameConfig, State};
use runtime_bench::policy::Dist;
use serde_json::{json, Value};
use std::time::Instant;
use std::{
    fs::File,
    io::{self, BufRead, Read, Seek, SeekFrom, Write},
    path::Path,
};
const SEED: u64 = 0x5348_4152_494e_4700;
fn bad(s: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s.into())
}
fn emit(v: Value) -> io::Result<()> {
    println!("{v}");
    io::stdout().flush()
}
fn action_json(a: Action) -> Value {
    match a {
        Action::Fold => json!({"kind":"fold"}),
        Action::Check => json!({"kind":"check"}),
        Action::Call => json!({"kind":"call"}),
        Action::RaiseTo(to) => json!({"kind":"raise","to":to}),
    }
}
fn action_from_json(a: &Value) -> io::Result<Action> {
    match a["kind"].as_str() {
        Some("fold") => Ok(Action::Fold),
        Some("check") => Ok(Action::Check),
        Some("call") => Ok(Action::Call),
        Some("raise") => Ok(Action::RaiseTo(
            a["to"]
                .as_i64()
                .and_then(|x| i32::try_from(x).ok())
                .ok_or_else(|| bad("invalid raise"))?,
        )),
        _ => Err(bad("invalid concrete action")),
    }
}
fn actual_distribution(menu: &Value, weights: &[f32]) -> io::Result<Dist> {
    let acts = menu.as_array().ok_or_else(|| bad("invalid action menu"))?;
    if acts.is_empty()
        || acts.len() != weights.len()
        || weights.iter().any(|x| !x.is_finite() || *x < 0.0)
        || weights.iter().map(|&x| x as f64).sum::<f64>() <= 0.0
    {
        return Err(bad("invalid actual distribution; no fallback"));
    }
    let mut d = Dist::new();
    for (a, &weight) in acts.iter().zip(weights) {
        d.push(action_from_json(a)?, weight);
    }
    Ok(d)
}
fn covered(ranges: &[(u64, u64)], start: u64, len: u64) -> bool {
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let mut cursor = start;
    for &(a, b) in ranges {
        if a > cursor {
            break;
        }
        if b > cursor {
            cursor = b;
        }
        if cursor >= end {
            return true;
        }
    }
    len == 0
}
fn validate_distribution(q: &[u8], n: usize) -> io::Result<()> {
    if n == 0 || q.len() != n {
        return Err(bad("action_count_mismatch"));
    }
    if q.iter().map(|&x| x as usize).sum::<usize>() != 255 {
        return Err(bad("invalid_probability_sum"));
    }
    Ok(())
}
struct Guard {
    file: File,
    ranges: Vec<(u64, u64)>,
}
impl Guard {
    fn read(&mut self, off: u64, len: u64) -> io::Result<Vec<u8>> {
        if !covered(&self.ranges, off, len) {
            return Err(bad(format!("unhydrated_range:{off}:{}", off + len)));
        }
        let mut bytes = vec![0u8; usize::try_from(len).map_err(|_| bad("range too large"))?];
        self.file.seek(SeekFrom::Start(off))?;
        self.file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
    fn u64(&mut self, off: u64) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.read(off, 8)?.try_into().unwrap()))
    }
}
struct Proof {
    index: Option<usize>,
    q: Vec<u8>,
    offsets: Value,
}
fn prove(path: &Path, ranges: &[(u64, u64)], key: u64) -> io::Result<Proof> {
    let mut g = Guard {
        file: File::open(path)?,
        ranges: ranges.to_vec(),
    };
    let h = g.read(0, 4096)?;
    if &h[..8] != b"PLCP1\0\0\0" {
        return Err(bad("bad PLCP1 header"));
    }
    let u = |i: usize| u64::from_le_bytes(h[i * 8..i * 8 + 8].try_into().unwrap());
    let n = u(1);
    let d = u(2);
    let off = [u(4), u(5), u(6), u(7), u(8)];
    let size = g.file.metadata()?.len();
    if d == 0 || d >= 40 || u(14) != size || off.iter().any(|x| x % 4096 != 0) {
        return Err(bad("invalid header"));
    }
    let b = key >> (64 - d);
    let lo = g.u64(off[0] + b * 8)?;
    let hi = g.u64(off[0] + (b + 1) * 8)?;
    if lo > hi || hi > n || (hi - lo) > 1_000_000 {
        return Err(bad("invalid directory interval"));
    }
    // Cover the ENTIRE candidate span: std binary_search uses branch-independent probes.
    let keys = g.read(off[1] + lo * 8, (hi - lo) * 8)?;
    let vals: Vec<u64> = keys
        .chunks_exact(8)
        .map(|x| u64::from_le_bytes(x.try_into().unwrap()))
        .collect();
    let Ok(local) = vals.binary_search(&key) else {
        return Ok(Proof {
            index: None,
            q: vec![],
            offsets: json!({"directory":off[0]+b*8,"key_start":off[1]+lo*8,"key_end":off[1]+hi*8}),
        });
    };
    let index = lo + local as u64;
    let block = index / 64;
    let na = g.read(off[2] + block * 64, index - block * 64 + 1)?;
    let base = g.u64(off[3] + block * 8)?;
    let rel = base + na[..na.len() - 1].iter().map(|&x| x as u64).sum::<u64>();
    let len = *na.last().unwrap() as u64;
    if len == 0 || len > 24 || rel + len > u(3) {
        return Err(bad("invalid policy entry"));
    }
    let q = g.read(off[4] + rel, len)?;
    Ok(Proof {
        index: Some(index as usize),
        q,
        offsets: json!({"directory":off[0]+b*8,"key_start":off[1]+lo*8,"key_end":off[1]+hi*8,"key":off[1]+index*8,"na_start":off[2]+block*64,"na_end":off[2]+index+1,"base":off[3]+block*8,"blob_start":off[4]+rel,"blob_end":off[4]+rel+len}),
    })
}
fn ack() -> io::Result<Vec<(u64, u64)>> {
    let mut line = String::new();
    io::stdin().lock().read_line(&mut line)?;
    let v: Value = serde_json::from_str(&line).map_err(|e| bad(e.to_string()))?;
    if v["ready"] != true {
        return Err(bad("hydration not ready"));
    }
    let mut ranges = Vec::new();
    for r in v["ranges"]
        .as_array()
        .ok_or_else(|| bad("verified ranges required"))?
    {
        let a = r[0].as_u64().ok_or_else(|| bad("invalid range"))?;
        let b = r[1].as_u64().ok_or_else(|| bad("invalid range"))?;
        if a >= b {
            return Err(bad("empty hydration range"));
        }
        ranges.push((a, b));
    }
    ranges.sort_unstable();
    Ok(ranges)
}
fn visible_context(
    state: &State,
    deal: &Deal,
    hist: HistKey,
    public: &[Value],
    hand: usize,
    ply: usize,
    bucket: u32,
) -> Value {
    let seat = state.to_act().unwrap();
    let street = state.street();
    let sizing = runtime_bench::bp::sizing_by_name("medium").unwrap();
    let mut menu = ActionList::new();
    abstract_actions(state, &sizing, &mut menu);
    json!({"id":format!("{hand}:{ply}"),"hand":hand,"ply":ply,"seat":seat,"street":street as u8,
        "hole":deal.holes[seat],"board":&deal.board[..street.board_len()],"history":hist.key(),"bucket":bucket,
        "key":blueprint::store::infoset_key(hist.key(),bucket),"actions":menu.as_slice().iter().copied().map(action_json).collect::<Vec<_>>(),
        "public_history":public,"pot":state.pot(),"stacks":(0..6).map(|s|state.stack(s)).collect::<Vec<_>>(),
        "street_bets":(0..6).map(|s|state.street_bet(s)).collect::<Vec<_>>(),"folded":(0..6).map(|s|state.is_folded(s)).collect::<Vec<_>>()})
}
struct Hand {
    id: usize,
    deal: Deal,
    state: State,
    hist: HistKey,
    public: Vec<Value>,
    ply: usize,
    done: bool,
}
impl Hand {
    fn new(id: usize) -> Self {
        Self {
            id,
            deal: Deal::random(&mut Rng::new(SEED + id as u64)),
            state: State::new(&GameConfig::new(6)),
            hist: HistKey::new(),
            public: vec![],
            ply: 0,
            done: false,
        }
    }
    fn row(&self, t: &BucketTables) -> Value {
        let seat = self.state.to_act().unwrap();
        let bucket = t.bucket(
            self.deal.holes[seat],
            &self.deal.board[..self.state.street().board_len()],
        );
        visible_context(
            &self.state,
            &self.deal,
            self.hist,
            &self.public,
            self.id,
            self.ply,
            bucket,
        )
    }
    fn apply(&mut self, index: usize) -> io::Result<()> {
        let sizing = runtime_bench::bp::sizing_by_name("medium").unwrap();
        let mut menu = ActionList::new();
        abstract_actions(&self.state, &sizing, &mut menu);
        if index >= menu.len() || self.ply >= 512 {
            return Err(bad("invalid action index or exceeded ply limit"));
        }
        let action = menu.get(index);
        self.public.push(json!({"seat":self.state.to_act(),"street":self.state.street() as u8,"index":index,"action":action_json(action)}));
        self.hist = self.hist.pushed(index);
        self.state.apply(action);
        self.ply += 1;
        let total: i32 = (0..6)
            .map(|s| self.state.stack(s) + self.state.contributed(s))
            .sum();
        if total != 60_000 {
            return Err(bad("chip conservation violated"));
        }
        Ok(())
    }
}
fn passive_contexts(t: &BucketTables, count: usize) -> io::Result<Vec<Value>> {
    let mut rows = vec![];
    for id in 0..count {
        let mut h = Hand::new(id);
        while !h.state.is_terminal() {
            let row = h.row(t);
            let passive = if h.state.legal().can_check {
                "check"
            } else {
                "call"
            };
            let index = row["actions"]
                .as_array()
                .unwrap()
                .iter()
                .position(|a| a["kind"] == passive)
                .ok_or_else(|| bad("passive action missing"))?;
            rows.push(row);
            h.apply(index)?;
        }
    }
    Ok(rows)
}
fn query_batch(path: &Path, rows: &[Value], mode: &str) -> io::Result<Vec<Value>> {
    emit(json!({"event":"requests","mode":mode,"requests":rows}))?;
    let ranges = ack()?;
    let batch_begin = Instant::now();
    let proof_begin = Instant::now();
    // Verify ALL accesses before allowing the unchanged Compact to see this sparse file.
    let proofs: Vec<Proof> = rows
        .iter()
        .map(|r| prove(path, &ranges, r["key"].as_u64().unwrap()))
        .collect::<io::Result<_>>()?;
    let proof_ns = proof_begin.elapsed().as_nanos();
    let map_begin = Instant::now();
    let compact = Compact::open(path)?;
    let map_open_ns = map_begin.elapsed().as_nanos();
    let mut results = vec![];
    for (row, p) in rows.iter().zip(proofs) {
        let key = row["key"].as_u64().unwrap();
        let find_begin = Instant::now();
        let found_index = compact.find(key);
        let native_find_ns = find_begin.elapsed().as_nanos();
        if found_index != p.index {
            return Err(bad("reference/native index disagreement"));
        }
        let mut out = row.clone();
        out["event"] = json!("result");
        out["offsets"] = p.offsets;
        out["index"] = json!(p.index);
        out["native_find_ns"] = json!(native_find_ns);
        out["batch_access_proof_ns"] = json!(proof_ns);
        out["batch_map_open_ns"] = json!(map_open_ns);
        if let Some(i) = p.index {
            let q = compact.entry(i);
            if q != p.q {
                return Err(bad("raw entry mismatch"));
            }
            out["raw_q"] = json!(q);
            let n = row["actions"].as_array().unwrap().len();
            match validate_distribution(q, n) {
                Err(e) => {
                    out["status"] = json!(e.to_string());
                }
                Ok(()) => {
                    let mut probs = vec![f32::NAN; n];
                    let probs_begin = Instant::now();
                    if !compact.probs(
                        row["history"].as_u64().unwrap(),
                        row["bucket"].as_u64().unwrap() as u32,
                        &mut probs,
                    ) {
                        return Err(bad("native probs failed"));
                    }
                    out["native_probs_ns"] = json!(probs_begin.elapsed().as_nanos());
                    let dist = actual_distribution(&row["actions"], &probs)?;
                    out["final_normalized_action_probs"] =
                        json!((0..dist.len()).map(|i| dist.prob(i)).collect::<Vec<_>>());
                    out["final_concrete_actions"] = json!(dist
                        .actions()
                        .iter()
                        .copied()
                        .map(action_json)
                        .collect::<Vec<_>>());
                    let sum: f64 = probs.iter().map(|&x| x as f64).sum();
                    if probs.iter().any(|x| !x.is_finite() || *x < 0.0) || (sum - 1.0).abs() > 1e-6
                    {
                        return Err(bad("native probability validation failed"));
                    }
                    out["status"] = json!("found");
                    out["probs"] = json!(probs);
                    out["norm"] = json!(sum);
                    out["f32_bits"] = json!(probs.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
                    let mut mismatch = vec![123.25f32; n + 1];
                    out["mismatch_rejected_unchanged"] = json!(
                        !compact.probs(
                            row["history"].as_u64().unwrap(),
                            row["bucket"].as_u64().unwrap() as u32,
                            &mut mismatch
                        ) && mismatch.iter().all(|&x| x == 123.25)
                    );
                }
            }
        } else {
            let mut sentinel = vec![123.25f32; row["actions"].as_array().unwrap().len()];
            let found = compact.probs(
                row["history"].as_u64().unwrap(),
                row["bucket"].as_u64().unwrap() as u32,
                &mut sentinel,
            );
            if found || sentinel.iter().any(|&x| x != 123.25) {
                return Err(bad("missing record changed output"));
            }
            out["status"] = json!("missing");
            out["missing_rejected_unchanged"] = json!(true);
        }
        results.push(out);
    }
    drop(compact);
    let batch_window_ns = batch_begin.elapsed().as_nanos();
    for result in &mut results {
        result["batch_native_window_ns"] = json!(batch_window_ns);
    }
    Ok(results)
}
fn drive(path: &Path, t: &BucketTables, count: usize, batch: usize) -> io::Result<()> {
    let mut hands: Vec<Hand> = (0..count).map(Hand::new).collect();
    let mut rng = Rng::new(SEED ^ 0x5341_4d50_4c45);
    let (mut completed, mut aborted, mut decisions) = (0usize, 0usize, 0usize);
    loop {
        let ids: Vec<usize> = hands
            .iter()
            .enumerate()
            .filter(|(_, h)| !h.done)
            .take(batch)
            .map(|(i, _)| i)
            .collect();
        if ids.is_empty() {
            break;
        }
        let rows: Vec<Value> = ids.iter().map(|&i| hands[i].row(t)).collect();
        let results = query_batch(path, &rows, "drive")?;
        for (i, mut result) in ids.into_iter().zip(results) {
            let h = &mut hands[i];
            decisions += 1;
            if result["status"] != "found" {
                h.done = true;
                aborted += 1;
                emit(result)?;
                emit(
                    json!({"event":"aborted","hand":h.id,"reason":"missing_or_invalid_actual_record","ply":h.ply,"substitution":false}),
                )?;
                continue;
            }
            let weights: Vec<f32> = result["probs"]
                .as_array()
                .ok_or_else(|| bad("missing upstream weights"))?
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let dist = actual_distribution(&result["actions"], &weights)?;
            let uniform = rng.f64();
            let sampled_index = dist.sample(uniform);
            let concrete = dist.action(sampled_index);
            let a = result["actions"]
                .as_array()
                .unwrap()
                .iter()
                .position(|v| action_from_json(v).ok() == Some(concrete))
                .ok_or_else(|| bad("concrete action absent from original menu"))?;
            result["sample_uniform"] = json!(uniform);
            result["sampled_dist_index"] = json!(sampled_index);
            result["selected_index"] = json!(a);
            result["selected_action"] = action_json(concrete);
            emit(result)?;
            h.apply(a)?;
            if h.state.is_terminal() {
                let payoffs = h.state.payoffs(&h.deal);
                if payoffs.iter().sum::<i32>() != 0 {
                    return Err(bad("settlement not zero sum"));
                }
                let final_chips: Vec<i32> = (0..6).map(|s| 10_000 + payoffs[s]).collect();
                if final_chips.iter().any(|&x| x < 0) || final_chips.iter().sum::<i32>() != 60_000 {
                    return Err(bad("invalid settlement"));
                }
                h.done = true;
                completed += 1;
                emit(
                    json!({"event":"settlement","hand":h.id,"actions":h.ply,"showdown":h.state.showdown(),"payoffs":&payoffs[..6],"final_chips":final_chips,"sum_payoffs":0,"sum_final_chips":60_000,"public_history":h.public}),
                )?;
            }
        }
    }
    emit(
        json!({"event":"summary","mode":"drive","attempted":count,"completed":completed,"aborted":aborted,"decisions":decisions,"players":6,"stack":10_000,"small_blind":50,"big_blind":100,"ante":0,"straddle":0,"rake":0,"sizing":"medium","policy":"actual_upstream_Compact_only","fallback_actions":0,"context_seed_base":SEED}),
    )
}
fn run() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("");
    match cmd {
        "contexts" if args.len()>=2=> {let t=BucketTables::load(Path::new(&args[1]))?;let count=args.get(2).and_then(|s|s.parse().ok()).unwrap_or(8);emit(json!({"contexts":passive_contexts(&t,count)?,"players":6,"sizing":"medium","context_seed_base":SEED}))},
        "query"|"drive" if args.len()>=3=> {let path=Path::new(&args[1]);let t=BucketTables::load(Path::new(&args[2]))?;
            if cmd=="drive" {let count=args.get(3).and_then(|s|s.parse().ok()).unwrap_or(200);let batch=args.get(4).and_then(|s|s.parse().ok()).unwrap_or(32usize);if count==0||batch==0 {return Err(bad("zero hands or batch"));} drive(path,&t,count,batch)}
            else {let count=args.get(3).and_then(|s|s.parse().ok()).unwrap_or(8);let rows=passive_contexts(&t,count)?;let results=query_batch(path,&rows,"query")?;let found=results.iter().filter(|r|r["status"]=="found").count();for r in results {emit(r)?;}emit(json!({"event":"summary","mode":"query","total":rows.len(),"found":found,"missing_or_invalid":rows.len()-found}))}
        },
        _=>Err(bad("usage: contexts BUCKETDIR [hands=8] | query POLICY BUCKETDIR [hands=8] | drive POLICY BUCKETDIR [hands=200] [batch=32]"))
    }
}
fn main() {
    if let Err(e) = run() {
        let _ = emit(json!({"event":"error","error":e.to_string()}));
        std::process::exit(1);
    }
}
#[cfg(test)]
#[path = "tests.rs"]
mod tests;
