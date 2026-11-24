//! Global-domain, single-thread over-RAM probe; uses upstream Compact unchanged.
use blueprint::compact::Compact;
#[cfg(windows)]
use blueprint::windows_compat::FileExt;
use serde_json::{json, Value};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::{
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
const PAGE: u64 = 4096;
fn bad(s: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s.into())
}
fn number(v: &Value, k: &str) -> io::Result<u64> {
    v[k].as_u64()
        .ok_or_else(|| bad(format!("missing integer {k}")))
}
fn product(a: u64, b: u64) -> io::Result<u64> {
    a.checked_mul(b).ok_or_else(|| bad("overflow"))
}
struct Plan {
    raw: Value,
    path: PathBuf,
    mode: String,
    n: u64,
    groups: u64,
    bits: u32,
    bytes: u64,
    blob: u64,
    off: [u64; 5],
    seed: u64,
}
impl Plan {
    fn read(path: &Path) -> io::Result<Self> {
        let raw: Value = serde_json::from_reader(File::open(path)?)?;
        let mut off = [0; 5];
        let offsets = raw["offsets"]
            .as_array()
            .ok_or_else(|| bad("offsets must be an array"))?;
        if offsets.len() != 5 {
            return Err(bad("need five offsets"));
        }
        for (i, x) in offsets.iter().enumerate() {
            off[i] = x.as_u64().ok_or_else(|| bad("bad offset"))?;
        }
        let p = Self {
            path: PathBuf::from(raw["path"].as_str().ok_or_else(|| bad("missing path"))?),
            mode: raw["mode"].as_str().unwrap_or("").into(),
            n: number(&raw, "n")?,
            groups: number(&raw, "groups")?,
            bits: u32::try_from(number(&raw, "dir_bits")?).map_err(|_| bad("bits overflow"))?,
            bytes: number(&raw, "file_bytes")?,
            blob: number(&raw, "blob_len")?,
            off,
            seed: number(&raw, "seed")?,
            raw,
        };
        if p.n == 0
            || p.n >= (1 << 30)
            || p.n != product(p.groups, 64)?
            || !(1..40).contains(&p.bits)
        {
            return Err(bad("invalid n/groups/dir_bits"));
        }
        let lengths = [
            product((1u64 << p.bits) + 1, 8)?,
            product(p.n, 8)?,
            p.n,
            product(p.groups, 8)?,
            p.blob,
        ];
        for i in 0..5 {
            if p.off[i] < PAGE
                || p.off[i] % PAGE != 0
                || p.off[i].checked_add(lengths[i]).map_or(true, |end| {
                    end > if i == 4 { p.bytes } else { p.off[i + 1] }
                })
            {
                return Err(bad("invalid section bounds/alignment"));
            }
        }
        if p.bytes > usize::MAX as u64 || p.blob < product(p.n, 64)? {
            return Err(bad("invalid file/blob length"));
        }
        Ok(p)
    }
    fn header(&self) -> [u8; 4096] {
        let mut h = [0u8; 4096];
        h[..8].copy_from_slice(b"PLCP1\0\0\0");
        let words = [
            self.n,
            self.bits as u64,
            self.blob,
            self.off[0],
            self.off[1],
            self.off[2],
            self.off[3],
            self.off[4],
            self.n,
            0,
            1,
            0,
            0,
            self.bytes,
        ];
        for (i, w) in words.iter().enumerate() {
            h[(i + 1) * 8..(i + 2) * 8].copy_from_slice(&w.to_le_bytes());
        }
        h
    }
}
// Inclusive upper bounds: 1us bins to10ms, then100us bins to3s, overflow.
struct Histogram {
    bins: Vec<u64>,
    count: u64,
    max: u64,
}
impl Histogram {
    fn new() -> Self {
        Self {
            bins: vec![0; 39902],
            count: 0,
            max: 0,
        }
    }
    fn record(&mut self, ns: u64) {
        let index = if ns <= 10_000_000 {
            ns.saturating_add(999) / 1000
        } else if ns <= 3_000_000_000 {
            10000 + (ns - 10_000_000 + 99999) / 100000
        } else {
            39901
        };
        self.bins[index as usize] += 1;
        self.count += 1;
        self.max = self.max.max(ns);
    }
    fn percentile(&self, pct: u64) -> Value {
        if self.count == 0 {
            return Value::Null;
        }
        let rank = (self.count * pct + 99) / 100;
        let mut seen = 0;
        for (i, &n) in self.bins.iter().enumerate() {
            seen += n;
            if seen >= rank {
                return if i == 39901 {
                    json!(self.max)
                } else if i <= 10000 {
                    json!(i as u64 * 1000)
                } else {
                    json!(10_000_000 + (i as u64 - 10000) * 100000)
                };
            }
        }
        Value::Null
    }
    fn result(&self, elapsed: f64) -> Value {
        json!({"operations":self.count,"actual_entry_bytes_consumed":self.count*64,"p50_ns_upper_bound":self.percentile(50),"p95_ns_upper_bound":self.percentile(95),"p99_ns_upper_bound":self.percentile(99),"max_ns_exact":self.max,"overflow_above_3s_count":self.bins[39901],"bins_counts":self.bins,"bin_schema":{"units":"nanoseconds","counts_length":39902,"index_0":"exactly zero ns","indices_1_through_10000":"inclusive upper bound index*1000; exclusive lower bound (index-1)*1000","indices_10001_through_39900":"inclusive upper bound 10000000+(index-10000)*100000; exclusive lower bound 10000000+(index-10001)*100000","index_39901":"strictly greater than 3000000000; percentile upper bound is max_ns_exact","percentile_rank":"ceil(operations*percent/100), one-based; take first cumulative bin count >= rank; null when operations=0"},"operations_per_wall_second":self.count as f64/elapsed.max(1e-12),"entry_bytes_per_wall_second":(self.count*64) as f64/elapsed.max(1e-12)})
    }
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
struct Permutation {
    next: u64,
    domain: u64,
    half: u32,
    mask: u64,
    seed: u64,
    n: u64,
}
impl Permutation {
    fn new(n: u64, seed: u64) -> Self {
        let bits = (64 - (n - 1).leading_zeros()).max(2);
        let bits = bits + bits % 2;
        Self {
            next: 0,
            domain: 1 << bits,
            half: bits / 2,
            mask: (1 << (bits / 2)) - 1,
            seed,
            n,
        }
    }
    fn permute(&self, v: u64) -> u64 {
        let (mut l, mut r) = (v >> self.half, v & self.mask);
        for round in 0..6 {
            let t = l
                ^ (mix(r ^ self.seed ^ (round as u64).wrapping_mul(0x9e3779b97f4a7c15))
                    & self.mask);
            l = r;
            r = t;
        }
        (l << self.half) | r
    }
}
impl Iterator for Permutation {
    type Item = u64;
    fn next(&mut self) -> Option<u64> {
        while self.next < self.domain {
            let v = self.permute(self.next);
            self.next += 1;
            if v < self.n {
                return Some(v);
            }
        }
        None
    }
}
struct Bitmap {
    bytes: Vec<u8>,
    unique: u64,
}
impl Bitmap {
    fn new(n: u64) -> Self {
        Self {
            bytes: vec![0; ((n + 7) / 8) as usize],
            unique: 0,
        }
    }
    fn insert(&mut self, p: u64) -> bool {
        let b = &mut self.bytes[(p / 8) as usize];
        let mask = 1 << (p % 8);
        if *b & mask != 0 {
            return false;
        }
        *b |= mask;
        self.unique += 1;
        true
    }
}
fn pass2_complete(elapsed: f64, minimum: f64) -> bool {
    elapsed >= minimum
}
fn utc_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}
fn ns(t: Instant) -> u64 {
    t.elapsed().as_nanos().min(u64::MAX as u128) as u64
}
fn q(row: u64) -> [u8; 64] {
    let mut b = [0; 64];
    let mut sum = 0;
    for (i, v) in b[..6].iter_mut().enumerate() {
        *v = ((row >> (i * 5)) & 31) as u8;
        sum += *v;
    }
    b[6] = 255 - sum;
    b
}
fn guard(label: &str) -> io::Result<Value> {
    let m = crate::metrics::snapshot(label);
    if m["physical_available_bytes"]
        .as_u64()
        .map_or(false, |n| n < 4 * 1024 * 1024 * 1024)
    {
        return Err(bad(format!("available RAM below 4GiB: {m}")));
    }
    if m["rss_bytes"]
        .as_u64()
        .map_or(false, |n| n >= 2 * 1024 * 1024 * 1024)
    {
        return Err(bad(format!("RSS reached 2GiB: {m}")));
    }
    Ok(m)
}
fn write_json(path: &Path, v: &Value) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, serde_json::to_vec(v)?)?;
    if path.exists() {
        fs::remove_file(path)?;
    }
    fs::rename(tmp, path)
}
struct Run<'a> {
    p: &'a Plan,
    pass: u64,
    seed: u64,
    start: Instant,
    start_ms: u64,
    progress: Instant,
    checkpoint: Instant,
    compact: Option<Compact>,
    bitmap: Bitmap,
    cycle_bitmap: Bitmap,
    cycle: u64,
    count: u64,
    remaps: u64,
    remap_queries: u64,
    core: Histogram,
    end: Histogram,
    checksum: u64,
    trace_hash: u64,
    page_sum: u64,
    page_xor: u64,
    remap_max_ns: u64,
    initial_map_ns: u64,
    prefix: String,
    progress_file: File,
    domain_bucket_query_counts: Vec<u64>,
    domain_bucket_unique_counts: Vec<u64>,
    order: Option<BufWriter<File>>,
}
impl<'a> Run<'a> {
    fn new(p: &'a Plan, pass: u64, seed: u64, prefix: &str) -> io::Result<Self> {
        guard("before_overram_stage")?;
        let start = Instant::now();
        let start_ms = utc_ms();
        let t = Instant::now();
        let compact = Compact::open(&p.path)?;
        let initial_map_ns = ns(t);
        let progress_file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(format!("{prefix}.progress.jsonl"))?;
        let r = Self {
            p,
            pass,
            seed,
            start,
            start_ms,
            progress: Instant::now(),
            checkpoint: Instant::now(),
            compact: Some(compact),
            bitmap: Bitmap::new(p.groups),
            cycle_bitmap: Bitmap::new(p.groups),
            cycle: 0,
            count: 0,
            remaps: 0,
            remap_queries: p.raw["remap_queries"].as_u64().unwrap_or(8192).max(1),
            core: Histogram::new(),
            end: Histogram::new(),
            checksum: 0,
            trace_hash: 0xcbf29ce484222325,
            page_sum: 0,
            page_xor: 0,
            remap_max_ns: 0,
            initial_map_ns,
            prefix: prefix.into(),
            progress_file,
            domain_bucket_query_counts: vec![0; 64],
            domain_bucket_unique_counts: vec![0; 64],
            order: if pass == 1 {
                Some(BufWriter::with_capacity(
                    65536,
                    File::create(format!("{prefix}.pass1.order.u32le"))?,
                ))
            } else {
                None
            },
        };
        eprintln!(
            "{}",
            json!({"event":"overram_stage_start","pass":pass,"seed":seed,"stage_start_unix_ms":start_ms,"pid":std::process::id()})
        );
        Ok(r)
    }
    fn checkpoint(&self) -> io::Result<()> {
        let path = format!("{}.pass{}.bitmap", self.prefix, self.pass);
        let tmp = format!("{path}.tmp");
        fs::write(&tmp, &self.bitmap.bytes)?;
        if Path::new(&path).exists() {
            fs::remove_file(&path)?;
        }
        fs::rename(tmp, path)?;
        Ok(())
    }
    fn brief(&self) -> Value {
        json!({"event":"overram_progress","pid":std::process::id(),"pass":self.pass,"seed":self.seed,"stage_start_unix_ms":self.start_ms,"utc_unix_ms":utc_ms(),"elapsed_ns":ns(self.start),"queries":self.count,"unique_pages":self.bitmap.unique,"global_pages":self.p.groups,"domain_bucket_query_counts":self.domain_bucket_query_counts,"domain_bucket_unique_counts":self.domain_bucket_unique_counts,"cycle":self.cycle,"cycle_unique_pages":self.cycle_bitmap.unique,"remap_count":self.remaps,"trace_hash":self.trace_hash,"page_sum":self.page_sum,"page_xor":self.page_xor,"checksum":self.checksum})
    }
    fn query(&mut self, page: u64) -> io::Result<()> {
        let end_start = Instant::now();
        let previous = self.count;
        let result = self.query_inner(page);
        if self.count > previous {
            self.end.record(ns(end_start));
        }
        result
    }
    fn query_inner(&mut self, page: u64) -> io::Result<()> {
        if self.count > 0 && self.count % self.remap_queries == 0 {
            let t = Instant::now();
            drop(self.compact.take());
            self.compact = Some(Compact::open(&self.p.path)?);
            self.remap_max_ns = self.remap_max_ns.max(ns(t));
            self.remaps += 1;
        }
        if self.count % 128 == 0 {
            guard("overram_query_guard")?;
        }
        let row = page * 64;
        let expected = q(row);
        let t = Instant::now();
        let c = self.compact.as_ref().unwrap();
        let found = c
            .find(std::hint::black_box((row << 34) | 1))
            .ok_or_else(|| bad(format!("missing row {row}")))?;
        let bytes = c.entry(found);
        if found as u64 != row || bytes.len() != 64 {
            return Err(bad(format!("Compact index/length mismatch {row}")));
        }
        let mut mismatch = 0u8;
        let mut sum = 0u64;
        for i in 0..64 {
            let b = std::hint::black_box(bytes[i]);
            mismatch |= b ^ expected[i];
            sum = sum.wrapping_add(b as u64);
        }
        if mismatch != 0 {
            return Err(bad(format!("Compact probability mismatch {row}")));
        }
        self.core.record(ns(t));
        if !self.cycle_bitmap.insert(page) {
            return Err(bad("duplicate page within global cycle"));
        }
        let bucket = (page * 64 / self.p.groups) as usize;
        self.domain_bucket_query_counts[bucket] += 1;
        if self.bitmap.insert(page) {
            self.domain_bucket_unique_counts[bucket] += 1;
        }
        if let Some(order) = self.order.as_mut() {
            order.write_all(&(page as u32).to_le_bytes())?;
        }
        self.count += 1;
        self.checksum = self.checksum.wrapping_add(sum);
        self.page_sum = self.page_sum.wrapping_add(page);
        self.page_xor ^= page;
        self.trace_hash = (self.trace_hash ^ page).wrapping_mul(0x100000001b3);
        if self.count % 8192 == 0 || self.progress.elapsed().as_secs() >= 1 {
            let mut v = self.brief();
            v["memory"] = guard("overram_progress")?;
            eprintln!("{v}");
            writeln!(self.progress_file, "{v}")?;
            self.progress_file.flush()?;
            if let Some(order) = self.order.as_mut() {
                order.flush()?;
            }
            write_json(Path::new(&format!("{}.progress.json", self.prefix)), &v)?;
            self.progress = Instant::now();
        }
        if self.checkpoint.elapsed().as_secs() >= 60 {
            self.checkpoint()?;
            self.checkpoint = Instant::now();
        }
        Ok(())
    }
    fn finish(mut self, status: &str, error: Option<String>) -> Value {
        drop(self.compact.take());
        let order_save_error = self
            .order
            .as_mut()
            .and_then(|o| o.flush().err())
            .map(|e| e.to_string());
        drop(self.order.take());
        let save = self.checkpoint().err().map(|e| e.to_string());
        let end_ms = utc_ms();
        let elapsed = self.start.elapsed().as_secs_f64();
        let memory = crate::metrics::snapshot("after_overram_drop");
        let mut result = json!({"stage":format!("overram_global_pass{}",self.pass),"pass":self.pass,"seed":self.seed,"status":status,"error":error,"bitmap_write_error":save,"order_write_error":order_save_error,"ordered_pages_u32le_path":if self.pass==1{Some(format!("{}.pass1.order.u32le",self.prefix))}else{None},"expected_page_sum_one_cycle":self.p.groups*(self.p.groups-1)/2,"expected_checksum_one_cycle":self.p.groups*255,"pid":std::process::id(),"stage_start_unix_ms":self.start_ms,"stage_end_unix_ms":end_ms,"elapsed_seconds":elapsed,"compact_find_calls":self.count,"compact_entry_calls":self.count,"queries":self.count,"unique_pages":self.bitmap.unique,"expected_unique_pages":self.p.groups,"full_global_coverage":self.bitmap.unique==self.p.groups,"bitmap_popcount":self.bitmap.bytes.iter().map(|x|x.count_ones()as u64).sum::<u64>(),"bitmap_path":format!("{}.pass{}.bitmap",self.prefix,self.pass),"bitmap_bytes":self.bitmap.bytes.len(),"bitmap_bit_convention":"bit page%8 in byte page/8; little bit order; only verified successful queries inserted","completed_global_cycles":self.count/self.p.groups,"current_cycle":self.cycle,"current_cycle_unique_pages":self.cycle_bitmap.unique,"trace_hash_fnv1a_pages":self.trace_hash,"page_sum":self.page_sum,"page_xor":self.page_xor,"checksum_all_64_bytes":self.checksum,"compact":self.core.result(elapsed),"query_end_to_end":self.end.result(elapsed),"total_query_throughput_per_second":self.count as f64/elapsed.max(1e-12),"remap_count":self.remaps,"remap_queries":self.remap_queries,"max_remap_ns":self.remap_max_ns,"initial_map_open_ns":self.initial_map_ns,"memory_after_drop":memory});
        result["domain_bucket_query_counts"] = json!(self.domain_bucket_query_counts);
        result["domain_bucket_unique_counts"] = json!(self.domain_bucket_unique_counts);
        result["domain_bucket_rule"] =
            json!("floor(page*64/global_pages), 64 equal global address ranges");
        result
    }
}
pub fn probe(path: &Path) -> io::Result<Value> {
    let p = Plan::read(path)?;
    let deadline = number(&p.raw, "hard_deadline_unix_ms")?;
    let minimum = p.raw["pass2_min_seconds"].as_f64().unwrap_or(1800.);
    let tiny = p.raw["tiny_test"].as_bool().unwrap_or(false);
    if !minimum.is_finite() || minimum < 0. || (!tiny && minimum < 1800.) {
        return Err(bad(
            "pass2_min_seconds must be >=1800 unless tiny_test=true",
        ));
    }
    if tiny && p.bytes >= 64 * 1024 * 1024 {
        return Err(bad("tiny_test requires file under 64MiB"));
    }
    if p.mode != "pressure" || p.blob != product(p.n, 64)? {
        return Err(bad("requires dense pressure layout"));
    }
    let prefix = p.raw["output_bitmap_prefix"]
        .as_str()
        .ok_or_else(|| bad("output_bitmap_prefix missing"))?;
    let second = p.raw["pass2_seed"]
        .as_u64()
        .unwrap_or(p.seed ^ 0x5041535354574f);
    if second == p.seed {
        return Err(bad("pass2_seed must differ"));
    }
    let file = File::open(&p.path)?;
    if file.metadata()?.len() != p.bytes {
        return Err(bad("file length differs from plan"));
    }
    let mut h = [0; 4096];
    file.read_exact_at(&mut h, 0)?;
    if h[..72] != p.header()[..72] || h[112..120] != p.header()[112..120] {
        return Err(bad("header differs from plan"));
    }
    let start_ms = utc_ms();
    let mut stages = Vec::new();
    let mut overall = "complete";
    for (pass, seed) in [(1, p.seed), (2, second)] {
        if utc_ms() >= deadline {
            overall = "deadline";
            break;
        }
        let mut r = match Run::new(&p, pass, seed, prefix) {
            Ok(r) => r,
            Err(e) => {
                overall = "error";
                stages
                    .push(json!({"pass":pass,"status":"error","error":e.to_string(),"queries":0}));
                break;
            }
        };
        let mut permutation = Permutation::new(p.groups, seed);
        let mut status = "complete";
        let mut error = None;
        loop {
            if utc_ms() >= deadline {
                status = "deadline";
                break;
            }
            if pass == 2 && pass2_complete(r.start.elapsed().as_secs_f64(), minimum) {
                break;
            }
            let page = match permutation.next() {
                Some(v) => v,
                None => {
                    if pass == 1 {
                        break;
                    }
                    r.cycle += 1;
                    r.cycle_bitmap = Bitmap::new(p.groups);
                    permutation = Permutation::new(p.groups, seed);
                    continue;
                }
            };
            if let Err(e) = r.query(page) {
                status = "error";
                error = Some(e.to_string());
                break;
            }
        }
        let summary = r.finish(status, error);
        eprintln!(
            "{}",
            json!({"event":"overram_stage_end","pass":pass,"status":status,"utc_unix_ms":utc_ms()})
        );
        stages.push(summary);
        let partial = json!({"status":status,"stages":stages,"pid":std::process::id(),"start_unix_ms":start_ms,"hard_deadline_unix_ms":deadline});
        write_json(Path::new(&format!("{prefix}.summary.json")), &partial)?;
        if status != "complete" {
            overall = status;
            break;
        }
    }
    let result = json!({"status":overall,"stages":stages,"pid":std::process::id(),"file":p.path,"file_bytes":p.bytes,"global_pages":p.groups,"rows":p.n,"start_unix_ms":start_ms,"end_unix_ms":utc_ms(),"hard_deadline_unix_ms":deadline,"pass2_min_seconds":minimum,"primary_threads":1,"row_within_page":0,"permutation":"six-round seeded balanced Feistel over next even-bit power of two, reject outputs outside global page domain; each cycle visits all pages once","cache_condition":"no cache advice, purge or prewarm; default upstream Compact mapping unchanged","latency_scope":"compact=find+entry+all64-byte verification; end-to-end additionally includes remap, guard, bitmap, hashes, progress and checkpoint I/O; throughput includes initial mapping and final bitmap persistence"});
    write_json(Path::new(&format!("{prefix}.summary.json")), &result)?;
    Ok(result)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn permutation_covers_non_power_of_two_once() {
        for n in [1, 3, 17, 130, 10003] {
            let order: Vec<_> = Permutation::new(n, 42).collect();
            let mut sorted = order.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..n).collect::<Vec<_>>());
        }
    }
    #[test]
    fn different_seeds_change_global_order() {
        assert_ne!(
            Permutation::new(10003, 42).collect::<Vec<_>>(),
            Permutation::new(10003, 43).collect::<Vec<_>>()
        );
    }
    #[test]
    fn second_pass_duration_requires_1800_seconds_but_accepts_global_prefix() {
        assert!(!pass2_complete(1799.9, 1800.));
        assert!(pass2_complete(1801., 1800.));
        assert!(pass2_complete(1800., 1800.));
    }
    #[test]
    fn partial_prefix_bitmap_proves_only_successful_unique_queries() {
        let mut b = Bitmap::new(10003);
        for p in Permutation::new(10003, 42).take(913) {
            assert!(b.insert(p));
        }
        assert_eq!(b.unique, 913);
        let first = Permutation::new(10003, 42).next().unwrap();
        assert!(!b.insert(first));
        assert_eq!(b.unique, 913);
        assert_eq!(
            b.bytes.iter().map(|v| v.count_ones() as u64).sum::<u64>(),
            913
        );
    }
}
