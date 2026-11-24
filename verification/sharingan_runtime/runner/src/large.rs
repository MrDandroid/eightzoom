//! Native V2 synthetic address/pressure probe. This is experimental verification tooling.
//! No cache advice, cache purge, training, policy search, or production algorithm changes.
use blueprint::compact::{Compact, Mmap};
#[cfg(windows)]
use blueprint::windows_compat::FileExt;
use serde_json::{json, Value};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::{
    fs::{File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
    time::Instant,
};

const PAGE: u64 = 4096;
const BUFFER: usize = 8 * 1024 * 1024;
const DENSE_SYNC_INTERVAL: u64 = 64 * 1024 * 1024;
const REMAP: u64 = 8192;
fn bad(s: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s.into())
}
fn number(v: &Value, k: &str) -> io::Result<u64> {
    v[k].as_u64()
        .ok_or_else(|| bad(format!("missing integer {k}")))
}
fn product(a: u64, b: u64) -> io::Result<u64> {
    a.checked_mul(b).ok_or_else(|| bad("integer overflow"))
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
fn q(row: u64) -> [u8; 64] {
    let mut out = [0; 64];
    let mut sum = 0;
    for (i, b) in out[..6].iter_mut().enumerate() {
        *b = ((row >> (5 * i)) & 31) as u8;
        sum += *b;
    }
    out[6] = 255 - sum;
    out
}
fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
fn guard(label: &str) -> io::Result<Value> {
    let m = crate::metrics::snapshot(label);
    if m["physical_available_bytes"]
        .as_u64()
        .map_or(false, |x| x < 4 * 1024 * 1024 * 1024)
    {
        return Err(bad(format!("available RAM below 4GiB: {m}")));
    }
    if m["rss_bytes"]
        .as_u64()
        .map_or(false, |x| x >= 2 * 1024 * 1024 * 1024)
    {
        return Err(bad(format!("RSS reached 2GiB: {m}")));
    }
    Ok(m)
}
struct DenseWriter {
    file: File,
    pos: u64,
    last: u64,
    start: Instant,
    buffer: Vec<u8>,
    periodic_sync_count: u64,
}
impl DenseWriter {
    fn write(&mut self, n: usize) -> io::Result<()> {
        let mut written = 0;
        while written < n {
            let take = (n - written).min((DENSE_SYNC_INTERVAL - (self.pos - self.last)) as usize);
            self.file.write_all(&self.buffer[written..written + take])?;
            written += take;
            self.pos += take as u64;
            if self.pos - self.last == DENSE_SYNC_INTERVAL {
                // Flush only this fixture's dirty writes before checking memory and reporting.
                // This changes neither mapping advice nor the system cache policy.
                self.file.sync_data()?;
                self.periodic_sync_count += 1;
                self.last = self.pos;
                eprintln!(
                    "{}",
                    json!({"event":"generate_progress","bytes_written":self.pos,"periodic_sync_count":self.periodic_sync_count,"sync_interval_bytes":DENSE_SYNC_INTERVAL,"elapsed_ns":self.start.elapsed().as_nanos(),"memory":guard("generate")?})
                );
            }
        }
        Ok(())
    }
    fn padding(&mut self, until: u64) -> io::Result<()> {
        self.buffer.fill(0xa5);
        while self.pos < until {
            self.write((until - self.pos).min(BUFFER as u64) as usize)?;
        }
        Ok(())
    }
    fn words(&mut self, count: u64, f: impl Fn(u64) -> u64) -> io::Result<()> {
        let mut i = 0;
        while i < count {
            let count_now = (count - i).min((BUFFER / 8) as u64);
            for j in 0..count_now {
                self.buffer[j as usize * 8..j as usize * 8 + 8]
                    .copy_from_slice(&f(i + j).to_le_bytes());
            }
            self.write(count_now as usize * 8)?;
            i += count_now;
        }
        Ok(())
    }
}
pub fn generate(path: &Path) -> io::Result<Value> {
    let p = Plan::read(path)?;
    if p.mode != "pressure" || p.bits != 25 || p.blob != product(p.n, 64)? {
        return Err(bad(
            "dense generation requires pressure mode, dir_bits25, blob_len=n*64",
        ));
    }
    guard("before_generate")?;
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&p.path)?;
    let mut w = DenseWriter {
        file,
        pos: 0,
        last: 0,
        start: Instant::now(),
        buffer: vec![0; BUFFER],
        periodic_sync_count: 0,
    };
    w.buffer[..4096].copy_from_slice(&p.header());
    w.write(4096)?;
    w.padding(p.off[0])?;
    w.words((1u64 << p.bits) + 1, |b| (b * 32).min(p.n))?;
    w.padding(p.off[1])?;
    w.words(p.n, |row| (row << 34) | 1)?;
    w.padding(p.off[2])?;
    w.buffer.fill(64);
    let mut remain = p.n;
    while remain != 0 {
        let take = remain.min(BUFFER as u64) as usize;
        w.write(take)?;
        remain -= take as u64;
    }
    w.padding(p.off[3])?;
    w.words(p.groups, |g| g * PAGE)?;
    w.padding(p.off[4])?;
    let mut row = 0;
    while row < p.n {
        let take = (p.n - row).min((BUFFER / 64) as u64);
        for j in 0..take {
            w.buffer[j as usize * 64..j as usize * 64 + 64].copy_from_slice(&q(row + j));
        }
        w.write(take as usize * 64)?;
        row += take;
    }
    w.padding(p.bytes)?;
    w.file.sync_all()?;
    Ok(
        json!({"operation":"large-generate","path":p.path,"file_bytes":w.pos,"dense_bytes_written":w.pos,"n":p.n,"groups":p.groups,"buffer_bytes":BUFFER,"periodic_flush_method":"sync_data on this generated file only","periodic_flush_interval_bytes":DENSE_SYNC_INTERVAL,"periodic_flush_count":w.periodic_sync_count,"elapsed_ns":w.start.elapsed().as_nanos(),"fsync_completed":true,"memory":guard("after_generate")?}),
    )
}

// Balanced six-round Feistel is bijective on the even-bit power-of-two domain.
// Iterate domain once and reject outputs >=groups; no cycle walking or replacement.
struct Permutation {
    next: u64,
    domain: u64,
    half: u32,
    mask: u64,
    seed: u64,
}
impl Permutation {
    fn new(groups: u64, seed: u64) -> Self {
        let bits = (64 - (groups - 1).leading_zeros()).max(2);
        let bits = bits + (bits % 2);
        Self {
            next: 0,
            domain: 1u64 << bits,
            half: bits / 2,
            mask: (1u64 << (bits / 2)) - 1,
            seed,
        }
    }
    fn permute(&self, v: u64) -> u64 {
        let (mut l, mut r) = (v >> self.half, v & self.mask);
        for round in 0..6 {
            let t = l
                ^ (mix(r ^ self.seed ^ (round as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                    & self.mask);
            l = r;
            r = t;
        }
        (l << self.half) | r
    }
    fn next_group(&mut self, groups: u64) -> Option<u64> {
        while self.next < self.domain {
            let v = self.permute(self.next);
            self.next += 1;
            if v < groups {
                return Some(v);
            }
        }
        None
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
fn elapsed_ns(start: Instant) -> u64 {
    start.elapsed().as_nanos().min(u64::MAX as u128) as u64
}
fn positioned_offset(file: &File, p: &Plan, row: u64) -> io::Result<u64> {
    let mut base = [0; 8];
    file.read_exact_at(&mut base, p.off[3] + (row / 64) * 8)?;
    p.off[4]
        .checked_add(u64::from_le_bytes(base))
        .and_then(|x| x.checked_add((row % 64) * 64))
        .filter(|&x| {
            x.checked_add(64)
                .map_or(false, |end| end <= p.off[4] + p.blob)
        })
        .ok_or_else(|| bad("entry offset out of bounds"))
}
struct QueryRun<'a> {
    p: &'a Plan,
    file: &'a File,
    compact: Option<Compact>,
    compact_hist: Histogram,
    file_hist: Histogram,
    end_to_end_hist: Histogram,
    count: u64,
    checksum: u64,
    remaps: u64,
    initial_map_open_ns: u64,
    max_remap_ns: u64,
    start: Instant,
    progress: Instant,
    batch: u64,
    label: String,
}
impl<'a> QueryRun<'a> {
    fn new(p: &'a Plan, file: &'a File, label: &str) -> io::Result<Self> {
        guard(label)?;
        let map_start = Instant::now();
        let compact = Compact::open(&p.path)?;
        let initial_map_open_ns = elapsed_ns(map_start);
        Ok(Self {
            p,
            file,
            compact: Some(compact),
            compact_hist: Histogram::new(),
            file_hist: Histogram::new(),
            end_to_end_hist: Histogram::new(),
            count: 0,
            checksum: 0,
            remaps: 0,
            initial_map_open_ns,
            max_remap_ns: 0,
            start: Instant::now(),
            progress: Instant::now(),
            batch: p.raw["batch_queries"].as_u64().unwrap_or(REMAP).max(1),
            label: label.into(),
        })
    }
    fn query(&mut self, row: u64, offset: u64, positioned: bool) -> io::Result<()> {
        let query_start = Instant::now();
        if row >= self.p.n {
            return Err(bad("row out of bounds"));
        }
        if self.count > 0 && self.count % REMAP == 0 {
            let remap_start = Instant::now();
            drop(self.compact.take());
            self.compact = Some(Compact::open(&self.p.path)?);
            self.max_remap_ns = self.max_remap_ns.max(elapsed_ns(remap_start));
            self.remaps += 1;
        }
        if self.count % 128 == 0 {
            guard("query_guard")?;
        }
        let expected = q(row);
        let key = (row << 34) | 1;
        let op = Instant::now();
        let c = self.compact.as_ref().unwrap();
        let found = c
            .find(std::hint::black_box(key))
            .ok_or_else(|| bad(format!("missing key row={row}")))?;
        let bytes = c.entry(found);
        if found as u64 != row || bytes != expected {
            return Err(bad(format!("Compact mismatch row={row}")));
        }
        // Consume all64B inside measured operation, including the zero-valued tail.
        let sum = crate::consume(std::hint::black_box(bytes));
        self.compact_hist.record(elapsed_ns(op));
        if positioned {
            let mut buf = [0; 64];
            let op = Instant::now();
            self.file.read_exact_at(&mut buf, offset)?;
            if buf != expected {
                return Err(bad(format!(
                    "positioned read mismatch row={row}, offset={offset}"
                )));
            }
            let sum2 = crate::consume(std::hint::black_box(&buf));
            self.file_hist.record(elapsed_ns(op));
            self.checksum = self.checksum.wrapping_add(sum2);
        }
        self.checksum = self.checksum.wrapping_add(sum).wrapping_add(row);
        self.count += 1;
        if self.count % self.batch == 0 || self.progress.elapsed().as_secs() >= 1 {
            self.progress = Instant::now();
            eprintln!(
                "{}",
                json!({"event":"probe_progress","stage":self.label,"compact_operations":self.count,"elapsed_ns":self.start.elapsed().as_nanos(),"memory":guard("probe_progress")?})
            );
        }
        // Includes remapping, periodic memory guards, samples, checksum and progress I/O.
        self.end_to_end_hist.record(elapsed_ns(query_start));
        Ok(())
    }
    fn finish(mut self) -> io::Result<Value> {
        drop(self.compact.take());
        let seconds = self.start.elapsed().as_secs_f64();
        Ok(
            json!({"stage":self.label,"compact_operations":self.count,"compact_find_calls":self.count,"compact_entry_calls":self.count,"positioned_read_64_calls":self.file_hist.count,"compact":self.compact_hist.result(seconds),"positioned":self.file_hist.result(seconds),"query_end_to_end":self.end_to_end_hist.result(seconds),"initial_map_open_ns":self.initial_map_open_ns,"max_remap_ns":self.max_remap_ns,"elapsed_ns":self.start.elapsed().as_nanos(),"remap_count":self.remaps,"checksum":self.checksum,"memory_after_drop":guard("after_stage_drop")?}),
        )
    }
}
pub fn probe(path: &Path) -> io::Result<Value> {
    let p = Plan::read(path)?;
    let memory_before = guard("before_probe")?;
    let file = File::open(&p.path)?;
    if file.metadata()?.len() != p.bytes {
        return Err(bad("file length differs from plan"));
    }
    // Validate metadata against plan before allowing unchecked production reader accesses.
    let mut header = [0; 4096];
    file.read_exact_at(&mut header, 0)?;
    if header[..72] != p.header()[..72] || header[112..120] != p.header()[112..120] {
        return Err(bad("header differs from plan"));
    }
    let mut stages = Vec::new();
    let mut markers = Vec::new();
    if p.mode == "sparse" {
        let raw = Mmap::open(&p.path)?;
        if let Some(items) = p.raw["markers"].as_array() {
            for m in items {
                let offset = number(m, "offset")?;
                let len = m["length"]
                    .as_u64()
                    .unwrap_or(64)
                    .min(4096)
                    .min(p.bytes.saturating_sub(offset));
                if offset >= p.bytes || len == 0 {
                    return Err(bad("marker out of bounds"));
                }
                let bytes = &raw.bytes()[offset as usize..(offset + len) as usize];
                let mut read = vec![0; len as usize];
                file.read_exact_at(&mut read, offset)?;
                if bytes != read {
                    return Err(bad("marker mmap/positioned mismatch"));
                }
                markers.push(json!({"name":m["name"],"offset":offset,"length":len,"mmap_bytes":bytes,"positioned_bytes":read}));
            }
        }
        drop(raw);
        let rows = p.raw["rows"]
            .as_array()
            .ok_or_else(|| bad("sparse rows missing"))?;
        let mut run = QueryRun::new(&p, &file, "sparse_high_offset_find_entry")?;
        for value in rows {
            let row = value.as_u64().ok_or_else(|| bad("bad sparse row"))?;
            let offset = positioned_offset(&file, &p, row)?;
            run.query(row, offset, true)?;
        }
        let mut stage = run.finish()?;
        stage["base_metadata_positioned_reads"] = json!(rows.len());
        stages.push(stage);
    } else if p.mode == "pressure" {
        if p.bits != 25 || p.blob != p.n * 64 {
            return Err(bad("pressure layout differs from dense layout"));
        }
        let cap = p.raw["max_queries"]
            .as_u64()
            .unwrap_or(p.groups)
            .min(p.groups);
        let prefix = p.raw["output_bitmap_prefix"]
            .as_str()
            .ok_or_else(|| bad("output_bitmap_prefix missing"))?;
        for pass in 0..2 {
            let mut permutation = Permutation::new(p.groups, p.seed);
            let mut bitmap = vec![0u8; ((p.groups + 7) / 8) as usize];
            let mut run = QueryRun::new(&p, &file, &format!("pressure_traversal_{pass}"))?;
            for _ in 0..cap {
                let group = permutation
                    .next_group(p.groups)
                    .ok_or_else(|| bad("permutation exhausted"))?;
                let mask = 1u8 << (group % 8);
                let slot = &mut bitmap[(group / 8) as usize];
                if *slot & mask != 0 {
                    return Err(bad("duplicate group in permutation"));
                }
                *slot |= mask;
                let row = group * 64 + (mix(group ^ p.seed) % 64);
                run.query(
                    row,
                    p.off[4] + row * 64,
                    run.count % ((cap + 1023) / 1024).max(1) == 0,
                )?;
            }
            let mut stage = run.finish()?;
            let count: u64 = bitmap.iter().map(|x| x.count_ones() as u64).sum();
            if count != cap {
                return Err(bad("bitmap count mismatch"));
            }
            let bitmap_path = format!("{prefix}.pass{pass}.bitmap");
            let mut out = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&bitmap_path)?;
            out.write_all(&bitmap)?;
            out.sync_all()?;
            stage["bitmap_path"] = json!(bitmap_path);
            stage["bitmap_bytes"] = json!(bitmap.len());
            stage["unique_groups"] = json!(count);
            stage["unique_payload_page_address_bytes"] = json!(count * PAGE);
            stage["full_traversal"] = json!(count == p.groups);
            stage["verified_unique_payload_address_span_exceeds_host_ram"] = json!(
                count == p.groups
                    && memory_before["physical_total_bytes"]
                        .as_u64()
                        .map_or(false, |ram| count * PAGE > ram)
            );
            stage["permutation_domain"] = json!(permutation.domain);
            stage["permutation_inputs_examined"] = json!(permutation.next);
            stages.push(stage);
        }
        // A fixed subset bounded to16MiB payload. Separate warmup, then65536 queries.
        let hot_groups = p.groups.min(4096);
        let mut hot = QueryRun::new(&p, &file, "bounded_hot_subset_warmup")?;
        for group in 0..hot_groups {
            let row = group * 64 + (mix(group ^ p.seed) % 64);
            hot.query(row, p.off[4] + row * 64, hot.count % 64 == 0)?;
        }
        stages.push(hot.finish()?);
        let mut hot = QueryRun::new(&p, &file, "bounded_hot_subset_measured")?;
        for i in 0..65536 {
            let group = i % hot_groups;
            let row = group * 64 + (mix(group ^ p.seed) % 64);
            hot.query(row, p.off[4] + row * 64, hot.count % 64 == 0)?;
        }
        let mut stage = hot.finish()?;
        stage["unique_groups"] = json!(hot_groups);
        stage["unique_payload_page_address_bytes"] = json!(hot_groups * PAGE);
        stages.push(stage);
    } else {
        return Err(bad("unknown mode"));
    }
    Ok(
        json!({"operation":"large-probe","mode":p.mode,"path":p.path,"file_bytes":p.bytes,"n":p.n,"groups":p.groups,"seed":p.seed,"cache_condition":"pass0 first traversal; pass1 repeats identical trace; no physical cold/hot assertion or cache purge","mapping_protocol":"drop/reopen unchanged Compact every8192 queries in each stage; no cache advice; checks every128 queries","latency_scope":"compact: find+entry+64B comparison+consumption; positioned: read64+comparison+consumption sampled at most1024 times per pressure traversal; query_end_to_end: starts before remap/guard, includes compact, sampled positioned reads, checksum, memory checks and progress I/O; initial open reported separately; wall throughput includes samples and safety instrumentation","histogram":"1us inclusive upper bounds to10ms,100us to3s; overflow percentile uses exact stage max","markers":markers,"stages":stages,"memory_before":memory_before,"memory_after":guard("after_probe")?}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn formula_is_normalized_and_encodes_row() {
        for row in [0, 31, 32, 1023, (1 << 29) - 1] {
            let a = q(row);
            assert_eq!(a.iter().map(|&x| x as u64).sum::<u64>(), 255);
            for i in 0..6 {
                assert_eq!(a[i], ((row >> (5 * i)) & 31) as u8);
            }
        }
    }
    #[test]
    fn permutation_rejects_without_duplicates() {
        for n in [1, 2, 3, 64, 65, 1023, 4096, 5001] {
            let mut p = Permutation::new(n, 7);
            let mut seen = vec![false; n as usize];
            while let Some(g) = p.next_group(n) {
                assert!(!seen[g as usize]);
                seen[g as usize] = true;
            }
            assert!(seen.into_iter().all(|v| v));
        }
    }
    #[test]
    fn histogram_boundaries() {
        let mut h = Histogram::new();
        for ns in [
            0,
            1,
            999,
            1000,
            10_000_000,
            10_000_001,
            3_000_000_000,
            3_000_000_001,
        ] {
            h.record(ns);
        }
        assert_eq!(h.count, 8);
        assert_eq!(h.bins[39901], 1);
        assert_eq!(h.percentile(100), json!(3_000_000_001u64));
    }
}
