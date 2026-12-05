//! Offline binary storage replay. No game state, policy or traversal is run.
use native_row_store::{Options, Result, Row, Store};
use std::env;
use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Barrier;
use std::time::Instant;

const WORKERS: usize = 20;
const RECORD: usize = 16;
const BACKGROUND: u64 = 1 << 24;
const LOW_MASK: u64 = (1 << 40) - 1;

fn background_key(rank: u64) -> u64 {
    let high = rank.wrapping_sub(BACKGROUND / 2) << 40;
    let low = (rank * 0x7f4a7c15 + 0xb4d01231) & LOW_MASK;
    high | low | 1
}

fn background_rank(key: u64) -> Option<u64> {
    let rank = ((key as i64 >> 40) + (BACKGROUND / 2) as i64) as u64;
    (background_key(rank) == key).then_some(rank)
}

fn background_row(rank: u64) -> Row {
    match rank % 8 {
        0 => Row::new(2, true, &[0; 4]),
        1 => Row::new(2, false, &[0; 2]),
        2 => Row::new(3, true, &[0; 6]),
        3 | 6 => Row::new(3, false, &[0; 3]),
        4 => Row::new(4, false, &[-113, 66, 0, 0]),
        5 => Row::new(2, true, &[-7500, 18900, 0, 0]),
        _ => Row::new(4, true, &[120501, 0, -17839, 0, 0, 0, 0, 0]),
    }
    .expect("in-range constant row")
}

fn seed(dir: &Path, count: u64) -> Result<()> {
    if count == 0 || count > BACKGROUND || (dir.exists() && fs::read_dir(dir)?.next().is_some()) {
        return Err("seed requires a fresh empty store and 1..=16777216 rows".into());
    }
    let store = Store::open(dir, Options::default())?;
    let started = Instant::now();
    let split = count.min(BACKGROUND / 2);
    let ranks = (split..count).chain(0..split); // sorted by unsigned key
    store.bulk_load(ranks.map(|i| (background_key(i), background_row(i))))?;
    store.checkpoint()?;
    println!(
        "{{\"background\":{count},\"build_s\":{}}}",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn load_inputs(dir: &Path) -> Result<Vec<Vec<u8>>> {
    let mut inputs = Vec::with_capacity(WORKERS);
    for worker in 0..WORKERS {
        let bytes = fs::read(dir.join(format!("worker-{worker:02}.bin")))?;
        if bytes.is_empty() || bytes.len() % RECORD != 0 {
            return Err(format!("worker {worker} trace length invalid").into());
        }
        if inputs
            .first()
            .is_some_and(|first: &Vec<u8>| first.len() != bytes.len())
        {
            return Err("unequal per-worker trace lengths".into());
        }
        for event in bytes.chunks_exact(RECORD) {
            let key = u64::from_le_bytes(event[..8].try_into()?);
            if !(1..=8).contains(&event[8])
                || event[9] > 1
                || event[10] > 3
                || (event[11] != 255
                    && usize::from(event[11])
                        >= usize::from(event[8]) * (1 + usize::from(event[9])))
                || (event[11] == 255 && event[12..16] != [0; 4])
                || background_rank(key).is_some()
            {
                return Err(format!("worker {worker} has invalid event/filler collision").into());
            }
        }
        inputs.push(bytes);
    }
    Ok(inputs)
}

struct Span {
    range: Range<usize>,
    created: usize,
    changed: usize,
    first_latency_ns: Vec<u64>,
    repeat_latency_ns: Vec<u64>,
    work_s: f64,
    save_s: f64,
}

#[derive(Default)]
struct WorkerStats {
    created: usize,
    changed: usize,
    first_latency_ns: Vec<u64>,
    repeat_latency_ns: Vec<u64>,
}

fn latency_json(values: &mut [u64]) -> String {
    if values.is_empty() {
        return "null".into();
    }
    values.sort_unstable();
    let us = |p: usize| values[(values.len() * p).div_ceil(100) - 1] as f64 / 1_000.0;
    format!(
        "{{\"samples\":{},\"p50_us\":{},\"p95_us\":{},\"p99_us\":{}}}",
        values.len(),
        us(50usize),
        us(95),
        us(99)
    )
}

fn play(store: &Store, inputs: &[Vec<u8>], range: Range<usize>) -> Result<Span> {
    let gate = Barrier::new(WORKERS + 1);
    let start_byte = range.start * RECORD;
    let end_byte = range.end * RECORD;
    let (combined, work_s) = std::thread::scope(|scope| -> Result<_> {
        let mut jobs = Vec::with_capacity(WORKERS);
        for (worker_no, worker) in inputs.iter().enumerate() {
            let data = &worker[start_byte..end_byte];
            let gate = &gate;
            jobs.push(scope.spawn(move || -> Result<WorkerStats> {
                gate.wait();
                let mut stats = WorkerStats::default();
                let mut checksum = 0i64;
                for (i, event) in data.chunks_exact(RECORD).enumerate() {
                    let key = u64::from_le_bytes(event[..8].try_into()?);
                    let action = (event[11] != 255).then_some(usize::from(event[11]));
                    let delta = i32::from_le_bytes(event[12..].try_into()?);
                    let sampled = (i % 256 == worker_no).then(Instant::now);
                    let (fresh, row) = store.visit(key, event[8], event[9] != 0, action, delta)?;
                    if let Some(t) = sampled {
                        let elapsed = t.elapsed().as_nanos() as u64;
                        if fresh {
                            stats.first_latency_ns.push(elapsed);
                        } else {
                            stats.repeat_latency_ns.push(elapsed);
                        }
                    }
                    stats.created += usize::from(fresh);
                    stats.changed += usize::from(action.is_some());
                    for value in row.values() {
                        checksum = checksum.wrapping_add(i64::from(*value));
                    }
                }
                black_box(checksum);
                Ok(stats)
            }));
        }
        let started = Instant::now();
        gate.wait();
        let mut combined = WorkerStats::default();
        for job in jobs {
            let mut stats = job.join().map_err(|_| "worker panicked")??;
            combined.created += stats.created;
            combined.changed += stats.changed;
            combined
                .first_latency_ns
                .append(&mut stats.first_latency_ns);
            combined
                .repeat_latency_ns
                .append(&mut stats.repeat_latency_ns);
        }
        Ok((combined, started.elapsed().as_secs_f64()))
    })?;
    Ok(Span {
        range,
        created: combined.created,
        changed: combined.changed,
        first_latency_ns: combined.first_latency_ns,
        repeat_latency_ns: combined.repeat_latency_ns,
        work_s,
        save_s: 0.0,
    })
}

fn replay_options(args: &[String], crash: bool) -> Result<(Options, &[String])> {
    let mut options = Options::default();
    if let [offsets @ .., flag, size] = args {
        if !crash && flag == "--page-cache-mib" {
            let mib: usize = size.parse()?;
            options.page_cache_bytes = mib
                .checked_mul(1 << 20)
                .filter(|&bytes| bytes > 0)
                .ok_or("page cache must be a positive MiB count that fits in memory addressing")?;
            return Ok((options, offsets));
        }
    }
    Ok((options, args))
}

fn replay(dir: &Path, source: &Path, args: &[String], crash: bool) -> Result<()> {
    let (options, offsets) = replay_options(args, crash)?;
    let page_cache_mib = options.page_cache_bytes >> 20;
    let preparing = Instant::now();
    let inputs = load_inputs(source)?;
    let worker_len = inputs[0].len() / RECORD;
    let half = worker_len / 2;
    let (mut start, end) = match offsets {
        [] => (0, worker_len),
        [from, to] if !crash => (from.parse()?, to.parse()?),
        _ => return Err("replay offsets require both START and END per worker".into()),
    };
    if start >= end || end > worker_len || half == 0 {
        return Err("invalid per-worker replay range".into());
    }
    let store = if start == 0 {
        Store::open(dir, options)?
    } else {
        existing(dir, options)?
    };
    let prepare_s = preparing.elapsed().as_secs_f64();
    let mut spans = Vec::new();
    while start < end {
        let bound = if start < half { half.min(end) } else { end };
        let mut span = play(&store, &inputs, start..bound)?;
        let save = Instant::now();
        store.checkpoint()?;
        span.save_s = save.elapsed().as_secs_f64();
        spans.push(span);
        start = bound;
        if crash {
            let extra = play(&store, &inputs, start..(start + 1024).min(end))?;
            println!(
                "{{\"saved_visits\":{},\"uncommitted_visits\":{},\"uncommitted_created\":{}}}",
                start * WORKERS,
                extra.range.len() * WORKERS,
                extra.created
            );
            std::io::stdout().flush()?;
            std::process::exit(73);
        }
    }
    let stats = store.stats();
    drop(store);
    let end_to_end_s = preparing.elapsed().as_secs_f64();
    let visits: usize = spans.iter().map(|s| s.range.len() * WORKERS).sum();
    let created: usize = spans.iter().map(|s| s.created).sum();
    let changed: usize = spans.iter().map(|s| s.changed).sum();
    let work_s: f64 = spans.iter().map(|s| s.work_s).sum();
    let save_s: f64 = spans.iter().map(|s| s.save_s).sum();
    let halves = spans.iter_mut().map(|s| format!(
        "{{\"start_per_worker\":{},\"end_per_worker\":{},\"visits\":{},\"created\":{},\"changed\":{},\"work_s\":{},\"save_s\":{},\"first_latency\":{},\"repeat_latency\":{}}}",
        s.range.start, s.range.end, s.range.len() * WORKERS, s.created, s.changed, s.work_s, s.save_s,
        latency_json(&mut s.first_latency_ns), latency_json(&mut s.repeat_latency_ns)
    )).collect::<Vec<_>>().join(",");
    let backend = format!(
        "{{\"visits\":{},\"created\":{},\"hot_hits\":{},\"pending_hits\":{},\"filter_negatives\":{},\"committed_searches\":{},\"uncommitted_searches\":{},\"false_positives\":{},\"flushes\":{},\"rows_written\":{}}}",
        stats.visits,
        stats.created,
        stats.hot_hits,
        stats.pending_hits,
        stats.filter_negatives,
        stats.committed_searches,
        stats.uncommitted_searches,
        stats.false_positives,
        stats.flushes,
        stats.rows_written
    );
    println!(
        "{{\"page_cache_mib\":{page_cache_mib},\"visits\":{visits},\"created\":{created},\"changed\":{changed},\"work_s\":{work_s},\"save_s\":{save_s},\"per_s\":{},\"durable_per_s\":{},\"prepare_s\":{prepare_s},\"end_to_end_s\":{end_to_end_s},\"checkpoints\":{},\"halves\":[{halves}],\"backend\":{backend}}}",
        visits as f64 / work_s,
        visits as f64 / (work_s + save_s),
        spans.len()
    );
    Ok(())
}

fn encode_row(writer: &mut impl Write, key: u64, row: &Row) -> std::io::Result<()> {
    writer.write_all(&key.to_le_bytes())?;
    writer.write_all(&[row.n, u8::from(row.avg)])?;
    for value in row.values() {
        writer.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn existing(dir: &Path, options: Options) -> Result<Store> {
    if !dir.is_dir() || fs::read_dir(dir)?.next().is_none() {
        return Err("store to inspect does not exist".into());
    }
    Store::open(dir, options)
}

fn export(dir: &Path, output: &Path, count: u64) -> Result<()> {
    if count > BACKGROUND {
        return Err("invalid background count".into());
    }
    let store = existing(dir, Options::default())?;
    let mut writer = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(output)?,
    );
    let mut seen = vec![0u8; (count as usize).div_ceil(8)];
    let (mut verified, mut rows, mut cells) = (0u64, 0u64, 0u64);
    store.scan(|key, row| {
        if let Some(rank) = background_rank(key) {
            if rank >= count {
                return Err(format!("unexpected background key {key}").into());
            }
            let bit = 1 << (rank % 8);
            let part = &mut seen[rank as usize / 8];
            if *part & bit != 0 {
                return Err(format!("duplicate background key {key}").into());
            }
            *part |= bit;
            let expect = background_row(rank);
            if row.n != expect.n || row.avg != expect.avg || row.values() != expect.values() {
                return Err(format!("incorrect background value at {key}").into());
            }
            verified += 1;
        } else {
            encode_row(&mut writer, key, &row)?;
            rows += 1;
            cells += row.values().len() as u64;
        }
        Ok(())
    })?;
    writer.flush()?;
    if verified != count {
        return Err(format!("missing background rows: actual={verified} expected={count}").into());
    }
    println!(
        "{{\"verified_background\":{verified},\"exported_rows\":{rows},\"exported_cells\":{cells}}}"
    );
    Ok(())
}

fn run(args: &[String]) -> Result<()> {
    match args {
        [op, dir, count] if op == "seed" => seed(Path::new(dir), count.parse()?),
        [op, dir, source, rest @ ..] if op == "replay" || op == "crash" =>
            replay(Path::new(dir), Path::new(source), rest, op == "crash"),
        [op, dir, output, count @ ..] if op == "export" && count.len() <= 1 =>
            export(Path::new(dir), Path::new(output), count.first().map(|c| c.parse()).transpose()?.unwrap_or(0)),
        [op, dir, keys @ ..] if op == "get" && !keys.is_empty() => {
            let store = existing(Path::new(dir), Options::default())?;
            for key in keys {
                let key: u64 = key.parse()?;
                match store.read(key)? {
                    Some(row) => println!("{{\"key\":{key},\"n\":{},\"avg\":{},\"values\":{:?}}}",row.n,row.avg,row.values()),
                    None => println!("{{\"key\":{key},\"missing\":true}}"),
                }
            }
            Ok(())
        }
        _ => Err("use seed DIR ROWS | replay DIR INPUT [START END] [--page-cache-mib MIB] | crash DIR INPUT | export DIR OUTPUT [BACKGROUND] | get DIR KEY...".into()),
    }
}

fn main() {
    if let Err(err) = run(&env::args().skip(1).collect::<Vec<_>>()) {
        eprintln!("{err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_replay_cache_keeps_optional_partial_offsets() {
        let args = ["25000", "50000", "--page-cache-mib", "128"].map(String::from);
        let (opt, offsets) = replay_options(&args, false).unwrap();
        assert_eq!(opt.page_cache_bytes, 128 << 20);
        assert_eq!(offsets, &args[..2]);
        assert_eq!(
            replay_options(&[], false).unwrap().0.page_cache_bytes,
            5 << 20
        );
        let zero = ["--page-cache-mib", "0"].map(String::from);
        assert!(replay_options(&zero, false).is_err());
    }

    #[test]
    fn background_inverse_and_expected_payload() {
        assert_eq!(background_key(0), 0x80000000b4d01231);
        for rank in [0, 1, 19, 1 << 23, BACKGROUND - 1] {
            assert_eq!(background_rank(background_key(rank)), Some(rank));
            assert_eq!(background_rank(background_key(rank) ^ 2), None);
        }
        assert_eq!(
            background_row(7).values(),
            &[120501, 0, -17839, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn exchange_encoding_has_exact_signed_little_endian_values() {
        let mut bytes = Vec::new();
        encode_row(&mut bytes, 1, &Row::new(2, false, &[-1, 0x1234]).unwrap()).unwrap();
        assert_eq!(
            &bytes[..],
            &[1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 255, 255, 255, 255, 52, 18, 0, 0]
        );
    }
}
