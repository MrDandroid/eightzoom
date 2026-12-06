//! Isolated two-window experiment. Traversal, bucket lookup, index and mutable
//! counters are the native V7 ones. Archive codecs run only after all workers join.
use super::*;
use rayon::prelude::*;
use ring::digest::{Context, SHA256};
use serde_json::Value;
use std::io::{BufReader, Error, ErrorKind, Result as Io};
use std::sync::atomic::AtomicU64;
use zoom8_mccfr::{native_delta, native_delta_aux};

const START: u64 = 2_571_670;
const STEPS: u64 = 8_192;
pub(super) const END: u64 = START + 2 * STEPS;
const SOURCE_SHA: &str = "c11e475b3f0f99e0d3cd9437c2028460fff128b857cd80afd8d99609e1666695";
fn check(ok: bool, reason: &str) -> Io<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::new(ErrorKind::InvalidData, reason))
    }
}
fn json_file(path: &Path) -> Io<Value> {
    Ok(serde_json::from_reader(File::open(path)?)?)
}
fn endpoint(n: usize) -> Io<u64> {
    check((1..=2).contains(&n), "window must be 1 or 2")?;
    Ok(START + n as u64 * STEPS)
}
fn base(run: &Path) -> PathBuf {
    run.join(format!("checkpoint-{START}"))
}
fn delta(run: &Path, n: usize) -> PathBuf {
    run.join(format!("delta-{}", START + n as u64 * STEPS))
}
fn archive_paths(run: &Path, n: usize, name: &str) -> Vec<PathBuf> {
    (1..=n).map(|i| delta(run, i).join(name)).collect()
}
const FILES: [&str; 3] = ["arena.delta", "flags.delta", "fill.delta"];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Full,
    Delta,
}
impl Mode {
    pub(super) fn parse(s: &str) -> Io<Self> {
        match s {
            "full" => Ok(Self::Full),
            "delta" => Ok(Self::Delta),
            _ => Err(Error::other("expected full or delta")),
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Delta => "delta",
        }
    }
}

pub(super) fn validate_isolation(run: &Path) -> Io<()> {
    let run = fs::canonicalize(run)?;
    check(
        plain_entry(&run, true) && !run.ends_with("v7-disk-live-seed11/run"),
        "isolated native archive experiment only",
    )?;
    check(
        fs::read_to_string(run.join("storage-pilot.owner"))?.trim() == "v7-native-archive-short",
        "wrong owner",
    )?;
    let src = base(&run);
    check(
        latest(&run) == Some((START, src.clone())),
        "only the original start checkpoint is allowed",
    )?;
    let marker = json_file(&src.join("complete.json"))?;
    check(
        marker["seed"] == 11
            && marker["iteration"] == START
            && marker["checkpoint_sha256"] == SOURCE_SHA
            && marker["snapshot_count"] == 0,
        "expected frozen seed 11 input with no snapshots",
    )?;
    for i in 1..=2 {
        let end = endpoint(i)?;
        for p in [
            delta(&run, i),
            run.join(format!("checkpoint-{end}")),
            run.join(format!("window-{i}.json")),
        ] {
            check(!p.try_exists()?, "output already exists")?;
        }
    }
    Ok(())
}

pub(super) struct Hashes {
    pub blueprint: String,
    pub stats: String,
    pub fill: String,
    pub manifest: String,
}
pub(super) fn save_delta(
    run: &Path,
    iter: u64,
    t: &Trainer<'_, impl Bucketer>,
    out: &Path,
) -> Io<Hashes> {
    let n = if iter == endpoint(1)? {
        1
    } else if iter == END {
        2
    } else {
        return Err(Error::other("unexpected delta boundary"));
    };
    let src = base(run);
    let prev = if n == 1 {
        src.clone()
    } else {
        delta(run, n - 1)
    };
    let parent_sha = hash_file(&prev.join("complete.json"))?;
    let arena = native_delta::save(
        &t.store,
        &src.join("blueprint.bin"),
        &archive_paths(run, n - 1, FILES[0]),
        &out.join(FILES[0]),
    )?;
    let stats = native_delta_aux::save(
        Some(&src.join(STREET_FILE)),
        &archive_paths(run, n - 1, FILES[1]),
        &out.join(FILES[1]),
        |w| t.street_stats.as_ref().unwrap().write_to(w, &t.store, iter),
    )?;
    let fill = native_delta_aux::save(
        Some(&src.join(FILL_FILE)),
        &archive_paths(run, n - 1, FILES[2]),
        &out.join(FILES[2]),
        |w| t.pl_recording.as_ref().unwrap().write_formal_to(w),
    )?;
    let mut payload = serde_json::Map::new();
    for name in FILES {
        payload.insert(name.into(), json!(hash_file(&out.join(name))?));
    }
    let manifest = out.join("archive.json");
    write_new(
        &manifest,
        &json!({"schema":"v7-native-incremental-short-1","window":n,"iteration":iter,"previous_iteration":iter-STEPS,
        "parent_marker_sha256":parent_sha,"immutable_start":START,"immutable_start_blueprint_sha256":SOURCE_SHA,
        "files":payload,"arena":arena,"street_flags":stats,"fill":fill,"snapshot_count":0}),
    );
    Ok(Hashes {
        blueprint: arena["blueprint_sha256"]
            .as_str()
            .ok_or_else(|| Error::other("missing blueprint hash"))?
            .to_string(),
        stats: stats.sha256,
        fill: fill.sha256,
        manifest: hash_file(&manifest)?,
    })
}

/// Order-independent index fingerprint. Arena values use an independent full SHA256
/// in stable slot order. Native row serialization can change order after a reopen.
#[derive(Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, Debug)]
struct IndexSignature {
    rows: u64,
    sum1: u64,
    sum2: u64,
}
fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
impl IndexSignature {
    fn row(&mut self, k: u64, off: u64, actions: u8, avg: bool) {
        let shape = (off << 5) | (u64::from(actions) << 1) | u64::from(avg);
        self.rows += 1;
        self.sum1 = self.sum1.wrapping_add(mix(k ^ mix(shape)));
        self.sum2 = self
            .sum2
            .wrapping_add(mix(shape.wrapping_add(mix(k.rotate_left(31)))));
    }
    fn join(mut self, b: Self) -> Self {
        self.rows += b.rows;
        self.sum1 = self.sum1.wrapping_add(b.sum1);
        self.sum2 = self.sum2.wrapping_add(b.sum2);
        self
    }
}
#[repr(align(64))]
#[derive(Default)]
struct IndexLane([AtomicU64; 3]);
fn finish_hash(c: Context) -> String {
    c.finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
fn live_signature(s: &Store) -> Io<Value> {
    // Rayon may execute a small range directly on the non-worker caller. Include
    // that lane explicitly; per-lane atomics are only used for this offline audit.
    let workers = rayon::current_num_threads();
    let lanes: Vec<IndexLane> = (0..=workers).map(|_| IndexLane::default()).collect();
    s.par_scan(0, s.table_len(), |k, v| {
        let mut row = IndexSignature::default();
        row.row(k, v.offset, v.n_actions, v.with_avg);
        let cells = &lanes[rayon::current_thread_index().unwrap_or(workers)].0;
        cells[0].fetch_add(1, Relaxed);
        cells[1].fetch_add(row.sum1, Relaxed);
        cells[2].fetch_add(row.sum2, Relaxed);
    });
    let index = lanes
        .iter()
        .map(|v| IndexSignature {
            rows: v.0[0].load(Relaxed),
            sum1: v.0[1].load(Relaxed),
            sum2: v.0[2].load(Relaxed),
        })
        .fold(IndexSignature::default(), IndexSignature::join);
    check(
        index.rows == s.infosets() as u64,
        "incomplete live index fingerprint",
    )?;
    let mut sha = Context::new(&SHA256);
    let mut bytes = vec![0u8; 1 << 22];
    let slots = usize::try_from(s.used_slots()).map_err(Error::other)?;
    for a in (0..slots).step_by(bytes.len() / 4) {
        let n = (slots - a).min(bytes.len() / 4);
        let cells = s.raw(a as u64, n);
        bytes[..n * 4]
            .par_chunks_mut(4096)
            .enumerate()
            .for_each(|(j, chunk)| {
                for (i, b) in chunk.chunks_exact_mut(4).enumerate() {
                    b.copy_from_slice(&cells.at(j * 1024 + i).load(Relaxed).to_le_bytes());
                }
            });
        sha.update(&bytes[..n * 4]);
    }
    Ok(json!({"index":index,"slots":slots,"arena_sha256":finish_hash(sha)}))
}
fn file_signature(p: &Path) -> Io<Value> {
    let mut f = BufReader::with_capacity(1 << 20, File::open(p)?);
    let mut h = [0; 24];
    f.read_exact(&mut h)?;
    check(&h[..8] == b"PLBP4\0\0\0", "invalid PLBP4 header")?;
    let rows = u64::from_le_bytes(h[8..16].try_into().unwrap());
    let slots = u64::from_le_bytes(h[16..].try_into().unwrap());
    let mut index = IndexSignature::default();
    let mut b = vec![0u8; 18 * (1 << 17)];
    while index.rows < rows {
        let n = (rows - index.rows).min((b.len() / 18) as u64) as usize;
        f.read_exact(&mut b[..18 * n])?;
        let chunk = b[..18 * n]
            .par_chunks(18 * 256)
            .map(|part| {
                let mut sig = IndexSignature::default();
                for v in part.chunks_exact(18) {
                    sig.row(
                        u64::from_le_bytes(v[..8].try_into().unwrap()),
                        u64::from_le_bytes(v[8..16].try_into().unwrap()),
                        v[16],
                        v[17] != 0,
                    );
                }
                sig
            })
            .reduce(IndexSignature::default, IndexSignature::join);
        index = index.join(chunk);
    }
    let mut left = slots
        .checked_mul(4)
        .ok_or_else(|| Error::other("invalid slot count"))?;
    let mut sha = Context::new(&SHA256);
    while left > 0 {
        let n = left.min(b.len() as u64) as usize;
        f.read_exact(&mut b[..n])?;
        sha.update(&b[..n]);
        left -= n as u64;
    }
    check(f.read(&mut [0])? == 0, "extra data after arena")?;
    Ok(json!({"index":index,"slots":slots,"arena_sha256":finish_hash(sha)}))
}

pub(super) fn execute(
    cp: &mut TrainingCheckpoints<'_>,
    t: &Trainer<'_, impl Bucketer>,
    mode: Mode,
) -> Io<()> {
    check(
        t.store.is_disk()
            && rayon::current_num_threads() == 20
            && cp.last_committed == START
            && cp.config.seed == 11
            && t.snapshot_after > END
            && cp.snapshot_count == 0
            && t.batch_size == 256,
        "unexpected native settings",
    )?;
    for n in 1..=2 {
        let end = endpoint(n)?;
        let start = end - STEPS;
        check(cp.preflight(t), "preflight guard stopped experiment")?;
        let mut batches = Vec::new();
        let mut last_t = start;
        let mut last_clock = Instant::now();
        let start_clock = last_clock;
        let start_nodes = t.nodes.load(Relaxed);
        let start_pre = t.average_triggers.load(Relaxed);
        let before = t.iterations.load(Relaxed);
        t.run_while(start,end,|tr,i,_|{
            let now=Instant::now();
            let discounted=i<tr.sched.lcfr_until && i%tr.sched.discount_interval==0;
            batches.push(json!({"from":last_t,"end":i,"seconds":(now-last_clock).as_secs_f64(),"global_discount":discounted}));
            last_t=i;last_clock=now;
            if let Some(capacity)=&mut cp.capacity{capacity.completed_batch(&tr.store);}
            cp.disk_stop=cp.disk_guard(tr,i);
            cp.disk_stop.is_none()
        });
        let train_s = start_clock.elapsed().as_secs_f64();
        check(
            last_t == end
                && t.iterations.load(Relaxed) - before == STEPS
                && !t.resource_halt.load(Relaxed)
                && !t.store.is_full()
                && cp.disk_stop.is_none()
                && t.store.collisions() == 0,
            "incomplete short traversal",
        )?;
        let save_start = Instant::now();
        cp.save(t, end, false);
        let save_s = save_start.elapsed().as_secs_f64();
        let audit = Instant::now();
        let sig = live_signature(&t.store)?;
        let audit_s = audit.elapsed().as_secs_f64();
        let report = json!({"mode":mode.name(),"start":start,"end":end,"threads":20,"iterations":STEPS,
            "iteration_rate":STEPS as f64/train_s,"training_s":train_s,"saving_s":save_s,"independent_live_audit_s":audit_s,
            "new_nodes":t.nodes.load(Relaxed)-start_nodes,"average_trigger_calls":t.average_triggers.load(Relaxed)-start_pre,
            "index_signature":"two independent non-cryptographic order-insensitive 64-bit row sums; exact SHA256 for all arena bytes",
            "frozen_value_decompressions":0,"native_store":true,"batches":batches,"live_signature":sig});
        write_new(&cp.run.join(format!("window-{n}.json")), &report);
        println!(
            "{}",
            json!({"phase":"short-window-complete","end":end,"training_s":train_s,"saving_s":save_s,"audit_s":audit_s})
        );
    }
    Ok(())
}

pub(super) fn audit_file(run: &Path, n: usize, cp: &Path) -> Io<()> {
    let end = endpoint(n)?;
    let marker = json_file(&cp.join("complete.json"))?;
    check(
        marker["iteration"] == end && marker["seed"] == 11,
        "unexpected checkpoint for audit",
    )?;
    verify_payload(cp, &marker)?;
    let expected = json_file(&run.join(format!("window-{n}.json")))?;
    let actual = file_signature(&cp.join("blueprint.bin"))?;
    check(
        actual == expected["live_signature"],
        "native live and reopened index/counters differ",
    )?;
    println!(
        "{}",
        json!({"phase":"archive-audit","window":n,"disk_signature":actual,"live_signature_match":true,"sidecar_sha_match":true})
    );
    Ok(())
}

pub(super) fn materialize(run: &Path, n: usize, target: &Path) -> Io<()> {
    let end = endpoint(n)?;
    let cp_name = format!("checkpoint-{end}");
    check(
        target.file_name().and_then(|x| x.to_str()) == Some(cp_name.as_str())
            && !target.try_exists()?,
        "fresh standard checkpoint path required",
    )?;
    let parent = target
        .parent()
        .ok_or_else(|| Error::other("missing target parent"))?;
    check(plain_entry(parent, true), "target parent must exist")?;
    let src = base(run);
    let mut prev = src.clone();
    let base_marker = json_file(&src.join("complete.json"))?;
    check(
        base_marker["checkpoint_sha256"] == SOURCE_SHA && base_marker["iteration"] == START,
        "wrong base identity",
    )?;
    for i in 1..=n {
        let d = delta(run, i);
        let marker = json_file(&d.join("complete.json"))?;
        let mpath = d.join("archive.json");
        let manifest = json_file(&mpath)?;
        check(
            marker["archive_manifest_sha256"] == hash_file(&mpath)?
                && manifest["schema"] == "v7-native-incremental-short-1"
                && manifest["window"] == i
                && manifest["iteration"] == endpoint(i)?
                && marker["iteration"] == endpoint(i)?
                && manifest["parent_marker_sha256"] == hash_file(&prev.join("complete.json"))?,
            "invalid generation lineage",
        )?;
        for name in FILES {
            check(
                manifest["files"][name] == hash_file(&d.join(name))?,
                "archive checksum mismatch",
            )?;
        }
        prev = d;
    }
    let temp = parent.join(format!(".{cp_name}.{}.partial", std::process::id()));
    fs::create_dir(&temp)?;
    let bp = native_delta::materialize(
        &src.join("blueprint.bin"),
        &archive_paths(run, n, FILES[0]),
        &temp.join("blueprint.bin"),
    )?;
    let flags = native_delta_aux::restore(
        Some(&src.join(STREET_FILE)),
        &archive_paths(run, n, FILES[1]),
        &temp.join(STREET_FILE),
    )?;
    let fill = native_delta_aux::restore(
        Some(&src.join(FILL_FILE)),
        &archive_paths(run, n, FILES[2]),
        &temp.join(FILL_FILE),
    )?;
    let marker = json_file(&prev.join("complete.json"))?;
    check(
        marker["checkpoint_sha256"] == bp["blueprint_sha256"]
            && marker["street_stats_sha256"] == flags.sha256
            && marker["preflop_fill_sha256"] == fill.sha256,
        "recovered bytes differ from live checkpoint",
    )?;
    // Preserve exact native marker bytes including newline. Publish only when all verification passes.
    fs::copy(prev.join("complete.json"), temp.join("complete.json"))?;
    sync_data(&temp.join("complete.json"));
    audit_file(run, n, &temp)?;
    fs::rename(&temp, target)?;
    println!(
        "{}",
        json!({"phase":"archive-materialized","window":n,"iteration":end,"verified":true,"materialized":target})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_fingerprint_detects_offset_shape_and_counter_changes() {
        let tag = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "zoom8-native-fingerprint-{}-{tag}",
            std::process::id()
        ));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("blueprint.bin");
        let store = Store::with_packed_index(256, 256);
        for i in 0..12 {
            let slot = store.infoset(i * 31, i as u32, 3, 169, false);
            store
                .raw(slot.offset, 3)
                .at(1)
                .store((i as i32) - 5, Relaxed);
        }
        io::save(&store, &path).unwrap();
        let live = live_signature(&store).unwrap();
        assert_eq!(live, file_signature(&path).unwrap());
        let mut bytes = fs::read(&path).unwrap();
        let mut r = [0; 18];
        r.copy_from_slice(&bytes[24..42]);
        bytes.copy_within(42..60, 24);
        bytes[42..60].copy_from_slice(&r);
        fs::write(&path, &bytes).unwrap();
        assert_eq!(live, file_signature(&path).unwrap());
        bytes[32] ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert_ne!(live["index"], file_signature(&path).unwrap()["index"]);
        bytes[32] ^= 1;
        bytes[40] ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert_ne!(live["index"], file_signature(&path).unwrap()["index"]);
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&path, &bytes).unwrap();
        assert_ne!(
            live["arena_sha256"],
            file_signature(&path).unwrap()["arena_sha256"]
        );
        fs::remove_file(path).unwrap();
        fs::remove_dir(dir).unwrap();
    }
}
