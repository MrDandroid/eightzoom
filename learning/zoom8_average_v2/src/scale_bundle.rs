use crate::pilot::Config;
use serde::{Deserialize, Serialize};
use std::io::{self, Error};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{BufReader, Read, Write},
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use zoom8_average_v2::scale_hybrid as hybrid;
use zoom8_average_v2::{FrozenPolicy, Overlay};
use zoom8_mccfr::{wide_snapshot::ResidentSnapshots, store::Store};
pub(crate) const RAW: &str = "raw.bin";
pub(crate) const POST: &str = "snapshots.sum";
pub(crate) const OVERLAY: &str = "corrected.json";
const MODEL: &str = "average.bin";
const META: &str = "average.bin.meta.json";
const KIND: &str = "zoom8-scale-corrected-preflop-wide-snapshot-postflop-inference-v1";
const FORMAT: &str = "zoom8-scale-wide-checkpoint-v1";

pub fn sha256(path: &Path) -> io::Result<String> {
    let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
    let mut f = File::open(path)?;
    let mut buffer = vec![0u8; 1 << 18];
    loop {
        let n = f.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    Ok(hash
        .finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}
pub fn write_new(path: &Path, data: &impl Serialize) -> io::Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(&mut file, data)?;
    file.write_all(b"\n")?;
    file.sync_all()
}
pub fn read<T: serde::de::DeserializeOwned>(path: &Path) -> io::Result<T> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}
pub fn check_deadline(deadline: Instant) -> io::Result<()> {
    if Instant::now() >= deadline {
        Err(Error::new(io::ErrorKind::TimedOut, "pilot deadline"))
    } else {
        Ok(())
    }
}
pub fn directory(run: &Path, boundary: u64) -> PathBuf {
    run.join(format!("checkpoint-{boundary}"))
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub format: String,
    pub boundary: u64,
    pub config_sha256: String,
    pub bucket_sha256: BTreeMap<String, String>,
    pub source_fingerprint: String,
    pub snapshot_count: u64,
    pub files: BTreeMap<String, String>,
    pub corrected_rows: usize,
}
impl Manifest {
    fn metadata(&self) -> serde_json::Value {
        let mut value = serde_json::json!({"format":KIND,"iteration":self.boundary,"inference_only":true,"model_sha256":self.files[MODEL],
            "config_sha256":self.config_sha256,"bucket_sha256":self.bucket_sha256,"checkpoint_sha256":self.files[RAW],
            "snapshot_sha256":self.files[POST],"overlay_sha256":self.files[OVERLAY],"snapshot_count":self.snapshot_count,
            "preflop_source":"corrected full-opponent own-reach counts at completed boundaries; missing uniform",
            "postflop_source":"native pure rounded postflop snapshot mean; missing uniform",
            "source_preflop_fingerprint":self.source_fingerprint,"corrected_preflop_rows":self.corrected_rows});
        if cfg!(feature="public-state") {
            value["information_mode"] = serde_json::json!("public_state_v1");
            value["recall_scope"] = serde_json::json!("imperfect recall: postflop cumulative public history discarded, monetary geometry quantized; no convergence guarantee");
        }
        if cfg!(feature="compact-average") {value["average_storage"] = serde_json::json!("lossless-packed-v1");}
        value
    }
}
pub fn aliases(run: &Path, dir: &Path, m: &Manifest) -> io::Result<()> {
    for (file, suffix) in [(MODEL, ".bin"), (META, ".bin.meta.json")] {
        let target = run.join(format!("average-{}{suffix}", m.boundary));
        if target.exists() {
            if sha256(&target)? != m.files[file] {
                return Err(Error::other("existing export alias has wrong hash"));
            }
        } else {
            fs::hard_link(dir.join(file), target)?;
        }
    }
    Ok(())
}
pub fn verify(run: &Path, c: &Config, config_sha: &str, boundary: u64) -> io::Result<Manifest> {
    let dir = directory(run, boundary);
    let m: Manifest = read(&dir.join("complete.json"))?;
    if m.format != FORMAT
        || m.boundary != boundary
        || m.config_sha256 != config_sha
        || m.bucket_sha256 != c.bucket_sha256
        || m.snapshot_count != boundary / c.snapshot_every
        || m.files.len() != 5
    {
        return Err(Error::other("incompatible corrected checkpoint manifest"));
    }
    for name in [RAW, POST, OVERLAY, MODEL, META] {
        if Some(&sha256(&dir.join(name))?) != m.files.get(name) {
            return Err(Error::other(format!("checkpoint hash mismatch: {name}")));
        }
    }
    if read::<serde_json::Value>(&dir.join(META))? != m.metadata()
        || zoom8_mccfr::wide_snapshot::snapshot_count(&dir.join(POST))? as u64 != m.snapshot_count
    {
        return Err(Error::other(
            "inconsistent model sidecar or postflop snapshot count",
        ));
    }
    Ok(m)
}
pub struct Parents<'a> {
    pub raw: &'a Store,
    pub post: &'a ResidentSnapshots,
    pub overlay: &'a Overlay,
    pub source: &'a FrozenPolicy,
}
pub fn publish(
    run: &Path,
    c: &Config,
    config_sha: &str,
    t: u64,
    p: Parents,
    deadline: Instant,
) -> io::Result<()> {
    check_deadline(deadline)?;
    let dst = directory(run, t);
    if dst.exists()
        || run.join(format!("average-{t}.bin")).exists()
        || run.join(format!("average-{t}.bin.meta.json")).exists()
    {
        return Err(Error::other(
            "immutable checkpoint or export path already exists",
        ));
    }
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(Error::other)?
        .as_nanos();
    let stage = run.join(format!(".stage-{t}-{}-{stamp}", std::process::id()));
    fs::create_dir(&stage)?;
    let raw = stage.join(RAW);
    let post = stage.join(POST);
    let overlay = stage.join(OVERLAY);
    let export = stage.join(MODEL);
    let started=Instant::now();
    zoom8_mccfr::io::save(p.raw, &raw)?;
    eprintln!("{}",serde_json::json!({"event":"scale-phase","phase":"raw-save","iteration":t,"seconds":started.elapsed().as_secs_f64()}));
    let started=Instant::now();
    p.post.save(&post)?;
    eprintln!("{}",serde_json::json!({"event":"scale-phase","phase":"snapshot-save","iteration":t,"seconds":started.elapsed().as_secs_f64()}));
    for path in [&raw, &post] {
        OpenOptions::new().write(true).open(path)?.sync_all()?;
    }
    let started=Instant::now();
    p.overlay.save_new(&overlay).map_err(Error::other)?;
    eprintln!("{}",serde_json::json!({"event":"scale-phase","phase":"corrected-average-save","iteration":t,"seconds":started.elapsed().as_secs_f64()}));
    check_deadline(deadline)?;
    hybrid::write_hybrid(&raw, &post, p.overlay, &export)?;
    let started=Instant::now();
    let mut files = BTreeMap::new();
    for name in [RAW, POST, OVERLAY, MODEL] {
        files.insert(name.to_string(), sha256(&stage.join(name))?);
    }
    let mut m = Manifest {
        format: FORMAT.into(),
        boundary: t,
        config_sha256: config_sha.into(),
        bucket_sha256: c.bucket_sha256.clone(),
        source_fingerprint: p.source.fingerprint().into(),
        snapshot_count: p.post.count() as u64,
        files,
        corrected_rows: p.overlay.row_count(),
    };
    write_new(&stage.join(META), &m.metadata())?;
    m.files.insert(META.into(), sha256(&stage.join(META))?);
    eprintln!("{}",serde_json::json!({"event":"scale-phase","phase":"checkpoint-hash","iteration":t,"seconds":started.elapsed().as_secs_f64()}));
    write_new(&stage.join("complete.json"), &m)?;
    check_deadline(deadline)?;
    fs::rename(&stage, &dst)?;
    aliases(run, &dst, &m)
}
