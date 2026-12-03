//! Read one frozen training checkpoint for evaluation or table play.
use super::{lazy_average::LazyAverage, Profile};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};
use zoom8_mccfr::{
    game::{BetSizing, GameConfig},
    sha_abstraction::tables::BucketTables,
    store::Store,
};

pub struct Checkpoint {
    pub game: GameConfig,
    pub sizing: BetSizing,
    pub tables: std::sync::Arc<BucketTables>,
    pub lazy: LazyAverage,
    pub store: Store,
    pub consumed: BTreeMap<String, String>,
    // Must outlive every lookup, including the final integrity check.
    _generation_lease: Option<File>,
}
fn sha(path: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let mut f = File::open(path)?;
    let mut h = ring::digest::Context::new(&ring::digest::SHA256);
    let mut bytes = [0; 65536];
    loop {
        let n = f.read(&mut bytes)?;
        if n == 0 {
            break;
        }
        h.update(&bytes[..n]);
    }
    Ok(h.finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}
fn validate_manifest(m: &Value) -> Result<(), String> {
    validate_manifest_mode(m, false)
}
fn validate_manifest_mode(m: &Value, live: bool) -> Result<(), String> {
    let boundary = m["completed_boundary"]
        .as_u64()
        .ok_or("manifest boundary")?;
    let snapshots = m["snapshots"].as_array().ok_or("snapshots")?;
    if m["format"] != "zoom8-lazy-growth-v1"
        || m["information_mode"] != "legacy"
        || m["snapshot_every"] != 1000
        || !([10000, 50000, 100000, 200000, 300000, 500000, 1000000].contains(&boundary)
            || (live && boundary > 0 && boundary % 1000 == 0))
        || snapshots.len() as u64 * 1000 != boundary
        || snapshots
            .iter()
            .enumerate()
            .any(|(i, s)| s["boundary"].as_u64() != Some((i as u64 + 1) * 1000))
        || m["post_model"]["verified_native_boundary"].as_u64() != Some(boundary)
        || m["post_model"]["scope"] != "postflop only"
        || m["profile"]["seed"] != m["seed"]
    {
        return Err("growth manifest lineage invalid".into());
    }
    let proof = &m["raw_proofs"][boundary.to_string()];
    let hash = proof["sha256"].as_str().ok_or("raw hash")?;
    if proof["boundary"].as_u64() != Some(boundary)
        || hash.len() != 64
        || !hash.bytes().all(|c| c.is_ascii_hexdigit())
    {
        return Err("raw proof missing".into());
    }
    Ok(())
}
fn bind(
    path: &Path,
    expected: &str,
    consumed: &mut BTreeMap<String, String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let digest = sha(path)?;
    if digest != expected {
        return Err(format!("bound input mismatch: {}", path.display()).into());
    }
    consumed.insert(path.to_string_lossy().into_owned(), digest);
    Ok(())
}
pub fn load(
    manifest_path: &Path,
    buckets: &Path,
    live: bool,
) -> Result<Checkpoint, Box<dyn std::error::Error>> {
    load_bound(manifest_path, buckets, live, true)
}

/// Play verifies the selected training boundary and every policy input.
/// Earlier raw regret tables are ancestry evidence used only in evaluation.
pub fn load_for_play(
    manifest_path: &Path,
    buckets: &Path,
    live: bool,
) -> Result<Checkpoint, Box<dyn std::error::Error>> {
    load_bound(manifest_path, buckets, live, false)
}

fn load_bound(
    manifest_path: &Path,
    buckets: &Path,
    live: bool,
    verify_ancestry: bool,
) -> Result<Checkpoint, Box<dyn std::error::Error>> {
    let manifest: Value = serde_json::from_reader(File::open(manifest_path)?)?;
    if live {
        validate_manifest_mode(&manifest, true)?
    } else {
        validate_manifest(&manifest)?;
    }
    let game: GameConfig = serde_json::from_value(manifest["game"].clone())?;
    game.validate()?;
    let sizing: BetSizing = serde_json::from_value(manifest["sizing"].clone())?;
    let profile: Profile = serde_json::from_value(manifest["profile"].clone())?;
    if game != profile.game || sizing != profile.sizing || game.bb != 200 || game.cap_bb != 10 {
        return Err("manifest profile/rules mismatch".into());
    }
    let paths: Vec<PathBuf> = if manifest.get("storage_archive").is_some() {
        vec![]
    } else {
        manifest["snapshots"]
            .as_array()
            .ok_or("snapshot list")?
            .iter()
            .map(|r| r["path"].as_str().map(PathBuf::from).ok_or("snapshot path"))
            .collect::<Result<_, _>>()?
    };
    // Keep this generation readable through the final hash check while live training rotates.
    let _generation_lease = if manifest["post_model"]["storage"] == "derive-from-raw-and-sums-v1" {
        let key = manifest["completed_boundary"].to_string();
        let raw = Path::new(
            manifest["raw_proofs"][key]["path"]
                .as_str()
                .ok_or("raw path")?,
        );
        let lease = File::open(raw.with_file_name("retention.lock"))?;
        lease.lock_shared()?;
        Some(lease)
    } else {
        None
    };
    let mut consumed = BTreeMap::from([(
        manifest_path.to_string_lossy().into_owned(),
        sha(manifest_path)?,
    )]);
    for name in ["meta.txt", "flop.u16", "turn.u16", "river.u16"] {
        bind(
            &buckets.join(name),
            manifest["bucket_sha256"][name]
                .as_str()
                .ok_or("bucket hash missing")?,
            &mut consumed,
        )?;
    }
    for (boundary, proof) in manifest["raw_proofs"]
        .as_object()
        .ok_or("raw proofs")?
        .iter()
    {
        if !verify_ancestry && *boundary != manifest["completed_boundary"].to_string() {
            continue;
        }
        let expected = proof["sha256"].as_str().ok_or("raw proof SHA")?;
        bind(
            Path::new(proof["path"].as_str().ok_or("raw proof path")?),
            expected,
            &mut consumed,
        )?;
    }
    for (p, r) in paths.iter().zip(manifest["snapshots"].as_array().unwrap()) {
        if manifest.get("storage_archive").is_some() {
            continue;
        }
        let digest = sha(p)?;
        if Some(digest.as_str()) != r["sha256"].as_str() {
            return Err("snapshot SHA mismatch".into());
        }
        consumed.insert(p.to_string_lossy().into_owned(), digest);
    }
    let lazy = if let Some(a) = manifest.get("storage_archive") {
        let path = Path::new(a["path"].as_str().ok_or("archive path")?);
        bind(
            path,
            a["sha256"].as_str().ok_or("archive SHA")?,
            &mut consumed,
        )?;
        let hashes = manifest["snapshots"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| {
                s["sha256"]
                    .as_str()
                    .map(str::to_owned)
                    .ok_or("snapshot SHA")
            })
            .collect::<Result<Vec<_>, _>>()?;
        LazyAverage::load_bound_history(
            path,
            a["sha256"].as_str().ok_or("history SHA")?,
            a["format"].as_str().ok_or("history format")?,
            &profile,
            &hashes,
            6 * 1024 * 1024 * 1024,
            crate::lazy_average::disk_history::CACHE_BYTES,
        )?
    } else {
        LazyAverage::load(&paths, &profile, 6 * 1024 * 1024 * 1024)?
    };
    for (path, digest) in lazy.history_dependencies() {
        consumed.insert(path.to_string_lossy().into_owned(), digest);
    }
    let tables = BucketTables::load(buckets)?;
    let store = if manifest["post_model"]["storage"] == "derive-from-raw-and-sums-v1" {
        let boundary = manifest["completed_boundary"].as_u64().ok_or("boundary")?;
        let raw = manifest["raw_proofs"][boundary.to_string()]["path"]
            .as_str()
            .ok_or("raw path")?;
        let sums = Path::new(manifest["post_sums"]["path"].as_str().ok_or("sums path")?);
        bind(
            sums,
            manifest["post_sums"]["sha256"].as_str().ok_or("sums SHA")?,
            &mut consumed,
        )?;
        if zoom8_mccfr::wide_snapshot::snapshot_count(sums)? as u64 != crate::postflop_schedule::expected_count(&manifest)? {
            return Err("snapshot count mismatch".into());
        }
        let store = zoom8_mccfr::io::load(Path::new(raw), 0, 0)?;
        zoom8_mccfr::wide_snapshot::export_average_in_place(&store, Some(sums))?;
        store
    } else {
        let post = manifest["post_model"]["path"]
            .as_str()
            .ok_or("proved post-model path required")?;
        let digest = sha(Path::new(post))?;
        if Some(digest.as_str()) != manifest["post_model"]["sha256"].as_str() {
            return Err("post model hash mismatch".into());
        }
        consumed.insert(post.into(), digest);
        let sidecar = format!("{post}.meta.json");
        let meta: Value = serde_json::from_reader(File::open(&sidecar)?)?;
        let boundary = manifest["completed_boundary"].as_u64().unwrap();
        if meta["iteration"] != manifest["completed_boundary"]
            || meta["checkpoint_sha256"] != manifest["raw_proofs"][boundary.to_string()]["sha256"]
            || meta["model_sha256"] != manifest["post_model"]["sha256"]
            || meta["config_sha256"] != manifest["native_config_sha256"]
            || meta["snapshot_count"].as_u64() != Some(crate::postflop_schedule::expected_count(&manifest)?)
            || meta["information_mode"].as_str().unwrap_or("legacy") != "legacy"
        {
            return Err("post sidecar does not bind proved legacy native boundary".into());
        }
        consumed.insert(sidecar.clone(), sha(Path::new(&sidecar))?);
        zoom8_mccfr::io::load(Path::new(post), 0, 0)?
    };
    Ok(Checkpoint {
        game,
        sizing,
        tables: std::sync::Arc::new(tables),
        lazy,
        store,
        consumed,
        _generation_lease,
    })
}
impl Checkpoint {
    pub fn verify_inputs(&self) -> Result<(), Box<dyn std::error::Error>> {
        for (path, digest) in &self.consumed {
            if sha(Path::new(path))? != *digest {
                return Err(format!("input changed: {path}").into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn manifest_rejects_unproved_or_cross_boundary_post_reuse() {
        let hash = "a".repeat(64);
        let valid = json!({"format":"zoom8-lazy-growth-v1","information_mode":"legacy","completed_boundary":10000,"snapshot_every":1000,"seed":11,"profile":{"seed":11},
        "snapshots":(1..=10).map(|i|json!({"boundary":i*1000})).collect::<Vec<_>>(),
        "post_model":{"verified_native_boundary":10000,"scope":"postflop only"},
        "raw_proofs":{"10000":{"boundary":10000,"matched":true,"sha256":hash,"reference_sha256":hash}}});
        assert!(validate_manifest(&valid).is_ok());
        for (field, value) in [
            ("completed_boundary", json!(50000)),
            ("format", json!("other")),
            ("information_mode", json!("public_state_v1")),
        ] {
            let mut m = valid.clone();
            m[field] = value;
            assert!(validate_manifest(&m).is_err());
        }
        let mut m = valid.clone();
        m["profile"]["seed"] = json!(22);
        assert!(validate_manifest(&m).is_err());
        let mut m = valid.clone();
        m["post_model"]["verified_native_boundary"] = json!(50000);
        assert!(validate_manifest(&m).is_err());
    }
    #[test]
    fn changed_bound_input_is_rejected() {
        let dir = Path::new("E:/eightzoom/outputs/zoom8-test-temp");
        std::fs::create_dir_all(dir).unwrap();
        let p = dir.join(format!("zoom8-growth-bound-{}.bin", std::process::id()));
        std::fs::write(&p, b"original table").unwrap();
        let expected = sha(&p).unwrap();
        let mut receipt = BTreeMap::new();
        assert!(bind(&p, &expected, &mut receipt).is_ok());
        std::fs::write(&p, b"different table").unwrap();
        assert!(bind(&p, &expected, &mut receipt).is_err());
        std::fs::remove_file(p).unwrap();
    }
    #[test]
    fn enlarged_growth_boundaries_require_complete_snapshot_lineage() {
        for boundary in [300000u64, 500000, 1000000] {
            let mut m = json!({"format":"zoom8-lazy-growth-v1","information_mode":"legacy","completed_boundary":boundary,"snapshot_every":1000,"seed":11,"profile":{"seed":11},
            "snapshots":(1..=boundary/1000).map(|i|json!({"boundary":i*1000})).collect::<Vec<_>>(),
            "post_model":{"verified_native_boundary":boundary,"scope":"postflop only"},
            "raw_proofs":{boundary.to_string():{"boundary":boundary,"sha256":"a".repeat(64)}}});
            assert!(validate_manifest(&m).is_ok());
            m["snapshots"].as_array_mut().unwrap().pop();
            assert!(validate_manifest(&m).is_err());
        }
    }
    #[test]
    fn live_checkpoint_smoke_does_not_expand_frozen_acceptance_by_default() {
        let m = json!({"format":"zoom8-lazy-growth-v1","information_mode":"legacy","completed_boundary":2000,"snapshot_every":1000,"seed":11,"profile":{"seed":11},"snapshots":[{"boundary":1000},{"boundary":2000}],"post_model":{"verified_native_boundary":2000,"scope":"postflop only"},"raw_proofs":{"2000":{"boundary":2000,"sha256":"a".repeat(64)}}});
        assert!(validate_manifest(&m).is_err());
        assert!(validate_manifest_mode(&m, true).is_ok());
        let mut bad = m;
        bad["snapshots"].as_array_mut().unwrap().pop();
        assert!(validate_manifest_mode(&bad, true).is_err());
    }
}
