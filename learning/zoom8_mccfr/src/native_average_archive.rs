//! Incremental V7 archive, paired with a native checkpoint from the same quiescent state.
//! The native reference is transient and explicit in this pilot. Only deltas and
//! provenance are retained. No decompression is added to the training lookup.
use crate::{native_delta, native_delta_aux as aux, store::Store, wide_snapshot};
use ring::digest::{Context, SHA256};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};
type R<T> = io::Result<T>;
const SRC: &str = "native-marker.json";
const MANIFEST: &str = "archive.json";
const BLUE: &str = "blueprint.bin";
const SNAP: &str = "snapshots.sum";
const ARENA: &str = "arena.delta";
const HEAD: &str = "snapshot.header";
const PAY: &str = "snapshot-payload.delta";
const SIDE: [(&str, &str, &str); 2] = [
    ("preflop-fill.bin", "preflop_fill_sha256", "fill.delta"),
    ("v7-street-stats.bin", "street_stats_sha256", "flags.delta"),
];
fn check(ok: bool, msg: &str) -> R<()> {
    if ok {
        Ok(())
    } else {
        Err(io::Error::new(io::ErrorKind::InvalidData, msg.to_owned()))
    }
}
fn json_file(p: &Path) -> R<Value> {
    Ok(serde_json::from_reader(File::open(p)?)?)
}
fn hash(path: &Path) -> R<String> {
    let mut f = File::open(path)?;
    let mut h = Context::new(&SHA256);
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

// Native full checkpoints enumerate rows in table scan order; the delta uses
// stable slot order. Match every key/shape/offset, and hash the unchanged-order
// arena bytes independently, before accepting the reference as the same state.
fn verify_reference(store: &Store, path: &Path, source: &Value, arena: &Value) -> R<()> {
    let mut file = File::open(path)?;
    let mut h = [0; 24];
    file.read_exact(&mut h)?;
    let mut file_hash = Context::new(&SHA256);
    file_hash.update(&h);
    let mut row_count = u64::from_le_bytes(h[8..16].try_into().unwrap());
    let slots = u64::from_le_bytes(h[16..24].try_into().unwrap());
    check(
        &h[..8] == b"PLBP4\0\0\0" && source["infosets"] == row_count && source["slots"] == slots,
        "native full header differs",
    )?;
    let mut buf = vec![0; 18 * (1 << 16)];
    let mut compare = native_delta::VerifyRows(store);
    while row_count > 0 {
        let n = row_count.min((buf.len() / 18) as u64) as usize;
        let data = &mut buf[..n * 18];
        file.read_exact(data)?;
        file_hash.update(data);
        compare.write_all(data)?;
        row_count -= n as u64;
    }
    let mut values = Context::new(&SHA256);
    let mut left = slots
        .checked_mul(4)
        .ok_or_else(|| io::Error::other("invalid slot length"))?;
    while left > 0 {
        let n = left.min(buf.len() as u64) as usize;
        file.read_exact(&mut buf[..n])?;
        values.update(&buf[..n]);
        file_hash.update(&buf[..n]);
        left -= n as u64;
    }
    let hex = |ctx: Context| {
        ctx.finish()
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    check(
        file.read(&mut h)? == 0
            && source["checkpoint_sha256"] == hex(file_hash)
            && arena["arena_sha256"] == hex(values),
        "native full reference bytes differ from live state",
    )
}
fn durable(path: &Path, bytes: &[u8]) -> R<()> {
    let mut f = File::create_new(path)?;
    f.write_all(bytes)?;
    f.sync_all()
}
fn publish<F>(out: &Path, f: F) -> R<Value>
where
    F: FnOnce(&Path) -> R<Value>,
{
    static NONCE: AtomicU64 = AtomicU64::new(0);
    check(!out.try_exists()?, "output already exists")?;
    let dir = out.with_added_extension(format!(
        "{}.{}.partial",
        std::process::id(),
        NONCE.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&dir)?;
    let result = f(&dir).and_then(|v| {
        fs::rename(&dir, out)?;
        Ok(v)
    });
    if result.is_err() {
        for entry in fs::read_dir(&dir)?.flatten() {
            if entry.file_type()?.is_file() {
                let _ = fs::remove_file(entry.path());
            }
        }
        let _ = fs::remove_dir(&dir);
    }
    result
}
fn snap_path(base: &Path) -> R<Option<PathBuf>> {
    let p = base.join(SNAP);
    Ok(p.try_exists()?.then_some(p))
}
fn prefix_len(p: &Path) -> R<u64> {
    // Native reader verifies width (PLSA1 or PLSA2), count, every boundary and exact EOF.
    let k = wide_snapshot::snapshot_count(p)?;
    (k as u64)
        .checked_mul(8)
        .and_then(|v| v.checked_add(24))
        .ok_or_else(|| io::Error::other("overflow in snapshot header"))
}
fn snapshot_marker(dir: &Path, m: &Value) -> R<Option<PathBuf>> {
    let p = snap_path(dir)?;
    match &p {
        Some(path) => check(
            m["snapshot_sha256"].is_string()
                && Some(wide_snapshot::snapshot_count(path)? as u64)
                    == m["snapshot_count"].as_u64(),
            "snapshot schedule mismatch",
        )?,
        None => check(
            m["snapshot_sha256"].is_null() && m["snapshot_count"] == 0,
            "missing native snapshots",
        )?,
    }
    Ok(p)
}
fn identity(last: &Value, next: &Value) -> R<()> {
    for k in ["seed", "config_sha256", "rules", "bucket_hashes"] {
        check(
            !last[k].is_null() && last[k] == next[k],
            "archive seed/rules/config mismatch",
        )?;
    }
    for k in ["iteration", "snapshot_count", "infosets", "slots"] {
        let a = last[k]
            .as_u64()
            .ok_or_else(|| io::Error::other("invalid marker counter"))?;
        let b = next[k]
            .as_u64()
            .ok_or_else(|| io::Error::other("invalid marker counter"))?;
        check(
            if k == "iteration" { a < b } else { a <= b },
            "archive counters went backwards",
        )?;
    }
    Ok(())
}
struct Link {
    path: PathBuf,
    manifest: Value,
    source: Value,
}
fn chain(base: &Path, prior: &[PathBuf]) -> R<(Value, String, Vec<Link>)> {
    let base_m = base.join("complete.json");
    let m = json_file(&base_m)?;
    let mut parent = hash(&base_m)?;
    let mut parent_m = m.clone();
    let mut links = Vec::new();
    for p in prior {
        let archive = p.join(MANIFEST);
        let v = json_file(&archive)?;
        check(
            v["version"] == "v7-native-average-v1" && v["parent"] == parent,
            "wrong archive parent",
        )?;
        check(
            v["files"][SRC] == hash(&p.join(SRC))?,
            "incorrect original marker",
        )?;
        let source = json_file(&p.join(SRC))?;
        identity(&parent_m, &source)?;
        let kind = v["snapshot_kind"].as_str().unwrap_or("");
        check(
            matches!(kind, "absent" | "inherited" | "payload"),
            "unrecognized snapshot treatment",
        )?;
        check(
            match kind {
                "absent" => source["snapshot_count"] == 0 && source["snapshot_sha256"].is_null(),
                "inherited" => {
                    source["snapshot_sha256"].is_string()
                        && source["snapshot_sha256"] == parent_m["snapshot_sha256"]
                }
                _ => source["snapshot_sha256"].is_string(),
            },
            "incorrect recorded average ancestry",
        )?;
        let mut names = vec![ARENA, SIDE[0].2, SIDE[1].2];
        if kind == "payload" {
            names.extend([HEAD, PAY]);
        }
        for n in names {
            check(
                v["files"][n] == hash(&p.join(n))?,
                "archive file hash mismatch",
            )?;
        }
        parent = hash(&archive)?;
        parent_m = source.clone();
        links.push(Link {
            path: p.clone(),
            manifest: v,
            source,
        });
    }
    Ok((m, parent, links))
}
fn paths(links: &[Link], name: &str) -> Vec<PathBuf> {
    links
        .iter()
        .filter(|l| name != PAY || l.manifest["snapshot_kind"] == "payload")
        .map(|l| l.path.join(name))
        .collect()
}

pub fn seal(
    store: &Store,
    base: &Path,
    prior: &[PathBuf],
    native_reference: &Path,
    out: &Path,
) -> R<Value> {
    let (base_m, parent, links) = chain(base, prior)?;
    let previous = links.last().map_or(&base_m, |l| &l.source);
    let src_path = native_reference.join("complete.json");
    let src = json_file(&src_path)?;
    identity(previous, &src)?;
    check(
        src["infosets"] == store.infosets() as u64 && src["slots"] == store.used_slots(),
        "reference and live store extents differ",
    )?;
    let source_snap = snapshot_marker(native_reference, &src)?;
    let base_snap = snapshot_marker(base, &base_m)?;
    publish(out, |dst| {
        let arena = native_delta::save_checked(
            store,
            &base.join(BLUE),
            &paths(&links, ARENA),
            &dst.join(ARENA),
        )?;
        verify_reference(store, &native_reference.join(BLUE), &src, &arena)?;
        let parent_bp = links.last().map_or(&base_m["checkpoint_sha256"], |l| {
            &l.manifest["arena"]["blueprint_sha256"]
        });
        check(
            &arena["parent_blueprint_sha256"] == parent_bp,
            "base strategy hash mismatch",
        )?;
        let mut files = serde_json::Map::new();
        files.insert(ARENA.into(), json!(hash(&dst.join(ARENA))?));
        let mut side = serde_json::Map::new();
        for (name, field, delta) in SIDE {
            let report = aux::save(
                Some(&base.join(name)),
                &paths(&links, delta),
                &dst.join(delta),
                |w| {
                    io::copy(&mut File::open(native_reference.join(name))?, w)?;
                    Ok(())
                },
            )?;
            check(
                src[field] == report.sha256,
                "reference sidecar digest mismatch",
            )?;
            files.insert(delta.into(), json!(hash(&dst.join(delta))?));
            side.insert(name.into(), json!(report));
        }
        let mut snap = Value::Null;
        let kind = if let Some(p) = source_snap {
            check(
                src["snapshot_sha256"] == hash(&p)?,
                "wrong snapshot reference digest",
            )?;
            if src["snapshot_sha256"] == previous["snapshot_sha256"] {
                "inherited"
            } else {
                let skip = prefix_len(&p)?;
                let mut f = File::open(&p)?;
                let mut head = vec![0; usize::try_from(skip).map_err(io::Error::other)?];
                f.read_exact(&mut head)?;
                durable(&dst.join(HEAD), &head)?;
                let base_skip = base_snap
                    .as_deref()
                    .map(prefix_len)
                    .transpose()?
                    .unwrap_or(0);
                let report = aux::save_payload(
                    base_snap.as_deref(),
                    base_skip,
                    &paths(&links, PAY),
                    &dst.join(PAY),
                    |w| {
                        io::copy(&mut f, w)?;
                        Ok(())
                    },
                )?;
                snap = json!(report);
                for n in [HEAD, PAY] {
                    files.insert(n.into(), json!(hash(&dst.join(n))?));
                }
                "payload"
            }
        } else {
            "absent"
        };
        durable(&dst.join(SRC), &fs::read(&src_path)?)?;
        files.insert(SRC.into(), json!(hash(&dst.join(SRC))?));
        let manifest = json!({"version":"v7-native-average-v1","parent":parent,"files":files,"arena":arena,
            "sidecars":side,"snapshot_kind":kind,"snapshot_payload":snap});
        durable(&dst.join(MANIFEST), &serde_json::to_vec_pretty(&manifest)?)?;
        Ok(manifest)
    })
}
pub fn restore(base: &Path, archives: &[PathBuf], out: &Path) -> R<Value> {
    let (m, _, links) = chain(base, archives)?;
    let tip = links
        .last()
        .ok_or_else(|| io::Error::other("empty archive chain"))?;
    let base_snap = snapshot_marker(base, &m)?;
    publish(out, |dst| {
        let bp =
            native_delta::materialize(&base.join(BLUE), &paths(&links, ARENA), &dst.join(BLUE))?;
        check(
            bp["blueprint_sha256"] == tip.manifest["arena"]["blueprint_sha256"],
            "incorrect materialized blueprint",
        )?;
        let mut target = tip.source.clone();
        target["checkpoint_sha256"] = bp["blueprint_sha256"].clone();
        for (name, k, delta) in SIDE {
            let v = aux::restore(
                Some(&base.join(name)),
                &paths(&links, delta),
                &dst.join(name),
            )?;
            check(target[k] == v.sha256, "incorrect restored sidecar")?;
        }
        if target["snapshot_sha256"].is_string() {
            if let Some(l) = links
                .iter()
                .rev()
                .find(|l| l.manifest["snapshot_kind"] == "payload")
            {
                let prefix = fs::read(l.path.join(HEAD))?;
                let skip = base_snap
                    .as_deref()
                    .map(prefix_len)
                    .transpose()?
                    .unwrap_or(0);
                let value = aux::restore_payload(
                    base_snap.as_deref(),
                    skip,
                    &paths(&links, PAY),
                    &dst.join(SNAP),
                    &prefix,
                )?;
                check(
                    l.manifest["snapshot_payload"]["sha256"] == value.sha256,
                    "incorrect average payload",
                )?;
            } else {
                fs::copy(
                    base_snap
                        .as_deref()
                        .ok_or_else(|| io::Error::other("missing inherited snapshot"))?,
                    dst.join(SNAP),
                )?;
                fs::OpenOptions::new()
                    .write(true)
                    .open(dst.join(SNAP))?
                    .sync_all()?;
            }
            check(
                target["snapshot_sha256"] == hash(&dst.join(SNAP))?,
                "restored strategy average hash mismatch",
            )?;
        }
        snapshot_marker(dst, &target)?;
        durable(
            &dst.join("complete.json"),
            &serde_json::to_vec_pretty(&target)?,
        )?;
        Ok(target)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{checkpoint_io, snapshot};
    use std::sync::atomic::Ordering::Relaxed;
    fn cp(root: &Path, n: u64, store: &Store, old: Option<&Path>, fold: bool) -> PathBuf {
        let p = root.join(format!("c{n}"));
        fs::create_dir(&p).unwrap();
        checkpoint_io::save(store, &p.join(BLUE)).unwrap();
        for (name, _, _) in SIDE {
            fs::write(p.join(name), format!("{name} {n}")).unwrap();
        }
        if fold {
            snapshot::accumulate_into(
                store,
                &old.map_or_else(|| root.join("missing"), |x| x.join(SNAP)),
                &p.join(SNAP),
            )
            .unwrap();
        } else if let Some(o) = old {
            fs::copy(o.join(SNAP), p.join(SNAP)).unwrap();
        }
        let present = p.join(SNAP).is_file();
        let marker = json!({"seed":11,"config_sha256":"abc","rules":"test","bucket_hashes":{"a":"test"},
            "iteration":n,"infosets":store.infosets(),"slots":store.used_slots(),
            "checkpoint_sha256":hash(&p.join(BLUE)).unwrap(),"snapshot_count":if present{wide_snapshot::snapshot_count(&p.join(SNAP)).unwrap()}else{0},
            "snapshot_sha256":present.then(||hash(&p.join(SNAP)).unwrap()),"preflop_fill_sha256":hash(&p.join(SIDE[0].0)).unwrap(),
            "street_stats_sha256":hash(&p.join(SIDE[1].0)).unwrap()});
        fs::write(
            p.join("complete.json"),
            serde_json::to_vec(&marker).unwrap(),
        )
        .unwrap();
        p
    }
    #[test]
    fn first_fold_header_growth_inherit_restore_and_detect_corruption() {
        let root = std::env::temp_dir().join(format!("zoom8-avg-cp-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let store = Store::with_packed_index(512, 512);
        let f = store.infoset(13, 2, 2, 169, false);
        let base = cp(&root, 0, &store, None, false);
        store.raw(f.offset, 2).at(0).store(10, Relaxed);
        let c1 = cp(&root, 1, &store, None, true);
        let d1 = root.join("d1");
        assert_eq!(
            seal(&store, &base, &[], &c1, &d1).unwrap()["snapshot_kind"],
            "payload"
        );
        let g = store.infoset(25, 3, 3, 200, false);
        store.raw(g.offset, 3).at(1).store(14, Relaxed);
        let c2 = cp(&root, 2, &store, Some(&c1), true);
        let d2 = root.join("d2");
        assert_eq!(
            seal(&store, &base, std::slice::from_ref(&d1), &c2, &d2).unwrap()["snapshot_kind"],
            "payload"
        );
        // A full baseline that already contains an average has a nonzero
        // payload offset; a subsequent fold enlarges its coverage header.
        let preexisting = root.join("from-first-native-fold");
        seal(&store, &c1, &[], &c2, &preexisting).unwrap();
        let second = root.join("rematerialized-second-fold");
        restore(&c1, &[preexisting], &second).unwrap();
        assert_eq!(
            hash(&c2.join(SNAP)).unwrap(),
            hash(&second.join(SNAP)).unwrap()
        );
        store.raw(f.offset, 2).at(1).store(42, Relaxed);
        let c3 = cp(&root, 3, &store, Some(&c2), false);
        let d3 = root.join("d3");
        let mut prior = vec![d1.clone(), d2.clone()];
        assert_eq!(
            seal(&store, &base, &prior, &c3, &d3).unwrap()["snapshot_kind"],
            "inherited"
        );
        prior.push(d3.clone());
        assert!(!d3.join(PAY).exists());
        let r = root.join("r");
        let m = restore(&base, &prior, &r).unwrap();
        for n in [SNAP, SIDE[0].0, SIDE[1].0] {
            assert_eq!(fs::read(r.join(n)).unwrap(), fs::read(c3.join(n)).unwrap());
        }
        verify_reference(
            &store,
            &r.join(BLUE),
            &m,
            &json_file(&d3.join(MANIFEST)).unwrap()["arena"],
        )
        .unwrap();
        assert!(restore(&base, &[d2.clone(), d1.clone()], &root.join("badorder")).is_err());
        let unrelated = Store::with_packed_index(512, 512);
        unrelated.infoset(81, 2, 2, 169, false);
        unrelated.infoset(82, 3, 3, 200, false);
        assert!(seal(&unrelated, &c2, &[], &c3, &root.join("wrong-keys")).is_err());
        let extra = root.join("from-native-base");
        seal(&store, &c2, &[], &c3, &extra).unwrap();
        let rx = root.join("rx");
        restore(&c2, &[extra], &rx).unwrap();
        assert_eq!(
            fs::read(rx.join(SNAP)).unwrap(),
            fs::read(c3.join(SNAP)).unwrap()
        );
        fs::write(d1.join(PAY), b"corrupt").unwrap();
        assert!(restore(&base, &prior, &root.join("corrupt")).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
