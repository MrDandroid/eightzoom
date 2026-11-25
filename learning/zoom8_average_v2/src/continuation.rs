//! Extend only the runtime publication schedule. The copied pilot config remains
//! the profile origin and the parent bundle is opened read-only on its own volume.
use super::{bundle, load_config, Config, Session};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs::{self, OpenOptions},
    io::{self, Error, Write},
    path::{Path, PathBuf},
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};
use zoom8_mccfr::trainer::Bucketer;

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Plan {
    format: String,
    parent_run: PathBuf,
    parent_manifest_sha256: String,
    parent: bundle::Manifest,
    checkpoints: [u64; 2],
}

fn child_path(parent: &Path, out: &Path) -> io::Result<PathBuf> {
    let out = std::path::absolute(out)?;
    let path = if out.try_exists()? {
        fs::canonicalize(&out)?
    } else {
        let container = out
            .parent()
            .ok_or_else(|| Error::other("missing child container"))?;
        fs::canonicalize(container)?.join(
            out.file_name()
                .ok_or_else(|| Error::other("invalid child name"))?,
        )
    };
    if path.starts_with(parent) || parent.starts_with(&path) {
        return Err(Error::other(
            "parent and child directories must be disjoint",
        ));
    }
    Ok(path)
}

pub(super) fn execute<B: Bucketer>(
    c: &Config,
    buckets: &B,
    parent: &Path,
    out: &Path,
    base: u64,
    checkpoints: [u64; 2],
    target: u64,
    resume: bool,
    deadline: Instant,
) -> io::Result<Value> {
    if !c.checkpoints.contains(&base)
        || base >= checkpoints[0]
        || checkpoints[0] >= checkpoints[1]
        || !checkpoints.contains(&target)
        || checkpoints.iter().any(|t| t % c.average_every != 0)
    {
        return Err(Error::other("invalid continuation boundaries"));
    }
    let parent = fs::canonicalize(parent)?;
    let out = child_path(&parent, out)?;
    let parent_config = parent.join("config.json");
    let bytes = fs::read(&parent_config)?;
    let parent_rules: Config = serde_json::from_slice(&bytes)?;
    if parent_rules != *c {
        return Err(Error::other(format!(
            "parent configuration or rules differ (parent cap={}BB, requested cap={}BB); changed rules require a new run",
            parent_rules.game.cap_bb, c.game.cap_bb,
        )));
    }
    let config_sha = bundle::sha256(&parent_config)?;
    let manifest = bundle::verify(&parent, c, &config_sha, base)?;
    let plan = Plan {
        format: "zoom8-corrected-average-continuation-v1".into(),
        parent_manifest_sha256: bundle::sha256(
            &bundle::directory(&parent, base).join("complete.json"),
        )?,
        parent_run: parent.clone(),
        parent: manifest,
        checkpoints,
    };
    let lock_path = out.join("continuation.lock");
    let lock = if resume {
        OpenOptions::new().read(true).write(true).open(lock_path)?
    } else {
        fs::create_dir(&out)?;
        OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(lock_path)?
    };
    lock.try_lock().map_err(Error::other)?;
    let config_file = out.join("config.json");
    let plan_file = out.join("continuation-plan.json");
    if resume {
        if fs::read(&config_file)? != bytes || bundle::read::<Plan>(&plan_file)? != plan {
            return Err(Error::other("continuation parent or child plan changed"));
        }
    } else {
        let mut cfg = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(config_file)?;
        cfg.write_all(&bytes)?;
        cfg.sync_all()?;
        bundle::write_new(&plan_file, &plan)?;
    }

    let mut latest = None;
    let mut gap = false;
    for t in checkpoints {
        let cp = bundle::directory(&out, t);
        if cp.try_exists()? {
            if gap || t > target {
                return Err(Error::other(
                    "checkpoint gap or target predates latest checkpoint",
                ));
            }
            let m = bundle::verify(&out, c, &config_sha, t)?;
            bundle::aliases(&out, &cp, &m)?;
            latest = Some(m);
        } else {
            if out.join(format!("average-{t}.bin")).try_exists()?
                || out
                    .join(format!("average-{t}.bin.meta.json"))
                    .try_exists()?
            {
                return Err(Error::other(
                    "export exists without its committed checkpoint",
                ));
            }
            gap = true;
        }
    }
    let source_run = if latest.is_some() { &out } else { &parent };
    let source = latest.as_ref().unwrap_or(&plan.parent);
    let offset = source.boundary;
    let mut session = Session::open(c, buckets, source_run, &config_sha, Some(source), deadline)?;
    let mut completed = offset;
    let mut failure = None;
    while completed < target {
        match session.advance(c, &out, &config_sha, completed, &checkpoints, deadline) {
            Ok(()) => completed += c.average_every,
            Err(e) => {
                failure = Some(e.to_string());
                break;
            }
        }
    }
    let last = checkpoints
        .iter()
        .rev()
        .find(|&&t| bundle::directory(&out, t).join("complete.json").is_file())
        .copied()
        .unwrap_or(base);
    Ok(
        json!({"status":if failure.is_none(){"completed"}else{"halted"},"reason":failure,"seed":c.seed,
        "requested_target":target,"last_completed_cycle_and_checkpoint_work":completed,"latest_checkpoint":last,
        "native_iterations_executed":offset+session.trainer.iterations.load(Relaxed),"resume_from":offset,
        "config_sha256":config_sha,"bucket_sha256":c.bucket_sha256,"run_directory":out}),
    )
}

pub(crate) fn cli(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let mut seed = None;
    let mut buckets = None;
    let mut parent = None;
    let mut out = None;
    let mut target = None;
    let mut seconds = None;
    let mut resume = false;
    while let Some(flag) = args.next() {
        if flag == "--resume" {
            resume = true;
            continue;
        }
        let v = args.next().ok_or("missing continuation argument")?;
        match flag.as_str() {
            "--seed" => seed = Some(v.parse::<u64>().map_err(|_| "invalid seed")?),
            "--target" => target = Some(v.parse::<u64>().map_err(|_| "invalid target")?),
            "--seconds" => seconds = Some(v.parse::<u64>().map_err(|_| "invalid seconds")?),
            "--buckets" => buckets = Some(PathBuf::from(v)),
            "--parent-run" => parent = Some(PathBuf::from(v)),
            "--out-dir" => out = Some(PathBuf::from(v)),
            _ => return Err(format!("unknown continuation flag {flag}")),
        }
    }
    let seed = seed
        .filter(|s| [11, 22, 33].contains(s))
        .ok_or("requires seed 11, 22 or 33")?;
    let target = target
        .filter(|t| [75000, 100000].contains(t))
        .ok_or("requires target 75000 or 100000")?;
    let seconds = seconds
        .filter(|t| (1..=1800).contains(t))
        .ok_or("requires seconds 1..=1800")?;
    let deadline = Instant::now() + Duration::from_secs(seconds);
    let parent = parent.ok_or("requires --parent-run")?;
    let out = out.ok_or("requires --out-dir")?;
    let (c, tables) = load_config(seed, &buckets.ok_or("requires --buckets")?)?;
    let result = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .map_err(|e| e.to_string())?
        .install(|| {
            execute(
                &c,
                &tables,
                &parent,
                &out,
                50000,
                [75000, 100000],
                target,
                resume,
                deadline,
            )
        })
        .map_err(|e| e.to_string())?;
    println!("{result}");
    if result["status"] != "completed" {
        return Err("continuation halted; inspect structured summary".into());
    }
    Ok(())
}
#[cfg(test)]
mod continuation_tests {
    use super::super::{
        tests::{config, root, run, Cards},
        *,
    };

    fn child(
        c: &Config,
        parent: &Path,
        out: &Path,
        target: u64,
        resume: bool,
    ) -> io::Result<Value> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                continuation::execute(
                    c,
                    &Cards,
                    parent,
                    out,
                    2,
                    [4, 6],
                    target,
                    resume,
                    Instant::now() + Duration::from_secs(60),
                )
            })
    }
    fn inventory(root: &Path) -> BTreeMap<PathBuf, String> {
        let mut files = BTreeMap::new();
        for entry in fs::read_dir(root).unwrap() {
            let p = entry.unwrap().path();
            if p.is_dir() {
                files.extend(inventory(&p));
            } else {
                files.insert(p.clone(), bundle::sha256(&p).unwrap());
            }
        }
        files
    }

    #[test]
    fn current_rules_reject_legacy_five_bb_parent_before_creating_output() {
        let current = config();
        let mut old = current.clone();
        old.game.cap_bb = 5;
        old.format = "zoom8-corrected-early-pilot-config-v1".into();
        let parent = root("old-rake-parent");
        let out = root("new-rake-child");
        run(&old, &parent, 2, false).unwrap();
        let before = inventory(&parent);
        assert!(child(&current, &parent, &out, 4, false).is_err());
        assert!(!out.exists());
        assert_eq!(before, inventory(&parent));
        fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn continuation_two_restarts_equal_uninterrupted_and_preserve_parent() {
        let c = config();
        let parent = root("parent");
        let out = root("child");
        let full = root("full");
        run(&c, &parent, 2, false).unwrap();
        let original = inventory(&parent);
        assert_eq!(
            child(&c, &parent, &out, 4, false).unwrap()["latest_checkpoint"],
            4
        );
        assert_eq!(child(&c, &parent, &out, 6, true).unwrap()["resume_from"], 4);
        assert_eq!(
            fs::read(parent.join("config.json")).unwrap(),
            fs::read(out.join("config.json")).unwrap()
        );
        fs::create_dir(&full).unwrap();
        fs::copy(parent.join("config.json"), full.join("config.json")).unwrap();
        let origin = bundle::sha256(&full.join("config.json")).unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                let mut s = Session::open(&c, &Cards, &full, &origin, None, deadline).unwrap();
                for from in 0..6 {
                    s.advance(&c, &full, &origin, from, &[4, 6], deadline)
                        .unwrap();
                }
            });
        for t in [4, 6] {
            let direct = bundle::directory(&full, t);
            let resumed = bundle::directory(&out, t);
            for item in fs::read_dir(direct).unwrap() {
                let item = item.unwrap();
                assert_eq!(
                    fs::read(item.path()).unwrap(),
                    fs::read(resumed.join(item.file_name())).unwrap()
                );
            }
        }
        assert_eq!(inventory(&parent), original);
        for dir in [parent, out, full] {
            fs::remove_dir_all(dir).unwrap();
        }
    }
    #[test]
    fn continuation_between_snapshot_folds_survives_deadline_without_parent_alias_repair() {
        let c = config();
        let parent = root("missing-alias-parent");
        let out = root("between-folds");
        run(&c, &parent, 2, false).unwrap();
        fs::remove_file(parent.join("average-2.bin")).unwrap();
        let original = inventory(&parent);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let short_run = |target, resume, seconds| {
            pool.install(|| {
                continuation::execute(
                    &c,
                    &Cards,
                    &parent,
                    &out,
                    2,
                    [3, 6],
                    target,
                    resume,
                    Instant::now() + Duration::from_secs(seconds),
                )
            })
            .unwrap()
        };
        assert_eq!(short_run(3, false, 60)["latest_checkpoint"], 3);
        let cp = bundle::directory(&out, 3);
        let m: bundle::Manifest = bundle::read(&cp.join("complete.json")).unwrap();
        assert_eq!(m.snapshot_count, 1);
        let prior = inventory(&cp);
        let halted = short_run(6, true, 0);
        assert_eq!(halted["status"], "halted");
        assert_eq!(halted["latest_checkpoint"], 3);
        assert!(!bundle::directory(&out, 6).exists());
        assert_eq!(short_run(6, true, 60)["latest_checkpoint"], 6);
        assert_eq!(inventory(&cp), prior);
        assert_eq!(inventory(&parent), original);
        for dir in [parent, out] {
            fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn continuation_rejects_wrong_parent_config_duplicate_and_partial() {
        let c = config();
        let parent = root("parent");
        let other = root("other-parent");
        let out = root("child");
        run(&c, &parent, 2, false).unwrap();
        run(&c, &other, 2, false).unwrap();
        let original = inventory(&parent);
        assert!(child(&c, &parent, &parent.join("child"), 4, false).is_err());
        let mut wrong = c.clone();
        wrong.seed += 1;
        assert!(child(&wrong, &parent, &out, 4, false).is_err());
        child(&c, &parent, &out, 4, false).unwrap();
        assert!(child(&c, &parent, &out, 4, false).is_err());
        assert!(child(&c, &other, &out, 6, true).is_err());
        let raw = bundle::directory(&parent, 2).join(bundle::RAW);
        let bytes = fs::read(&raw).unwrap();
        fs::write(&raw, b"bad").unwrap();
        assert!(child(&c, &parent, &out, 6, true).is_err());
        fs::write(&raw, bytes).unwrap();
        fs::create_dir(bundle::directory(&out, 6)).unwrap();
        assert!(child(&c, &parent, &out, 6, true).is_err());
        assert_eq!(inventory(&parent), original);
        for dir in [parent, other, out] {
            fs::remove_dir_all(dir).unwrap();
        }
    }
}
