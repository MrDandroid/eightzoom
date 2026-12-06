//! Compare native training data and the production average export at a frozen barrier.
use super::*;
use serde_json::Value;
use std::io::{Error, ErrorKind, Result as Io};
use std::sync::atomic::AtomicBool;
use zoom8_mccfr::native_average_archive;
use zoom8_mccfr::trainer::PlRecorder;

fn require(ok: bool, msg: &str) -> Io<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::new(ErrorKind::InvalidData, msg))
    }
}

fn validated_marker(dir: &Path) -> Io<Value> {
    let m: Value = serde_json::from_reader(File::open(dir.join("complete.json"))?)?;
    require(
        m["seed"] == 11 && m["rules"] == mixed::FORMAT_V7,
        "expected seed 11 V7",
    )?;
    verify_payload(dir, &m)?;
    for (n, field) in [
        (STREET_FILE, "street_stats_sha256"),
        (FILL_FILE, "preflop_fill_sha256"),
    ] {
        require(
            m[field] == hash_file(&dir.join(n))?,
            "auxiliary checksum mismatch",
        )?;
    }
    Ok(m)
}

fn load_store(dir: &Path) -> Io<Store> {
    io::load_packed(&dir.join("blueprint.bin"), 0, 0, false)
}

fn compare_rows(a: &Store, b: &Store, compare_all_counters: bool) -> Io<()> {
    compare_mapped_rows(a, b, compare_all_counters, true)
}

fn compare_mapped_rows(
    a: &Store,
    b: &Store,
    compare_all_counters: bool,
    require_same_offsets: bool,
) -> Io<()> {
    require(
        a.infosets() == b.infosets() && a.used_slots() == b.used_slots(),
        "row/slot totals differ",
    )?;
    let bad = AtomicBool::new(false);
    a.par_scan(0, a.table_len(), |key, row| {
        let Some(other) = b.lookup_raw_key(key) else {
            bad.store(true, Relaxed);
            return;
        };
        if (require_same_offsets && row.offset != other.offset)
            || row.n_actions != other.n_actions
            || row.with_avg != other.with_avg
        {
            bad.store(true, Relaxed);
            return;
        }
        let n =
            usize::from(row.n_actions) * (1 + usize::from(compare_all_counters && row.with_avg));
        let left = a.raw(row.offset, n);
        let right = b.raw(other.offset, n);
        for i in 0..n {
            if left.at(i).load(Relaxed) != right.at(i).load(Relaxed) {
                bad.store(true, Relaxed);
                return;
            }
        }
    });
    require(
        !bad.load(Relaxed),
        "key, offset, shape or action value mismatch",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_all_training_and_exported_action_cells() {
        let lhs = Store::with_packed_index(256, 64);
        let rhs = Store::with_packed_index(256, 64);
        let a = lhs.infoset(9, 3, 3, 169, true);
        let b = rhs.infoset(9, 3, 3, 169, true);
        lhs.bump_avg(a, 2);
        assert!(compare_rows(&lhs, &rhs, true).is_err());
        rhs.bump_avg(b, 2);
        assert!(compare_rows(&lhs, &rhs, true).is_ok());
        lhs.add_regret(a, 1, 15.);
        assert!(compare_rows(&lhs, &rhs, false).is_err());
        rhs.add_regret(b, 1, 15.);
        assert!(compare_rows(&lhs, &rhs, false).is_ok());
        lhs.infoset(11, 4, 2, 200, false);
        rhs.infoset(11, 5, 2, 200, false);
        assert!(compare_rows(&lhs, &rhs, true).is_err());
    }

    #[test]
    fn policy_comparison_accepts_relocated_rows_and_detects_changed_action_weight() {
        let left = Store::with_packed_index(256, 64);
        let right = Store::with_packed_index(256, 64);
        let a = left.infoset(17, 1, 3, 169, true);
        left.infoset(21, 3, 4, 200, false);
        right.infoset(21, 3, 4, 200, false);
        let b = right.infoset(17, 1, 3, 169, true);
        left.add_regret(a, 1, 250000.);
        right.add_regret(b, 1, 250000.);
        assert_ne!(a.offset, b.offset);
        assert!(compare_mapped_rows(&left, &right, true, false).is_ok());
        right.add_regret(b, 2, 1.);
        assert!(compare_mapped_rows(&left, &right, true, false).is_err());
    }
}

fn export(dir: &Path, s: &Store) -> Io<Value> {
    let fill = PlRecorder::load_formal(&dir.join(FILL_FILE), s)?;
    let snapshot = dir.join("snapshots.sum");
    let report = fill.with_fill_counts(|counts| {
        snapshot::export_average_with_preflop_fill(s, Some(&snapshot), counts)
    })?;
    Ok(serde_json::to_value(report)?)
}

fn compare(a: &Path, b: &Path) -> Io<Value> {
    let x = validated_marker(a)?;
    let y = validated_marker(b)?;
    for field in [
        "iteration",
        "seed",
        "config_sha256",
        "bucket_hashes",
        "rules",
        "mixed_depth",
        "infosets",
        "slots",
        "street_stats",
        "last_snapshot_iteration",
        "snapshot_count",
        "street_stats_sha256",
        "preflop_fill_sha256",
        "snapshot_sha256",
        "average_trigger_calls",
        "base_average_trigger_calls",
        "extra_average_trigger_calls",
        "last_layout_ticks",
        "next_layout_ticks",
    ] {
        require(
            x[field] == y[field],
            &format!("checkpoint field differs: {field}"),
        )?;
    }
    require(
        x["snapshot_count"].as_u64().unwrap_or(0) > 0,
        "expected a nonempty snapshot history",
    )?;
    let left = load_store(a)?;
    let right = load_store(b)?;
    compare_rows(&left, &right, true)?;
    // The same production exporter applies base phi, its supplemental ledger and postflop sums.
    // It overwrites only the temporary loaded counter copies.
    let report = export(a, &left)?;
    let other = export(b, &right)?;
    require(report == other, "average export coverage differs")?;
    compare_rows(&left, &right, false)?;
    Ok(
        json!({"passed":true,"iteration":x["iteration"],"training_iterations":0,"threads":rayon::current_num_threads(),
        "verified_information_sets":left.infosets(),"verified_training_i32":left.used_slots(),
        "verified_average_strategy_rows":left.infosets(),"export":report,"snapshot_count":x["snapshot_count"],
        "average_trigger_calls":x["average_trigger_calls"],"snapshots_sha256":x["snapshot_sha256"],
        "preflop_fill_sha256":x["preflop_fill_sha256"],"street_stats_sha256":x["street_stats_sha256"]}),
    )
}

pub(super) struct Twin {
    base: PathBuf,
    predecessors: Vec<PathBuf>,
    output: PathBuf,
}

impl Twin {
    pub(super) fn seal(&self, store: &Store, full: &Path) -> Io<Value> {
        native_average_archive::seal(store, &self.base, &self.predecessors, full, &self.output)
    }
}

pub(super) fn dispatch(args: &[String]) -> Io<bool> {
    let Some(cmd) = args.first().map(String::as_str) else {
        return Ok(false);
    };
    if cmd == "average-archive-twin" {
        require(
            args.len() >= 5,
            "average-archive-twin ISOLATED_RUN TARGET BASE NEW_DELTA [PRIOR_DELTA...]",
        )?;
        let run = fs::canonicalize(&args[1])?;
        require(
            fs::read_to_string(run.join("average-archive-test.owner"))?.trim()
                == "v7-average-archive-pilot",
            "fresh isolated trial run required",
        )?;
        let target = args[2].parse::<u64>().map_err(Error::other)?;
        let config_path = run.join("config.json");
        let config: Config = serde_json::from_reader(File::open(&config_path)?)?;
        require(
            config.format == mixed::FORMAT_V7
                && config.seed == 11
                && RuntimeStore::from_environment(&config)
                    .map_err(Error::other)?
                    .threads
                    == 20,
            "expected V7 seed 11 and 20 native workers",
        )?;
        let twin = Twin {
            base: fs::canonicalize(&args[3])?,
            output: PathBuf::from(&args[4]),
            predecessors: args[5..].iter().map(PathBuf::from).collect(),
        };
        require(
            !twin.output.try_exists()?,
            "archive destination already exists",
        )?;
        train_backend_audit(
            &config_path,
            &run,
            target,
            None,
            None,
            false,
            run.join("disk-origin.json").is_file(),
            None,
            Some(&twin),
        );
        return Ok(true);
    }
    if !matches!(
        cmd,
        "average-archive-seal"
            | "average-archive-restore"
            | "average-archive-compare"
            | "average-archive-policy-files"
    ) {
        return Ok(false);
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(20)
        .build_global()
        .map_err(Error::other)?;
    let report = match cmd {
        "average-archive-policy-files" => {
            require(
                args.len() == 3,
                "average-archive-policy-files ORIGINAL_POLICY RESTORED_POLICY",
            )?;
            let a = Path::new(&args[1]);
            let b = Path::new(&args[2]);
            let old = io::load_policy(a, mixed::FORMAT_V7)?;
            let new = io::load_policy(b, mixed::FORMAT_V7)?;
            // Exported policies have no external position-indexed sidecar: the information-set key
            // and action ordinal identify a weight even if the exporter relocates the record.
            compare_mapped_rows(&old, &new, true, false)?;
            json!({"passed":true,"verified_information_sets":old.infosets(),"verified_i32_cells":old.used_slots(),
                "threads":rayon::current_num_threads(),"original_sha256":hash_file(a)?,"restored_sha256":hash_file(b)?})
        }
        "average-archive-compare" => {
            require(args.len() == 3, "average-archive-compare FULL RESTORED")?;
            compare(Path::new(&args[1]), Path::new(&args[2]))?
        }
        "average-archive-restore" => {
            require(
                args.len() >= 4,
                "average-archive-restore BASE NEW_FULL DELTA [DELTA...]",
            )?;
            let chain: Vec<PathBuf> = args[3..].iter().map(PathBuf::from).collect();
            native_average_archive::restore(Path::new(&args[1]), &chain, Path::new(&args[2]))?
        }
        _ => {
            require(
                args.len() >= 4,
                "average-archive-seal BASE NATIVE_FULL NEW_DELTA [PRIOR_DELTA...]",
            )?;
            let full = Path::new(&args[2]);
            validated_marker(full)?;
            let store = load_store(full)?;
            let chain: Vec<PathBuf> = args[4..].iter().map(PathBuf::from).collect();
            native_average_archive::seal(
                &store,
                Path::new(&args[1]),
                &chain,
                full,
                Path::new(&args[3]),
            )?
        }
    };
    println!("{report}");
    Ok(true)
}
