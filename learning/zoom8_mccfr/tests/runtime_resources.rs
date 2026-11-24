use std::fs;
use std::process::Command;

use serde_json::json;
use zoom8_mccfr::game::{BetSizing, GameConfig};

#[test]
fn invalid_runtime_geometry_is_rejected_before_loading_bucket_tables() {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("zoom8-runtime-{}-{nonce}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let profile = root.join("profile.json");
    fs::write(&profile, json!({
        "format":"zoom8-selfplay-config-v2", "game":GameConfig::default(), "sizing":BetSizing::default(),
        "seed":11, "planned_iterations":200000, "threads":4, "memory_gb":5.0,
        "schedule":{"discount_interval":1000,"lcfr_until":10000,"prune_after":5000,
            "prune_prob":0.95,"prune_threshold":-300000000,"strategy_interval":1000,"avg_after":10000},
        "snapshot_every":50000, "checkpoint_every":50000, "batch_size":1000,
        "buckets":root.join("missing-buckets"), "bucket_hashes":{}
    }).to_string()).unwrap();
    for (index, arena, budget, guard, threads, expected) in [
        (Some("2.60"), None, "4.45", "80", "1", "must be set together"),
        (None, Some("1.85"), "4.45", "80", "1", "must be set together"),
        (Some("2.60"), Some("1.86"), "4.45", "80", "1", "exceed ZOOM8_STORE_GB"),
        (Some("0"), Some("1.85"), "4.45", "80", "1", "finite and positive"),
        (Some("2.60"), Some("-1"), "4.45", "80", "1", "finite and positive"),
        (Some("NaN"), Some("1.85"), "4.45", "80", "1", "finite and positive"),
        (Some("2.60"), Some("inf"), "4.45", "80", "1", "finite and positive"),
        (Some("0.000000001"), Some("1"), "4.45", "80", "1", "16-entry index"),
        (Some("1"), Some("0.000000001"), "4.45", "80", "1", "one arena slot"),
        (None, None, "inf", "65", "1", "ZOOM8_STORE_GB"),
        (None, None, "NaN", "65", "1", "ZOOM8_STORE_GB"),
        (None, None, "5.01", "65", "1", "configured memory_gb"),
        (None, None, "4.45", "0", "1", "1..=80"),
        (None, None, "4.45", "81", "1", "1..=80"),
        (None, None, "4.45", "79.5", "1", "ZOOM8_INDEX_GUARD_PCT"),
        (None, None, "4.45", "66", "2", "requires one runtime thread"),
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_zoom8_mccfr"));
        command.arg("train").arg(&profile).arg(root.join("run")).args(["1", "1"])
            .env_remove("ZOOM8_INDEX_GB").env_remove("ZOOM8_ARENA_GB")
            .env("ZOOM8_STORE_GB", budget).env("ZOOM8_INDEX_GUARD_PCT", guard)
            .env("ZOOM8_THREADS", threads);
        if let Some(value) = index { command.env("ZOOM8_INDEX_GB", value); }
        if let Some(value) = arena { command.env("ZOOM8_ARENA_GB", value); }
        let result = command.output().unwrap();
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(!result.status.success() && stderr.contains(expected), "{expected}: {stderr}");
        assert!(!root.join("run").exists());
    }
    fs::remove_dir_all(root).unwrap();
}
