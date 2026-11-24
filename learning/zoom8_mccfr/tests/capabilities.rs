#[test]
fn binary_reports_resident_snapshot_support_before_training() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_zoom8_mccfr"))
        .arg("capabilities")
        .output()
        .unwrap();
    assert!(output.status.success());
    let capabilities: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(capabilities["format"], "zoom8-mccfr-capabilities-v1");
    assert_eq!(capabilities["resident_snapshots"], true);
    assert_eq!(capabilities["algorithm_unchanged"], true);
}

#[test]
fn binary_reports_streamed_sparse_and_serial_geometry_support() {
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_zoom8_mccfr"))
        .arg("capabilities")
        .output()
        .unwrap();
    assert!(output.status.success());
    let capabilities: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(capabilities["streamed_sparse_snapshots"], true);
    assert_eq!(capabilities["custom_store_geometry"], true);
    assert_eq!(capabilities["serial_index_guard_max_pct"], 80);
}
