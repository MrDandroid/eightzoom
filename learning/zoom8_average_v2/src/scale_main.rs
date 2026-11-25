//! Separately versioned readiness candidate. No legacy model paths are overwritten.
pub use zoom8_average_v2::{FrozenPolicy, Limits, Overlay, Profile};
#[path = "scale_pilot.rs"]
mod pilot;
#[path = "scale_bundle.rs"]
mod pilot_bundle;
mod warmup;
mod scale_memory;

fn main() {
    if let Err(error) = pilot::cli(std::env::args().skip(1)) {
        eprintln!("{error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod readiness_tests {
    use super::*;
    fn error(args: &[&str]) -> String {
        pilot::cli(args.iter().map(|s| s.to_string())).unwrap_err()
    }
    #[test]
    fn configurable_workers_geometry_and_early_checkpoints_validate_before_loading_data() {
        assert_eq!(error(&["--seed","11","--threads","4","--slots","16777216",
            "--checkpoints","1000,10000","--target","1000"]),"pilot requires --buckets");
    }
    #[test]
    fn invalid_runtime_options_fail_before_output_creation() {
        for args in [vec!["--threads","0"],vec!["--slots","17"],
            vec!["--checkpoints","1000,1501"],vec!["--checkpoints","10000,1000"]] {
            let e = error(&args);
            assert!(e.contains("invalid scale"), "unexpected validation: {e}");
        }
    }
    #[test]
    fn oversized_store_is_rejected_before_loading_buckets_or_allocating() {
        let e=error(&["--seed","11","--slots","17179869184","--target","1000"]);
        assert!(e.contains("memory preflight"),"{e}");
    }
}
