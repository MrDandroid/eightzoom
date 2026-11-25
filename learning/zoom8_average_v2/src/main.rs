mod pilot;
mod pilot_bundle;
mod warmup;
use serde_json::json;
use std::{
    env,
    io::{self, Write},
    path::{Path, PathBuf},
    time::Instant,
};
use zoom8_average_v2::{
    legacy_comparison_with_progress, FrozenPolicy, Limits, Overlay, PassReport, Profile,
};
use zoom8_mccfr::game::{BetSizing, GameConfig};

fn publish(
    overlay: Overlay,
    path: Option<&Path>,
    committed: bool,
    profile: &Profile,
    source: &FrozenPolicy,
) -> Result<serde_json::Value, String> {
    let Some(path) = path else {
        return Ok(json!({"status":"not-requested","verified":false}));
    };
    if !committed {
        return Ok(json!({"status":"cycle-not-committed","requested_path":path,"verified":false}));
    }
    let started = Instant::now();
    overlay.save_new(path)?;
    let save_seconds = started.elapsed().as_secs_f64();
    drop(overlay);
    let started = Instant::now();
    let restored = Overlay::load(path, profile, Some(source))?;
    let load_seconds = started.elapsed().as_secs_f64();
    drop(restored);
    let size = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    Ok(
        json!({"status":"published","verified":true,"path":path,"bytes":size,"save_seconds":save_seconds,"load_verify_seconds":load_seconds}),
    )
}

fn run() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let command = args.next();
    if command.as_deref() == Some("continue") {
        return pilot::continuation::cli(args);
    }
    if command.as_deref() == Some("pilot") {
        return pilot::cli(args);
    }
    if command.as_deref() != Some("benchmark-root") {
        return Err("usage: benchmark-root --seed 11 --mode full|legacy-support --max-nodes 200000 --seconds 10 [--warmup-iterations 1000 --buckets DIR] [--output-overlay NEW_PATH]".into());
    }
    let mut seed = 11;
    let mut mode = String::from("full");
    let mut max_nodes = 200000;
    let mut seconds = 10;
    let mut n = 0u64;
    let mut buckets = None;
    let mut output = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or("missing flag value")?;
        match flag.as_str() {
            "--seed" => seed = value.parse().map_err(|_| "invalid seed")?,
            "--mode" => mode = value,
            "--max-nodes" => max_nodes = value.parse().map_err(|_| "invalid node limit")?,
            "--seconds" => seconds = value.parse().map_err(|_| "invalid duration")?,
            "--warmup-iterations" => n = value.parse().map_err(|_| "invalid warmup length")?,
            "--buckets" => buckets = Some(PathBuf::from(value)),
            "--output-overlay" => output = Some(PathBuf::from(value)),
            _ => return Err(format!("unknown flag {flag}")),
        }
    }
    let limits = Limits::new(max_nodes, seconds)?;
    if mode != "full" && mode != "legacy-support" {
        return Err("unknown comparison mode".into());
    }
    if mode == "legacy-support" && output.is_some() {
        return Err("only full mode can publish a corrected overlay".into());
    }
    let (profile, source, warmup) = match (n, buckets) {
        (0, None) => {
            let p = Profile::initial(GameConfig::default(), BetSizing::default(), seed)?;
            let f = FrozenPolicy::initial(&p)?;
            (p, f, json!({"completed_iterations":0,"halted":false}))
        }
        (1..=1000, Some(path)) => warmup::capture(&path, n, seed)?,
        _ => return Err("warmup requires a bucket directory and 1..=1000 iterations".into()),
    };
    eprintln!(
        "{}",
        json!({"event":"cycle-start","mode":mode,"seed":seed,"warmup":warmup,"snapshot":source.fingerprint()})
    );
    let progress = |p: &PassReport| {
        eprintln!(
            "{}",
            json!({"event":"seat-finished","mode":mode,"seed":seed,"pass":p})
        );
        let _ = io::stderr().flush();
    };
    let (report, artifact) = if mode == "full" {
        let mut overlay = Overlay::new(profile.clone())?;
        let report = overlay.cycle_with_progress(&source, limits, progress)?;
        let artifact = publish(
            overlay,
            output.as_deref(),
            report.committed,
            &profile,
            &source,
        )?;
        (report, artifact)
    } else {
        (
            legacy_comparison_with_progress(&source, limits, progress)?,
            json!({"status":"not-requested","verified":false}),
        )
    };
    println!(
        "{}",
        json!({"profile":profile,"warmup":warmup,"limits_per_seat":limits,"report":report,"overlay":artifact})
    );
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn optional_output_requires_complete_cycle_and_roundtrips() {
        let profile = Profile::initial(
            GameConfig::default(),
            BetSizing {
                max_raises: [0; 4],
                ..Default::default()
            },
            11,
        )
        .unwrap();
        let frozen = FrozenPolicy::initial(&profile).unwrap();
        let path = std::env::temp_dir().join(format!(
            "zoom8-cli-artifact-test-{}.json",
            std::process::id()
        ));
        let mut overlay = Overlay::new(profile.clone()).unwrap();
        let report = overlay.cycle(&frozen, Limits::new(1, 2).unwrap()).unwrap();
        assert!(!report.committed);
        let artifact = publish(overlay, Some(&path), report.committed, &profile, &frozen).unwrap();
        assert_eq!(artifact["status"], "cycle-not-committed");
        assert!(!path.exists());
        let mut overlay = Overlay::new(profile.clone()).unwrap();
        let report = overlay
            .cycle(&frozen, Limits::new(5_000, 2).unwrap())
            .unwrap();
        assert!(report.committed);
        let artifact = publish(overlay, Some(&path), report.committed, &profile, &frozen).unwrap();
        assert_eq!(artifact["verified"], true);
        assert_eq!(artifact["bytes"], std::fs::metadata(&path).unwrap().len());
        std::fs::remove_file(path).unwrap();
    }
}
