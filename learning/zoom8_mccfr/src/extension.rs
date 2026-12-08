//! An opt-in child of a completed formal run. Keep the original config bytes
//! and absolute training schedule; only the authenticated child has a later end.
use super::*;

const FILE: &str = "extension.json";
const PARENT: &str = "parent-extension.json";

fn extension_formats(rules: &str) -> (&'static str, &'static str) {
    match rules {
        mixed::FORMAT_V6 => ("zoom8-v6-horizon-extension-v1", "zoom8-v6-chained-horizon-v2"),
        mixed::FORMAT_V7 => ("zoom8-v7-horizon-extension-v1", "zoom8-v7-chained-horizon-v2"),
        _ => panic!("unsupported horizon-extension rules"),
    }
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    format: String,
    seed: u64,
    from_iteration: u64,
    target_iteration: u64,
    config_sha256: String,
    parent_marker_sha256: String,
    #[serde(default,skip_serializing_if="Option::is_none")]
    parent_extension_sha256: Option<String>,
}

pub(super) fn validate_end(config: &Config, end: u64) {
    assert!(uses_preflop_fill(&config.format, config.mixed_depth.as_ref()), "requires an authenticated preflop-fill checkpoint");
    assert!(end > config.planned_iterations && end <= u64::MAX / 16, "invalid extension horizon");
    // The formal PLSA1 accumulator stores round(255*p) per snapshot in u16 cells.
    let snapshots = end.checked_sub(config.schedule.avg_after).map_or(0, |n| 1 + n / config.snapshot_every);
    assert!(config.format == mixed::FORMAT_V7 || snapshots <= u64::from(u16::MAX) / 255, "extension would exceed compact snapshot capacity");
}

pub(super) fn prepare(parent: &Path, child: &Path, end: u64) {
    assert!(plain_entry(parent, true), "explicit parent checkpoint must be a directory");
    let parent = fs::canonicalize(parent).unwrap();
    let origin = parent.parent().unwrap();
    let _pin = match File::open(origin.join(ROTATION_LOCK)) {
        Ok(lock) => { lock.lock_shared().unwrap(); Some(lock) }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => panic!("cannot pin parent checkpoint: {e}"),
    };
    let source_config = origin.join("config.json");
    let config: Config = serde_json::from_reader(File::open(&source_config).unwrap()).unwrap();
    config.validate_training_profile().unwrap();
    validate_end(&config, end);
    let marker_file = parent.join("complete.json");
    let marker: serde_json::Value = serde_json::from_reader(File::open(&marker_file).unwrap()).unwrap();
    config.check_checkpoint_profile(&marker).unwrap();
    let (first_format, chained_format) = extension_formats(&config.format);
    let start = marker["iteration"].as_u64().expect("missing parent iteration");
    let ck_name = format!("checkpoint-{start}");
    assert_eq!(parent.file_name().unwrap(), ck_name.as_str());
    assert!(end > start);
    assert_eq!(marker["seed"], config.seed);
    assert_eq!(marker["full"], false);
    assert_eq!(marker["collisions"], 0);
    let previous = if start == config.planned_iterations {
        assert!(marker.get("extension_sha256").is_none());
        None
    } else {
        // This pilot extends the completed original horizon extension, never an intermediate save.
        let prev = read_manifest(&origin.join(FILE));
        assert_eq!(prev.format,first_format);
        assert_eq!(prev.target_iteration,start);
        let digest=check(origin,&config,start,&(start,parent.clone()));
        assert_eq!(marker["extension_sha256"],digest);
        Some(digest)
    };
    assert!(marker.get("experimental_pl_recording").is_none());
    let config_sha256 = hash(&source_config);
    assert_eq!(marker["config_sha256"], config_sha256);
    verify_payload(&parent, &marker).unwrap();
    verify_formal_average(&config,&parent,&marker);
    let child_parent = fs::canonicalize(child.parent().unwrap()).unwrap();
    assert!(!child_parent.starts_with(origin), "child must be outside parent run");
    assert!(fs::symlink_metadata(child).is_err(), "child destination must be new");
    let nonce=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let stage = child_parent.join(format!(".prepare-extension-{}-{nonce}",std::process::id()));
    fs::create_dir(&stage).unwrap();
    let copied = stage.join(ck_name);
    fs::create_dir(&copied).unwrap();
    let new_config = stage.join("config.json");
    fs::copy(&source_config,&new_config).unwrap();
    sync_data(&new_config);
    assert_eq!(hash(&new_config),config_sha256);
    for name in [zoom8_mccfr::checkpoint_encoding::payload_name(&marker).unwrap(), "snapshots.sum", FILL_FILE, STREET_FILE, "complete.json"] {
        if name == STREET_FILE && marker.get("v7_checkpoint_schema").is_none() {continue;}
        if name == "snapshots.sum" && marker["snapshot_sha256"].is_null() {continue;}
        let dest = copied.join(name);
        fs::copy(parent.join(name),&dest).unwrap();
        sync_data(&dest);
    }
    verify_payload(&copied,&marker).unwrap();
    let parent_marker_sha256 = hash(&marker_file);
    assert_eq!(hash(&copied.join("complete.json")),parent_marker_sha256);
    if let Some(parent_hash)=previous.as_ref() {
        let archive=stage.join(PARENT);
        fs::copy(origin.join(FILE),&archive).unwrap();
        sync_data(&archive);
        assert_eq!(&hash(&archive),parent_hash);
    }
    let manifest = Manifest {format:if previous.is_some(){chained_format.into()}else{first_format.into()},
        seed:config.seed, from_iteration:start, parent_extension_sha256:previous,
        target_iteration:end, config_sha256, parent_marker_sha256};
    write_new(&stage.join(FILE),&manifest);
    fs::rename(stage,child).unwrap();
    println!("{}",json!({"seed":config.seed,"run":child,"from_iteration":start,
                         "target_iteration":end,"extension_sha256":hash(&child.join(FILE))}));
}

fn read_manifest(file: &Path) -> Manifest {
    serde_json::from_reader(File::open(file).unwrap()).unwrap()
}

pub(super) fn check(run: &Path, config: &Config, target: u64, head: &(u64,PathBuf)) -> String {
    let file = run.join(FILE);
    let manifest = read_manifest(&file);
    validate_end(config,manifest.target_iteration);
    assert_eq!(manifest.seed,config.seed);
    assert_eq!(manifest.config_sha256,hash(&run.join("config.json")));
    let (first_format, chained_format) = extension_formats(&config.format);
    match manifest.format.as_str() {
        format if format == first_format => {
            assert!(manifest.parent_extension_sha256.is_none());
            assert_eq!(manifest.from_iteration,config.planned_iterations);
        }
        format if format == chained_format => {
            let archive=run.join(PARENT);
            assert_eq!(Some(hash(&archive)),manifest.parent_extension_sha256);
            let prev=read_manifest(&archive);
            assert_eq!(prev.format,first_format);
            assert!(prev.parent_extension_sha256.is_none());
            assert_eq!(prev.seed,config.seed);
            assert_eq!(prev.config_sha256,manifest.config_sha256);
            assert_eq!(prev.from_iteration,config.planned_iterations);
            assert_eq!(prev.target_iteration,manifest.from_iteration);
            validate_end(config,prev.target_iteration);
            assert!(manifest.target_iteration>prev.target_iteration);
        }
        _ => panic!("unknown extension format")
    }
    assert!((manifest.from_iteration..=manifest.target_iteration).contains(&head.0));
    assert!((head.0..=manifest.target_iteration).contains(&target),"requested target exceeds the child manifest");
    let digest = hash(&file);
    let marker = head.1.join("complete.json");
    let m: serde_json::Value = serde_json::from_reader(File::open(&marker).unwrap()).unwrap();
    config.check_checkpoint_profile(&m).unwrap();
    if head.0 == manifest.from_iteration {
        assert_eq!(hash(&marker),manifest.parent_marker_sha256,"initial checkpoint differs from parent");
        assert_eq!(m["extension_sha256"].as_str(),manifest.parent_extension_sha256.as_deref());
    } else {
        assert_eq!(m["extension_sha256"],digest,"checkpoint belongs to a different extension");
    }
    digest
}

pub(super) fn verify_zero(run: &Path, reference: &Path, output: &Path) {
    let config: Config = serde_json::from_reader(File::open(run.join("config.json")).unwrap()).unwrap();
    let head=latest(run).expect("missing child checkpoint");
    assert_eq!(head.0,read_manifest(&run.join(FILE)).from_iteration,"zero-step verification requires untouched child");
    check(run,&config,head.0,&head);
    export_with_layout(&head.1, output, snapshot::ExportMode::AverageOrUniform, Some(reference));
}
