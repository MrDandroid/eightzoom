//! Target-rule training, immutable checkpoint bundles, and independent exports.
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant};

use abstraction::tables::BucketTables;
use zoom8_mccfr::store::Store;
use zoom8_mccfr::street_stats::{StreetStats, FILE_NAME as STREET_FILE};
use zoom8_mccfr::{checkpoint_io as io, snapshot, wide_snapshot};
use zoom8_mccfr::mixed;
use serde::{Deserialize, Serialize};
use serde_json::json;
use zoom8_mccfr::game::{BetSizing, GameConfig, Street};
use zoom8_mccfr::trainer::{Bucketer, Schedule, Trainer, DEFAULT_INDEX_GUARD_PCT, SERIAL_INDEX_GUARD_MAX_PCT};
mod extension;
mod cpu_budget;
mod disk_live;
mod online_growth;
mod sealed_prepare;
#[cfg(all(test, feature = "online-qa"))]
#[path = "../tests/support/online_growth_qa.rs"]
mod online_growth_qa;
#[cfg(target_os = "linux")]
mod linux_numa;
#[cfg(any(target_os = "linux", test))]
mod linux_pretouch;
#[cfg(target_os = "linux")]
use linux_pretouch::prefault_fresh_index;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct ScheduleConfig {
    discount_interval: u64,
    lcfr_until: u64,
    prune_after: u64,
    prune_prob: f32,
    prune_threshold: i32,
    strategy_interval: u64,
    avg_after: u64,
}

impl ScheduleConfig {
    fn native(&self) -> Schedule {
        Schedule {
            discount_interval: self.discount_interval,
            lcfr_until: self.lcfr_until,
            prune_after: self.prune_after,
            prune_prob: self.prune_prob,
            prune_threshold: self.prune_threshold,
            strategy_interval: self.strategy_interval,
            avg_after: self.avg_after,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct Config {
    format: String,
    game: GameConfig,
    sizing: BetSizing,
    seed: u64,
    planned_iterations: u64,
    threads: usize,
    memory_gb: f64,
    schedule: ScheduleConfig,
    snapshot_every: u64,
    batch_size: u64,
    buckets: PathBuf,
    bucket_hashes: std::collections::BTreeMap<String, String>,
    checkpoint_every: u64,
    #[serde(default, skip_serializing_if = "zero_interval")]
    checkpoint_seconds: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extra_average_interval: Option<u64>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    resident_snapshots: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    streamed_sparse_snapshots: bool,
    #[serde(default,skip_serializing_if="Option::is_none")]
    mixed_depth:Option<serde_json::Value>,
}

const FORMAL_CHECKPOINT_SECONDS: u64 = 6 * 3600;
const PREFLOP_FILL: &str = "sampled-empty-only-v1";
const FILL_FILE: &str = "preflop-fill.bin";
fn zero_interval(value: &u64) -> bool { *value == 0 }

/// SHARINGAN-2 maps an eight-day run to 11,520 paper minutes using integer division.
fn formal_averaging(horizon: u64) -> (u64, u64) {
    let iterations_per_minute = (horizon / 11_520).max(1);
    (800 * iterations_per_minute, 200 * iterations_per_minute)
}

impl Config {
    fn validate_training_profile(&self) -> Result<(), String> {
        self.game.validate()?;
        let formal = mixed::formal(&self.format);
        if !formal && self.sizing.formal_menu.is_some() {
            return Err("formal betting menu requires its matching infoset profile".into());
        }
        if !formal && self.checkpoint_seconds != 0 {
            return Err("wall-clock checkpoint schedule requires a formal profile".into());
        }
        if versioned_profile(&self.format) {
            let expected_menu = mixed::formal_sizing(&self.format).unwrap_or_default();
            let valid_schedule = if formal {
                (2..=u64::MAX / 16).contains(&self.planned_iterations)
                    && (self.schedule.avg_after, self.snapshot_every) == formal_averaging(self.planned_iterations)
                    && self.schedule.strategy_interval == 10_000
                    && self.checkpoint_every == 0 && self.checkpoint_seconds == FORMAL_CHECKPOINT_SECONDS
                    && !self.streamed_sparse_snapshots
            } else {
                self.streamed_sparse_snapshots && self.snapshot_every > 0
                    && self.schedule.avg_after == self.snapshot_every
                    && self.planned_iterations / self.snapshot_every <= 255
            };
            let valid_profile = self.mixed_depth.as_ref().is_some_and(|profile| {
                *profile == initial_profile(&self.format)
                    || (self.format == mixed::FORMAT_V6 && *profile == profile_for(&self.format))
            });
            if self.game != profile_game(&self.format) || self.sizing != expected_menu
                || !valid_profile || !valid_schedule
                || self.extra_average_interval.is_some() || self.resident_snapshots
                || self.threads==0 || self.memory_gb<=0. || !self.memory_gb.is_finite() {
                return Err("invalid mixed-depth rule, sampler, key, schedule or runtime profile".into());
            }
            return Ok(());
        }
        if self.mixed_depth.is_some() {return Err("mixed profile requires its own format".into());}
        if self.resident_snapshots && self.streamed_sparse_snapshots {
            return Err("resident_snapshots and streamed_sparse_snapshots are mutually exclusive".into());
        }
        match (self.format.as_str(), self.extra_average_interval) {
            ("zoom8-selfplay-config-v2", None) => Ok(()),
            ("zoom8-selfplay-config-v3", Some(10))
                if self.game == GameConfig::default() && self.schedule.strategy_interval == 1000 => Ok(()),
            _ => Err("expected v2 with no extra averaging, or v3 target 200BB profile with extra_average_interval=10 and unchanged base strategy_interval=1000".into()),
        }
    }

    fn check_checkpoint_profile(&self, marker: &serde_json::Value) -> Result<(), &'static str> {
        if marker["rules"].as_str() != Some(self.format.as_str()) {
            return Err("checkpoint format differs from run configuration");
        }
        if Some(&marker["mixed_depth"]) != self.mixed_depth.as_ref() {
            return Err("checkpoint representation or averaging profile differs from run configuration");
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct RuntimeStore {
    packed: bool,
    threads: usize,
    budget_gb: f64,
    index_gb: f64,
    arena_gb: f64,
    max_infosets: usize,
    arena_slots: usize,
    index_guard_pct: usize,
    custom_geometry: bool,
}

// During restore, all workers repeatedly compete to fault in the same sparse
// index regions. Limit only that phase on large, opt-in interleaved hosts.
fn restore_workers(training_threads: usize, interleaved: bool) -> Option<usize> {
    (interleaved && training_threads >= 64).then_some(16)
}

impl RuntimeStore {
    fn from_environment(config: &Config) -> Result<Self, String> {
        fn option<T: std::str::FromStr>(name: &str) -> Result<Option<T>, String> {
            match std::env::var(name) {
                Ok(value) => value.parse().map(Some).map_err(|_| format!("invalid value for {name}")),
                Err(std::env::VarError::NotPresent) => Ok(None),
                Err(error) => Err(format!("invalid value for {name}: {error}")),
            }
        }
        Self::resolve(
            config,
            option("ZOOM8_THREADS")?.unwrap_or(config.threads),
            option("ZOOM8_STORE_GB")?.unwrap_or(config.memory_gb),
            option("ZOOM8_INDEX_GB")?,
            option("ZOOM8_ARENA_GB")?,
            option("ZOOM8_INDEX_GUARD_PCT")?.unwrap_or(DEFAULT_INDEX_GUARD_PCT),
        )
    }

    fn resolve(
        config: &Config, threads: usize, budget_gb: f64,
        index_gb: Option<f64>, arena_gb: Option<f64>, index_guard_pct: usize,
    ) -> Result<Self, String> {
        if threads == 0 || (!versioned_profile(&config.format) && threads > config.threads) {
            return Err("ZOOM8_THREADS must be positive and at most the configured threads".into());
        }
        if !budget_gb.is_finite() || budget_gb <= 0. || (!versioned_profile(&config.format) && budget_gb > config.memory_gb)
            || budget_gb > isize::MAX as f64 / 1e9
        {
            return Err("ZOOM8_STORE_GB must be finite, positive, addressable, and at most configured memory_gb".into());
        }
        if !(1..=SERIAL_INDEX_GUARD_MAX_PCT).contains(&index_guard_pct) {
            return Err(format!("ZOOM8_INDEX_GUARD_PCT must be in 1..={SERIAL_INDEX_GUARD_MAX_PCT}"));
        }
        if index_guard_pct > DEFAULT_INDEX_GUARD_PCT && threads != 1 {
            return Err("ZOOM8_INDEX_GUARD_PCT above 65 requires one runtime thread".into());
        }
        let (index_gb, arena_gb, index_bytes, arena_bytes, custom_geometry) = match (index_gb, arena_gb) {
            (Some(index), Some(arena)) => {
                if !index.is_finite() || !arena.is_finite() || index <= 0. || arena <= 0. {
                    return Err("ZOOM8_INDEX_GB and ZOOM8_ARENA_GB must be finite and positive".into());
                }
                if index + arena > budget_gb + 1e-9 {
                    return Err("ZOOM8_INDEX_GB plus ZOOM8_ARENA_GB must not exceed ZOOM8_STORE_GB".into());
                }
                (index, arena, index * 1e9, arena * 1e9, true)
            }
            (None, None) => (budget_gb * 0.64, budget_gb * 0.36, budget_gb * 1e9 * 0.64, budget_gb * 1e9 * 0.36, false),
            _ => return Err("ZOOM8_INDEX_GB and ZOOM8_ARENA_GB must be set together".into()),
        };
        let max_infosets = (index_bytes / 16. * 0.7) as usize;
        let arena_slots = (arena_bytes / 4.) as usize;
        if arena_slots == 0 || (custom_geometry && index_bytes < 16. * 16.) {
            return Err("Store geometry must provide at least one arena slot and a 16-entry index".into());
        }
        Ok(Self { packed: config.format == mixed::FORMAT_V7, threads, budget_gb, index_gb, arena_gb, max_infosets, arena_slots, index_guard_pct, custom_geometry })
    }

    #[cfg(test)]
    fn load(&self, committed: Option<&Path>) -> std::io::Result<Store> {
        self.load_from(committed, None)
    }

    fn load_from(&self, committed: Option<&Path>, marker: Option<&serde_json::Value>) -> std::io::Result<Store> {
        match committed {
            // Training must respect the operator's selection, even on restart. A read-only
            // policy export can still size its store from the saved payload.
            Some(path) if self.packed => {
                let load = || match marker {
                    Some(m) => io::load_packed_verified(path, m, self.arena_slots, self.max_infosets, true),
                    None => io::load_packed(path, self.arena_slots, self.max_infosets, true),
                };
                let interleaved = cfg!(target_os = "linux")
                    && std::env::var_os("ZOOM8_NUMA_INTERLEAVE").as_deref() == Some(std::ffi::OsStr::new("1"));
                match restore_workers(self.threads, interleaved) {
                    Some(n) => rayon::ThreadPoolBuilder::new().num_threads(n).build()
                        .map_err(std::io::Error::other)?.install(load),
                    None => load(),
                }
            }
            Some(path) if self.custom_geometry => io::load_with_fixed_geometry(path, self.arena_slots, self.max_infosets),
            Some(path) => io::load(path, self.arena_slots, self.max_infosets),
            None if self.packed => Ok(Store::with_packed_index(self.arena_slots, self.max_infosets)),
            None => Ok(Store::with_index(self.arena_slots, self.max_infosets)),
        }
    }
}

fn hash(path: &Path) -> String {
    hash_file(path).unwrap()
}

fn hash_file(path: &Path) -> std::io::Result<String> {
    let mut context = ring::digest::Context::new(&ring::digest::SHA256);
    let mut file = File::open(path)?;
    let mut buffer = vec![0; 1 << 20];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 { break; }
        context.update(&buffer[..count]);
    }
    Ok(context.finish().as_ref().iter().map(|b|format!("{b:02x}")).collect())
}

fn bucket_hashes(directory: &Path) -> std::collections::BTreeMap<String, String> {
    ["meta.txt", "flop.u16", "turn.u16", "river.u16"].into_iter()
        .map(|name|(name.to_owned(),hash(&directory.join(name)))).collect()
}

fn sync_data(path: &Path) {
    OpenOptions::new().read(true).write(true).open(path).unwrap().sync_all().unwrap();
}

fn versioned_profile(format:&str)->bool {
    mixed::supported(format) || format==mixed::FORMAT_FIXED200
}

fn compact_v2(format:&str)->bool {
    matches!(format,mixed::FORMAT_V2|mixed::FORMAT_FIXED200)
}

fn profile_game(format:&str)->GameConfig {
    let ticks=if format==mixed::FORMAT_FIXED200 {40000} else {mixed::MIN_TICKS};
    GameConfig{stacks:[ticks;8],cap_bb:mixed::profile_rake_cap_bb(format),..GameConfig::default()}
}

fn profile_stacks(game:&GameConfig,independent_depths:bool,seed:u64,iteration:u64)->[u32;8] {
    if independent_depths {mixed::sample_stacks(seed,iteration)} else {game.stacks}
}

fn mixed_profile(format:&str)->serde_json::Value {
    json!({"sampler":mixed::SAMPLER,"representation":mixed::REPRESENTATION,
        "min_ticks":mixed::MIN_TICKS,"max_ticks":mixed::MAX_TICKS,"tick_chip":0.01,
        "sb_ticks":100,"bb_ticks":200,"live_utg_straddle_ticks":400,"ante_ticks":0,
        "rake_bps":500,"rake_cap_bb":mixed::profile_rake_cap_bb(format),"rake_preflop":false,
        "root":"one sampled eight-seat layout per absolute iteration, shared by every traversal and preflop averaging pass in that iteration",
        "game_stacks":"placeholder lower endpoints; iteration_root always supplies all eight realized stacks",
        "averaging":"preflop sampled own-action counts from UPDATE-STRATEGY with positive-reach opponents on previously allocated rows; postflop mean of quantized current strategies at scheduled boundaries since row allocation; pure export marks empty rows as zero",
        "information":"imperfect recall; no eight-player equilibrium guarantee"})
}

fn profile_for(format:&str)->serde_json::Value {
    let mut profile=mixed_profile(format);
    if compact_v2(format) {profile["representation"]=json!(mixed::REPRESENTATION_V2);}
    if format==mixed::FORMAT_V3 {profile["representation"]=json!(mixed::REPRESENTATION_V3);}
    if let Some(representation) = mixed::formal_representation(format) { profile["representation"]=json!(representation); }
    if format==mixed::FORMAT_FIXED200 {
        profile["sampler"]=json!("fixed-200bb-eight-seats-v1");
        profile["min_ticks"]=json!(40000);
        profile["max_ticks"]=json!(40000);
        profile["root"]=json!("eight seats at 200 original BB for every traversal and preflop averaging pass");
        profile["game_stacks"]=json!("eight configured starting stacks, each 40000 ticks");
    }
    profile
}

// Existing V6 jobs keep the averaging semantics authenticated by their config hash.
fn initial_profile(format: &str) -> serde_json::Value {
    let mut profile = profile_for(format);
    if matches!(format, mixed::FORMAT_V6 | mixed::FORMAT_V7) {
        profile["preflop_fill"] = json!(PREFLOP_FILL);
        profile["averaging"] = json!("base preflop sampled own-action counts take priority; where all base counts are zero use sampled all-opponent-action supplementary counts on existing rows; otherwise export zero; postflop fold schedule unchanged");
    }
    profile
}

fn uses_preflop_fill(format: &str, profile: Option<&serde_json::Value>) -> bool {
    matches!(format, mixed::FORMAT_V6 | mixed::FORMAT_V7) && profile.is_some_and(|p| p["preflop_fill"] == PREFLOP_FILL)
}
struct PublicProfile {
    varying: bool,
    full_history: bool,
    public_key: fn(&zoom8_mccfr::game::State,&zoom8_mccfr::game::HistKey,&BetSizing)->u64,
}
impl PublicProfile {
    fn new(format:&str)->Self {
        let public_key = match format {
            mixed::FORMAT_V7 => mixed::history_key_v7,
            mixed::FORMAT_V5 | mixed::FORMAT_V6 => mixed::history_key_v5,
            mixed::FORMAT_V4 => mixed::history_key_v4,
            mixed::FORMAT_V3 => mixed::price_history_key,
            mixed::FORMAT_V2 | mixed::FORMAT_FIXED200 => mixed::coarse_history_key,
            mixed::FORMAT => mixed::history_key,
            _ => |_: &zoom8_mccfr::game::State, h: &zoom8_mccfr::game::HistKey, _: &BetSizing| h.key(),
        };
        Self {varying:mixed::supported(format), full_history:format==mixed::FORMAT_V7, public_key}
    }
    fn root(&self,game:&GameConfig,seed:u64,t:u64)->zoom8_mccfr::game::State {
        zoom8_mccfr::game::State::new(&GameConfig{stacks:profile_stacks(game,self.varying,seed,t),..game.clone()})
    }
    fn key(&self,s:&zoom8_mccfr::game::State,h:&zoom8_mccfr::game::HistKey,z:&BetSizing)->u64 {
        (self.public_key)(s,h,z)
    }
}
struct Tables {cards:BucketTables,public:PublicProfile,stop_file:Option<PathBuf>,cpu_budget:Option<cpu_budget::CpuBudget>}
impl Bucketer for Tables {
    fn defer_postflop_buckets(&self) -> bool { self.public.full_history }
    fn stop_before_batch(&self)->bool {
        self.stop_file.as_ref().is_some_and(|p|p.exists())
            || self.cpu_budget.as_ref().is_some_and(|budget|budget.reached())
    }
    fn iteration_root(&self,game:&GameConfig,seed:u64,t:u64)->zoom8_mccfr::game::State {self.public.root(game,seed,t)}
    fn history_key(&self,s:&zoom8_mccfr::game::State,h:&zoom8_mccfr::game::HistKey,z:&BetSizing)->u64 {self.public.key(s,h,z)}
    #[inline]
    fn history_key_with_menu(&self, s: &zoom8_mccfr::game::State, h: &zoom8_mccfr::game::HistKey,
                             z: &BetSizing, menu: &zoom8_mccfr::game::ActionList) -> u64 {
        if self.public.full_history {
            mixed::history_key_v7_from_menu(s, h, z, menu)
        } else {
            self.public.key(s, h, z)
        }
    }
    fn advance_history(&self,state:&zoom8_mccfr::game::State,hist:zoom8_mccfr::game::HistKey,
                       menu:&zoom8_mccfr::game::ActionList,index:usize)->zoom8_mccfr::game::HistKey {
        if self.public.full_history {
            mixed::advance_menu_history(mixed::FORMAT_V7,state,hist,menu,index)
        } else {
            hist.pushed(index)
        }
    }
    fn bucket(&self, _street: Street, hole: [u8; 2], board: &[u8]) -> u32 {
        self.cards.bucket(hole, board)
    }
    fn n_buckets(&self, street: Street) -> u32 {
        if street == Street::Preflop { 169 } else { self.cards.buckets[street.idx() - 1] as u32 }
    }
}

fn write_new(path: &Path, value: &impl Serialize) {
    let mut file = OpenOptions::new().create_new(true).write(true).open(path).unwrap();
    serde_json::to_writer_pretty(&mut file, value).unwrap();
    file.write_all(b"\n").unwrap();
    file.sync_all().unwrap();
}

/// The discoverable marker is published only after all of its bytes are on disk.
fn publish_marker(path:&Path,value:&impl Serialize) {
    assert!(!path.exists(),"attempt to replace committed metadata");
    let nonce=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let tmp=path.with_extension(format!("{}-{nonce}.partial",std::process::id()));
    write_new(&tmp,value);
    fs::rename(tmp,path).unwrap();
    #[cfg(unix)]
    File::open(path.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."))).unwrap().sync_all().unwrap();
}

fn latest(run: &Path) -> Option<(u64, PathBuf)> {
    fs::read_dir(run).ok()?.filter_map(Result::ok).filter_map(|entry| {
        let path = entry.path();
        let name = entry.file_name().to_str()?.to_owned();
        let iteration = name.strip_prefix("checkpoint-")?.parse::<u64>().ok()?;
        path.join("complete.json").exists().then_some((iteration, path))
    }).max_by_key(|(iteration, _)| *iteration)
}

fn verify_checkpoint(path: &Path) {
    let marker: serde_json::Value = serde_json::from_reader(File::open(path.join("complete.json")).unwrap()).unwrap();
    verify_payload(path, &marker).unwrap();
}

fn verify_payload(path: &Path, marker: &serde_json::Value) -> std::io::Result<()> {
    zoom8_mccfr::checkpoint_encoding::verify(path,marker)?;
    verify_sidecars(path, marker)
}

// Only skip the stand-alone payload scan if a verified loader will authenticate
// the actual stream before publishing it. Rotation always checks the full bundle.
fn verify_sidecars(path: &Path, marker: &serde_json::Value) -> std::io::Result<()> {
    use std::io::{Error, ErrorKind::InvalidData};
    let sums = path.join("snapshots.sum");
    let ledger = path.join(FILL_FILE);
    if uses_preflop_fill(marker["rules"].as_str().unwrap_or_default(), marker.get("mixed_depth")) {
        let expected = marker["preflop_fill_sha256"].as_str()
            .ok_or_else(|| Error::new(InvalidData, "missing preflop fill checksum"))?;
        if !plain_entry(&ledger, false) || expected != hash_file(&ledger)? {
            return Err(Error::new(InvalidData, "preflop fill checksum mismatch"));
        }
    } else if marker.get("preflop_fill_sha256").is_some() || fs::symlink_metadata(&ledger).is_ok() {
        return Err(Error::new(InvalidData, "unexpected preflop fill data in legacy checkpoint"));
    }
    let street_file = path.join(STREET_FILE);
    let declares_stats = ["v7_checkpoint_schema", "street_stats_sha256", "street_stats", "capacity_guard"]
        .iter().any(|field| marker.get(*field).is_some());
    if declares_stats {
        if marker["rules"] != mixed::FORMAT_V7 || marker["v7_checkpoint_schema"] != 1
            || !marker["street_stats"].is_object() || !marker["capacity_guard"].is_object()
            || !plain_entry(&street_file, false) {
            return Err(Error::new(InvalidData, "incomplete V7 street statistics manifest"));
        }
        let guard: BatchCapacity = serde_json::from_value(marker["capacity_guard"].clone())?;
        if Some(guard.rows) != marker["infosets"].as_u64() || Some(guard.slots) != marker["slots"].as_u64() {
            return Err(Error::new(InvalidData, "V7 capacity history does not match the committed store"));
        }
        if marker["street_stats_sha256"].as_str() != Some(&hash_file(&street_file)?) {
            return Err(Error::new(InvalidData, "V7 street statistics checksum mismatch"));
        }
    } else if fs::symlink_metadata(&street_file).is_ok() {
        return Err(Error::new(InvalidData, "unclaimed V7 street statistics"));
    }
    match marker["snapshot_sha256"].as_str() {
        Some(expected) if !plain_entry(&sums, false) || expected != hash_file(&sums)? =>
            Err(Error::new(InvalidData, "snapshot checksum mismatch")),
        None if fs::symlink_metadata(sums).is_ok() =>
            Err(Error::new(InvalidData, "unexpected snapshot in committed bundle")),
        _ => Ok(()),
    }
}

fn verify_formal_average(config: &Config, checkpoint: &Path, marker: &serde_json::Value) {
    let iteration = marker["iteration"].as_u64().expect("missing formal checkpoint iteration");
    let first = config.schedule.avg_after;
    let step = config.snapshot_every;
    let count = if iteration < first { 0 } else { 1 + (iteration - first) / step };
    let last_fold = (count > 0).then(|| first + (count - 1) * step);
    let sums = checkpoint.join("snapshots.sum");
    let actual = if sums.exists() { wide_snapshot::snapshot_count(&sums).unwrap() as u64 } else { 0 };
    assert_eq!(marker["seed"].as_u64(), Some(config.seed), "incorrect formal seed");
    assert_eq!(marker["bucket_hashes"], json!(config.bucket_hashes), "incorrect formal buckets");
    assert_eq!(marker["last_snapshot_iteration"], json!(last_fold), "incorrect formal snapshot boundary");
    assert_eq!(marker["snapshot_count"].as_u64(), Some(count), "incomplete formal snapshot schedule");
    assert_eq!(actual, count, "missing or extra formal strategy sums");
}
/// Only the native formal writer (under its job lock) rotates its own complete bundles.
/// Keep the latest two generations. Never recursively delete or follow links, and
/// leave directories containing user files, archived models or unrelated metadata alone.
fn prune_formal_checkpoints(run: &Path, committed: &serde_json::Value) {
    if let Err(error) = rotate_formal_checkpoints(run, committed) {
        eprintln!("Formal checkpoint saved, but old generations could not be rotated: {error}");
    }
}

const ROTATION_LOCK: &str = ".v4-checkpoint-rotation.lock";

fn plain_entry(path: &Path, directory: bool) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else { return false; };
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        if meta.file_attributes() & 0x400 != 0 { return false; }
    }
    if directory { meta.file_type().is_dir() } else { meta.file_type().is_file() }
}

fn rotate_formal_checkpoints(run: &Path, committed: &serde_json::Value) -> std::io::Result<()> {
    if !committed["rules"].as_str().is_some_and(mixed::formal) {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "formal checkpoint rules required"));
    }
    let run = fs::canonicalize(run)?;
    let rotation = OpenOptions::new().read(true).write(true).create(true).truncate(false)
        .open(run.join(ROTATION_LOCK))?;
    match rotation.try_lock() {
        Ok(()) => {}
        Err(std::fs::TryLockError::WouldBlock) => return Ok(()), // A concurrent export has pinned the bundles.
        Err(std::fs::TryLockError::Error(error)) => return Err(error),
    }
    retire_checkpoints(&run, committed, 2)
}

// Caller holds the run's exclusive rotation lock. Only retire owned bundles
// of this seed and configuration, never sibling jobs or exported files.
fn retire_checkpoints(run: &Path, committed: &serde_json::Value, keep: usize) -> std::io::Result<()> {
    let mut complete = Vec::new();
    let mut expired = Vec::new();
    for entry in fs::read_dir(&run)? {
        let entry = entry?;
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue; };
        let (pending, suffix) = if let Some(s) = name.strip_prefix("checkpoint-") { (false, s) }
            else if let Some(s) = name.strip_prefix(".expired-checkpoint-") { (true, s) }
            else { continue; };
        let Ok(iteration) = suffix.parse::<u64>() else { continue; };
        if suffix != iteration.to_string() || !plain_entry(&path, true)
            || !plain_entry(&path.join("complete.json"), false) { continue; }
        let marker: serde_json::Value = match serde_json::from_reader(File::open(path.join("complete.json"))?) {
            Ok(m) => m, Err(_) => continue,
        };
        if marker["rules"] != committed["rules"] || marker["config_sha256"] != committed["config_sha256"]
            || marker["seed"] != committed["seed"] || marker["iteration"].as_u64() != Some(iteration)
            || iteration > committed["iteration"].as_u64().unwrap() { continue; }
        if pending { expired.push((path, marker)); } else { complete.push((iteration, path, marker)); }
    }
    complete.sort_unstable_by_key(|(iteration, _, _)| *iteration);
    let remove = complete.len().saturating_sub(keep);
    if keep > 0 && remove > 0 {
        let (_, previous, marker) = &complete[remove]; // The older of the two retained restore points.
        verify_payload(previous, marker)?;
    }
    let mut retiring = Vec::new();
    for (iteration, path, marker) in complete.into_iter().take(remove) {
        let payload_name = zoom8_mccfr::checkpoint_encoding::payload_name(&marker)?;
        let mut owned = true;
        for entry in fs::read_dir(&path)? {
            let file = entry?;
            let name = file.file_name();
            let fill_owned = name == FILL_FILE && marker["preflop_fill_sha256"].is_string()
                && uses_preflop_fill(marker["rules"].as_str().unwrap_or_default(), marker.get("mixed_depth"));
            let stats_owned = name == STREET_FILE && marker["rules"] == mixed::FORMAT_V7
                && marker["v7_checkpoint_schema"] == 1 && marker["street_stats_sha256"].is_string();
            if !plain_entry(&file.path(), false) || !(fill_owned || stats_owned || matches!(name.to_str(),
                Some("complete.json" | "snapshots.sum")) ||
                name.to_str()==Some(payload_name)) { owned = false; break; }
        }
        if !owned {
            if keep == 0 { return Err(std::io::Error::other(format!("unexpected file in {}", path.display()))); }
            continue;
        }
        let pending = run.join(format!(".expired-checkpoint-{iteration}"));
        if pending.exists() {
            if keep == 0 { return Err(std::io::Error::other("conflicting retired checkpoint directory")); }
            continue;
        }
        retiring.push((path, pending, marker));
    }
    for (path, pending, marker) in retiring {
        fs::rename(path, &pending)?;
        expired.push((pending, marker));
    }
    for (path, marker) in expired {
        for file in [zoom8_mccfr::checkpoint_encoding::payload_name(&marker)?, "snapshots.sum", FILL_FILE, STREET_FILE, "complete.json"] {
            if file == STREET_FILE && !(marker["rules"] == mixed::FORMAT_V7 && marker["v7_checkpoint_schema"] == 1
                && marker["street_stats_sha256"].is_string()) { continue; }
            if file == FILL_FILE && !(marker["preflop_fill_sha256"].is_string()
                && uses_preflop_fill(marker["rules"].as_str().unwrap_or_default(), marker.get("mixed_depth"))) { continue; }
            let target = path.join(file);
            if plain_entry(&target, false) { fs::remove_file(target)?; }
        }
        fs::remove_dir(path)?;
    }
    Ok(())
}

fn check_v7_resume(run: &Path, head: Option<&(u64, PathBuf)>) -> std::io::Result<()> {
    if head.is_none() {
        for entry in fs::read_dir(run)? {
            let entry = entry?;
            let name = entry.file_name();
            if name.to_str().and_then(|s| s.strip_prefix("checkpoint-"))
                .is_some_and(|n| n.parse::<u64>().is_ok()) {
                return Err(std::io::Error::other("interrupted V7 save: no complete checkpoint; restore a backup or explicitly start in a new directory"));
            }
        }
    }
    Ok(())
}

fn export(run: &Path, output: &Path) {
    export_with_mode(run, output, snapshot::ExportMode::UpstreamAverageOrCurrent);
}

fn appended_path(path: &Path, suffix: &str) -> PathBuf {
    let mut value = path.as_os_str().to_os_string();
    value.push(suffix);
    PathBuf::from(value)
}

fn select_export_checkpoint(source: &Path) -> (u64, PathBuf) {
    let marker = source.join("complete.json");
    if marker.exists() {
        let marker: serde_json::Value = serde_json::from_reader(File::open(marker).expect("cannot read checkpoint marker")).expect("invalid checkpoint marker");
        let iteration = marker["iteration"].as_u64().expect("committed checkpoint needs an iteration");
        return (iteration, source.to_path_buf());
    }
    let checkpoint_name = source.file_name().and_then(|n|n.to_str()).and_then(|n|n.strip_prefix("checkpoint-")).is_some_and(|n|n.parse::<u64>().is_ok());
    assert!(!checkpoint_name && !source.join("blueprint.bin").exists() && !source.join("blueprint.bin.zst").exists() && !source.join("snapshots.sum").exists(), "explicit checkpoint is incomplete: complete.json is required");
    latest(source).expect("no committed checkpoint")
}

fn export_with_mode(run: &Path, output: &Path, mode: snapshot::ExportMode) {
    export_with_layout(run,output,mode,None)
}

fn export_with_layout(run: &Path, output: &Path, mode: snapshot::ExportMode, reference: Option<&Path>) {
    let sidecar = appended_path(output, ".export.json");
    let staging = appended_path(output, ".export-staging");
    assert!(fs::symlink_metadata(output).is_err(), "export output must be new");
    assert!(fs::symlink_metadata(&sidecar).is_err(), "export sidecar must be new");
    assert!(fs::symlink_metadata(&staging).is_err(), "export staging directory must be new");
    let directory = if run.file_name().and_then(|n|n.to_str()).is_some_and(|s|s.starts_with("checkpoint-"))
        { run.parent().unwrap() } else { run };
    let _rotation_guard = match File::open(directory.join(ROTATION_LOCK)) {
        Ok(lock) => { lock.lock_shared().expect("cannot pin checkpoints for export"); Some(lock) }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => panic!("cannot pin checkpoints for export: {error}"),
    };
    let (iteration, checkpoint) = select_export_checkpoint(run);
    let checkpoint = fs::canonicalize(&checkpoint).or_else(|_|std::path::absolute(&checkpoint)).unwrap();
    let marker: serde_json::Value = serde_json::from_reader(File::open(checkpoint.join("complete.json")).unwrap()).unwrap();
    let packed = marker["rules"] == mixed::FORMAT_V7;
    if packed { verify_sidecars(&checkpoint, &marker).unwrap(); }
    else { verify_payload(&checkpoint, &marker).unwrap(); }
    if marker["rules"].as_str().is_some_and(versioned_profile) {
        assert_eq!(mode,snapshot::ExportMode::AverageOrUniform,"mixed candidates require pure average export");
        let config_path=checkpoint.parent().unwrap().join("config.json");
        assert_eq!(marker["config_sha256"].as_str(),Some(hash(&config_path).as_str()));
        let saved:Config=serde_json::from_reader(File::open(&config_path).unwrap()).unwrap();
        saved.validate_training_profile().unwrap();
        saved.check_checkpoint_profile(&marker).unwrap();
        if mixed::formal(&saved.format) { verify_formal_average(&saved, &checkpoint, &marker); }
    }
    assert_eq!(marker["iteration"].as_u64(), Some(iteration), "checkpoint iteration mismatch");
    let raw = zoom8_mccfr::checkpoint_encoding::check_path(&checkpoint,&marker).unwrap();
    let store = if packed { io::load_packed_verified(&raw, &marker, 0, 0, false) }
        else { io::load_policy(&raw, marker["rules"].as_str().unwrap_or_default()) }.unwrap();
    let sums = checkpoint.join("snapshots.sum");
    let report = if uses_preflop_fill(marker["rules"].as_str().unwrap_or_default(), marker.get("mixed_depth")) {
        let ledger = zoom8_mccfr::trainer::PlRecorder::load_formal(&checkpoint.join(FILL_FILE), &store).unwrap();
        ledger.with_fill_counts(|counts| snapshot::export_average_with_preflop_fill(&store, Some(&sums), counts)).unwrap()
    } else {
        snapshot::export_with_mode(&store, Some(&sums), mode).unwrap()
    };
    fs::create_dir(&staging).unwrap();
    let staged_policy = staging.join("policy.bin");
    let staged_sidecar = staging.join("export.json");
    let reference_hash = reference.map(|path| {
        let meta:serde_json::Value=serde_json::from_reader(File::open(appended_path(path,".export.json")).unwrap()).unwrap();
        for field in ["iteration","seed","rules","checkpoint_sha256","snapshot_sha256","preflop_fill_sha256","config_sha256","bucket_hashes"] {
            assert_eq!(meta[field],marker[field],"reference export has different {field}");
        }
        assert_eq!(meta["mode"],"average_or_uniform");
        let digest=hash(path);
        assert_eq!(meta["policy_sha256"],digest);
        io::save_in_reference_order(&store,path,&staged_policy).unwrap();
        digest
    });
    if reference.is_none() { io::save(&store, &staged_policy).unwrap(); }
    sync_data(&staged_policy);
    let policy_sha256 = hash(&staged_policy);
    if let Some(expected)=reference_hash { assert_eq!(policy_sha256,expected,"zero-step regenerated policy differs"); }
    let mut provenance = json!({
        "format":"zoom8-export-provenance-v1","mode":mode,"source":checkpoint,"iteration":iteration,
        "checkpoint_sha256":marker["checkpoint_sha256"],"snapshot_sha256":marker["snapshot_sha256"],
        "policy_sha256":policy_sha256,"infosets":store.infosets(),
        "counts_by_street":{"preflop":report.preflop,"flop":null,"turn":null,"river":null},
        "postflop_unknown_street":report.postflop_unknown_street,
        "street_identification":"with_avg identifies preflop; hashed keys do not preserve separate flop/turn/river identity",
        "empty_average_policy":match mode {
            snapshot::ExportMode::UpstreamAverageOrCurrent => "original upstream current-regret matching (uniform only if no positive current regrets)",
            snapshot::ExportMode::AverageOrUniform => "all-zero exported weights; evaluator uniformly samples legal abstract actions",
        },
        "counts_unit":"allocated infosets, not evaluation visits"
    });
    if marker["rules"].as_str().is_some_and(versioned_profile) {
        for field in ["rules","mixed_depth","config_sha256","bucket_hashes","seed"] {
            provenance[field]=marker[field].clone();
        }
    }
    if let Some(lineage)=marker.get("extension_sha256") {
        provenance["extension_sha256"]=lineage.clone();
    }
    if let Some(experiment)=marker.get("experimental_pl_recording") {
        provenance["experimental_pl_recording"]=experiment.clone();
    }
    if let Some(sha) = marker.get("preflop_fill_sha256") {
        provenance["preflop_fill_sha256"] = sha.clone();
    }
    write_new(&staged_sidecar, &provenance);
    // Hard-link publication fails if either destination already exists; never replaces a file.
    publish_export_file(&staged_policy, output).unwrap();
    publish_export_file(&staged_sidecar, &sidecar).unwrap();
    fs::remove_file(staged_policy).unwrap();
    fs::remove_file(staged_sidecar).unwrap();
    fs::remove_dir(staging).unwrap();
    println!("{}", json!({"export":output,"source":checkpoint,"infosets":store.infosets(),"mode":mode,"sidecar":sidecar,"policy_sha256":policy_sha256}));
}

fn publish_export_file(source:&Path,dest:&Path)->std::io::Result<()> {
    match fs::hard_link(source,dest) {
        Ok(())=>Ok(()),
        Err(e) if matches!(e.kind(),std::io::ErrorKind::Unsupported|std::io::ErrorKind::PermissionDenied)=>{
            // Filesystems without hard links still publish the verified policy before its
            // trust marker, never replacing a file another writer already created.
            let mut out=OpenOptions::new().write(true).create_new(true).open(dest)?;
            std::io::copy(&mut File::open(source)?,&mut out)?;
            out.sync_all()?;
            if hash(source)!=hash(dest) {return Err(std::io::Error::other("export copy checksum mismatch"));}
            Ok(())
        }
        Err(e)=>Err(e),
    }
}

fn train(config_path: &Path, run: &Path, target: u64, seconds: u64) {
    train_inner(config_path,run,target,seconds,None,false);
}

fn train_inner(config_path: &Path, run: &Path, target: u64, seconds: u64, comparison:Option<(&Path,u64)>, extension:bool) {
    train_backend(config_path, run, target, Some(seconds), comparison, extension, false);
}

/// Keep the persisted profile and averaging clock unchanged. Wide pools otherwise
/// drain the short iterations and wait at the barrier for a periodic recorder.
/// A shortage of either kind of storage reverts to the existing dispatch size.
/// run_while still splits at discounts, snapshot boundaries and the final target.
fn resident_batch(configured: u64, threads: usize, eligible: bool, spare_rows: u64, spare_slots: u64) -> u64 {
    if !eligible { return configured; }
    online_growth::select_batch(configured, threads, spare_rows, spare_slots, |_| true).unwrap()
}

fn resident_promoted_widths(threads: usize) -> [u64; 2] {
    let workers = threads.min(128) as u64;
    let normal = (workers * 32).next_power_of_two().clamp(256, 4096);
    let wide = if workers >= 64 { (workers * 512).next_power_of_two() } else { normal };
    [wide, normal]
}

fn train_backend(config_path: &Path, run: &Path, target: u64, seconds: Option<u64>,
                 comparison: Option<(&Path,u64)>, extension: bool, disk: bool) {
    let config: Config = serde_json::from_reader(File::open(config_path).unwrap()).unwrap();
    config.validate_training_profile().unwrap();
    let runtime = RuntimeStore::from_environment(&config).unwrap();
    #[cfg(target_os = "linux")]
    linux_numa::configure(!disk && config.format == mixed::FORMAT_V7)
        .expect("cannot configure V7 memory placement");
    let versioned=versioned_profile(&config.format);
    let buckets=if versioned {
        std::env::var_os("ZOOM8_BUCKETS").map(PathBuf::from).unwrap_or_else(||config.buckets.clone())
    }else{config.buckets.clone()};
    assert_eq!(config.bucket_hashes, bucket_hashes(&buckets), "bucket artifacts changed");
    let long_v7 = !disk && seconds.is_none();
    let compressed = match std::env::var("ZOOM8_CHECKPOINT_ZSTD").as_deref() {
        Ok("1") => {
            assert!(long_v7 && config.format==mixed::FORMAT_V7,"compressed writes require the resident timed V7 training command");
            zoom8_mccfr::checkpoint_encoding::require_encoder().unwrap(); true
        }
        Ok("0") | Err(std::env::VarError::NotPresent) => false,
        _ => panic!("ZOOM8_CHECKPOINT_ZSTD must be 0 or 1"),
    };
    if long_v7 {
        assert_eq!(config.format, mixed::FORMAT_V7);
        assert!(target > 0 && target <= u64::MAX / 16 && comparison.is_none() && !extension);
        assert!(!run.join("extension.json").exists(), "use train-extension for a signed extension");
    }
    assert!((disk || extension || long_v7 || target <= config.planned_iterations) && seconds.is_none_or(|s| s > 0));
    assert!(disk || !run.join("disk-origin.json").exists(), "use the disk training entry point for this run");
    if disk {
        assert_eq!(config.format, mixed::FORMAT_V7);
        assert!(comparison.is_none() && !extension && seconds.is_none() && std::env::var_os("ZOOM8_CPU_BUDGET_SECONDS").is_none());
    }
    assert!(config.schedule.discount_interval > 0 && config.schedule.strategy_interval > 0);
    assert!(config.snapshot_every > 0 && (config.checkpoint_every > 0 || config.checkpoint_seconds > 0)
            && config.memory_gb > 0.);
    fs::create_dir_all(run).unwrap();
    let _writer=if versioned {
        let lock=OpenOptions::new().read(true).write(true).create(true).truncate(false)
            .open(run.join("mixed-train.lock")).unwrap();
        lock.try_lock().expect("another trainer is writing this run");
        Some(lock)
    }else{None};
    if mixed::formal(&config.format) {
        OpenOptions::new().create(true).truncate(false).write(true)
            .open(run.join(ROTATION_LOCK)).expect("cannot initialize formal checkpoint rotation lock");
    }
    let saved_config = run.join("config.json");
    if saved_config.exists() {
        let original: Config = serde_json::from_reader(File::open(&saved_config).unwrap()).unwrap();
        assert_eq!(config, original, "resume profile/schedule must stay identical");
    } else {
        if versioned {publish_marker(&saved_config,&config);}else{write_new(&saved_config, &config);}
    }
    #[cfg(target_os = "linux")]
    linux_numa::initialize_workers(runtime.threads, long_v7)
        .expect("cannot initialize V7 training workers");
    #[cfg(not(target_os = "linux"))]
    rayon::ThreadPoolBuilder::new().num_threads(runtime.threads).build_global().unwrap();
    let tables = Tables{cards:BucketTables::load(&buckets).unwrap(),public:PublicProfile::new(&config.format),
        cpu_budget:cpu_budget::CpuBudget::from_env(),
        stop_file:if versioned {std::env::var_os("ZOOM8_STOP_FILE").map(PathBuf::from)}else{None}};
    let committed = latest(run);
    if config.format == mixed::FORMAT_V7 { check_v7_resume(run, committed.as_ref()).unwrap(); }
    if tables.cpu_budget.is_some() {
        assert!(matches!(config.format.as_str(),mixed::FORMAT_V6 | mixed::FORMAT_V7) && committed.is_none()
                && !extension && comparison.is_none(), "equal-compute training must start from an empty formal run");
    }
    let extension_sha256 = extension.then(|| extension::check(run,&config,target,committed.as_ref().expect("extension requires restore point")));
    let pinned = committed.as_ref().map(|(_, path)| {
        let marker: serde_json::Value = serde_json::from_reader(File::open(path.join("complete.json")).unwrap()).unwrap();
        if runtime.packed { verify_sidecars(path, &marker).unwrap(); }
        else { verify_payload(path, &marker).unwrap(); }
        if versioned {
            config.check_checkpoint_profile(&marker).unwrap();
            assert!(marker.get("experimental_pl_recording").is_none(),"an experimental B ledger is for evaluation only");
            assert_eq!(marker["config_sha256"].as_str(),Some(hash(&saved_config).as_str()));
            assert_eq!(marker["iteration"].as_u64(),committed.as_ref().map(|(i,_)|*i));
            if mixed::formal(&config.format) { verify_formal_average(&config, path, &marker); }
        }
        let raw = zoom8_mccfr::checkpoint_encoding::check_path(path,&marker).unwrap();
        (raw,marker)
    });
    let online = match std::env::var("ZOOM8_ONLINE_GROWTH").as_deref() {
        Ok("1") => { assert!(long_v7 && config.format == mixed::FORMAT_V7 && tables.cpu_budget.is_none()); true }
        Err(std::env::VarError::NotPresent) | Ok("0") => false,
        _ => panic!("invalid online growth setting"),
    };
    let runtime = if online {
        let (free_ram, _) = disk_live::resources(run).expect("cannot read available RAM for initial geometry");
        match std::env::var("ZOOM8_HOST_SIZED_INDEX").as_deref() {
            Ok("1") if pinned.is_none() => runtime.fresh_host_geometry(free_ram).unwrap(),
            Ok("0" | "1") | Err(std::env::VarError::NotPresent) => {
                runtime.online_geometry(pinned.as_ref().map(|p| &p.1), free_ram).unwrap()
            }
            _ => panic!("invalid host sizing setting"),
        }
    } else { runtime };
    #[cfg(all(test, feature = "online-qa"))]
    let runtime = online_growth_qa::matched_geometry(&config, run, runtime);
    let start = committed.as_ref().map_or(0, |(iteration, _)| *iteration);
    assert!(target > start, "target must advance past existing checkpoint");
    if let Some((_,m)) = &pinned {
        if runtime.packed && (disk || long_v7) {
            let bytes = io::range_guard_bytes(m["slots"].as_u64().expect("missing slots")).unwrap();
            if !disk_live::can_validate_ranges(run, bytes).unwrap() {
                println!("{}", json!({"finished_at":start,"target":target,"reason":"ram_floor","resumable":true,
                    "checkpoint_written_this_run":false,"phase":"restore_stopped"}));
                return;
            }
        }
    }
    let disk_origin = disk.then(|| disk_live::check_origin(run, &config, committed.as_ref().unwrap(), target));
    let scratch = disk.then(|| disk_live::Scratch::new(run).unwrap());
    let store = if let Some(work) = &scratch {
        let (path, marker) = pinned.as_ref().unwrap();
        let stop_without_advancing = |reason: &str| {
            println!("{}", json!({"finished_at":start,"target":target,"reason":reason,"resumable":true,
                "checkpoint_written_this_run":false,"phase":"restore_stopped"}));
        };
        if let Some(reason) = disk_live::restore_limit(run, marker).unwrap() {
            stop_without_advancing(reason);
            return;
        }
        println!("{}", json!({"phase":"restoring","progress":start,"infosets":marker["infosets"],"backend":"v7-disk"}));
        let mut restore_stop = None;
        let loaded = io::load_v7_disk_verified(path, marker, &work.dir, || {
            restore_stop = if tables.stop_before_batch() { Some("stop_file") }
                else { disk_live::stop_reason(run, 0, 1 << 28) };
            if let Some(reason) = restore_stop { Err(std::io::Error::other(reason)) } else { Ok(()) }
        });
        if let Some(reason) = restore_stop {
            stop_without_advancing(reason);
            return;
        }
        loaded.unwrap()
    } else if online {
        println!("{}", json!({"phase":"restoring","progress":start,"backend":"resident_online"}));
        std::io::stdout().flush().unwrap();
        match runtime.load_online(run, pinned.as_ref().map(|p| p.0.as_path()), pinned.as_ref().map(|p| &p.1)) {
            Ok(store) => store,
            Err(error) if matches!(error.kind(), std::io::ErrorKind::Interrupted | std::io::ErrorKind::OutOfMemory | std::io::ErrorKind::StorageFull) => {
                println!("{}", json!({"finished_at":start,"target":target,"reason":error.to_string(),"phase":"restore_stopped",
                    "resumable":committed.is_some(),"checkpoint_written_this_run":false}));
                return;
            }
            Err(error) => panic!("online restore failed: {error}"),
        }
    } else {
        runtime.load_from(pinned.as_ref().map(|p| p.0.as_path()), pinned.as_ref().map(|p| &p.1)).unwrap()
    };
    #[cfg(target_os = "linux")]
    let store = {
        let mut store = store;
        if long_v7 && committed.is_none() && tables.cpu_budget.is_none()
            && !prefault_fresh_index(&mut store, run, tables.stop_file.as_deref())
                .expect("cannot pre-touch fresh V7 index")
        {
            println!("{}", json!({"phase":"pretouch_stopped","finished_at":0,
                "reason":"pretouch_guard_or_stop","resumable":false,"checkpoint_written_this_run":false}));
            return;
        }
        let fast = std::env::var_os("ZOOM8_FAST_CLAIMS");
        if linux_pretouch::tuning(fast.as_ref().map(|s| s.to_str().unwrap_or("")))
            .expect("invalid parallel reservation setting")
        {
            assert!(long_v7 && tables.cpu_budget.is_none() && runtime.packed,
                "parallel reservations require the resident V7 training command");
            store.enable_parallel_claims_with_guard(runtime.index_guard_pct);
            store.enable_chunk_preparation();
            eprintln!("V7 parallel reservations and batch metadata preparation enabled");
        }
        store
    };
    let mut trainer = Trainer::with_store(config.game.clone(), config.sizing.clone(), config.schedule.native(), &tables, store, config.seed);
    trainer.atomic_regret_updates=versioned;
    trainer.guard_average_count=versioned;
    trainer.index_guard_pct = runtime.index_guard_pct;
    let row_limit = trainer.store.index_capacity() * trainer.index_guard_pct / 100;
    let slot_limit = trainer.store.capacity() as u64 * 4 / 5;
    trainer.batch_size = resident_batch(config.batch_size, runtime.threads,
        long_v7 && tables.cpu_budget.is_none() && runtime.packed,
        row_limit.saturating_sub(trainer.store.infosets()) as u64,
        slot_limit.saturating_sub(trainer.store.used_slots()));
    #[cfg(target_os = "linux")]
    if linux_pretouch::tuning(std::env::var("ZOOM8_AUTO_SOCKET").ok().as_deref()).unwrap() {
        assert!(long_v7 && tables.cpu_budget.is_none() && runtime.packed && !disk
            && std::env::var("ZOOM8_PIN_WORKERS").as_deref() == Ok("1"),
            "worker comparison requires pinned resident workers");
        trainer.enable_socket_comparison(linux_numa::local_pool().unwrap());
    }
    trainer.snapshot_every = config.snapshot_every;
    trainer.snapshot_after = config.schedule.avg_after;
    trainer.deadline = seconds.map(|s| Instant::now() + Duration::from_secs(s));
    trainer.extra_average_interval = config.extra_average_interval;
    restore_street_stats(&mut trainer, &config, committed.as_ref().map(|(_, path)| path.as_path()), start);
    if uses_preflop_fill(&config.format, config.mixed_depth.as_ref()) {
        trainer.pl_recording = Some(match &committed {
            Some((_, checkpoint)) => zoom8_mccfr::trainer::PlRecorder::load_formal(&checkpoint.join(FILL_FILE), &trainer.store).unwrap(),
            None => zoom8_mccfr::trainer::PlRecorder::formal(),
        });
    }
    #[cfg(target_os = "linux")]
    match std::env::var_os("ZOOM8_PARALLEL_LEDGER").as_deref().map(|v| v.to_str().unwrap_or("")) {
        None | Some("0") => {}
        Some("1") => {
            assert!(long_v7 && tables.cpu_budget.is_none() && runtime.packed && !disk,
                "parallel ledger requires the resident V7 training command");
            let recorder = trainer.pl_recording.as_mut().expect("formal recorder required");
            recorder.partition(trainer.store.capacity());
            eprintln!("V7 parallel ledger enabled");
        }
        _ => panic!("ZOOM8_PARALLEL_LEDGER must be 0 or 1"),
    }
    if let Some((_,limit))=comparison {
        assert_eq!(config.format,mixed::FORMAT_V5);
        assert!(config.extra_average_interval.is_none() && config.schedule.avg_after > config.schedule.lcfr_until);
        trainer.pl_recording=Some(zoom8_mccfr::trainer::PlRecorder::new(limit));
    }
    #[cfg(all(test, feature = "online-qa"))]
    if online_growth_qa::on_loaded(&mut trainer, &config, run, start, runtime, committed.as_ref()) { return; }
    let mut checkpoints=TrainingCheckpoints::new(&config, run, &trainer.store, committed, runtime);
    checkpoints.extension_sha256=extension_sha256;
    checkpoints.disk_origin=disk_origin;
    checkpoints.guard_timed_store = long_v7;
    checkpoints.compressed=compressed;
    if disk || long_v7 {
        println!("{}", json!({"phase":"restored","progress":start,"infosets":trainer.store.infosets(),
            "slots":trainer.store.used_slots(),"threads":runtime.threads,"target":target,
            "configured_batch":config.batch_size,"runtime_batch":trainer.batch_size,
            "snapshot_count":checkpoints.snapshot_count,"last_snapshot_iteration":checkpoints.last_fold}));
        std::io::stdout().flush().unwrap();
    }
    checkpoints.run_metered(&mut trainer, target, tables.cpu_budget.as_ref(), tables.stop_file.as_deref());
    if let Some((output,_))=comparison {
        let recording=trainer.pl_recording.take().unwrap();
        let mut report=recording.write_evidence(output).unwrap();
        let last=latest(run).map(|x|x.0).unwrap_or(0);
        report["from_iteration"]=json!(start);
        report["target_iteration"]=json!(target);
        report["last_checkpoint"]=json!(last);
        report["profile"]=json!(config.format);
        report["complete"]=json!(last==target && !trainer.resource_halt.load(Relaxed));
        write_new(&output.join("recording.json"),&report);
        assert_eq!(report["complete"],true,"comparison incomplete; cost diagnostics only");
        let trigger_count=(start..target).filter(|i|*i>=config.schedule.avg_after && *i%config.schedule.strategy_interval==0).count();
        assert_eq!(report["complete_contexts"],(trigger_count*config.game.players) as u64);
        drop(trainer);
        let (_,checkpoint)=latest(run).unwrap();
        let positive=output.join("positive"); fs::create_dir(&positive).unwrap();
        export_with_mode(&checkpoint,&positive.join("policy.bin"),snapshot::ExportMode::AverageOrUniform);
        let all=output.join("all-actions"); fs::create_dir(&all).unwrap();
        fs::copy(run.join("config.json"),all.join("config.json")).unwrap();
        let counterfactual=all.join(checkpoint.file_name().unwrap()); fs::create_dir(&counterfactual).unwrap();
        let store=io::load(&checkpoint.join("blueprint.bin"),0,0).unwrap();
        recording.apply_to(&store);
        let sha=io::save_verified(&store,&counterfactual.join("blueprint.bin")).unwrap();
        drop(store);
        let mut marker: serde_json::Value=serde_json::from_reader(File::open(checkpoint.join("complete.json")).unwrap()).unwrap();
        if marker["snapshot_sha256"].is_string() {
            fs::copy(checkpoint.join("snapshots.sum"),counterfactual.join("snapshots.sum")).unwrap();
        }
        marker["experimental_pl_recording"]=json!({"version":1,"scope":"V5 counterfactual average-play ledger, evaluation only",
            "from_iteration":start,"through_iteration_exclusive":target,"parent_positive_checkpoint_sha256":marker["checkpoint_sha256"],
            "extra_samples_sha256":hash(&output.join("extra-actions.bin")),
            "opponents":"all legal abstract actions; no read/allocation needed for an unknown opponent",
            "own_actions":"only existing own rows; common path uses V5 sample; extra paths sample current strategy using separate path-specific variates"});
        marker["checkpoint_sha256"]=json!(sha);
        write_new(&counterfactual.join("complete.json"),&marker);
        export_with_mode(&counterfactual,&all.join("policy.bin"),snapshot::ExportMode::AverageOrUniform);
    }
}

fn compare_preflop(config_path:&Path, base:&str, output:&Path, target:u64, seconds:u64, limit:u64) {
    let config:Config=serde_json::from_reader(File::open(config_path).unwrap()).unwrap();
    assert_eq!(config.format,mixed::FORMAT_V5,"comparison restricted to frozen V5");
    assert!(limit>0 && target>0 && target<=config.planned_iterations && seconds>0);
    fs::create_dir(output).expect("comparison output must be a new directory");
    let run=output.join("common"); fs::create_dir(&run).unwrap();
    if base!="-" {
        let base=Path::new(base);
        verify_checkpoint(base);
        let base_config=base.parent().unwrap().join("config.json");
        let frozen:Config=serde_json::from_reader(File::open(&base_config).unwrap()).unwrap();
        assert_eq!(config,frozen);
        fs::copy(base_config,run.join("config.json")).unwrap();
        let copied=run.join(base.file_name().unwrap());
        fs::create_dir(&copied).unwrap();
        for name in ["blueprint.bin","snapshots.sum","complete.json"] {
            if base.join(name).exists() {fs::copy(base.join(name),copied.join(name)).unwrap();}
        }
    }
    train_inner(config_path,&run,target,seconds,Some((output,limit)),false);
}

fn restore_street_stats(trainer: &mut Trainer<'_, impl Bucketer>, config: &Config, committed: Option<&Path>, start: u64) {
    if config.format != mixed::FORMAT_V7 { return; }
    if let Some(path) = committed {
        // Sidecars and loaded payload have been authenticated against the pinned marker.
        let marker: serde_json::Value = serde_json::from_reader(File::open(path.join("complete.json")).unwrap()).unwrap();
        if marker["v7_checkpoint_schema"] == 1 {
            let stats = StreetStats::load(&path.join(STREET_FILE), &trainer.store, start).unwrap();
            assert_eq!(stats.report(), marker["street_stats"], "V7 street totals differ from the saved checkpoint");
            trainer.street_stats = Some(stats);
            return;
        }
    }
    trainer.street_stats = Some(StreetStats::for_store(&trainer.store, start, trainer.store.infosets() as u64).unwrap());
}

/// Capacity is checked while all workers are joined. Persist the observed worst batch
/// so relaunching a blocked checkpoint with the same geometry cannot erase its reserve.
#[derive(Serialize, Deserialize, Debug)]
struct BatchCapacity {
    rows: u64,
    slots: u64,
    max_batch_new_rows: u64,
    max_batch_new_slots: u64,
}

impl BatchCapacity {
    fn new(store: &Store, previous: Option<&Path>) -> Self {
        if let Some(path) = previous {
            let marker: serde_json::Value = serde_json::from_reader(File::open(path.join("complete.json")).unwrap()).unwrap();
            if let Some(saved) = marker.get("capacity_guard") {
                let history: Self = serde_json::from_value(saved.clone()).unwrap();
                assert_eq!((history.rows, history.slots), (store.infosets() as u64, store.used_slots()));
                return history;
            }
        }
        Self { rows: store.infosets() as u64, slots: store.used_slots(), max_batch_new_rows: 0, max_batch_new_slots: 0 }
    }

    fn completed_batch(&mut self, store: &Store) {
        let rows = store.infosets() as u64;
        let slots = store.used_slots();
        self.max_batch_new_rows = self.max_batch_new_rows.max(rows - self.rows);
        self.max_batch_new_slots = self.max_batch_new_slots.max(slots - self.slots);
        self.rows = rows;
        self.slots = slots;
    }

    fn soft_limit(hard: u64, largest_growth: u64) -> u64 {
        hard.saturating_sub(hard.div_ceil(10).max(largest_growth.saturating_mul(2)))
    }

    fn limits(&self, store: &Store, index_pct: usize) -> (u64, u64) {
        let hard_rows = (store.index_capacity() * index_pct / 100) as u64;
        let hard_slots = store.capacity() as u64 * 4 / 5;
        (Self::soft_limit(hard_rows, self.max_batch_new_rows), Self::soft_limit(hard_slots, self.max_batch_new_slots))
    }

    fn reached(&self, store: &Store, index_pct: usize) -> bool {
        let (rows, slots) = self.limits(store, index_pct);
        self.rows >= rows || self.slots >= slots
    }

    fn report(&self, store: &Store, index_pct: usize, stopped: bool) -> serde_json::Value {
        let (rows, slots) = self.limits(store, index_pct);
        let mut report = json!(self);
        report["soft_index_rows"] = json!(rows);
        report["soft_arena_slots"] = json!(slots);
        report["stop_before_next_batch"] = json!(stopped);
        report
    }
}

struct TrainingCheckpoints<'a> {
    config: &'a Config,
    extension_sha256: Option<String>,
    run: &'a Path,
    last_committed: u64,
    previous: Option<PathBuf>,
    last_fold: Option<u64>,
    timed_sums: Option<wide_snapshot::DiskSnapshots>,
    resident: Option<snapshot::ResidentSnapshots>,
    working_sums: Option<PathBuf>,
    snapshot_count: usize,
    committed_snapshot_count: usize,
    runtime: RuntimeStore,
    started: Instant,
    last_save_at: Instant,
    last_progress_at: Option<Instant>,
    capacity: Option<BatchCapacity>,
    capacity_stopped: bool,
    stage_preparer: sealed_prepare::Preparer,
    guard_timed_store: bool,
    reclaimable_bytes: u64,
    compressed: bool,
    disk_origin: Option<String>,
    disk_stop: Option<&'static str>,
}

impl<'a> TrainingCheckpoints<'a> {
    fn new(
        config: &'a Config, run: &'a Path, store: &Store, committed: Option<(u64, PathBuf)>,
        runtime: RuntimeStore,
    ) -> Self {
        let (last_committed, previous) = committed.map_or((0, None), |(i, p)| (i, Some(p)));
        let sums = previous.as_ref().map(|p| p.join("snapshots.sum")).filter(|p| p.exists());
        let resident = config.resident_snapshots.then(|| {
            snapshot::ResidentSnapshots::load(store, sums.as_deref()).unwrap()
        });
        // The config bytes and fold schedule stay identical across old and new checkpoints.
        // Disk-backed training retains its own resource/lineage contract.
        let timed_sums = (config.format == mixed::FORMAT_V7 && !store.is_disk()).then(|| {
            wide_snapshot::DiskSnapshots::load(store, sums.as_deref(), run).unwrap()
        });
        let snapshot_count = match (&resident, &sums) {
            (Some(sums), _) => sums.count(),
            (None, Some(path)) => wide_snapshot::snapshot_count(path).unwrap(),
            (None, None) => 0,
        };
        let last_fold = (snapshot_count > 0).then(|| {
            let marker: serde_json::Value = serde_json::from_reader(
                File::open(previous.as_ref().unwrap().join("complete.json")).unwrap(),
            ).unwrap();
            let anchor = marker["last_snapshot_iteration"].as_u64().unwrap_or_else(|| {
                if marker["new_snapshot"] == true {
                    last_committed
                } else {
                    (last_committed - last_committed % config.snapshot_every).max(config.schedule.avg_after)
                }
            });
            assert!((config.schedule.avg_after..=last_committed).contains(&anchor), "invalid last snapshot iteration");
            anchor
        });
        let working_sums = config.streamed_sparse_snapshots.then(|| {
            let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            let directory = run.join(format!("snapshot-work-{}-{nonce}", std::process::id()));
            fs::create_dir(&directory).unwrap();
            let working = directory.join("snapshots.sum");
            if let Some(source) = sums {
                fs::copy(source, &working).unwrap();
            }
            working
        });
        let now = Instant::now();
        let capacity = (config.format == mixed::FORMAT_V7).then(|| BatchCapacity::new(store, previous.as_deref()));
        let reclaimable_bytes = previous.as_deref().filter(|_| config.format == mixed::FORMAT_V7)
            .map_or(0, |dir| disk_live::reclaimable_payload(run, dir));
        Self {
            config, extension_sha256:None,run, last_committed, previous, last_fold, resident, timed_sums, working_sums, snapshot_count,
            committed_snapshot_count: snapshot_count, runtime, started: now, last_save_at: now,
            last_progress_at: None, capacity, capacity_stopped: false, stage_preparer:sealed_prepare::Preparer::new(), guard_timed_store: false, reclaimable_bytes, compressed:false, disk_origin: None, disk_stop: None,
        }
    }

    fn sparse(&self) -> bool {
        self.resident.is_some() || self.working_sums.is_some() || self.timed_sums.is_some()
    }

    fn snapshot_storage_mode(&self) -> &'static str {
        if self.timed_sums.is_some() { "v7_timed_lossless" }
        else if self.resident.is_some() { "resident_sparse" }
        else if self.working_sums.is_some() { "streamed_sparse" }
        else { "streamed_frequent" }
    }

    fn working_path(&self) -> Option<&Path> {
        self.working_sums.as_deref().map(|path| path.strip_prefix(self.run).unwrap())
    }

    #[cfg(test)]
    fn run(&mut self, trainer: &mut Trainer<'_, impl Bucketer>, target: u64) {
        self.run_metered(trainer, target, None, None);
    }

    fn preflight(&mut self, trainer: &Trainer<'_, impl Bucketer>) -> bool {
        if self.disk_origin.is_some() {
            self.disk_stop = self.disk_guard(trainer, self.last_committed);
        } else {
            self.capacity_stopped = !trainer.store.is_online() && self.capacity.as_ref().is_some_and(|capacity|
                capacity.reached(&trainer.store, trainer.index_guard_pct));
        }
        if self.guard_timed_store { self.disk_stop = self.timed_guard(trainer); }
        !self.capacity_stopped && self.disk_stop.is_none()
    }

    fn run_metered(&mut self, trainer: &mut Trainer<'_, impl Bucketer>, target: u64,
                   budget: Option<&cpu_budget::CpuBudget>, stop_file: Option<&Path>) {
        let start = self.last_committed;
        let mut last_observed = start;
        let admitted = self.preflight(trainer);
        if admitted && trainer.store.is_online() {
            while last_observed < target && !trainer.bucketer.stop_before_batch() {
                if !self.prepare_online(trainer, last_observed, None) { break; }
                let before = last_observed;
                let mut continuing = true;
                trainer.run_while(before, target, |trainer, iteration, _| {
                    last_observed = iteration;
                    continuing = self.observe(trainer, iteration, target);
                    false
                });
                if !continuing || last_observed == before { break; }
            }
        } else if admitted {
            trainer.run_while(start, target, |trainer, iteration, _| {
                last_observed = iteration;
                self.observe(trainer, iteration, target)
            });
        }
        // A deadline can expire between callbacks and the next batch. Only publish
        // an observed batch if the trainer did not then run a discarded partial batch.
        if (self.sparse() || mixed::formal(&self.config.format)) && last_observed > self.last_committed
            && trainer.iterations.load(Relaxed) == last_observed - start
            && !trainer.resource_halt.load(Relaxed) && !trainer.store.is_full()
        {
            self.save(trainer, last_observed, false, self.disk_stop.unwrap_or("stop_boundary"));
        }
        let last = latest(self.run).map(|p|p.0).unwrap_or(0);
        if last == target {
            if let Some(path) = &self.working_sums {
                if path.exists() { fs::remove_file(path).unwrap(); }
                fs::remove_dir(path.parent().unwrap()).unwrap();
            }
        }
        let boundary = budget.and_then(|budget|budget.boundary_seconds());
        let reason=if last==target {"target"}else if trainer.average_full.load(Relaxed) {"average_count_capacity"}
            else if trainer.store.is_packed() && trainer.store.collisions() != 0 {"index_layout_mismatch"}
            else if let Some(reason) = self.disk_stop { reason }
            else if self.capacity_stopped {"capacity_checkpoint"}
            else if stop_file.is_some_and(Path::exists) || (budget.is_none() && trainer.bucketer.stop_before_batch()) {"stop_file"}
            else if trainer.resource_halt.load(Relaxed) || trainer.store.is_full() {"store_capacity"}
            else if boundary.is_some() {"cpu_budget"}
            else {"deadline"};
        println!("{}", json!({"finished_at":last,"target":target,"reason":reason,"store_full":trainer.store.is_full(),
            "cpu_budget_seconds":budget.map(|budget|budget.limit_seconds()),"cpu_at_boundary_seconds":boundary,
            "resumable":self.previous.is_some(),"checkpoint_written_this_run":last>start,
            "capacity_stop_at":self.capacity_stopped.then_some(if admitted {"batch_boundary"} else {"preflight"}),
            "capacity_guard":self.capacity.as_ref().filter(|_| self.capacity_stopped)
                .map(|capacity| capacity.report(&trainer.store, trainer.index_guard_pct, true)),
            "resource_halt":trainer.resource_halt.load(Relaxed),"elapsed":self.started.elapsed().as_secs_f64()}));
    }

    fn observe(&mut self, trainer: &Trainer<'_, impl Bucketer>, iteration: u64, target: u64) -> bool {
        if trainer.resource_halt.load(Relaxed) || trainer.store.is_full() { return false; }
        if let Some(capacity) = &mut self.capacity {
            capacity.completed_batch(&trainer.store);
            self.capacity_stopped = !trainer.store.is_online() && self.disk_origin.is_none() && iteration < target && capacity.reached(&trainer.store, trainer.index_guard_pct);
        }
        if self.disk_origin.is_some() && iteration < target { self.disk_stop = self.disk_guard(trainer, iteration); }
        if self.guard_timed_store && iteration < target {
            self.disk_stop = self.timed_guard(trainer);
            if self.disk_stop == Some("ram_floor") && self.stage_preparer.active() {
                self.stage_preparer.cancel();
                self.disk_stop=self.timed_guard(trainer);
            }
        }
        let config = self.config;
        let sparse = self.sparse();
        let formal = mixed::formal(&config.format);
        let fold = iteration >= config.schedule.avg_after && if sparse || formal {
            // Trainer::run lands exactly on these boundaries even when a resume
            // shifts ordinary callbacks. A full save may be many folds behind.
            (iteration == config.schedule.avg_after || iteration % config.snapshot_every == 0)
                && self.last_fold.is_none_or(|last| iteration > last)
        } else {
            iteration == config.schedule.avg_after
                || self.last_committed / config.snapshot_every != iteration / config.snapshot_every
        };
        if fold {
            self.stage_preparer.cancel();
            if let Some(sums) = &mut self.timed_sums {
                sums.fold(&trainer.store).unwrap();
                assert_eq!(sums.count(), self.snapshot_count + 1);
            }
            if let Some(sums) = &mut self.resident {
                sums.fold(&trainer.store).unwrap();
            }
            if let Some(path) = &self.working_sums {
                snapshot::accumulate(&trainer.store, path).unwrap();
            }
            self.last_fold = Some(iteration);
            self.snapshot_count += 1;
        }
        let stopping = (sparse || formal) && (self.capacity_stopped || self.disk_stop.is_some() || trainer.store.is_full()
            || trainer.resource_halt.load(Relaxed)
            || (formal && trainer.bucketer.stop_before_batch())
            || trainer.deadline.is_some_and(|deadline| Instant::now() >= deadline));
        let regular_save = if formal {
            self.last_save_at.elapsed() >= Duration::from_secs(config.checkpoint_seconds)
        } else {
            iteration / config.checkpoint_every != self.last_committed / config.checkpoint_every
        };
        if (fold && !sparse) || iteration == target || stopping || regular_save {
            let reason = self.disk_stop.unwrap_or(if iteration == target { "target" }
                else if self.capacity_stopped { "capacity_checkpoint" }
                else if stopping { "stop_boundary" }
                else if regular_save { "scheduled" } else { "average_boundary" });
            self.save(trainer, iteration, fold && !sparse, reason);
        } else if !formal || self.last_progress_at.is_none_or(|last| last.elapsed() >= Duration::from_secs(2)) {
            if formal { self.last_progress_at = Some(Instant::now()); }
            let mut progress = json!({"progress":iteration,"infosets":trainer.store.infosets(),"checkpointed":false,
                "resident_snapshots":config.resident_snapshots,"streamed_sparse_snapshots":config.streamed_sparse_snapshots,
                "snapshot_storage_mode":self.snapshot_storage_mode(),"snapshot_count":self.snapshot_count,
                "last_snapshot_iteration":self.last_fold,"new_snapshot":fold,
                "snapshots_since_last_checkpoint":self.snapshot_count-self.committed_snapshot_count});
            if let Some(n) = trainer.active_workers() { progress["active_workers"] = json!(n); }
            if trainer.store.is_online() { progress["runtime_batch"] = json!(trainer.batch_size); }
            if let Some(stats) = &trainer.street_stats { progress["street_stats"] = stats.report(); }
            println!("{progress}");
        }
        !self.capacity_stopped && self.disk_stop.is_none()
    }

    fn timed_save_space(&self, trainer: &Trainer<'_, impl Bucketer>) -> (u64, u64) {
        let slots = trainer.store.used_slots();
        let rows = trainer.store.infosets() as u64;
        let fill = trainer.pl_recording.as_ref().map_or(0, |r| r.fill_len());
        let has_sums = !trainer.store.is_online() || self.snapshot_count > 0;
        #[cfg(all(test, feature = "online-qa"))]
        let has_sums = if online_growth_qa::before_first_fold_case() { self.snapshot_count > 0 } else { has_sums };
        self.save_space_counts(rows, slots, fill, has_sums)
    }

    fn save_space_counts(&self, rows:u64, slots:u64, fill:u64, has_sums:bool) -> (u64,u64) {
        // Reserve both the next working fold and a complete checkpoint, including
        // filesystems where publishing the working sum requires a copy.
        let width = if self.snapshot_count >= 257 { 8 } else { 2 };
        let header = 32 + 8 * self.snapshot_count as u64;
        let sums = if has_sums { slots.saturating_mul(width).saturating_add(header) } else { 0 };
        let mut full = disk_live::save_space(rows, slots, fill, false).saturating_add(sums);
        if self.compressed {
            // Keep the raw-size reserve; incompressible payloads can expand slightly.
            let raw=zoom8_mccfr::checkpoint_encoding::logical_length(rows,slots).unwrap_or(u64::MAX);
            full=full.saturating_add(raw / 256).saturating_add(1 << 20);
        }
        (full, sums.saturating_add(1 << 30))
    }

    fn timed_guard(&self, trainer: &Trainer<'_, impl Bucketer>) -> Option<&'static str> {
        let (save, growth) = self.timed_save_space(trainer);
        disk_live::stop_reason(self.run, save.saturating_sub(self.reclaimable_bytes), growth)
    }

    fn disk_save_space(&self, trainer: &Trainer<'_, impl Bucketer>, iteration: u64) -> u64 {
        let counts = trainer.pl_recording.as_ref().map_or(0, |p| p.fill_len());
        let next_boundary = iteration.saturating_add(trainer.batch_size.max(1));
        let will_have_sum = self.snapshot_count != 0 || next_boundary >= self.config.schedule.avg_after;
        disk_live::save_space(trainer.store.infosets() as u64, trainer.store.used_slots(), counts, will_have_sum)
    }

    fn disk_guard(&self, trainer: &Trainer<'_, impl Bucketer>, iteration: u64) -> Option<&'static str> {
        let save = self.disk_save_space(trainer, iteration);
        disk_live::stop_reason(self.run, save.saturating_sub(self.reclaimable_bytes), trainer.store.disk_batch_headroom_bytes())
    }

    fn save(&mut self, trainer: &Trainer<'_, impl Bucketer>, iteration: u64, stream_fold: bool, reason: &str) {
        self.stage_preparer.cancel();
        #[cfg(all(test, feature = "online-qa"))]
        if online_growth_qa::before_first_fold_case() {
            assert_eq!(reason,"qa_growth_verification","QA must stop before an unscheduled scratch write");
        }
        assert!(!trainer.resource_halt.load(Relaxed) && !trainer.store.is_full(), "cannot commit a partial batch");
        let config = self.config;
        let run = self.run;
        let checkpoint = run.join(format!("checkpoint-{iteration}"));
        let timed = self.guard_timed_store;
        let save_started = Instant::now();
        let stage = |step: &str| {
            if timed {
                println!("{}", json!({"phase":"checkpoint_stage","step":step,"progress":iteration,
                    "reason":reason,"elapsed_seconds":save_started.elapsed().as_secs_f64()}));
                std::io::stdout().flush().unwrap();
            }
        };
        stage("prepare");
        if self.disk_origin.is_some() {
            println!("{}", json!({"phase":"saving","progress":iteration,"infosets":trainer.store.infosets(),
                "reason":self.disk_stop.unwrap_or("checkpoint")}));
            std::io::stdout().flush().unwrap();
        }
        let single = config.format == mixed::FORMAT_V7;
        // Pin readers to a complete generation, including during the interval
        // in which its predecessor has already been unlinked.
        let _exclusive = single.then(|| {
            let lock = OpenOptions::new().read(true).write(true).create(true).truncate(false)
                .open(run.join(ROTATION_LOCK)).unwrap();
            lock.lock().expect("cannot lock V7 checkpoint rotation");
            lock
        });
        let required = if self.guard_timed_store { Some(self.timed_save_space(trainer).0) }
            else if self.disk_origin.is_some() { Some(self.disk_save_space(trainer, iteration)) }
            else { None };
        if let Some(bytes) = required {
            let credit = self.previous.as_deref().map_or(0, |dir| disk_live::reclaimable_payload(run, dir));
            if !disk_live::can_publish(run, bytes, credit).expect("cannot check checkpoint disk space") {
                self.disk_stop = Some("insufficient_checkpoint_space");
                return;
            }
        }
        if checkpoint.exists() {
            assert!(!checkpoint.join("complete.json").exists(), "committed checkpoint must never be overwritten");
            let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
            fs::rename(&checkpoint, run.join(format!("abandoned-{iteration}-{nonce}"))).unwrap();
        }
        fs::create_dir(&checkpoint).unwrap();
        // Persist the pending directory before deleting the last restore point.
        // Its absence of complete.json makes an interrupted save unambiguous.
        #[cfg(unix)]
        if single { File::open(run).unwrap().sync_all().unwrap(); }
        let mut input_sum = None;
        if single {
            if let Some(previous) = &self.previous {
                let anchor: serde_json::Value = serde_json::from_reader(File::open(previous.join("complete.json")).unwrap()).unwrap();
                assert_eq!(anchor["iteration"], self.last_committed);
                assert_eq!(anchor["seed"], config.seed);
                assert_eq!(anchor["rules"], config.format);
                assert_eq!(anchor["config_sha256"], hash(&run.join("config.json")));
                // The disk backend streams its previous average during save.
                // Preserve just that input until the successor average is ready.
                if !self.sparse() && anchor["snapshot_sha256"].is_string() {
                    let old = previous.join("snapshots.sum");
                    let pinned = checkpoint.join(".input-snapshots.sum");
                    if fs::hard_link(&old, &pinned).is_err() { fs::copy(&old, &pinned).unwrap(); }
                    input_sum = Some(pinned);
                }
                stage("retire_previous_checkpoint");
                retire_checkpoints(run, &anchor, 0).expect("could not retire previous V7 checkpoint");
                assert!(!previous.exists(), "previous V7 checkpoint was not retired");
                self.previous = None;
                self.reclaimable_bytes = 0;
                if let Some(bytes) = required {
                    assert!(disk_live::can_publish(run, bytes, 0).unwrap(),
                        "disk space changed during replacement; no complete V7 checkpoint");
                }
            }
        }
        let snapshots = checkpoint.join("snapshots.sum");
        if let Some(sums) = &self.timed_sums {
            if sums.count() > 0 { sums.publish_checkpoint(&snapshots).unwrap(); }
        } else if let Some(sums) = &self.resident {
            if sums.count() > 0 {
                sums.save(&snapshots).unwrap();
            }
        } else if let Some(working) = &self.working_sums {
            if self.snapshot_count > 0 {
                fs::copy(working, &snapshots).unwrap();
            }
        } else {
            let old_sums = input_sum.clone().or_else(|| self.previous.as_ref().map(|p| p.join("snapshots.sum")));
            if stream_fold {
                let absent = run.join("never-created-empty-snapshot");
                snapshot::accumulate_into(&trainer.store, old_sums.as_deref().unwrap_or(&absent), &snapshots).unwrap();
            } else if let Some(old) = old_sums.filter(|p| p.exists()) {
                fs::copy(old, &snapshots).unwrap();
            }
        }
        if let Some(path) = input_sum { fs::remove_file(path).unwrap(); }
        stage("write_main_table");
        let encoded=if self.compressed {
            stage("compress_sync_verify_main_table");
            Some(io::save_zstd(&trainer.store,&checkpoint,self.runtime.threads).unwrap())
        } else {
            io::save(&trainer.store,&checkpoint.join("blueprint.bin")).unwrap();
            None
        };
        stage("sync_payloads");
        if encoded.is_none() {sync_data(&checkpoint.join("blueprint.bin"));}
        if snapshots.exists() { sync_data(&snapshots); }
        stage("checksum_payloads");
        let mut runtime = self.runtime;
        if trainer.store.is_online() {
            runtime.index_gb = trainer.store.index_capacity() as f64 * 16. / 1e9;
            runtime.arena_gb = trainer.store.capacity() as f64 * 4. / 1e9;
            runtime.budget_gb = runtime.index_gb + runtime.arena_gb;
        }
        let mut progress = json!({"iteration":iteration,"player_traversals":iteration*config.game.players as u64,
            "stage_iterations":trainer.iterations.load(Relaxed),"stage_nodes":trainer.nodes.load(Relaxed),
            "visits_by_street":trainer.visits_by_street.iter().map(|x|x.load(Relaxed)).collect::<Vec<_>>(),
            "regret_update_calls_by_street":trainer.regret_updates.iter().map(|x|x.load(Relaxed)).collect::<Vec<_>>(),
            "average_trigger_calls":trainer.average_triggers.load(Relaxed),
            "base_average_trigger_calls":trainer.base_average_triggers.load(Relaxed),
            "extra_average_trigger_calls":trainer.extra_average_triggers.load(Relaxed),
            "average_trigger_calls_scope":"current process/stage; total = base + extra; one call per sampled player context",
            "extra_average_interval":trainer.extra_average_interval,
            "extra_average_rng_domain":trainer.extra_average_interval.map(|_|format!("0x{:016X}",zoom8_mccfr::trainer::EXTRA_AVERAGE_DOMAIN)),
            "infosets":trainer.store.infosets(),
            "slots":trainer.store.used_slots(),"full":trainer.store.is_full(),"collisions":trainer.store.collisions(),
            "seconds_including_checkpoint":self.started.elapsed().as_secs_f64(),
            "new_snapshot":self.last_fold == Some(iteration),"seed":config.seed,
            "resident_snapshots":config.resident_snapshots,"streamed_sparse_snapshots":config.streamed_sparse_snapshots,
            "snapshot_storage_mode":self.snapshot_storage_mode(),"snapshot_count":self.snapshot_count,
            "snapshot_working_path_scope":self.working_path().map(|_| "run_relative_process_nonce"),
            "snapshot_working_path":self.working_path(),
            "last_snapshot_iteration":self.last_fold,
            "snapshots_since_last_checkpoint":self.snapshot_count-self.committed_snapshot_count,
            "rules":"zoom8-200bb-1-2-4-rake-v1","teacher_used":false,
            "runtime_store_budget_gb":runtime.budget_gb,"runtime_threads":runtime.threads,
            "configured_batch":config.batch_size,"runtime_batch":trainer.batch_size,
            "runtime_index_gb":runtime.index_gb,"runtime_arena_gb":runtime.arena_gb,
            "runtime_storage_layout":if self.disk_origin.is_some() {"v7-disk-mapped"} else if trainer.store.is_packed(){"v7-lossless-packed"}else{"native"},
            "runtime_allocated_index_gb":trainer.store.allocated_index_bytes() as f64 / 1e9,
            "runtime_allocated_arena_gb":trainer.store.allocated_arena_bytes() as f64 / 1e9,
            "runtime_index_guard_pct":runtime.index_guard_pct,
            "checkpoint_sha256":encoded.as_ref().map_or_else(||hash(&checkpoint.join("blueprint.bin")),|data|data.logical_sha.clone()),
            "snapshot_sha256":snapshots.exists().then(||hash(&snapshots))});
        if trainer.store.is_online() { progress["v7_online_growth"] = json!(true); }
        if versioned_profile(&config.format) {
            if let Some(data)=encoded {
                progress["checkpoint_encoding"]=json!(zoom8_mccfr::checkpoint_encoding::FORMAT);
                progress["checkpoint_uncompressed_bytes"]=json!(data.logical_bytes);
                progress["checkpoint_storage_bytes"]=json!(data.storage_bytes);
                progress["checkpoint_storage_sha256"]=json!(data.storage_sha);
            }
            stage("save_auxiliary_files");
            if timed { progress["checkpoint_reason"] = json!(reason); }
            progress["rules"]=json!(config.format);
            if let Some(origin) = &self.disk_origin {
                progress["disk_origin_sha256"] = json!(origin);
                progress["checkpoint_reason"] = json!(self.disk_stop.unwrap_or("disk_checkpoint"));
            }
            if let Some(capacity) = &self.capacity {
                let stats = trainer.street_stats.as_ref().expect("V7 checkpoint requires street statistics");
                let path = checkpoint.join(STREET_FILE);
                stats.save(&path, &trainer.store, iteration).unwrap();
                progress["v7_checkpoint_schema"] = json!(1);
                progress["street_stats_sha256"] = json!(hash(&path));
                progress["street_stats"] = stats.report();
                progress["capacity_guard"] = capacity.report(&trainer.store, trainer.index_guard_pct, self.capacity_stopped);
                if self.capacity_stopped { progress["checkpoint_reason"] = json!("capacity_checkpoint"); }
            }
            if let Some(digest)=&self.extension_sha256 {progress["extension_sha256"]=json!(digest);}
            progress["mixed_depth"]=config.mixed_depth.clone().unwrap_or_else(||profile_for(&config.format));
            if uses_preflop_fill(&config.format, config.mixed_depth.as_ref()) {
                let recorder = trainer.pl_recording.as_ref().expect("formal preflop fill was not enabled");
                progress["preflop_fill_sha256"] = json!(recorder.save_formal(&checkpoint.join(FILL_FILE)).unwrap());
            }
            progress["config_sha256"]=json!(hash(&run.join("config.json")));
            progress["bucket_hashes"]=json!(config.bucket_hashes);
            let varying=mixed::supported(&config.format);
            progress["last_layout_ticks"]=json!(profile_stacks(&config.game,varying,config.seed,iteration-1));
            progress["next_layout_ticks"]=json!(profile_stacks(&config.game,varying,config.seed,iteration));
            publish_marker(&checkpoint.join("complete.json"),&progress);
            #[cfg(unix)]
            File::open(run).unwrap().sync_all().unwrap();
        }else{write_new(&checkpoint.join("complete.json"), &progress);}
        println!("{progress}");
        std::io::stdout().flush().unwrap();
        if single { self.reclaimable_bytes = disk_live::reclaimable_payload(run, &checkpoint); }
        self.previous = Some(checkpoint);
        self.last_committed = iteration;
        self.committed_snapshot_count = self.snapshot_count;
        self.last_save_at = Instant::now();
        if !single && mixed::formal(&config.format) {
            stage("rotate_checkpoints");
            prune_formal_checkpoints(run, &progress);
        }
        stage("finished");
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("v7-reclaimable-bytes") => {
            assert_eq!(args.len(), 3, "v7-reclaimable-bytes RUN CHECKPOINT");
            let run = Path::new(&args[1]);
            let checkpoint = Path::new(&args[2]);
            let bytes = latest(run)
                .filter(|(_, path)| path == checkpoint)
                .map_or(0, |(_, path)| disk_live::reclaimable_payload(run, &path));
            println!("{bytes}");
        }
        Some("verify-checkpoint") => {
            assert_eq!(args.len(),2,"verify-checkpoint CHECKPOINT");
            verify_checkpoint(Path::new(&args[1]));
            println!("{{\"verified\":true}}");
        }
        Some("capabilities") => {
            assert_eq!(args.len(), 1, "capabilities");
            println!("{}", json!({"format":"zoom8-mccfr-capabilities-v1",
                "resident_snapshots":true,"streamed_sparse_snapshots":true,"custom_store_geometry":true,
                "serial_index_guard_max_pct":SERIAL_INDEX_GUARD_MAX_PCT,"algorithm_unchanged":true,
                "v6_preflop_fill":PREFLOP_FILL,"v6_horizon_extension":true,
                "v7_full_betting_history":true,"v7_horizon_extension":true,"v7_supervised_growth":true,
                "v7_storage_layout":"v7-lossless-packed","v7_capacity_checkpoint":true,"v7_online_growth":true,"v7_sealed_generations":true,"v7_stage_prepare":true,
                "v7_online_adaptive_batch":true,"v7_host_sized_index":true,"v7_disk_resume":true,
                "windows_batch_process_cpu_budget":cfg!(windows),
                "mixed_depth_format":mixed::FORMAT,"mixed_depth_formats":[mixed::FORMAT,mixed::FORMAT_V2,mixed::FORMAT_V3,mixed::FORMAT_V4,mixed::FORMAT_V5,mixed::FORMAT_V6,mixed::FORMAT_V7],
                "fixed_depth_formats":[mixed::FORMAT_FIXED200]}));
        }
        Some("init") => {
            assert_eq!(args.len(), 3, "init CONFIG SEED");
            let config = Config {
                format: "zoom8-selfplay-config-v2".into(), game: GameConfig::default(), sizing: BetSizing::default(),
                seed: args[2].parse().unwrap(), planned_iterations: 1_000_000, threads: 16, memory_gb: 8.,
                schedule: ScheduleConfig {discount_interval:1000,lcfr_until:10000,prune_after:5000,
                    prune_prob:0.95,prune_threshold:-300_000_000,strategy_interval:1000,avg_after:10000},
                snapshot_every:10000,batch_size:1000,buckets:PathBuf::from("E:/eightzoom-real-v1-20261124/buckets-200"),
                bucket_hashes:bucket_hashes(Path::new("E:/eightzoom-real-v1-20261124/buckets-200")),checkpoint_every:10000,checkpoint_seconds:0,
                extra_average_interval:None,resident_snapshots:false,streamed_sparse_snapshots:false,mixed_depth:None,
            };
            write_new(Path::new(&args[1]), &config);
        }
        Some("init-mixed")|Some("init-mixed-v2")|Some("init-mixed-v3")|Some("init-mixed-v4")|Some("init-mixed-v5")|Some("init-mixed-v6")|Some("init-mixed-v7")|Some("init-fixed200-v2")=>{
            let format=match args[0].as_str(){
                "init-fixed200-v2"=>mixed::FORMAT_FIXED200,"init-mixed-v2"=>mixed::FORMAT_V2,
                "init-mixed-v3"=>mixed::FORMAT_V3,"init-mixed-v4"=>mixed::FORMAT_V4,
                "init-mixed-v5"=>mixed::FORMAT_V5,"init-mixed-v6"=>mixed::FORMAT_V6,
                "init-mixed-v7"=>mixed::FORMAT_V7,_=>mixed::FORMAT
            };
            assert_eq!(args.len(),7,"init-mixed CONFIG BUCKETS SEED PLANNED_ITERATIONS THREADS MEMORY_GB");
            // Reading a known file does not require directory-handle privileges on Windows.
            // Its SHA256 supplies identity; only a cwd-independent path is needed here.
            let buckets=std::path::absolute(&args[2]).unwrap();
            let horizon=args[4].parse::<u64>().unwrap();
            assert!((2..=u64::MAX/16).contains(&horizon),"invalid mixed horizon");
            let formal = mixed::formal(format);
            let (avg_after, fold) = if formal {formal_averaging(horizon)} else {(horizon.div_ceil(64), horizon.div_ceil(64))};
            let sizing = mixed::formal_sizing(format).unwrap_or_default();
            let config=Config {format:format.into(),game:profile_game(format),sizing,
                seed:args[3].parse().unwrap(),planned_iterations:horizon,threads:args[5].parse().unwrap(),
                memory_gb:args[6].parse().unwrap(),
                schedule:ScheduleConfig{discount_interval:(horizon/1200).max(1),lcfr_until:horizon/28,
                    prune_after:horizon/58,prune_prob:0.95,prune_threshold:-300_000_000,
                    strategy_interval:if formal {10_000}else{(horizon/10000).clamp(1,1000)},avg_after},
                snapshot_every:fold,batch_size:fold.min(256),bucket_hashes:bucket_hashes(&buckets),buckets,
                checkpoint_every:if formal {0}else{fold*16},checkpoint_seconds:if formal {FORMAL_CHECKPOINT_SECONDS}else{0},
                extra_average_interval:None,resident_snapshots:false,
                streamed_sparse_snapshots:!formal,mixed_depth:Some(initial_profile(format))};
            config.validate_training_profile().unwrap();
            publish_marker(Path::new(&args[1]),&config);
        }
        Some("train") => {
            assert_eq!(args.len(), 5, "train CONFIG RUN TARGET SECONDS");
            train(Path::new(&args[1]), Path::new(&args[2]), args[3].parse().unwrap(), args[4].parse().unwrap());
        }
        Some("prepare-extension") => {
            assert_eq!(args.len(),4,"prepare-extension PARENT_CHECKPOINT NEW_RUN END");
            extension::prepare(Path::new(&args[1]),Path::new(&args[2]),args[3].parse().unwrap());
        }
        Some("verify-extension-zero") => {
            assert_eq!(args.len(),4,"verify-extension-zero RUN FROZEN_POLICY NEW_POLICY");
            extension::verify_zero(Path::new(&args[1]),Path::new(&args[2]),Path::new(&args[3]));
        }
        Some("verify-v7-disk-run") => {
            assert_eq!(args.len(), 3, "verify-v7-disk-run RUN TARGET");
            let run = Path::new(&args[1]);
            let target = args[2].parse().unwrap();
            let config: Config = serde_json::from_reader(File::open(run.join("config.json")).unwrap()).unwrap();
            config.validate_training_profile().unwrap();
            let runtime = RuntimeStore::from_environment(&config).unwrap();
            let head = latest(run).expect("missing complete V7 checkpoint");
            verify_checkpoint(&head.1);
            let marker: serde_json::Value = serde_json::from_reader(File::open(head.1.join("complete.json")).unwrap()).unwrap();
            config.check_checkpoint_profile(&marker).unwrap();
            verify_formal_average(&config, &head.1, &marker);
            let buckets = std::env::var_os("ZOOM8_BUCKETS").map(PathBuf::from).unwrap_or_else(|| config.buckets.clone());
            assert_eq!(bucket_hashes(&buckets), config.bucket_hashes);
            let origin = disk_live::check_origin(run, &config, &head, target);
            let guard = disk_live::restore_limit(run, &marker).unwrap();
            println!("{}", json!({"ready":guard.is_none(),"guard":guard,"disk_origin_sha256":origin,
                "iteration":head.0,"target":target,"threads":runtime.threads,"seed":config.seed,"new_iterations":0}));
        }
        Some("train-v7-timed") => {
            assert_eq!(args.len(), 3, "train-v7-timed RUN TARGET");
            let run = Path::new(&args[1]);
            train_backend(&run.join("config.json"), run, args[2].parse().unwrap(), None, None, false, false);
        }
        Some("train-v7-disk") => {
            assert_eq!(args.len(), 3, "train-v7-disk RUN TARGET");
            let run = Path::new(&args[1]);
            train_backend(&run.join("config.json"), run, args[2].parse().unwrap(), None, None, false, true);
        }
        Some("train-extension") => {
            assert_eq!(args.len(),4,"train-extension RUN TARGET SECONDS");
            let run=Path::new(&args[1]);
            train_inner(&run.join("config.json"),run,args[2].parse().unwrap(),args[3].parse().unwrap(),None,true);
        }
        Some("v5-compare-preflop") => {
            assert_eq!(args.len(),7,"v5-compare-preflop CONFIG BASE_CHECKPOINT_OR_- FRESH_OUTPUT TARGET SECONDS EXTRA_NODE_LIMIT");
            compare_preflop(Path::new(&args[1]),&args[2],Path::new(&args[3]),args[4].parse().unwrap(),
                args[5].parse().unwrap(),args[6].parse().unwrap());
        }
        Some("export") => {
            assert_eq!(args.len(), 3, "export RUN_OR_CHECKPOINT NEW_POLICY");
            export(Path::new(&args[1]), Path::new(&args[2]));
        }
        Some("verify-average-export") => {
            assert_eq!(args.len(),4,"verify-average-export CHECKPOINT REFERENCE NEW_POLICY");
            export_with_layout(Path::new(&args[1]),Path::new(&args[3]),snapshot::ExportMode::AverageOrUniform,Some(Path::new(&args[2])));
        }
        Some("export-average") => {
            assert_eq!(args.len(), 3, "export-average RUN_OR_CHECKPOINT NEW_POLICY");
            export_with_mode(Path::new(&args[1]), Path::new(&args[2]), snapshot::ExportMode::AverageOrUniform);
        }
        _ => panic!("expected capabilities, init, train, export or export-average"),
    }
}

#[cfg(test)]
mod profile_tests {
    use super::*;

    fn v7_config_fixture() -> Config {
        let mut cfg = legacy_config();
        cfg.format = mixed::FORMAT_V7.into();
        cfg.game = profile_game(&cfg.format);
        cfg.sizing = mixed::formal_sizing(&cfg.format).unwrap();
        cfg.mixed_depth = Some(initial_profile(&cfg.format));
        (cfg.schedule.avg_after, cfg.snapshot_every) = formal_averaging(cfg.planned_iterations);
        cfg.schedule.strategy_interval = 10_000;
        cfg.checkpoint_every = 0;
        cfg.checkpoint_seconds = FORMAL_CHECKPOINT_SECONDS;
        cfg.validate_training_profile().unwrap();
        cfg
    }

    #[test]
    fn only_large_interleaved_restores_use_a_bounded_loader() {
        for n in [1, 5, 10, 20, 40, 63] {
            assert_eq!(restore_workers(n, true), None);
        }
        for n in [64, 80, 112, 224] {
            assert_eq!(restore_workers(n, false), None);
            assert_eq!(restore_workers(n, true), Some(16));
        }
    }

    #[test]
    fn v7_authenticates_full_history_and_preserves_v6_game_and_fill() {
        let mut cfg = v7_config_fixture();
        assert_eq!(cfg.game, profile_game(mixed::FORMAT_V6));
        assert_eq!(cfg.sizing, mixed::formal_sizing(mixed::FORMAT_V6).unwrap());
        assert!(uses_preflop_fill(&cfg.format, cfg.mixed_depth.as_ref()));
        let v7 = cfg.mixed_depth.as_ref().unwrap();
        let mut v6 = initial_profile(mixed::FORMAT_V6);
        assert_eq!(v7["representation"], mixed::REPRESENTATION_V7);
        v6["representation"] = v7["representation"].clone();
        assert_eq!(v6, *v7, "the public history key is the single changed strategy feature");
        assert!(PublicProfile::new(&cfg.format).full_history);
        assert!(!PublicProfile::new(mixed::FORMAT_V6).full_history);
        let current = json!({"rules": cfg.format, "mixed_depth": v7});
        cfg.check_checkpoint_profile(&current).unwrap();
        let old = json!({"rules": mixed::FORMAT_V6, "mixed_depth": initial_profile(mixed::FORMAT_V6)});
        assert!(cfg.check_checkpoint_profile(&old).is_err());
        let mut forged = old.clone();
        forged["rules"] = json!(mixed::FORMAT_V7);
        assert!(cfg.check_checkpoint_profile(&forged).is_err());
        cfg.mixed_depth = Some(profile_for(mixed::FORMAT_V7));
        assert!(cfg.validate_training_profile().is_err(), "V7 never permits an unfilled averaging profile");
        cfg.mixed_depth = Some(initial_profile(mixed::FORMAT_V6));
        assert!(cfg.validate_training_profile().is_err(), "V7 rejects a compact-key config");
        cfg.format = mixed::FORMAT_V6.into();
        cfg.validate_training_profile().unwrap();
        assert!(cfg.check_checkpoint_profile(&current).is_err());
    }

    #[test]
    fn v7_rejects_v6_extension_identity_without_traversals() {
        let dir=std::env::temp_dir().join(format!("zoom8-v7-extension-{}-{}",std::process::id(),
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        fs::create_dir(&dir).unwrap();
        let cfg=v7_config_fixture();
        let start=cfg.planned_iterations;
        let head=dir.join(format!("checkpoint-{start}"));
        fs::create_dir(&head).unwrap();
        write_new(&dir.join("config.json"),&cfg);
        let marker=head.join("complete.json");
        write_new(&marker,&json!({"rules":cfg.format,"mixed_depth":cfg.mixed_depth}));
        let manifest=dir.join("extension.json");
        let mut data=json!({"format":"zoom8-v6-horizon-extension-v1","from_iteration":start,
            "target_iteration":start+1,"seed":cfg.seed,"config_sha256":hash(&dir.join("config.json")),
            "parent_marker_sha256":hash(&marker)});
        write_new(&manifest,&data);
        assert!(std::panic::catch_unwind(|| extension::check(&dir,&cfg,start,&(start,head.clone()))).is_err());
        data["format"]=json!("zoom8-v7-horizon-extension-v1");
        fs::write(&manifest,serde_json::to_vec(&data).unwrap()).unwrap();
        assert_eq!(extension::check(&dir,&cfg,start,&(start,head)),hash(&manifest));
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn fixed200_uses_all_configured_stacks_and_preserves_v2_public_keys() {
        let format="zoom8-fixed-200bb-compact-v2";
        let g=profile_game(format);
        assert_eq!(g.stacks,[40000;8]);
        assert_eq!(g.cap_bb,10);
        let profile=profile_for(format);
        assert_eq!(profile["sampler"],"fixed-200bb-eight-seats-v1");
        assert_eq!(profile["representation"],mixed::REPRESENTATION_V2);
        assert_eq!(profile["min_ticks"],40000);
        assert_eq!(profile["max_ticks"],40000);
        for seed in [0,11,22,33,u64::MAX] {
            for it in [0,1,15625,500000,1000000] {
                assert_eq!(profile_stacks(&g,false,seed,it),[40000;8]);
                assert_eq!(profile_stacks(&g,true,seed,it),mixed::sample_stacks(seed,it));
                let public=PublicProfile::new(format);
                let state=public.root(&g,seed,it);
                for seat in 0..8 {assert_eq!(state.hand().stack(seat)+state.hand().hand_commit(seat),40000);}
                let hist=zoom8_mccfr::game::HistKey::new();
                assert_eq!(public.key(&state,&hist,&BetSizing::default()),
                           PublicProfile::new(mixed::FORMAT_V2).key(&state,&hist,&BetSizing::default()));
            }
        }
        let mut cfg=legacy_config();
        cfg.format=format.into();cfg.game=g;cfg.mixed_depth=Some(profile);
        cfg.streamed_sparse_snapshots=true;cfg.snapshot_every=cfg.schedule.avg_after;
        assert!(cfg.validate_training_profile().is_ok());
        cfg.game.stacks[7]-=1;
        assert!(cfg.validate_training_profile().is_err());
        cfg.game.stacks[7]+=1;cfg.format=mixed::FORMAT_V2.into();
        assert!(cfg.validate_training_profile().is_err());
    }
    fn legacy_config() -> Config {
        serde_json::from_value(json!({
            "format":"zoom8-selfplay-config-v2","game":GameConfig::default(),"sizing":BetSizing::default(),
            "seed":11,"planned_iterations":200000,"threads":1,"memory_gb":1.5,
            "schedule":{"discount_interval":1000,"lcfr_until":10000,"prune_after":5000,
                "prune_prob":0.95,"prune_threshold":-300000000,"strategy_interval":1000,"avg_after":10000},
            "snapshot_every":50000,"checkpoint_every":50000,"batch_size":1000,
            "buckets":"unused-test-path","bucket_hashes":{}
        })).unwrap()
    }
    #[test]
    fn formal_profile_freezes_the_menu_fold_schedule_and_wall_clock_timer() {
        let mut cfg = legacy_config();
        cfg.sizing = BetSizing::formal_v4();
        assert!(cfg.validate_training_profile().is_err());
        cfg.format = mixed::FORMAT_V4.to_owned();
        cfg.mixed_depth = Some(profile_for(&cfg.format));
        cfg.game = profile_game(&cfg.format);
        cfg.sizing = BetSizing::formal_v4();
        (cfg.schedule.avg_after, cfg.snapshot_every) = formal_averaging(cfg.planned_iterations);
        cfg.schedule.strategy_interval = 10_000;
        cfg.checkpoint_every = 0;
        cfg.checkpoint_seconds = FORMAL_CHECKPOINT_SECONDS;
        assert!(cfg.validate_training_profile().is_ok());
        let mut v5 = cfg.clone();
        v5.format = mixed::FORMAT_V5.to_owned();
        v5.mixed_depth = Some(profile_for(&v5.format));
        assert!(v5.validate_training_profile().is_err(), "V5 cannot resume the fixed-open profile");
        v5.sizing = BetSizing::formal_v5();
        assert!(v5.validate_training_profile().is_ok(), "the original schedule must validate unchanged");
        let mut v6 = v5.clone();
        v6.format = mixed::FORMAT_V6.to_owned();
        v6.mixed_depth = Some(profile_for(&v6.format));
        assert!(v6.validate_training_profile().is_err(), "the new rules must reject the old 10BB cap");
        v6.game = profile_game(&v6.format);
        assert_eq!((v6.game.cap_bb, v6.game.rake_bps, v6.game.rake_preflop), (5, 500, false));
        assert_eq!(v6.mixed_depth.as_ref().unwrap()["rake_cap_bb"], 5);
        assert!(v6.validate_training_profile().is_ok());
        v6.mixed_depth = v5.mixed_depth.clone();
        assert!(v6.validate_training_profile().is_err(), "old training metadata must be rejected");
        let public = PublicProfile::new(&v5.format);
        let state = public.root(&v5.game, v5.seed, 0);
        let hist = zoom8_mccfr::game::HistKey::new();
        assert_eq!(public.key(&state, &hist, &v5.sizing), mixed::history_key_v5(&state, &hist, &v5.sizing));
        assert_ne!(public.key(&state, &hist, &v5.sizing), PublicProfile::new(&cfg.format).key(&state, &hist, &cfg.sizing));
        v5.format = cfg.format.clone();
        v5.mixed_depth = cfg.mixed_depth.clone();
        assert!(v5.validate_training_profile().is_err(), "V4 cannot load the pot-relative opening menu");
        let original = cfg.clone();
        cfg.snapshot_every += 1;
        assert!(cfg.validate_training_profile().is_err());
        cfg = original.clone();
        cfg.schedule.strategy_interval = 1000;
        assert!(cfg.validate_training_profile().is_err());
        cfg = original.clone();
        cfg.sizing = BetSizing::default();
        assert!(cfg.validate_training_profile().is_err());
        cfg = original.clone();
        cfg.checkpoint_seconds = 0;
        assert!(cfg.validate_training_profile().is_err());
        cfg = original;
        cfg.checkpoint_every = 1;
        assert!(cfg.validate_training_profile().is_err());
    }
    #[test]
    fn resident_snapshots_are_an_opt_in_for_both_profiles() {
        let v2 = serde_json::to_value(legacy_config()).unwrap();
        let mut v3 = v2.clone();
        v3["format"] = json!("zoom8-selfplay-config-v3");
        v3["extra_average_interval"] = json!(10);
        for mut profile in [v2, v3] {
            let defaults: Config = serde_json::from_value(profile.clone()).unwrap();
            assert!(defaults.validate_training_profile().is_ok());
            assert!(serde_json::to_value(&defaults).unwrap().get("resident_snapshots").is_none());
            profile["resident_snapshots"] = json!(false);
            assert_eq!(defaults, serde_json::from_value::<Config>(profile.clone()).unwrap());
            profile["resident_snapshots"] = json!(true);
            let enabled: Config = serde_json::from_value(profile).unwrap();
            assert!(enabled.validate_training_profile().is_ok());
            assert_eq!(serde_json::to_value(enabled).unwrap()["resident_snapshots"], true);
        }
    }
    #[test]
    fn streamed_sparse_snapshots_are_opt_in_and_exclude_resident_mode() {
        let v2 = serde_json::to_value(legacy_config()).unwrap();
        let mut v3 = v2.clone();
        v3["format"] = json!("zoom8-selfplay-config-v3");
        v3["extra_average_interval"] = json!(10);
        for mut profile in [v2, v3] {
            let default: Config = serde_json::from_value(profile.clone()).unwrap();
            assert!(serde_json::to_value(&default).unwrap().get("streamed_sparse_snapshots").is_none());
            profile["streamed_sparse_snapshots"] = json!(false);
            assert_eq!(default, serde_json::from_value::<Config>(profile.clone()).unwrap());
            profile["streamed_sparse_snapshots"] = json!(true);
            let enabled: Config = serde_json::from_value(profile.clone()).unwrap();
            assert!(enabled.validate_training_profile().is_ok());
            assert_eq!(serde_json::to_value(enabled).unwrap()["streamed_sparse_snapshots"], true);
            profile["resident_snapshots"] = json!(true);
            assert!(serde_json::from_value::<Config>(profile).unwrap().validate_training_profile().is_err());
        }
    }
    #[test]
    fn averaging_density_profile_is_explicit_and_legacy_v2_defaults_to_none() {
        let mut config = legacy_config();
        assert_eq!(config.extra_average_interval,None);
        assert!(config.validate_training_profile().is_ok());
        assert!(serde_json::to_value(&config).unwrap().get("extra_average_interval").is_none());
        config.extra_average_interval = Some(10);
        assert!(config.validate_training_profile().is_err(),"v2 must never silently enable extra averaging");
        config.format = "zoom8-selfplay-config-v3".into();
        assert!(config.validate_training_profile().is_ok());
        for interval in [None,Some(0),Some(20)] {
            config.extra_average_interval = interval;
            assert!(config.validate_training_profile().is_err());
        }
        config.extra_average_interval = Some(10);
        config.schedule.strategy_interval = 10;
        assert!(config.validate_training_profile().is_err(),"base strategy interval must remain 1000");
        config.schedule.strategy_interval = 1000;
        config.game.stacks[0] = 20_000;
        assert!(config.validate_training_profile().is_err(),"v3 experiment requires target 200BB profile");
        config.game = GameConfig::default();
        config.format = "unversioned".into();
        assert!(config.validate_training_profile().is_err());
    }
}

#[cfg(test)]
mod checkpoint_tests;
#[cfg(test)]
mod v7_capacity_replay;

#[cfg(test)]
mod v7_zero_step_training;

#[cfg(test)]
mod export_tests {
    use super::*;

    fn tiny_run() -> PathBuf {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let run = std::env::temp_dir().join(format!("zoom8-export-cli-{}-{nonce}",std::process::id()));
        tiny_checkpoint(&run,42,23.);
        run
    }

    fn tiny_checkpoint(run: &Path, iteration: u64, regret: f32) -> PathBuf {
        let checkpoint = run.join(format!("checkpoint-{iteration}"));
        fs::create_dir_all(&checkpoint).unwrap();
        let store = Store::new(32);
        let slot = store.infoset(531,0,2,1,true);
        store.add_regret(slot,1,regret);
        io::save(&store,&checkpoint.join("blueprint.bin")).unwrap();
        write_new(&checkpoint.join("complete.json"),&json!({"iteration":iteration,"checkpoint_sha256":hash(&checkpoint.join("blueprint.bin")),"snapshot_sha256":null}));
        checkpoint
    }

    #[test]
    fn new_hybrid_exports_have_source_sidecar_without_overwriting_existing_exports() {
        let run = tiny_run();
        let output = run.join("hybrid.bin");
        export(&run,&output);
        let sidecar = run.join("hybrid.bin.export.json");
        assert!(sidecar.exists(), "new exports must carry explicit provenance");
        let metadata: serde_json::Value = serde_json::from_reader(File::open(&sidecar).unwrap()).unwrap();
        assert_eq!(metadata["mode"],"upstream_average_or_current");
        assert_eq!(metadata["iteration"],42);
        assert_eq!(metadata["policy_sha256"],hash(&output));
        let before = fs::read(&sidecar).unwrap();
        assert!(std::panic::catch_unwind(|| export(&run,&output)).is_err());
        assert_eq!(fs::read(&sidecar).unwrap(),before);
        fs::remove_dir_all(run).unwrap();
    }

    #[test]
    fn average_export_is_uniform_for_empty_phi_and_sidecars_identify_both_modes() {
        let run = tiny_run();
        let hybrid = run.join("hybrid.bin");
        let average = run.join("average.bin");
        let raw = run.join("checkpoint-42/blueprint.bin");
        let raw_hash = hash(&raw);
        export(&run,&hybrid);
        export_with_mode(&run,&average,snapshot::ExportMode::AverageOrUniform);
        let old_meta: serde_json::Value = serde_json::from_reader(File::open(appended_path(&hybrid,".export.json")).unwrap()).unwrap();
        let new_meta: serde_json::Value = serde_json::from_reader(File::open(appended_path(&average,".export.json")).unwrap()).unwrap();
        assert_eq!(old_meta["mode"],"upstream_average_or_current");
        assert_eq!(new_meta["mode"],"average_or_uniform");
        assert_eq!(new_meta["iteration"],42);
        assert_eq!(new_meta["checkpoint_sha256"],raw_hash);
        assert!(new_meta["snapshot_sha256"].is_null());
        assert_eq!(new_meta["policy_sha256"],hash(&average));
        assert_eq!(old_meta["counts_by_street"]["preflop"]["current_positive_fallback"],1);
        assert_eq!(new_meta["counts_by_street"]["preflop"]["average_empty"],1);
        assert_eq!(new_meta["counts_by_street"]["preflop"]["current_positive_fallback"],0);
        assert_eq!(new_meta["counts_by_street"]["preflop"]["uniform_empty"],1);
        assert!(new_meta["counts_by_street"]["flop"].is_null());
        let check = |path: &Path, expected: [i32;2]| {
            let store = io::load(path,0,0).unwrap();
            let slot = store.lookup(531,0).unwrap();
            assert_eq!(store.regrets(slot).iter().map(|v|v.load(Relaxed)).collect::<Vec<_>>(),expected);
        };
        check(&hybrid,[0,1_000_000]);
        check(&average,[0,0]);
        assert_eq!(hash(&raw),raw_hash,"export must leave raw training checkpoint untouched");
        let collision = run.join("sidecar-exists.bin");
        let collision_sidecar = appended_path(&collision,".export.json");
        write_new(&collision_sidecar,&json!({"already":"existing"}));
        let before = fs::read(&collision_sidecar).unwrap();
        assert!(std::panic::catch_unwind(|| export_with_mode(&run,&collision,snapshot::ExportMode::AverageOrUniform)).is_err());
        assert_eq!(fs::read(collision_sidecar).unwrap(),before);
        assert!(!collision.exists());
        fs::remove_dir_all(run).unwrap();
    }

    #[test]
    fn explicit_early_checkpoint_and_run_latest_select_the_actual_committed_source() {
        let run = tiny_run();
        let early = tiny_checkpoint(&run,50_000,37.);
        let late = tiny_checkpoint(&run,1_000_000,71.);
        let early_output = run.join("early-average.bin");
        export_with_mode(&early,&early_output,snapshot::ExportMode::AverageOrUniform);
        let late_output = run.join("latest-hybrid.bin");
        export(&run,&late_output);
        for (output,source,iteration) in [(&early_output,&early,50_000),(&late_output,&late,1_000_000)] {
            let meta: serde_json::Value = serde_json::from_reader(File::open(appended_path(output,".export.json")).unwrap()).unwrap();
            assert_eq!(meta["iteration"],iteration);
            assert_eq!(meta["source"],serde_json::to_value(fs::canonicalize(source).unwrap()).unwrap());
            assert_eq!(meta["checkpoint_sha256"],hash(&source.join("blueprint.bin")));
        }
        // An uncommitted checkpoint may contain committed children; never silently descend into it.
        let incomplete = run.join("checkpoint-2000000");
        tiny_checkpoint(&incomplete,3_000_000,91.);
        let rejected = run.join("incomplete.bin");
        assert!(std::panic::catch_unwind(|| export(&incomplete,&rejected)).is_err());
        assert!(!rejected.exists());
        // A complete marker selects the supplied bundle, whose hash must still verify.
        fs::write(early.join("blueprint.bin"),b"corrupted tiny test bundle").unwrap();
        let corrupt_output = run.join("corrupt.bin");
        assert!(std::panic::catch_unwind(|| export(&early,&corrupt_output)).is_err());
        assert!(!corrupt_output.exists());
        fs::remove_dir_all(run).unwrap();
    }
}
