//! Bounded, serial pilot only. Training and postflop accumulation are native.


use crate::{
    pilot_bundle as bundle,
    warmup::{self, Tables},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::{self, Error, Write},
    path::{Path, PathBuf},
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};
use zoom8_average_v2::{FrozenPolicy, Limits, Overlay, Profile};
use zoom8_mccfr::{
    game::{BetSizing, GameConfig},
    sha_abstraction::tables::BucketTables,
    wide_snapshot::ResidentSnapshots,
    store::Store,
    trainer::{Bucketer, Schedule, Trainer},
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Config {
    format: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    information_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    average_storage: Option<String>,
    game: GameConfig,
    sizing: BetSizing,
    seed: u64,
    pub bucket_sha256: BTreeMap<String, String>,
    loaded_table_sha256: String,
    slots: usize,
    average_every: u64,
    pub snapshot_every: u64,
    checkpoints: [u64; 2],
    native_schedule: Value,
    extra_average_interval: Option<u64>,
    threads: u8,
    atomic_regret_updates: bool,
    average_max_nodes_per_seat: u64,
}
fn schedule() -> Schedule {
    Schedule {
        discount_interval: 1000,
        lcfr_until: 10000,
        prune_after: 5000,
        prune_prob: 0.95,
        prune_threshold: -300_000_000,
        strategy_interval: 1000,
        avg_after: 10000,
    }
}
impl Config {
    fn target(
        seed: u64,
        bucket_sha256: BTreeMap<String, String>,
        loaded_table_sha256: String,
    ) -> Self {
        let s = schedule();
        let game: GameConfig = serde_json::from_str(include_str!(
            "../../../configs/zoom8-selfplay-current.json"
        )).expect("invalid embedded current self-play rules");
        game.validate().expect("invalid current self-play game profile");
        Self {
            format: if cfg!(feature="public-state") {"zoom8-public-state-rake10-config-v1"}
                else if cfg!(feature="compact-average") {"zoom8-packed-average-rake10-config-v1"}
                else {"zoom8-scale-readiness-rake10-config-v1"}.into(),
            information_mode: cfg!(feature="public-state").then(||"public_state_v1".into()),
            average_storage: cfg!(feature="compact-average").then(||"lossless-packed-v1".into()),
            game,
            sizing: BetSizing::default(),
            seed,
            bucket_sha256,
            loaded_table_sha256,
            slots: 1 << 26,
            average_every: 1000,
            snapshot_every: 10000,
            checkpoints: [10000, 50000],
            extra_average_interval: None,
            threads: 1,
            atomic_regret_updates: true,
            average_max_nodes_per_seat: 20_000_000,
            native_schedule: json!({"discount_interval":s.discount_interval,
            "lcfr_until":s.lcfr_until,"prune_after":s.prune_after,"prune_prob":s.prune_prob,"prune_threshold":s.prune_threshold,
            "strategy_interval":s.strategy_interval,"avg_after":s.avg_after}),
        }
    }
}

struct Session<'a, B: Bucketer> {
    trainer: Trainer<'a, B>,
    profile: Profile,
    origin: String,
    offset: u64,
    overlay: Overlay,
    post: ResidentSnapshots,
}
impl<'a, B: Bucketer> Session<'a, B> {
    fn open(
        c: &Config,
        buckets: &'a B,
        run: &Path,
        config_sha: &str,
        manifest: Option<&bundle::Manifest>,
        deadline: Instant,
    ) -> io::Result<Self> {
        let offset = manifest.map_or(0, |m| m.boundary);
        let store = if manifest.is_some() {
            zoom8_mccfr::io::load_with_fixed_geometry(
                &bundle::directory(run, offset).join(bundle::RAW),
                c.slots,
                c.slots / 2,
            )?
        } else {
            Store::new(c.slots)
        };
        let mut trainer = Trainer::with_store(
            c.game.clone(),
            c.sizing.clone(),
            schedule(),
            buckets,
            store,
            c.seed,
        );
        trainer.batch_size = c.average_every;
        trainer.atomic_regret_updates = c.atomic_regret_updates;
        trainer.snapshot_after = c.snapshot_every;
        trainer.snapshot_every = c.snapshot_every;
        trainer.deadline = Some(deadline);
        let origin = format!("zoom8-scale-from-empty-store/config-sha256-{config_sha}");
        let profile = Profile::training(&trainer, &origin, c.average_every, c.average_every)
            .map_err(Error::other)?;
        let (overlay, post) = if let Some(m) = manifest {
            let dir = bundle::directory(run, offset);
            let last = FrozenPolicy::capture_resumed(&trainer, offset, &origin, &profile, offset)
                .map_err(Error::other)?;
            if m.source_fingerprint != last.fingerprint() {
                return Err(Error::other(
                    "raw checkpoint fingerprint differs from manifest",
                ));
            }
            let overlay = Overlay::load(&dir.join(bundle::OVERLAY), &profile, Some(&last))
                .map_err(Error::other)?;
            if overlay.row_count() != m.corrected_rows {
                return Err(Error::other("overlay row count differs from manifest"));
            }
            let post = ResidentSnapshots::load(&trainer.store, Some(&dir.join(bundle::POST)))?;
            (overlay, post)
        } else {
            (
                Overlay::new(profile.clone()).map_err(Error::other)?,
                ResidentSnapshots::load(&trainer.store, None)?,
            )
        };
        Ok(Self {
            trainer,
            profile,
            origin,
            offset,
            overlay,
            post,
        })
    }
    fn advance(
        &mut self,
        c: &Config,
        run: &Path,
        config_sha: &str,
        from: u64,
        checkpoints: &[u64],
        deadline: Instant,
    ) -> io::Result<()> {
        let end = from
            .checked_add(c.average_every)
            .ok_or_else(|| Error::other("iteration overflow"))?;
        bundle::check_deadline(deadline)?;
        let mut at = None;
        let raw_started = Instant::now();
        self.trainer
            .run(from, end, |_, boundary, _| at = Some(boundary));
        eprintln!("{}", json!({"event":"scale-phase","phase":"native-traverse",
            "iteration":end,"seconds":raw_started.elapsed().as_secs_f64(),
            "threads":c.threads,"native_nodes":self.trainer.nodes.load(Relaxed),
            "infosets":self.trainer.store.infosets(),"used_slots":self.trainer.store.used_slots()}));
        if at != Some(end)
            || self.trainer.resource_halt.load(Relaxed)
            || self.trainer.store.is_full()
        {
            return Err(Error::other(
                "native batch interrupted by deadline or store guard",
            ));
        }
        let capture_started = Instant::now();
        let source = FrozenPolicy::capture_resumed(
            &self.trainer,
            end,
            &self.origin,
            &self.profile,
            self.offset,
        )
        .map_err(Error::other)?;
        eprintln!("{}", json!({"event":"scale-phase","phase":"frozen-capture",
            "iteration":end,"seconds":capture_started.elapsed().as_secs_f64()}));
        let budget = deadline.saturating_duration_since(Instant::now()).as_secs() / 8;
        if budget == 0 {
            return Err(Error::other(
                "insufficient deadline for complete averaging cycle",
            ));
        }
        let start = Instant::now();
        let report = self
            .overlay
            .cycle(
                &source,
                Limits::new(c.average_max_nodes_per_seat, budget.min(60)).map_err(Error::other)?,
            )
            .map_err(Error::other)?;
        let elapsed = start.elapsed().as_secs_f64();
        let nodes = report.passes.iter().map(|p| p.nodes).sum::<u64>();
        eprintln!(
            "{}",
            json!({"event":"pilot-average","iteration":end,"committed":report.committed,"snapshot":report.snapshot,
            "elapsed_seconds":elapsed,"nodes":nodes,"nodes_per_second":nodes as f64/elapsed,
            "corrected_rows":self.overlay.row_count(),"native_infosets":self.trainer.store.infosets(),"passes":report.passes})
        );
        let _ = io::stderr().flush();
        if !report.committed {
            return Err(Error::other("averaging cycle censored"));
        }
        bundle::check_deadline(deadline)?;
        if end % c.snapshot_every == 0 {
            let started = Instant::now();
            self.post.fold(&self.trainer.store)?;
            eprintln!("{}", json!({"event":"scale-phase","phase":"postflop-snapshot",
                "iteration":end,"seconds":started.elapsed().as_secs_f64(),"snapshots":self.post.count()}));
        }
        if checkpoints.contains(&end) {
            if self.post.count() as u64 != end / c.snapshot_every {
                return Err(Error::other("postflop snapshot schedule mismatch"));
            }
            let started = Instant::now();
            bundle::publish(
                run,
                c,
                config_sha,
                end,
                bundle::Parents {
                    raw: &self.trainer.store,
                    source: &source,
                    post: &self.post,
                    overlay: &self.overlay,
                },
                deadline,
            )?;
            eprintln!("{}", json!({"event":"scale-phase","phase":"checkpoint-publish",
                "iteration":end,"seconds":started.elapsed().as_secs_f64()}));
            eprintln!(
                "{}",
                json!({"event":"pilot-checkpoint","iteration":end,"directory":bundle::directory(run,end)})
            );
        }
        Ok(())
    }
}
fn execute<B: Bucketer>(
    c: &Config,
    buckets: &B,
    run: &Path,
    target: u64,
    resume: bool,
    deadline: Instant,
) -> io::Result<Value> {
    if !c.checkpoints.contains(&target) {
        return Err(Error::other(
            "target must be a declared immutable checkpoint",
        ));
    }
    let config_path = run.join("config.json");
    let lock = if resume {
        OpenOptions::new()
            .read(true)
            .write(true)
            .open(run.join("pilot.lock"))?
    } else {
        fs::create_dir(run)?;
        OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(run.join("pilot.lock"))?
    };
    lock.try_lock().map_err(Error::other)?;
    if resume {
        if bundle::read::<Config>(&config_path)? != *c {
            return Err(Error::other("incompatible pilot configuration or origin"));
        }
    } else {
        bundle::write_new(&config_path, c)?;
    }
    let config_sha = bundle::sha256(&config_path)?;
    let latest = || {
        c.checkpoints
            .iter()
            .rev()
            .copied()
            .find(|&t| bundle::directory(run, t).exists())
            .unwrap_or(0)
    };
    let offset = latest();
    if resume && offset == 0 {
        return Err(Error::other("no committed corrected bundle to resume"));
    }
    if offset > target {
        return Err(Error::other(
            "resume target predates latest committed checkpoint",
        ));
    }
    let manifest = if offset > 0 {
        Some(bundle::verify(run, c, &config_sha, offset)?)
    } else {
        None
    };
    let opened = Instant::now();
    let mut session = Session::open(c, buckets, run, &config_sha, manifest.as_ref(), deadline)?;
    let open_seconds = opened.elapsed().as_secs_f64();
    eprintln!("{}", json!({"event":"scale-phase","phase":"session-open",
        "seconds":open_seconds,"resume_from":offset,"threads":c.threads,"slots":c.slots}));
    if let Some(m) = manifest {
        bundle::aliases(run, &bundle::directory(run, offset), &m)?;
    }
    let mut completed = offset;
    let mut failure = None;
    while completed < target {
        match session.advance(c, run, &config_sha, completed, &c.checkpoints, deadline) {
            Ok(()) => completed += c.average_every,
            Err(e) => {
                failure = Some(e.to_string());
                break;
            }
        }
    }
    let last = latest();
    Ok(
        json!({"status":if failure.is_none(){"completed"}else{"halted"},"reason":failure,"seed":c.seed,
        "requested_target":target,"last_completed_cycle_and_checkpoint_work":completed,"latest_checkpoint":last,
        "native_iterations_executed":offset+session.trainer.iterations.load(Relaxed),"resume_from":offset,
        "session_open_seconds":open_seconds,"workers":c.threads,"store_slots":c.slots,
        "native_infosets":session.trainer.store.infosets(),"native_used_slots":session.trainer.store.used_slots(),
        "corrected_rows":session.overlay.row_count(),"postflop_snapshots":session.post.count(),
        "regret_updates":session.trainer.regret_updates.iter().map(|v|v.load(Relaxed)).collect::<Vec<_>>(),
        "visits_by_street":session.trainer.visits_by_street.iter().map(|v|v.load(Relaxed)).collect::<Vec<_>>(),
        "config_sha256":config_sha,"bucket_sha256":c.bucket_sha256,"run_directory":run}),
    )
}

fn load_config(seed: u64, path: &Path) -> Result<(Config, Tables), String> {
    let mut hashes = BTreeMap::new();
    for name in ["meta.txt", "flop.u16", "turn.u16", "river.u16"] {
        hashes.insert(
            name.into(),
            bundle::sha256(&path.join(name)).map_err(|e| e.to_string())?,
        );
    }
    let tables = Tables(BucketTables::load(path).map_err(|e| e.to_string())?);
    // Bind the loaded table contents as well as their serialized files.
    let c = Config::target(seed, hashes, warmup::table_digest(&tables.0)?);
    Ok((c, tables))
}
pub fn cli(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let mut seed = None;
    let mut buckets = None;
    let mut out = None;
    let mut target = 1000;
    let mut seconds = 900;
    let mut resume = false;
    let mut threads: usize = 1;
    let mut slots: usize = 1 << 24;
    let mut checkpoints = [1000u64, 10000u64];
    while let Some(flag) = args.next() {
        if flag == "--resume" {
            resume = true;
            continue;
        }
        let v = args.next().ok_or("missing pilot argument")?;
        match flag.as_str() {
            "--threads" => threads = v.parse().map_err(|_| "invalid scale threads")?,
            "--slots" => slots = v.parse().map_err(|_| "invalid scale slots")?,
            "--checkpoints" => {
                let parts: Vec<u64> = v.split(',').map(str::parse).collect::<Result<_,_>>().map_err(|_| "invalid scale checkpoints")?;
                checkpoints = parts.try_into().map_err(|_| "invalid scale checkpoints")?;
            },
            "--seed" => seed = Some(v.parse::<u64>().map_err(|_| "invalid pilot seed")?),
            "--buckets" => buckets = Some(PathBuf::from(v)),
            "--out-dir" => out = Some(PathBuf::from(v)),
            "--target" => target = v.parse().map_err(|_| "invalid pilot target")?,
            "--seconds" => seconds = v.parse().map_err(|_| "invalid pilot seconds")?,
            _ => return Err(format!("unknown pilot flag {flag}")),
        }
    }
    if !(1..=128).contains(&threads) || !slots.is_power_of_two() || !(1<<14..=1<<34).contains(&slots)
        || checkpoints[0] == 0 || checkpoints[0] >= checkpoints[1]
        || checkpoints.iter().any(|n| n % 1000 != 0) {
        return Err("invalid scale threads, slots or checkpoints".into());
    }
    crate::scale_memory::check(slots,crate::scale_memory::available_bytes()?)?;
    let seed = seed.ok_or("pilot requires --seed")?;
    if ![11, 22, 33].contains(&seed)
        || !checkpoints.contains(&target)
        || !(1..=900).contains(&seconds)
    {
        return Err("pilot requires seed 11,22,33; target in declared checkpoints; seconds 1..=900".into());
    }
    let path = buckets.ok_or("pilot requires --buckets")?;
    let run = out.ok_or("pilot requires --out-dir")?;
    let deadline = Instant::now() + Duration::from_secs(seconds);
    let (mut c, tables) = load_config(seed, &path)?;
    c.threads = threads as u8;
    c.slots = slots;
    c.checkpoints = checkpoints;
    let result = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?
        .install(|| execute(&c, &tables, &run, target, resume, deadline))
        .map_err(|e| e.to_string())?;
    println!("{result}");
    if result["status"] != "completed" {
        return Err("pilot halted; inspect structured summary".into());
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use zoom8_mccfr::{game::Street, sha_cards::preflop_class};

    fn requested_rules() -> Config {
        Config::target(11, BTreeMap::new(), "rule-fixture".into())
    }

    #[test]
    fn current_target_uses_ten_original_bb_rake_cap() {
        let c = requested_rules();
        assert_eq!(c.game.cap_bb, 10);
        assert!(c.format.contains("rake10"));
        assert_eq!(c.game.players, 8);
        assert_eq!(c.game.stacks, [40_000; 8]);
        assert_eq!((c.game.sb, c.game.bb), (100, 200));
        assert_eq!(c.game.rake_bps, 500);
        assert!(!c.game.rake_preflop);
    }

    #[test]
    fn ten_bb_cap_is_used_by_actual_settlement_and_preflop_exemption() {
        use zoom8_mccfr::game::{Action, State};
        let c = requested_rules();
        let mut allin = State::new(&c.game);
        allin.apply(Action::RaiseTo(40_000));
        while !allin.is_terminal() {
            allin.apply(Action::CheckCall);
        }
        assert_eq!(allin.hand().rake_chips(), 2_000); // 10BB = 20Chip.
        assert_eq!(allin.hand().utilities().iter().sum::<i64>(), -2_000);

        let mut small = State::new(&c.game);
        while !small.is_terminal() {
            small.apply(Action::CheckCall);
        }
        assert_eq!(small.hand().rake_chips(), 160); // 5% of 16BB.
        let mut preflop = State::new(&c.game);
        while !preflop.is_terminal() {
            preflop.apply(Action::Fold);
        }
        assert_eq!(preflop.hand().rake_chips(), 0);
    }

    #[test]
    fn ten_bb_cap_is_global_across_sidepots_and_excludes_unmatched_chips() {
        use zoom8_mccfr::game::{Action, Deal, State};
        let mut c = requested_rules();
        c.game.stacks[3] = 20_000;
        c.game.stacks[4] = 40_000;
        c.game.stacks[5] = 60_000;
        let front = zoom8_mccfr::cards::parse_cards(
            "2d 3d 4d 5d 6d 7d As Ah Ks Kh Qs Qh 8d 9d 2s 3s 2c 7h 9s Jh 4c",
        ).unwrap();
        let deck: [u8; 52] = front.iter().copied()
            .chain((0..52).filter(|card| !front.contains(card)))
            .collect::<Vec<_>>().try_into().unwrap();
        let deal = Deal {
            deck,
            holes: std::array::from_fn(|seat| [deck[2 * seat], deck[2 * seat + 1]]),
            board: deck[16..21].try_into().unwrap(),
        };
        let mut hand = State::from_deal(&c.game, &deal);
        for amount in [20_000, 40_000, 60_000] {
            hand.apply(Action::RaiseTo(amount));
        }
        while !hand.is_terminal() {
            hand.apply(Action::Fold);
        }
        assert_eq!(hand.hand().rake_chips(), 2_000);
        let returns = hand.payoffs(&deal);
        assert_eq!(returns.iter().sum::<i64>(), -2_000);
        assert_eq!(returns[5], -40_000, "unmatched 20,000 ticks returned in full");
    }

    pub(super) struct Cards;
    impl Bucketer for Cards {
        fn bucket(&self, s: Street, h: [u8; 2], board: &[u8]) -> u32 {
            assert_eq!(board.len(), s.board_len());
            if s == Street::Preflop {
                preflop_class(h[0], h[1]) as u32
            } else {
                0
            }
        }
        fn n_buckets(&self, s: Street) -> u32 {
            if s == Street::Preflop {
                169
            } else {
                1
            }
        }
    }
    pub(super) fn config() -> Config {
        let mut c = Config::target(
            22,
            BTreeMap::from([("tiny".into(), "one-postflop-bucket-fixture".into())]),
            "tiny-post".into(),
        );
        c.slots = 100_000;
        c.game.stacks = [800; 8];
        c.sizing.max_raises = [0; 4];
        c.average_every = 1;
        c.snapshot_every = 2;
        c.checkpoints = [2, 4];
        c
    }
    pub(super) fn root(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "zoom8-pilot-test-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }
    pub(super) fn run(c: &Config, dir: &Path, target: u64, resume: bool) -> io::Result<Value> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                execute(
                    c,
                    &Cards,
                    dir,
                    target,
                    resume,
                    Instant::now() + Duration::from_secs(60),
                )
            })
    }
    #[test]
    fn immutable_bundle_matches_uninterrupted_after_native_restart() {
        let c = config();
        let continuous = root("continuous");
        let staged = root("resume");
        assert_eq!(
            run(&c, &continuous, 4, false).unwrap()["status"],
            "completed"
        );
        assert_eq!(run(&c, &staged, 2, false).unwrap()["latest_checkpoint"], 2);
        // Interrupted top-level alias publication is recoverable from a verified bundle.
        fs::remove_file(staged.join("average-2.bin.meta.json")).unwrap();
        let report = run(&c, &staged, 4, true).unwrap();
        assert_eq!(report["status"], "completed");
        assert_eq!(report["resume_from"], 2);
        assert!(staged.join("average-2.bin.meta.json").exists());
        for n in [2, 4] {
            let a = bundle::directory(&continuous, n);
            let b = bundle::directory(&staged, n);
            for name in [
                bundle::RAW,
                bundle::POST,
                bundle::OVERLAY,
                "average.bin",
                "average.bin.meta.json",
                "complete.json",
            ] {
                assert_eq!(
                    fs::read(a.join(name)).unwrap(),
                    fs::read(b.join(name)).unwrap(),
                    "boundary={n} {name}"
                );
            }
            let sidecar: Value =
                bundle::read(&staged.join(format!("average-{n}.bin.meta.json"))).unwrap();
            assert_eq!(
                sidecar["model_sha256"],
                bundle::sha256(&staged.join(format!("average-{n}.bin"))).unwrap()
            );
            assert_eq!(sidecar["snapshot_count"], n / 2);
            assert_eq!(sidecar["inference_only"], true);
        }
        let mut wrong = c.clone();
        wrong.seed += 1;
        assert!(run(&wrong, &staged, 4, true).is_err());
        let b = bundle::directory(&staged, 4);
        for name in [
            bundle::RAW,
            bundle::POST,
            bundle::OVERLAY,
            "average.bin",
            "average.bin.meta.json",
        ] {
            let path = b.join(name);
            let bytes = fs::read(&path).unwrap();
            fs::write(&path, b"modified parent").unwrap();
            assert!(
                run(&c, &staged, 4, true).is_err(),
                "accepted altered {name}"
            );
            fs::write(&path, bytes).unwrap();
        }
        let manifest = b.join("complete.json");
        let original = fs::read(&manifest).unwrap();
        let mut data: Value = serde_json::from_slice(&original).unwrap();
        data["source_fingerprint"] = json!("wrong");
        fs::write(&manifest, serde_json::to_vec(&data).unwrap()).unwrap();
        assert!(run(&c, &staged, 4, true).is_err());
        fs::write(&manifest, b"{}").unwrap();
        assert!(run(&c, &staged, 4, true).is_err());
        fs::write(&manifest, original).unwrap();
        assert_eq!(run(&c, &staged, 4, true).unwrap()["status"], "completed");
        fs::remove_dir_all(continuous).unwrap();
        fs::remove_dir_all(staged).unwrap();
    }
    #[test]
    fn censored_cycle_keeps_raw_snapshot_and_inference_unpublished() {
        let mut c = config();
        c.average_max_nodes_per_seat = 1;
        let dir = root("halt");
        let report = run(&c, &dir, 4, false).unwrap();
        assert_eq!(report["status"], "halted");
        assert_eq!(report["latest_checkpoint"], 0);
        assert_eq!(report["native_iterations_executed"], 1);
        assert!(!bundle::directory(&dir, 2).exists());
        assert!(!dir.join("average-2.bin").exists());
        assert!(run(&c, &dir, 4, true).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
