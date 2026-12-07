//! Read-only CPU experiment. Each invocation restores a fresh copy of the same checkpoint.
//! The only writes to its trained state are anonymous memory updates that die with the process.
use super::*;
use serde_json::Value;

#[derive(Clone, Copy)]
struct ProcessUse { cpu: f64, minor: i64, major: i64 }

#[cfg(target_os = "linux")]
fn process_use() -> Option<ProcessUse> {
    let mut data = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // getrusage(RUSAGE_SELF) copies process-wide worker totals into this buffer.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, data.as_mut_ptr()) };
    assert_eq!(rc, 0, "getrusage failed");
    let u = unsafe { data.assume_init() };
    let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
    Some(ProcessUse { cpu: seconds(u.ru_utime) + seconds(u.ru_stime),
        minor: u.ru_minflt as i64, major: u.ru_majflt as i64 })
}

#[cfg(not(target_os = "linux"))]
fn process_use() -> Option<ProcessUse> { None }

struct Reading {
    wall: Instant,
    resources: Option<ProcessUse>,
    index: u64,
    nodes: u64,
    rows: usize,
    slots: u64,
    visits: [u64; 4],
    updates: [u64; 4],
    samples: u64,
}

impl Reading {
    fn get(t: &Trainer<'_, impl Bucketer>, index: u64) -> Self {
        Self { wall: Instant::now(), resources: process_use(), index, nodes: t.nodes.load(Relaxed),
            rows: t.store.infosets(), slots: t.store.used_slots(),
            visits: std::array::from_fn(|i| t.visits_by_street[i].load(Relaxed)),
            updates: std::array::from_fn(|i| t.regret_updates[i].load(Relaxed)),
            samples: t.average_triggers.load(Relaxed) }
    }
    fn since(&self, other: &Self) -> Value {
        let seconds = (self.wall-other.wall).as_secs_f64();
        let iterations = self.index-other.index;
        let resources = self.resources.zip(other.resources);
        let visits: [u64; 4] = std::array::from_fn(|i| self.visits[i]-other.visits[i]);
        let updates: [u64; 4] = std::array::from_fn(|i| self.updates[i]-other.updates[i]);
        json!({"start_iteration":other.index,"end_iteration":self.index,"iterations":iterations,
            "wall_seconds":seconds,"cpu_seconds":resources.map(|(b,a)|b.cpu-a.cpu),
            "minor_faults":resources.map(|(b,a)|b.minor-a.minor),"major_faults":resources.map(|(b,a)|b.major-a.major),
            "initial_rows":other.rows,"final_rows":self.rows,"new_rows":self.rows-other.rows,
            "initial_slots":other.slots,"final_slots":self.slots,"new_slots":self.slots-other.slots,
            "nodes":self.nodes-other.nodes,"visits":visits,"updates":updates,"average_triggers":self.samples-other.samples,
            "iterations_per_second":iterations as f64/seconds,"nodes_per_second":(self.nodes-other.nodes) as f64/seconds})
    }
}

fn emit(v: &Value) {
    println!("{v}");
    std::io::stdout().flush().unwrap();
}

// Diagnostic sample, not a policy-equivalence test. Schedule-independent equivalence is
// checked separately with a single worker and complete small-game states.
fn arena_sample_sha(store: &Store, warm_slots: u64) -> String {
    let mut h = ring::digest::Context::new(&ring::digest::SHA256);
    for (lo, hi) in [(0, warm_slots), (warm_slots, store.used_slots())] {
        let n = (hi-lo).min(4096);
        for k in 0..n {
            let offset = lo + (u128::from(k)*u128::from(hi-lo)/u128::from(n)) as u64;
            h.update(&offset.to_le_bytes());
            h.update(&store.raw(offset, 1).at(0).load(Relaxed).to_le_bytes());
        }
    }
    h.finish().as_ref().iter().map(|x|format!("{x:02x}")).collect()
}

pub(super) fn run(args: &[String]) {
    assert_eq!(args.len(), 4, "cpu-ab CHECKPOINT baseline|candidate BATCH_SIZE MEASURED_ITERATIONS");
    let checkpoint = Path::new(&args[0]);
    let local = match args[1].as_str() {
        "baseline" => false, "candidate" => true, _ => panic!("unknown experiment arm"),
    };
    let batch: u64 = args[2].parse().unwrap();
    let measured: u64 = args[3].parse().unwrap();
    assert!([256, 1024, 4096].contains(&batch) && measured > 0 && measured%batch == 0);
    let warm: u64 = std::env::var("ZOOM8_AB_WARMUP_ITERS").map(|x|x.parse().unwrap()).unwrap_or(8192);
    assert_eq!(warm%batch,0,"warmup must use complete batches");
    let rendezvous = std::env::var_os("ZOOM8_AB_START_FILE").map(PathBuf::from);
    if let Some(path) = &rendezvous { assert!(!path.exists(),"rendezvous path already exists before restore"); }
    let config_path = checkpoint.parent().unwrap().join("config.json");
    let config: Config = serde_json::from_reader(File::open(&config_path).unwrap()).unwrap();
    config.validate_training_profile().unwrap();
    assert_eq!(config.format, mixed::FORMAT_V7);
    let runtime = RuntimeStore::from_environment(&config).unwrap();
    let mark: Value = serde_json::from_reader(File::open(checkpoint.join("complete.json")).unwrap()).unwrap();
    let source = mark["iteration"].as_u64().unwrap();
    let start = source.checked_add(warm).unwrap();
    let end = start.checked_add(measured).unwrap();
    let first = config.schedule.avg_after;
    let next_fold = if source < first { first } else { (source/config.snapshot_every+1)*config.snapshot_every };
    assert!(end<next_fold,"CPU-only test cannot cross a strategy accumulation boundary");
    if source < config.schedule.lcfr_until {
        let di = config.schedule.discount_interval;
        let next_discount = (source/di+1)*di;
        assert!(next_discount >= config.schedule.lcfr_until || end < next_discount,
            "CPU-only test cannot cross a scheduled full-table discount");
    }
    emit(&json!({"phase":"cpu_bench_restoring","source_iteration":source,"mode":args[1]}));
    verify_checkpoint(checkpoint);
    config.check_checkpoint_profile(&mark).unwrap();
    verify_formal_average(&config, checkpoint, &mark);
    assert!(mark.get("experimental_pl_recording").is_none());
    assert_eq!(mark["seed"],config.seed);
    assert_eq!(mark["config_sha256"].as_str(),Some(hash(&config_path).as_str()));
    let buckets = std::env::var_os("ZOOM8_BUCKETS").map(PathBuf::from).unwrap_or_else(||config.buckets.clone());
    assert_eq!(config.bucket_hashes,bucket_hashes(&buckets));
    rayon::ThreadPoolBuilder::new().num_threads(runtime.threads).build_global().unwrap();
    let tables = Tables { cards:BucketTables::load(&buckets).unwrap(), public:PublicProfile::new(&config.format),
        stop_file:std::env::var_os("ZOOM8_STOP_FILE").map(PathBuf::from), cpu_budget:None };
    let store = runtime.load(Some(&checkpoint.join("blueprint.bin"))).unwrap();
    assert_eq!(mark["infosets"],store.infosets()); assert_eq!(mark["slots"],store.used_slots());
    let mut t=Trainer::with_store(config.game.clone(), config.sizing.clone(), config.schedule.native(), &tables, store, config.seed);
    t.atomic_regret_updates=true;
    t.guard_average_count=true;
    t.local_traversal_stats=local;
    t.index_guard_pct=runtime.index_guard_pct;
    t.batch_size=batch;
    t.snapshot_every=config.snapshot_every;
    t.snapshot_after=first;
    t.extra_average_interval=config.extra_average_interval;
    restore_street_stats(&mut t,&config,Some(checkpoint),source);
    assert!(uses_preflop_fill(&config.format,config.mixed_depth.as_ref()));
    t.pl_recording=Some(zoom8_mccfr::trainer::PlRecorder::load_formal(&checkpoint.join(FILL_FILE),&t.store).unwrap());
    let mut capacity=BatchCapacity::new(&t.store,Some(checkpoint));
    assert!(!capacity.reached(&t.store,t.index_guard_pct));
    let mut common=json!({"phase":"cpu_bench_ready","source_iteration":source,"measured_start":start,"target_iteration":end,
        "seed":config.seed,"threads":runtime.threads,"batch_size":batch,"warmup":warm,"mode":args[1],
        "index_capacity":t.store.table_len(),"arena_capacity":t.store.capacity(),"checkpoint_sha256":mark["checkpoint_sha256"],
        "config_sha256":mark["config_sha256"],"strategy_interval":config.schedule.strategy_interval});
    emit(&common);
    if let Some(path)=rendezvous {
        let limit=Instant::now()+Duration::from_secs(7200);
        while !path.is_file() {
            assert!(Instant::now()<limit,"CPU experiment release file timed out");
            assert!(!tables.stop_before_batch(),"CPU experiment stopped before release");
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    let mut budget_check = |trainer: &Trainer<'_, Tables>| {
        capacity.completed_batch(&trainer.store);
        !capacity.reached(&trainer.store,trainer.index_guard_pct)
    };
    t.run_while(source,start,|trainer,_,_|budget_check(trainer));
    assert_eq!(t.iterations.load(Relaxed),warm);
    common["phase"]=json!("cpu_bench_training_started"); emit(&common);
    let begin=Reading::get(&t,start);
    let mut windows=Vec::new();
    let mut last=None;
    let window=(measured/4/batch).max(1)*batch;
    let mut completed=start;
    t.run_while(start,end,|trainer,iteration,_|{
        completed=iteration;
        let previous=last.as_ref().unwrap_or(&begin);
        if iteration-previous.index>=window || iteration==end {
            let reading=Reading::get(trainer,iteration);
            windows.push(reading.since(previous));
            last=Some(reading);
        }
        budget_check(trainer)
    });
    assert_eq!(completed,end,"did not finish requested complete batches");
    assert_eq!(t.iterations.load(Relaxed),warm+measured);
    assert!(!t.resource_halt.load(Relaxed) && !t.average_full.load(Relaxed) && !t.store.is_full());
    let mut result=last.unwrap().since(&begin);
    result.as_object_mut().unwrap().extend(common.as_object().unwrap().clone());
    result["phase"]=json!("cpu_bench_result"); result["windows"]=windows.into();
    result["arena_sample_sha256"]=arena_sample_sha(&t.store,begin.slots).into();
    result["collision_count"]=t.store.collisions().into();
    result["full_checkpoints_written"]=0.into(); result["strategy_folds"]=0.into();
    emit(&result);
}

