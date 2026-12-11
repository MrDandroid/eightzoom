//! Large restored-state qualification. This module is absent from all production builds.
use super::*;
use serde_json::Value;
use zoom8_mccfr::online_growth_digest as digest;

#[path = "fresh_speed_gate.rs"]
mod fresh_speed_gate;

const ORIGIN: u64 = 334_633_792;
const THREADS: usize = 224;
const WINDOW: u64 = 65_536;
const WARMUP: u64 = 16_384;
const PAIRS: usize = 3;
const SENTINEL: u64 = 0xdaf0_c2b6_68b2_0110;

fn event(value: Value) {
    println!("{}", value);
    std::io::stdout().flush().unwrap();
}

fn evidence(path: &Path, name: &str, value: &Value) {
    write_new(&path.join(format!("qa-{name}.json")), value);
}

fn checked_directory(case: &str) -> PathBuf {
    let root = fs::canonicalize(std::env::var_os("ZOOM8_QA_ROOT").unwrap()).unwrap();
    let path = root.join(if case == "restore" { "candidate" } else { case });
    assert!(matches!(case, "baseline" | "candidate" | "restore"));
    assert_eq!(fs::canonicalize(&path).unwrap(), path);
    let manifest: Value = serde_json::from_reader(File::open(root.join("qa-plan.json")).unwrap()).unwrap();
    assert_eq!(manifest["origin"], ORIGIN);
    assert_eq!(manifest["threads"], THREADS);
    assert_eq!(manifest["window_iterations"], WINDOW);
    let source = fs::canonicalize(manifest["source"].as_str().unwrap()).unwrap();
    assert!(!path.starts_with(source.parent().unwrap()) && !source.starts_with(&root));
    path
}

pub(super) fn before_first_fold_case() -> bool {
    matches!(std::env::var("ZOOM8_QA_CASE").as_deref(), Ok("baseline" | "candidate"))
}

pub(super) fn matched_geometry(cfg: &Config, run: &Path, native: RuntimeStore) -> RuntimeStore {
    if fresh_speed_gate::requested() { return RuntimeStore::from_environment(cfg).unwrap(); }
    if !before_first_fold_case() { return native; }
    assert_eq!(checked_directory(&std::env::var("ZOOM8_QA_CASE").unwrap()), fs::canonicalize(run).unwrap());
    RuntimeStore::from_environment(cfg).unwrap()
}

fn no_resource_errors(trainer: &Trainer<'_, Tables>, run: &Path) {
    assert_eq!(trainer.store.collisions(), 0, "conflicting shape");
    assert!(!trainer.store.is_full() && !trainer.resource_halt.load(Relaxed));
    assert!(disk_live::stop_reason(run, 0, 0).is_none(), "physical safety floor reached");
}

fn timed(trainer: &mut Trainer<'_, Tables>, cp: &mut TrainingCheckpoints<'_>, start: u64, count: u64, label: &str) -> Value {
    let n = trainer.iterations.load(Relaxed);
    let nodes = trainer.nodes.load(Relaxed);
    let before_rows = trainer.store.infosets();
    let now = Instant::now();
    let mut completed = start;
    let mut core = Duration::ZERO;
    let mut prepare = Duration::ZERO;
    let mut growth = Duration::ZERO;
    let mut observe = Duration::ZERO;
    let mut batches = 0;
    // Buffer only monotonic timestamps, on both arms. No logging inside the
    // timed interval. A tail can then be compared at identical iteration IDs.
    let capture_batches = matches!(label, "growth" | "multigrowth") && fresh_speed_gate::requested();
    let mut batch_times = Vec::new();
    while completed < start + count {
        let mut index_grew = false;
        if trainer.store.is_online() {
            let cap = (trainer.store.index_capacity(),trainer.store.capacity());
            let begin = Instant::now();
            assert!(cp.prepare_online(trainer,completed,None),"native per-batch admission failed: {:?}",cp.disk_stop);
            let elapsed = begin.elapsed();
            index_grew = cap.0 != trainer.store.index_capacity();
            if cap != (trainer.store.index_capacity(),trainer.store.capacity()) { growth += elapsed; }
            prepare += elapsed;
        }
        let from = completed;
        let compute = Instant::now();
        if capture_batches { batch_times.push((from, compute.duration_since(now).as_secs_f64(), index_grew)); }
        trainer.run_while(from, start + count, |trainer, at, _| {
            core += compute.elapsed();
            completed = at;
            let joined = Instant::now();
            // Suppress only text output in both arms. Use the actual production checks,
            // recording schedule and stopping logic, with a target beyond these windows.
            cp.last_progress_at = Some(joined);
            assert!(cp.observe(trainer,at,ORIGIN + 4_000_000),"native completed-batch guard failed: {:?}",cp.disk_stop);
            observe += joined.elapsed();
            false
        });
        assert!(completed > from, "training halted inside a batch");
        batches += 1;
    }
    let seconds = now.elapsed().as_secs_f64();
    assert_eq!(completed, start + count);
    assert_eq!(trainer.iterations.load(Relaxed) - n, count);
    no_resource_errors(trainer, cp.run);
    let result = json!({"phase":"qa_window","window":label,"start":start,"end":completed,
        "iterations":count,"seconds":seconds,"iterations_s":count as f64/seconds,"batches":batches,
        "core_seconds":core.as_secs_f64(),"core_iterations_s":count as f64/core.as_secs_f64(),
        "admission_including_growth_seconds":prepare.as_secs_f64(),"admission_with_migration_seconds":growth.as_secs_f64(),
        "joined_checks_seconds":observe.as_secs_f64(),
        "added_rows":trainer.store.infosets()-before_rows,"visits":trainer.nodes.load(Relaxed)-nodes,
        "batch_times": batch_times});
    event(result.clone());
    result
}

fn sentinel(trainer: &Trainer<'_, Tables>, add: bool) -> Vec<Value> {
    let mut records = vec![];
    for (i, street) in [Street::Preflop, Street::Flop, Street::Turn, Street::River].into_iter().enumerate() {
        let h = SENTINEL + i as u64;
        let before = trainer.store.lookup_identified(h, 17);
        let rows = trainer.store.infosets();
        if add {
            rayon::broadcast(|_| {
                let slot = trainer.observe_strategy_row(street, h, 17, 3, 169).unwrap();
                assert!(trainer.update_regret(street, slot, 1, 1.0));
                if slot.with_avg { trainer.store.avg(slot).at(2).fetch_add(1, Relaxed); }
            });
            assert_eq!(trainer.store.infosets(), rows + usize::from(before.is_none()));
        }
        let slot = trainer.store.lookup_identified(h, 17).unwrap();
        assert!(before.is_none_or(|prev| prev == slot));
        let regret = trainer.store.regrets(slot).at(1).load(Relaxed);
        let avg = slot.with_avg.then(|| trainer.store.avg(slot).at(2).load(Relaxed));
        if slot.with_avg { assert_eq!(avg.unwrap(), regret); }
        records.push(json!({"offset":slot.offset,"n":slot.n_actions,"avg":avg,"regret":regret}));
    }
    records
}

fn full(trainer: &Trainer<'_, Tables>, label: &str, has_sentinels: bool) -> Value {
    let started = Instant::now();
    event(json!({"phase":"qa_scan","kind":label}));
    let result = json!({"index":digest::index(&trainer.store),"arena":digest::arena(&trainer.store),
        "stats":trainer.street_stats.as_ref().unwrap().report(),"sentinels":has_sentinels.then(||sentinel(trainer,false))});
    event(json!({"phase":"qa_scan_complete","kind":label,"seconds":started.elapsed().as_secs_f64()}));
    result
}

fn policy(trainer: &Trainer<'_, Tables>, checkpoint: &Path) -> Value {
    let report = trainer.pl_recording.as_ref().unwrap().with_fill_counts(|fill|
        snapshot::export_average_with_preflop_fill(&trainer.store, Some(&checkpoint.join("snapshots.sum")), fill)).unwrap();
    let sentinel_pre = trainer.store.lookup_identified(SENTINEL, 17).unwrap();
    assert_eq!(trainer.store.regrets(sentinel_pre).at(2).load(Relaxed), 1_000_000);
    json!({"report":report,"action_values":digest::arena(&trainer.store)})
}

pub(super) fn on_loaded(trainer: &mut Trainer<'_, Tables>, cfg: &Config, run: &Path, start: u64,
                  runtime: RuntimeStore, committed: Option<&(u64,PathBuf)>) -> bool {
    if fresh_speed_gate::requested() {
        assert!(committed.is_none() && start == 0);
        fresh_speed_gate::measure(trainer, cfg, run, runtime);
        return true;
    }
    let Ok(case) = std::env::var("ZOOM8_QA_CASE") else { return false };
    assert_eq!(checked_directory(&case), fs::canonicalize(run).unwrap());
    assert_eq!(runtime.threads, THREADS);
    assert_eq!(rayon::current_num_threads(), THREADS);
    assert_eq!(std::env::var("ZOOM8_AUTO_SOCKET").as_deref(), Ok("0"));
    assert_eq!(trainer.store.is_online(), case != "baseline");
    assert_eq!(cfg.seed, 11);
    assert_eq!(committed.unwrap().0, start);
    assert!(start + 2 * (WARMUP + PAIRS as u64 * WINDOW) < cfg.schedule.avg_after,
            "this isolated test must not cross an average boundary");
    no_resource_errors(trainer, run);
    if case == "restore" {
        let record = full(trainer, "fresh_restore_all", true);
        let expected: Value = serde_json::from_reader(File::open(run.join("qa-saved.json")).unwrap()).unwrap();
        assert_eq!(expected["iteration"], start);
        assert_eq!(record, expected["logical_state"]);
        let result = policy(trainer, &committed.unwrap().1);
        let expected_policy: Value = serde_json::from_reader(File::open(run.join("qa-saved-policy.json")).unwrap()).unwrap();
        assert_eq!(result, expected_policy);
        evidence(run, "restore", &json!({"iteration":start,"logical_state":record,"policy":result,
                "process":std::process::id()}));
        return true;
    }
    assert_eq!(start, ORIGIN);
    for i in 0..4 { assert!(trainer.store.lookup_identified(SENTINEL+i,17).is_none()); }
    let marker:Value = serde_json::from_reader(File::open(committed.unwrap().1.join("complete.json")).unwrap()).unwrap();
    let origin = json!({"logical_state":full(trainer,"initial_checkpoint",false),
        "fill_sha256":marker["preflop_fill_sha256"],"snapshot_sha256":marker["snapshot_sha256"],
        "source_sha256":marker["checkpoint_sha256"],"format":cfg.format});
    evidence(run,"original",&origin);
    if case == "candidate" {
        let reference: Value = serde_json::from_reader(File::open(run.parent().unwrap().join("baseline/qa-original.json")).unwrap()).unwrap();
        assert_eq!(origin,reference,"the two physical layouts loaded different original values");
    }
    let mut cp = TrainingCheckpoints::new(cfg, run, &trainer.store, committed.cloned(), runtime);
    cp.guard_timed_store = true;
    cp.compressed = true;
    assert_eq!(cp.snapshot_count, 0);
    assert_eq!(cp.reclaimable_bytes, 0, "QA source must remain pinned outside sandbox");
    // Both layouts use their normal production batch selection. The common
    // headroom makes the chosen dispatch size identical, checked in the report.
    let begin = Instant::now();
    assert!(cp.preflight(trainer),"native preflight failed: {:?}, capacity={}",cp.disk_stop,cp.capacity_stopped);
    let preflight = begin.elapsed().as_secs_f64();
    let initial_geometry = json!({"index_capacity":trainer.store.index_capacity(),"arena_capacity":trainer.store.capacity(),
                                  "index_budget_gb":runtime.index_gb,"arena_budget_gb":runtime.arena_gb});
    let mut windows = vec![];
    let mut at = start;
    timed(trainer, &mut cp, at, WARMUP, "warmup");
    at += WARMUP;
    for _ in 0..PAIRS {
        windows.push(timed(trainer,&mut cp,at,WINDOW,"before"));
        at += WINDOW;
    }
    let mut splits = vec![];
    if case == "candidate" {
        for i in 0..4 { assert!(trainer.store.lookup_identified(SENTINEL+i,17).is_none()); }
        let probes = sentinel(trainer, true);
        cp.capacity.as_mut().unwrap().completed_batch(&trainer.store);
        assert!(probes.iter().all(|p|p["regret"] == THREADS));
        let before = full(trainer,"before_splits",true);
        for i in 1..=3 {
            // Choose an existing key from the live restored table, not an empty test leaf.
            let table = trainer.store.table_len();
            let pos = (i * table) / 5;
            let key = (pos..table).find_map(|j| trainer.store.entry_at(j)).unwrap().0;
            let old_cap = trainer.store.index_capacity();
            let rows = trainer.store.infosets();
            let slots = trainer.store.used_slots();
            let tick = Instant::now();
            assert!(cp.prepare_online(trainer, at, Some(key)));
            assert!(trainer.store.index_capacity() > old_cap, "forced migration did not move a table");
            assert_eq!((rows,slots), (trainer.store.infosets(),trainer.store.used_slots()));
            let result = json!({"number":i,"probe_key":key,"rows":rows,"slots":slots,
                "old_capacity":old_cap,"new_capacity":trainer.store.index_capacity(),"seconds":tick.elapsed().as_secs_f64()});
            event(json!({"phase":"qa_split","result":result}));
            splits.push(result);
        }
        let after = full(trainer,"after_splits",true);
        assert_eq!(before,after,"migration changed training state");
        evidence(run,"splits",&json!({"boundaries":splits,"before":before,"after":after}));
        let after_add = sentinel(trainer,true);
        for (old, current) in probes.iter().zip(after_add.iter()) {
            assert_eq!(old["offset"], current["offset"]);
            assert_eq!(current["regret"], 2 * THREADS);
        }
    }
    // Both layouts rewarm at the same point, removing the exhaustive QA scan from
    // steady-state throughput. The independently timed split costs stay in the report.
    cp.last_save_at = Instant::now(); // Time spent scanning for QA is outside native training time.
    timed(trainer,&mut cp,at,WARMUP,"rewarm");
    at += WARMUP;
    for _ in 0..PAIRS {
        windows.push(timed(trainer,&mut cp,at,WINDOW,"after"));
        at += WINDOW;
    }
    evidence(run,"windows",&json!({"origin":start,"last":at,"threads":THREADS,"batch_size":trainer.batch_size,
              "windows":windows,"boundary_count":splits.len(),"initial_geometry":initial_geometry,
              "preflight_seconds":preflight}));
    if case == "candidate" {
        let logical = full(trainer,"before_checkpoint",true);
        assert!(disk_live::can_publish(run, cp.timed_save_space(trainer).0, 0).unwrap(),
                  "insufficient disk for independent checkpoint and both reserves");
        cp.save(trainer, at, false, "qa_growth_verification");
        let (iter, checkpoint) = latest(run).unwrap();
        assert_eq!(iter, at);
        evidence(run,"saved",&json!({"iteration":iter,"logical_state":logical,"process":std::process::id()}));
        evidence(run,"saved-policy",&policy(trainer, &checkpoint));
    }
    true
}

#[test]
#[ignore = "requires a pinned real checkpoint, 224 dedicated workers and isolated scratch"]
fn real_checkpoint() {
    let case = std::env::var("ZOOM8_QA_CASE").unwrap();
    let run = checked_directory(&case);
    assert_eq!(zoom8_mccfr::AVAILABLE_RAM_FLOOR_BYTES, 64 << 30);
    train_backend(&run.join("config.json"), &run, ORIGIN + 4_000_000, None, None, false, false);
    let expected = if case == "restore" { "qa-restore.json" } else { "qa-windows.json" };
    assert!(run.join(expected).is_file(), "training returned before the QA hook");
}

#[test]
fn parallel_updates_splits_and_exports_match_fixed_reference() {
    use zoom8_mccfr::store::infoset_key;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(20).build().unwrap();
    pool.install(|| {
        let fixed = Store::with_packed_index(8192, 1001);
        let mut split = Store::with_online_packed_index(8192, 1001);
        for h in 0..64 {
            for store in [&fixed, &split] { store.infoset(h, 3, 3, 169, h % 2 == 0); }
        }
        for n in 0..4 {
            for store in [&fixed, &split] {
                rayon::broadcast(|c| {
                    for j in 0..64 {
                        let h = (j + c.index() + n) as u64 % 64;
                        let slot = store.lookup_identified(h,3).unwrap();
                        store.regrets(slot).at(0).fetch_add(2, Relaxed);
                        if slot.with_avg { store.avg(slot).at(2).fetch_add(1, Relaxed); }
                    }
                });
            }
            let plan = split.online_index_plan_for_key(infoset_key(n as u64, 3)).unwrap();
            assert_eq!(plan.splits + plan.generations, 1);
            split.grow_online_index(&plan).unwrap();
            assert_eq!(digest::index(&fixed), digest::index(&split));
            assert_eq!(digest::arena(&fixed), digest::arena(&split));
        }
        let temporary = std::env::temp_dir().join(format!("v7-qa-grow-{}-{}.bin",
            std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
        io::save(&split,&temporary).unwrap();
        let restored=io::load_online_packed(&temporary,None,8192,1001,true,||Ok(())).unwrap();
        fs::remove_file(temporary).unwrap();
        assert_eq!(digest::index(&fixed), digest::index(&restored));
        assert_eq!(digest::arena(&fixed), digest::arena(&restored));
        for table in [&fixed,&split,&restored] {
            snapshot::export_average_in_place(table,None).unwrap();
            let pre = table.lookup_identified(0,3).unwrap();
            assert_eq!(table.regrets(pre).at(2).load(Relaxed),1_000_000);
        }
        assert_eq!(digest::arena(&fixed), digest::arena(&split));
        assert_eq!(digest::arena(&fixed), digest::arena(&restored));
    });
}
