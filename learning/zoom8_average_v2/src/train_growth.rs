//! Bounded cross-seed continuation of the unchanged native trainer.
//! Selected preflop own-reach means and native postflop snapshot means only.
mod warmup;
mod scale_memory;
use serde_json::{json,Value};
use std::{fs::{self,File,OpenOptions},io::{Read,Write},path::{Path,PathBuf},sync::atomic::Ordering::Relaxed,time::{Instant,Duration}};
use zoom8_average_v2::{DeltaCapture, DeltaFrame, FrozenPolicy,Profile,CaptureCache,lazy_average::{save_snapshot_new,temporal::{Archive,Builder}}};
use zoom8_average_v2::lazy_average::{disk_history,equivalence};
use zoom8_average_v2::postflop_schedule::PostflopSchedule;
use zoom8_mccfr::{game::{GameConfig,BetSizing},store::Store,trainer::{Trainer,Schedule,Bucketer},wide_snapshot::{ResidentSnapshots, DiskSnapshots}};
const SLOTS:usize=1<<26;
const STEP:u64=1000;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HistoryMode { Full, Incremental, Verify }
enum CapturedFrame { Full(FrozenPolicy), Incremental(DeltaFrame) }

impl HistoryMode {
    fn select(rolling: bool, legacy: bool, verify: bool) -> Result<Self, String> {
        if (legacy || verify) && !rolling {
            return Err("history mode flags require a rolling disk-history run".into());
        }
        if legacy && verify {
            return Err("choose legacy full history or incremental verification".into());
        }
        Ok(if verify { Self::Verify } else if rolling && !legacy { Self::Incremental } else { Self::Full })
    }
}
fn valid_target(n:u64)->bool{matches!(n,1000|10000|50000|100000|200000|300000|500000|1000000)}
fn requested_target(n:u64,live:bool)->bool{valid_target(n)||(live&&n>0&&n%STEP==0)}
fn live_reason(stop:bool,used:u64,capacity:u64)->Option<&'static str>{if stop{Some("user_stop")}else if used>=capacity*3/4{Some("capacity_save_watermark")}else{None}}
fn capacity_reason(stop:bool,used:u64,capacity:u64,infosets:usize,index:usize)->Option<&'static str>{
    live_reason(stop,used,capacity).or_else(||(infosets>=index*3/5).then_some("index_save_watermark"))
}
fn stage(live:bool,name:&str){if live{eprintln!("{}",json!({"event":"live-stage","stage":name}));}}
fn runtime_threads(request:i32,available:usize,live:bool)->Result<usize,String>{
    if !live&&request!=1{return Err("runtime thread override requires explicit live mode".into());}
    let n=if request==0||request== -1{available}else{usize::try_from(request).map_err(|_|"invalid threads")?};
    if n==0||n>available{return Err("threads exceed host available parallelism".into());}Ok(n)
}
fn valid_allocation(n:usize,resume:bool)->bool{[1<<26,1<<27,1<<28,1<<29].contains(&n)&&(resume||n==SLOTS)}
fn selected_index(slots:usize,index:Option<usize>,resume:bool,live:bool)->Result<usize,String>{
    match index{
        Some(n) if live&&resume&&slots>=SLOTS&&n>0=>{scale_memory::live_required_bytes(slots,n)?;Ok(n)},
        None if valid_allocation(slots,resume)=>Ok(slots/2),
        _=>Err("custom Store geometry requires explicit live resume".into())
    }
}
fn sha(p:&Path)->Result<String,String>{let mut f=File::open(p).map_err(|e|e.to_string())?;let mut h=ring::digest::Context::new(&ring::digest::SHA256);let mut b=[0;65536];loop{let n=f.read(&mut b).map_err(|e|e.to_string())?;if n==0{break;}h.update(&b[..n]);}Ok(h.finish().as_ref().iter().map(|b|format!("{b:02x}")).collect())}
fn read(p:&Path)->Result<Value,String>{serde_json::from_reader(File::open(p).map_err(|e|e.to_string())?).map_err(|e|e.to_string())}
fn write(p:&Path,v:&Value)->Result<(),String>{let mut f=OpenOptions::new().write(true).create_new(true).open(p).map_err(|e|e.to_string())?;serde_json::to_writer_pretty(&mut f,v).map_err(|e|e.to_string())?;f.write_all(b"\n").map_err(|e|e.to_string())?;f.sync_all().map_err(|e|e.to_string())}
fn path(p:&Path)->Result<PathBuf,String>{fs::canonicalize(p).map_err(|e|e.to_string())}
fn schedule()->Schedule{Schedule{discount_interval:1000,lcfr_until:10000,prune_after:5000,prune_prob:0.95,prune_threshold:-300_000_000,strategy_interval:1000,avg_after:10000}}
fn native<'a,B:Bucketer>(game:GameConfig,sizing:BetSizing,b:&'a B,store:Store,seed:u64,deadline:Instant)->Trainer<'a,B>{let mut t=Trainer::with_store(game,sizing,schedule(),b,store,seed);t.batch_size=STEP;t.atomic_regret_updates=true;t.snapshot_after=10000;t.snapshot_every=10000;t.deadline=Some(deadline);t}
enum PostflopSums {
    Resident(ResidentSnapshots),
    Disk(DiskSnapshots),
}

impl PostflopSums {
    fn report_disk(&self, schedule: PostflopSchedule, boundary: u64) {
        if let Self::Disk(s) = self {
            eprintln!("{}", json!({"event":"postflop-averaging","bits":if s.is_wide(){64}else{16},
                "count":s.count(),"boundary":boundary,"next_boundary":schedule.next_after(boundary)}));
        }
    }
    fn count(&self) -> usize {
        match self { Self::Resident(s) => s.count(), Self::Disk(s) => s.count() }
    }
    fn fold(&mut self, store: &Store) -> std::io::Result<()> {
        match self { Self::Resident(s) => s.fold(store), Self::Disk(s) => s.fold(store) }
    }
    fn save_verified(&self, path: &Path, verify_inline: bool) -> Result<String, String> {
        match self {
            Self::Disk(s) => s.save_verified(path).map_err(|e|e.to_string()),
            Self::Resident(s) if verify_inline => s.save_verified(path).map_err(|e|e.to_string()),
            Self::Resident(s) => { s.save(path).map_err(|e|e.to_string())?; sha(path) }
        }
    }
}
fn save_payload<B: Bucketer>(
    run: &Path, m: &mut Value, t: &Trainer<B>, post: &PostflopSums, profile: &Profile,
    disk: Option<&mut disk_history::Writer>, packed: Option<&mut Builder>, target: u64,
    from_boundary: u64, live: bool, rolling: bool, resident: bool,
    allocation: usize, index: usize, temporal: bool,
) -> Result<PathBuf, String> {
    stage(live,"saving_checkpoint");
    let dir=run.join(format!("checkpoint-{target}"));fs::create_dir(&dir).map_err(|e|e.to_string())?;
    let raw = dir.join("raw.bin");
    let raw_sha = if resident {
        zoom8_mccfr::io::save_verified(&t.store, &raw).map_err(|e| e.to_string())?
    } else {
        zoom8_mccfr::io::save(&t.store, &raw).map_err(|e| e.to_string())?;
        sha(&raw)?
    };
    let sums = dir.join("snapshots.sum");
    let sum_sha = post.save_verified(&sums, resident)?;
    if rolling {
        // Each rolling manifest authenticates its own recovery generation.
        m["parent_raw_sha256"] = m["raw_proofs"][from_boundary.to_string()]["sha256"].clone();
        m["raw_proofs"] = json!({});
    }
    m["raw_proofs"][target.to_string()]=json!({"boundary":target,"path":path(&raw)?,"sha256":raw_sha});
    m["post_sums"]=json!({"path":path(&sums)?,"sha256":sum_sha});
    if let PostflopSums::Disk(s) = post {
        m["post_sums"]["format"] = json!(if s.is_wide() { "PLSA2" } else { "PLSA1" });
        m["post_sums"]["snapshot_count"] = json!(s.count());
    }
    m["completed_boundary"]=json!(target);
    m["last_session"]=json!({"resume_from":from_boundary,"additional_iterations":target-from_boundary,"allocation_slots":allocation,"temporal":temporal});
    if live{m["last_session"]["workers"]=json!(rayon::current_num_threads());m["last_session"]["index_max_infosets"]=json!(index);}
    if let Some(b)=packed{
        let file=dir.join("preflop.pack");let stats=b.save_new(&file)?;
        let verified=Archive::load(&file,&profile,4*1024*1024*1024)?;
        for(i,s)in m["snapshots"].as_array().ok_or("snapshots")?.iter().enumerate(){if verified.frame_sha(i)!=s["sha256"].as_str(){return Err("saved archive source differs".into());}}
        verified.verify_prefix(verified.frame_count())?;
        m["storage_archive"]=json!({"path":path(&file)?,"sha256":sha(&file)?,"format":"zoom8-lossless-temporal-f32-v1","verified_snapshots":target/STEP,"physical_bytes":stats.bytes});
    }
    if let Some(w)=disk{
        let file=dir.join("preflop.history.json");let stats=w.save_new(&file)?;let digest=sha(&file)?;
        let r=disk_history::Reader::open(&file,&digest,&profile,disk_history::CACHE_BYTES)?;
        for(i,s)in m["snapshots"].as_array().ok_or("snapshots")?.iter().enumerate(){if r.frame_sha(i)!=s["sha256"].as_str(){return Err("disk history source lineage differs".into())}}
        m["storage_archive"]=json!({"path":path(&file)?,"sha256":digest,"format":disk_history::FORMAT,"verified_snapshots":target/STEP,"physical_bytes":stats.physical_bytes,"segments":stats.segments,"cache_limit_bytes":disk_history::CACHE_BYTES,"window_frames":disk_history::WINDOW});
    }
    Ok(dir)
}

fn publish(run: &Path, boundary: u64, manifest: &Value) -> Result<(), String> {
    write(&run.join(format!("manifest-{boundary}.json")), manifest)?;
    let next = run.join("manifest.next.json");
    write(&next, manifest)?;
    fs::rename(next, run.join("manifest.json")).map_err(|e| e.to_string())
}

fn rolling_model(dir: &Path, target: u64, manifest: &mut Value) -> Result<(), String> {
    let mut lock = File::create_new(dir.join("retention.lock")).map_err(|e| e.to_string())?;
    lock.write_all(b"1").and_then(|_| lock.sync_all()).map_err(|e| e.to_string())?;
    manifest["post_model"] = json!({"storage":"derive-from-raw-and-sums-v1","verified_native_boundary":target,"scope":"postflop only"});
    Ok(())
}

#[derive(Clone, Copy)]
enum CheckpointInterval {
    Iterations(u64),
    Seconds { seconds: u64, on_postflop_average: bool },
}

impl CheckpointInterval {
    fn due(self, new_iterations: u64, elapsed: Duration, average_added: bool) -> bool {
        match self {
            Self::Iterations(n) => new_iterations >= n,
            Self::Seconds { seconds, on_postflop_average } => new_iterations > 0
                && (elapsed >= Duration::from_secs(seconds) || (on_postflop_average && average_added)),
        }
    }
}

#[derive(Clone, Copy)]
struct ResidentCycles<'a> { interval: CheckpointInterval, ack: Option<&'a Path> }

impl<'a> ResidentCycles<'a> {
    fn from_options(iterations: Option<u64>, seconds: Option<u64>, ack: Option<&'a Path>,
                    rolling: bool, on_postflop_average: bool) -> Result<Option<Self>, String> {
        if on_postflop_average && seconds.is_none() {
            return Err("--checkpoint-on-postflop-average requires --resident-checkpoint-seconds".into());
        }
        let interval = match (iterations, seconds) {
            (Some(_), Some(_)) => return Err("choose a checkpoint interval in seconds or iterations, not both".into()),
            (None, None) if ack.is_some() => return Err("resident ACK requires a resident checkpoint interval".into()),
            (None, None) => return Ok(None),
            (Some(n), None) if n > 0 && n <= 50_000 && n % STEP == 0 => CheckpointInterval::Iterations(n),
            (Some(_), None) => return Err("resident checkpoint iteration interval must be 1000-aligned and in 1000..=50000".into()),
            (None, Some(0)) => return Err("resident checkpoint seconds must be positive".into()),
            (None, Some(seconds)) => CheckpointInterval::Seconds { seconds, on_postflop_average },
        };
        if !rolling { return Err("resident checkpoints require rolling mode".into()); }
        Ok(Some(Self { interval, ack }))
    }

    fn await_controller(&self, boundary: u64, stop: &Path, deadline: Instant) -> Result<Option<&'static str>, String> {
        let Some(ack) = self.ack else { return Ok(None) };
        let start = Instant::now();
        loop {
            if stop.exists() { return Ok(Some("user_stop")); }
            if Instant::now() + Duration::from_secs(300) >= deadline { return Ok(Some("checkpoint_window")); }
            if start.elapsed() >= Duration::from_secs(60) { return Ok(Some("resident_ack_timeout")); }
            match File::open(ack) {
                Ok(f) => {
                    let mut bytes = Vec::new();
                    f.take(128).read_to_end(&mut bytes).map_err(|e| e.to_string())?;
                    let confirmed: u64 = serde_json::from_slice(&bytes).map_err(|e| format!("invalid checkpoint ACK: {e}"))?;
                    if confirmed == boundary { return Ok(None); }
                    if confirmed > boundary { return Err("future checkpoint ACK".into()); }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.to_string()),
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

fn execute(buckets:&Path,run:&Path,template:&Path,seed:u64,target:u64,resume:bool,deadline:Instant,temporal:bool,allocation:usize,index:usize,live:Option<&Path>,disk_history:bool,rolling:bool,cycles:Option<ResidentCycles>,mode:HistoryMode,requested_horizon:Option<u64>)->Result<Value,String>{
    stage(live.is_some(),"verifying_inputs");
    let mut config=read(template)?;config["seed"]=json!(seed);
    let game:GameConfig=serde_json::from_value(config["game"].clone()).map_err(|e|e.to_string())?;
    let sizing:BetSizing=serde_json::from_value(config["sizing"].clone()).map_err(|e|e.to_string())?;
    let expected:GameConfig=serde_json::from_str(include_str!("../../../configs/zoom8-selfplay-current.json")).map_err(|e|e.to_string())?;
    if game!=expected||sizing!=BetSizing::default()||config["slots"]!=SLOTS||config["threads"]!=1{return Err("template rules/menu/geometry differ".into());}
    if !resume{fs::create_dir(run).map_err(|e|e.to_string())?;write(&run.join("config.json"),&config)?;}
    if read(&run.join("config.json"))?!=config{return Err("resume config mismatch".into());}
    let config_sha=sha(&run.join("config.json"))?;
    // Preserve seed11's exact historical profile identity, not JSON whitespace identity.
    let origin_sha=if seed==11{sha(template)?}else{config_sha.clone()};
    let lock=OpenOptions::new().read(true).write(true).create(true).truncate(false).open(run.join("growth.lock")).map_err(|e|e.to_string())?;
    lock.try_lock().map_err(|e|e.to_string())?;
    for name in ["meta.txt","flop.u16","turn.u16","river.u16"]{if config["bucket_sha256"][name]!=sha(&buckets.join(name))?{return Err(format!("bucket mismatch {name}"));}}
    stage(live.is_some(),"loading_buckets");
    let tables=warmup::Tables(zoom8_mccfr::sha_abstraction::tables::BucketTables::load(buckets).map_err(|e|e.to_string())?);
    if config["loaded_table_sha256"]!=warmup::table_digest(&tables.0)?{return Err("loaded bucket mismatch".into());}
    let mut m=if resume{read(&run.join("manifest.json"))?}else{json!({"format":"zoom8-lazy-growth-v1","seed":seed,"game":game,"sizing":sizing,"information_mode":"legacy","native_config_sha256":config_sha,"bucket_sha256":config["bucket_sha256"],"snapshot_every":STEP,"snapshots":[],"completed_boundary":0,"raw_proofs":{},"post_model":null,"snapshot_bytes":0})};
    if m["seed"]!=seed||m["native_config_sha256"]!=config_sha||m["format"]!="zoom8-lazy-growth-v1"{return Err("resume manifest identity mismatch".into());}
    let post_schedule=PostflopSchedule::from_manifest(&m,requested_horizon)?;
    if post_schedule != PostflopSchedule::Legacy { m["postflop_schedule"]=json!(post_schedule); }
    let mut completed=m["completed_boundary"].as_u64().ok_or("boundary")?;
    let mut from_boundary=completed;
    if completed>target{return Err("resume beyond target".into());}
    if m.get("storage_archive").is_some()&&!temporal{return Err("packed checkpoint requires explicit --temporal".into());}
    if !temporal{for s in m["snapshots"].as_array().ok_or("snapshot list")?{if sha(Path::new(s["path"].as_str().ok_or("snapshot path")?))?!=s["sha256"].as_str().ok_or("snapshot SHA")?{return Err("snapshot changed".into());}}}
    let previous_allocation=m["runtime_allocation_slots"].as_u64().unwrap_or(SLOTS as u64);
    if live.is_none()&&(allocation as u64)<previous_allocation{return Err("allocation cannot shrink on resume".into());}
    m["runtime_allocation_slots"]=json!(allocation);
    if live.is_some(){m["runtime_index_max_infosets"]=json!(index);}
    stage(live.is_some(),"loading_checkpoint");
    let store=if resume{let proof=&m["raw_proofs"][completed.to_string()];let raw=Path::new(proof["path"].as_str().ok_or("raw path")?);if sha(raw)?!=proof["sha256"].as_str().ok_or("raw SHA")?{return Err("raw changed".into());}zoom8_mccfr::io::load_with_fixed_geometry(raw,allocation,index).map_err(|e|e.to_string())?}else{Store::new(allocation)};
    if live.is_some(){eprintln!("{}",json!({"event":"live-geometry","allocation_slots":store.capacity(),"index_max_infosets":index,"index_capacity":store.index_capacity(),"used_slots":store.used_slots(),"infosets":store.infosets()}));}
    let mut t=native(game,sizing,&tables,store,seed,deadline);
    stage(live.is_some(),"restoring_average");
    let source=if resume{Some(Path::new(m["post_sums"]["path"].as_str().ok_or("post sums path")?))}else{None};
    if let Some(file) = source {
        if sha(file)? != m["post_sums"]["sha256"].as_str().ok_or("post sums SHA")? { return Err("post sums changed".into()); }
    }
    let mut post=match post_schedule {
        PostflopSchedule::Legacy => {
            let mut s=ResidentSnapshots::load(&t.store,source).map_err(|e|e.to_string())?;
            if live.is_some()||allocation==1<<29 {s.reserve_arena(allocation).map_err(|e|e.to_string())?;}
            PostflopSums::Resident(s)
        }
        PostflopSchedule::Sharingan { .. } => {
            let work=run.join("postflop-work");
            fs::create_dir_all(&work).map_err(|e|e.to_string())?;
            PostflopSums::Disk(DiskSnapshots::load(&t.store,source,&work).map_err(|e|e.to_string())?)
        }
    };
    if post.count()as u64!=post_schedule.count_at(completed){return Err("post snapshot count mismatch".into());}
    post.report_disk(post_schedule,completed);
    let origin=format!("zoom8-scale-from-empty-store/config-sha256-{origin_sha}");
    let profile=Profile::training(&t,&origin,STEP,STEP)?;
    if resume&&m["profile"]!=json!(profile){return Err("resume policy profile mismatch".into());}m["profile"]=json!(profile);
    stage(live.is_some(),"restoring_history");
    let mut disk=if disk_history{
        let work=run.join("history-parts");
        Some(if resume{
            let record=&m["storage_archive"];let file=Path::new(record["path"].as_str().ok_or("history path")?);let digest=record["sha256"].as_str().ok_or("history SHA")?;
            if record["format"]==disk_history::FORMAT{disk_history::Writer::resume(file,digest,&profile,&work,disk_history::WINDOW,disk_history::CACHE_BYTES)?}
            else{disk_history::Writer::import_legacy(file,digest,&profile,&work,disk_history::WINDOW,disk_history::CACHE_BYTES)?}
        }else{disk_history::Writer::new(&profile,&work,disk_history::WINDOW,disk_history::CACHE_BYTES)?})
    }else{None};
    if let Some(w)=&disk{if w.frame_count()as u64*STEP!=completed||m["snapshots"].as_array().ok_or("snapshot list")?.len()!=w.frame_count(){return Err("disk history boundary mismatch".into())}for(i,s)in m["snapshots"].as_array().unwrap().iter().enumerate(){if w.frame_sha(i)!=s["sha256"].as_str(){return Err("disk history source mismatch on resume".into())}}}
    if disk.is_some(){eprintln!("{}",json!({"event":"live-history","format":disk_history::FORMAT,"frames":completed/STEP,"cache_limit_bytes":disk_history::CACHE_BYTES,"window_frames":disk_history::WINDOW}));}
    let mut packed=if temporal&&!disk_history{
        Some(if resume{
            let record=&m["storage_archive"];let file=Path::new(record["path"].as_str().ok_or("resume requires a converted archive")?);
            if sha(file)?!=record["sha256"].as_str().ok_or("archive SHA")?{return Err("archive changed".into());}
            let a=Archive::load(file,&profile,4*1024*1024*1024)?;
            if a.frame_count()as u64*STEP!=completed||m["snapshots"].as_array().ok_or("snapshots")?.len()!=a.frame_count(){return Err("resume archive boundary differs".into());}
            for(i,s)in m["snapshots"].as_array().ok_or("snapshots")?.iter().enumerate(){if a.frame_sha(i)!=s["sha256"].as_str(){return Err("resume archive source differs".into());}}
            a.verify_prefix(a.frame_count())?;Builder::resume(&a)?
        }else{Builder::new(profile.clone())?})
    }else{None};
    let mut offset=completed;
    if live.is_some(){m.as_object_mut().ok_or("manifest object")?.remove("live_stop_reason");}
    if live.is_some(){m["runtime_workers"]=json!(rayon::current_num_threads());}
    stage(live.is_some(),"initializing_capture_cache");
    let make_full_cache = live.is_some() && mode == HistoryMode::Full;
    let mut capture_cache=if make_full_cache{Some(CaptureCache::new(&t)?)}else{None};
    let mut changes = if mode != HistoryMode::Full { Some(DeltaCapture::new(&t)?) } else { None };
    let mut reference_frames = Vec::new();
    let interval = cycles.map_or(CheckpointInterval::Iterations(50_000), |c| c.interval);
    loop {
    stage(live.is_some(),"training");
    let cycle_started = Instant::now();
    let saved_post_count = post.count();
    if let CheckpointInterval::Seconds { seconds, .. } = interval {
        eprintln!("{}", json!({"event":"checkpoint-clock-started", "interval_seconds":seconds}));
    }
    while completed<target{
        if let Some(stop)=live{
            let reason=capacity_reason(stop.exists(),t.store.used_slots(),t.store.capacity()as u64,t.store.infosets(),t.store.index_capacity())
                .or_else(||(Instant::now()+Duration::from_secs(300)>=deadline).then_some("checkpoint_window"))
                .or_else(||interval.due(completed-from_boundary, cycle_started.elapsed(), post.count() > saved_post_count).then_some("periodic_checkpoint"));
            if let Some(reason)=reason{m["live_stop_reason"]=json!(reason);break;}
        }
        if Instant::now()>=deadline{return Err("growth deadline".into());}
        let end=completed+STEP;let start=Instant::now();
        let mut cursor=completed;
        #[cfg(feature="batch-profile")]
        let mut fold_time=Duration::ZERO;
        while cursor < end {
            let next_fold=post_schedule.next_after(cursor);
            let boundary=end.min(next_fold.unwrap_or(end));
            let mut seen=None;
            t.run(cursor,boundary,|_,b,_|seen=Some(b));
            if seen!=Some(boundary)||t.resource_halt.load(Relaxed)||t.store.is_full(){return Err("native interrupted/store guard; previous completed checkpoint retained".into());}
            if next_fold==Some(boundary) {
                #[cfg(feature="batch-profile")]
                let fold_start=Instant::now();
                post.fold(&t.store).map_err(|e|e.to_string())?;
                post.report_disk(post_schedule,boundary);
                #[cfg(feature="batch-profile")]
                { fold_time+=fold_start.elapsed(); }
            }
            cursor=boundary;
        }
        #[cfg(feature="batch-profile")]
        let traversed = Instant::now();
        let frame = if let Some(changes) = &mut changes {
            let anchor = disk.as_ref().ok_or("incremental capture needs a disk writer")?.needs_anchor();
            CapturedFrame::Incremental(changes.capture(&t, end, &origin, &profile, offset, anchor)?)
        } else {
            let source=if let Some(cache)=capture_cache.as_mut(){cache.capture(&t,end,&origin,&profile,offset)?}
                else{FrozenPolicy::capture_resumed(&t,end,&origin,&profile,offset)?};
            CapturedFrame::Full(source)
        };
        let dest=run.join(format!("policy-{end}.bin"));
        #[cfg(feature="batch-profile")]
        let captured = Instant::now();
        let metadata = match &frame {
            CapturedFrame::Incremental(delta) => {
                let writer = disk.as_mut().ok_or("missing incremental history writer")?;
                writer.push_delta(delta)?;
                writer.last_metadata()?
            }
            CapturedFrame::Full(source) => if let Some(w)=disk.as_mut(){w.push_policy(source)?;w.last_metadata()?}else if let Some(b)=packed.as_mut(){b.push_policy(source)?;b.last_metadata()?}else{save_snapshot_new(&dest,source)?},
        };
        match frame {
            CapturedFrame::Full(source) => if let Some(cache)=capture_cache.as_mut(){cache.recycle(source)?;},
            CapturedFrame::Incremental(delta) => {
                eprintln!("{}", json!({"event":"incremental-history-frame","boundary":end,
                    "full":delta.full, "recorded_rows":delta.rows.len(),"source_rows":delta.total_source_rows}));
            }
        }
        #[cfg(feature="batch-profile")]
        let archived = Instant::now();
        if mode == HistoryMode::Verify {
            // The original full capture and serializer observe the very same joined workers.
            let source = FrozenPolicy::capture_resumed(&t, end, &origin, &profile, offset)?;
            reference_frames.push(equivalence::reference(&source)?);
        }
        let mut r=serde_json::to_value(&metadata).map_err(|e|e.to_string())?;if packed.is_none()&&disk.is_none(){r["path"]=json!(path(&dest)?);}m["snapshots"].as_array_mut().unwrap().push(r);
        m["snapshot_bytes"]=json!(m["snapshot_bytes"].as_u64().ok_or("bytes")?.checked_add(metadata.file_bytes).ok_or("overflow")?);
        completed=end;
        eprintln!("{}",json!({"event":"growth-boundary","boundary":end,"seconds":start.elapsed().as_secs_f64(),"seed":seed,"infosets":t.store.infosets(),"used_slots":t.store.used_slots(),"capacity":t.store.capacity(),"index_capacity":t.store.index_capacity(),"snapshot_bytes":metadata.file_bytes,"snapshot_total":m["snapshot_bytes"],"post_snapshots":post.count(),"native_nodes_local":t.nodes.load(Relaxed),"visits":t.visits_by_street.each_ref().map(|v|v.load(Relaxed)),"updates":t.regret_updates.each_ref().map(|v|v.load(Relaxed))}));
        #[cfg(feature="batch-profile")]
        eprintln!("{}", json!({"event":"batch-profile","boundary":end,
            "traversal_s":((traversed-start)-fold_time).as_secs_f64(),
            "capture_s":(captured-traversed).as_secs_f64(),
            "archive_s":(archived-captured).as_secs_f64(),
            "average_fold_s":fold_time.as_secs_f64(),
            "other_s":archived.elapsed().as_secs_f64()}));
        // Same native10k restart as the frozen seed11 predecessor.
        if end==10000&&end<target{let tmp=run.join("restart-10000.bin");zoom8_mccfr::io::save(&t.store,&tmp).map_err(|e|e.to_string())?;drop(capture_cache.take());drop(changes.take());drop(t);let s=zoom8_mccfr::io::load_with_fixed_geometry(&tmp,allocation,index).map_err(|e|e.to_string())?;t=native(serde_json::from_value(m["game"].clone()).map_err(|e|e.to_string())?,serde_json::from_value(m["sizing"].clone()).map_err(|e|e.to_string())?,&tables,s,seed,deadline);offset=10000;if make_full_cache{capture_cache=Some(CaptureCache::new(&t)?);}if mode!=HistoryMode::Full{changes=Some(DeltaCapture::new(&t)?);}}
    }
    if live.is_some()&&completed==from_boundary{return Ok(m);}
    if cycles.is_none() {
        drop(capture_cache.take());
        drop(changes.take());
    }
    let has_incremental_history = mode != HistoryMode::Full
        || m["storage_archive"]["contains_incremental_frames"].as_bool() == Some(true);
    let dir = save_payload(run, &mut m, &t, &post, &profile, disk.as_mut(), packed.as_mut(),
        completed, from_boundary, live.is_some(), rolling, cycles.is_some(), allocation, index, temporal)?;
    if has_incremental_history {
        m["storage_archive"]["contains_incremental_frames"] = json!(true);
    }
    if mode == HistoryMode::Verify {
        if reference_frames.len() as u64 != (completed-from_boundary)/STEP {
            return Err("missing full-history references".into());
        }
        equivalence::verify_generation(&dir.join("preflop.history.json"), &profile, &reference_frames)?;
        for proof in reference_frames.drain(..) {
            eprintln!("{}",json!({"event":"incremental-history-verified", "boundary":proof.boundary,
                "rows":proof.rows, "sha256":proof.sha256}));
        }
    }
    if let Some(cycle) = cycles {
        if post.count() as u64 != post_schedule.count_at(completed) { return Err("resident snapshot count mismatch".into()); }
        rolling_model(&dir, completed, &mut m)?;
        publish(run, completed, &m)?;
        let regular = completed < target && m["live_stop_reason"] == "periodic_checkpoint";
        eprintln!("{}", json!({"event":"live-checkpoint", "boundary":completed,
            "manifest":run.join(format!("manifest-{completed}.json")), "awaiting_ack":regular && cycle.ack.is_some()}));
        if !regular { return Ok(m); }
        if let Some(reason) = cycle.await_controller(completed, live.expect("validated live mode"), deadline)? {
            m["live_stop_reason"] = json!(reason);
            return Ok(m);
        }
        from_boundary = completed;
        m.as_object_mut().unwrap().remove("live_stop_reason");
        continue;
    }
    let target = completed;
    let raw = dir.join("raw.bin");
    let sums = dir.join("snapshots.sum");
    drop(disk);drop(packed);
    drop(t);drop(post);drop(tables);
    if rolling {

        // Exercise the restore readers before the controller may retire an old generation.
        let restored = zoom8_mccfr::io::load(&raw,0,0).map_err(|e|e.to_string())?;
        let restored_count = if post_schedule == PostflopSchedule::Legacy {
            ResidentSnapshots::load(&restored,Some(&sums)).map_err(|e|e.to_string())?.count()
        } else {
            DiskSnapshots::load(&restored,Some(&sums),&run.join("postflop-work")).map_err(|e|e.to_string())?.count()
        };
        if restored_count as u64 != post_schedule.count_at(target) {return Err("rolling restore snapshot count mismatch".into());}
        rolling_model(&dir, target, &mut m)?;
    } else {
        // Export only a loaded copy, preserving all live training regrets.
        stage(live.is_some(),"exporting_average");
        let copy=zoom8_mccfr::io::load(&raw,0,0).map_err(|e|e.to_string())?;
        let report=zoom8_mccfr::wide_snapshot::export_average_in_place(&copy,Some(&sums)).map_err(|e|e.to_string())?;
        let avg=dir.join("average.bin");zoom8_mccfr::io::save(&copy,&avg).map_err(|e|e.to_string())?;
        let avg_sha=sha(&avg)?;
        write(&dir.join("average.bin.meta.json"),&json!({"format":"zoom8-growth-native-average-v1","iteration":target,"snapshot_count":post_schedule.count_at(target),"checkpoint_sha256":m["raw_proofs"][target.to_string()]["sha256"],"model_sha256":avg_sha,"config_sha256":config_sha,"export":report,"information_mode":"legacy"}))?;
        m["post_model"]=json!({"path":path(&avg)?,"sha256":avg_sha,"verified_native_boundary":target,"scope":"postflop only"});
    }
    publish(run, target, &m)?;
    return Ok(m);
    }
}
fn cli()->Result<(),String>{
    if cfg!(feature="public-state")||cfg!(feature="compact-average"){return Err("growth requires unchanged default features".into());}
    let mut args=std::env::args().skip(1);let(mut buckets,mut out)=(None,None);let mut seed=11;let mut target=1000;let mut seconds=600;let mut resume=false;let mut temporal=false;let mut slots=None;
    let mut template=PathBuf::from("E:/eightzoom/outputs/zoom8-50k-growth-v1/run/config.json");let mut live=None;let mut requested_workers=1;
    let mut legacy_history=false;
    let mut verify_incremental=false;
    let mut on_postflop_average=false;
    let mut postflop_horizon=None;
    let mut index=None;let mut memory=None;let mut disk_history=false;let mut rolling=false;let mut period=None;let mut period_seconds=None;let mut ack=None;
while let Some(flag)=args.next(){
        if flag == "--checkpoint-on-postflop-average" { on_postflop_average = true; continue; }
        if flag=="--legacy-full-history"{legacy_history=true;continue;}
        if flag=="--verify-incremental-history"{verify_incremental=true;continue;}
        if flag=="--rolling"{rolling=true;continue;}if flag=="--resume"{resume=true;continue;}if flag=="--temporal"{temporal=true;continue;}if flag=="--disk-history"{disk_history=true;continue;}let value=args.next().ok_or("missing argument")?;match flag.as_str(){"--resident-checkpoint-every"=>period=Some(value.parse::<u64>().map_err(|_|"resident checkpoint interval")?),
        "--postflop-horizon"=>postflop_horizon=Some(value.parse::<u64>().map_err(|_|"postflop horizon must be a positive integer")?),
        "--resident-checkpoint-seconds"=>period_seconds=Some(value.parse::<u64>().map_err(|_|"resident checkpoint seconds must be a positive integer")?),
        "--resident-ack"=>ack=Some(PathBuf::from(value)),"--buckets"=>buckets=Some(PathBuf::from(value)),"--out-dir"=>out=Some(PathBuf::from(value)),"--seed"=>seed=value.parse().map_err(|_|"seed")?,"--target"=>target=value.parse().map_err(|_|"target")?,"--seconds"=>seconds=value.parse().map_err(|_|"seconds")?,"--allocation-slots"=>slots=Some(value.parse::<usize>().map_err(|_|"allocation slots")?),"--index-infosets"=>index=Some(value.parse::<usize>().map_err(|_|"index infosets")?),"--live-memory-bytes"=>memory=Some(value.parse::<u64>().map_err(|_|"memory bytes")?),"--template"=>template=PathBuf::from(value),"--live-stop"=>live=Some(PathBuf::from(value)),"--threads"=>requested_workers=value.parse().map_err(|_|"threads")?,_=>return Err(format!("unknown flag {flag}"))}}
    let cycles = ResidentCycles::from_options(period, period_seconds, ack.as_deref(), rolling, on_postflop_average)?;
    let mode = HistoryMode::select(rolling, legacy_history, verify_incremental)?;
    if rolling && !(disk_history && resume && live.is_some()) {return Err("rolling requires live disk-history resume".into());}
    if disk_history&&(!temporal||live.is_none()){return Err("disk history requires explicit live temporal mode".into())}
    if !requested_target(target,live.is_some())||![11,22,33].contains(&seed)||!(1..=36000).contains(&seconds){return Err("invalid seed/target/seconds".into());}
    let b=buckets.ok_or("requires --buckets")?;let out=out.ok_or("requires --out-dir")?;
    let existing = if resume {read(&out.join("manifest.json"))?} else {json!({"completed_boundary":0})};
    let disk_average=PostflopSchedule::from_manifest(&existing,postflop_horizon)?!=PostflopSchedule::Legacy;
    let allocation=slots.unwrap_or(if resume{read(&out.join("manifest.json"))?["runtime_allocation_slots"].as_u64().unwrap_or(SLOTS as u64)as usize}else{SLOTS});
    let max_infosets=selected_index(allocation,index,resume,live.is_some())?;
    if index.is_some(){
        scale_memory::check_live(allocation,max_infosets,memory.ok_or("custom live geometry requires memory budget")?,scale_memory::available_bytes()?,disk_average)?;
    }else{
        if memory.is_some(){return Err("live memory budget requires explicit index geometry".into())}
        scale_memory::check(allocation,scale_memory::available_bytes()?)?;
    }
    let available=zoom8_mccfr::cpu_workers::available()?;
    let workers=runtime_threads(requested_workers,available,live.is_some())?;
    let m=rayon::ThreadPoolBuilder::new().num_threads(workers).build().map_err(|e|e.to_string())?.install(||{
        if live.is_some(){eprintln!("{}",json!({"event":"live-runtime","workers":rayon::current_num_threads(),"requested_threads":requested_workers,"estimated_available_workers":available}));}
        execute(&b,&out,&template,seed,target,resume,Instant::now()+Duration::from_secs(seconds),temporal,allocation,max_infosets,live.as_deref(),disk_history,rolling,cycles,mode,postflop_horizon)
    })?;
    println!("{}",json!({"status":"completed","boundary":m["completed_boundary"],"seed":seed,"manifest":out.join("manifest.json"),"last_session":m["last_session"],"live_stop_reason":m.get("live_stop_reason")}));Ok(())
}
fn main(){if let Err(e)=cli(){eprintln!("{}",json!({"status":"halted","reason":e}));std::process::exit(1);}}
#[cfg(test)]mod tests {
    use super::*;
    #[test]
    fn incremental_history_is_the_rolling_default_and_shadow_is_explicit() {
        assert_eq!(HistoryMode::select(true, false, false).unwrap(), HistoryMode::Incremental);
        assert_eq!(HistoryMode::select(false, false, false).unwrap(), HistoryMode::Full);
        assert_eq!(HistoryMode::select(true, true, false).unwrap(), HistoryMode::Full);
        assert_eq!(HistoryMode::select(true, false, true).unwrap(), HistoryMode::Verify);
        assert!(HistoryMode::select(true, true, true).is_err());
        assert!(HistoryMode::select(false, false, true).is_err());
    }
    #[test]
    fn average_checkpoint_uses_completed_folds_and_keeps_the_timer() {
        let interval = CheckpointInterval::Seconds { seconds: 1800, on_postflop_average: true };
        // A restored average at 29k is already durable. The next 1k batch actually folds at 30k.
        assert!(!interval.due(0, Duration::ZERO, false));
        assert!(interval.due(STEP, Duration::ZERO, true));
        // Publication resets this comparison, including after a restart from the fold itself.
        assert!(!interval.due(STEP, Duration::ZERO, false));
        assert!(interval.due(STEP, Duration::from_secs(1800), false));
        assert!(!CheckpointInterval::Seconds { seconds: 1800, on_postflop_average: false }
            .due(STEP, Duration::ZERO, true));
    }

    #[test]
    fn timed_checkpoint_depends_on_training_time_and_new_work() {
        let interval = CheckpointInterval::Seconds { seconds: 1800, on_postflop_average: false };
        assert!(!interval.due(51_000, Duration::from_secs(1799), false));
        assert!(interval.due(STEP, Duration::from_secs(1800), false));
        assert!(!interval.due(0, Duration::from_secs(1802), false));
        // After publication/ACK the next interval starts with zero elapsed training time.
        assert!(!interval.due(STEP, Duration::ZERO, false));
        assert!(CheckpointInterval::Iterations(50_000).due(50_000, Duration::ZERO, false));
        assert!(!CheckpointInterval::Iterations(50_000).due(STEP, Duration::from_secs(1800), true));
    }

    #[test]
    fn timed_resident_requires_exactly_one_positive_interval_and_rolling() {
        for on_fold in [false, true] {
            assert!(ResidentCycles::from_options(None, Some(1800), None, true, on_fold).unwrap().is_some());
            assert!(ResidentCycles::from_options(None, Some(0), None, true, on_fold).is_err());
            assert!(ResidentCycles::from_options(None, Some(1800), None, false, on_fold).is_err());
            assert!(ResidentCycles::from_options(Some(STEP), Some(1800), None, true, on_fold).is_err());
        }
        assert!(ResidentCycles::from_options(None, None, None, true, true).is_err());
        assert!(ResidentCycles::from_options(Some(STEP), None, None, true, true).is_err());
    }

    #[test]
    fn resident_checkpoints_require_rolling_and_batch_alignment() {
        for period in [0, 999, 1001, 51000] {
            assert!(ResidentCycles::from_options(Some(period), None, None, true, false).is_err());
        }
        assert!(ResidentCycles::from_options(Some(50000), None, None, false, false).is_err());
        assert!(ResidentCycles::from_options(Some(50000), None, None, true, false).is_ok());
    }

    #[test]
    fn resident_checkpoint_ack_is_bound_to_the_committed_generation() {
        let dir = std::env::temp_dir().join(format!("zoom8-cycle-ack-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let ack = dir.join("ack");
        let stop = dir.join("stop");
        let cycle = ResidentCycles::from_options(Some(STEP), None, Some(&ack), true, false).unwrap().unwrap();
        let deadline = Instant::now() + Duration::from_secs(600);
        fs::write(&ack, "2000\n").unwrap();
        assert!(cycle.await_controller(1000, &stop, deadline).is_err());
        assert_eq!(cycle.await_controller(2000, &stop, deadline).unwrap(), None);
        assert_eq!(cycle.await_controller(3000, &stop, Instant::now()).unwrap(), Some("checkpoint_window"));
        fs::write(&stop, "").unwrap();
        assert_eq!(cycle.await_controller(3000, &stop, deadline).unwrap(), Some("user_stop"));
        fs::remove_file(ack).unwrap();
        fs::remove_file(stop).unwrap();
        fs::remove_dir(dir).unwrap();
    }
    #[test]fn only_frozen_growth_boundaries_are_allowed(){
        for n in [1000,10000,50000,100000,200000,300000,500000,1000000]{assert!(valid_target(n));}
        for n in [0,999,1001,1000001]{assert!(!valid_target(n));}
    }
    #[test]fn live_targets_are_opt_in_and_batch_aligned(){
        assert!(!requested_target(2_000_000,false));
        assert!(requested_target(2_000_000,true));
        assert!(!requested_target(2_000_001,true));
        assert!(!requested_target(0,true));
        assert!(requested_target(100_050_000,true));
    }
    #[test]fn runtime_threads_follow_the_live_request_without_changing_legacy(){
        assert_eq!(runtime_threads(0,20,true).unwrap(),20);
        assert_eq!(runtime_threads(-1,20,true).unwrap(),20);
        assert_eq!(runtime_threads(20,20,true).unwrap(),20);
        assert_eq!(runtime_threads(1,20,false).unwrap(),1);
        assert!(runtime_threads(20,20,false).is_err());
        assert!(runtime_threads(21,20,true).is_err());
        for available in [1,5,10,20,40,80] {
            assert_eq!(runtime_threads(0,available,true).unwrap(),available);
            for chosen in [1,5,10,20,40,80] {
                if chosen<=available {assert_eq!(runtime_threads(chosen as i32,available,true).unwrap(),chosen);}
            }
        }
    }
    #[test]fn live_stops_before_the_native_hard_capacity_guard(){
        assert_eq!(live_reason(true,10,100),Some("user_stop"));
        assert_eq!(live_reason(false,74,100),None);
        assert_eq!(live_reason(false,75,100),Some("capacity_save_watermark"));
    }
    #[test]fn larger_store_is_resume_only_and_bounded(){
        assert!(valid_allocation(1<<29,true));assert!(!valid_allocation(1<<29,false));
        assert!(!valid_allocation(1<<30,true));assert!(valid_allocation(SLOTS,false));
    }
    #[test]fn custom_geometry_is_live_resume_only_and_index_has_a_save_guard(){
        assert_eq!(selected_index(700_000_000,Some(260_000_000),true,true).unwrap(),260_000_000);
        assert!(selected_index(700_000_000,Some(260_000_000),true,false).is_err());
        assert!(selected_index(700_000_000,Some(260_000_000),false,true).is_err());
        assert!(selected_index(SLOTS,Some(0),true,true).is_err());
        assert_eq!(capacity_reason(false,10,100,59,100),None);
        assert_eq!(capacity_reason(false,10,100,60,100),Some("index_save_watermark"));
        assert_eq!(capacity_reason(true,75,100,60,100),Some("user_stop"));
    }
}
