//! Read-only exactness/performance comparison on one quiescent real Store.
mod warmup;
use serde_json::{json,Value};
use std::{fs::{self,File,OpenOptions},io::Read,path::Path,time::Instant};
use zoom8_average_v2::{CaptureCache,FrozenPolicy,Profile,lazy_average::save_snapshot_new};
use zoom8_mccfr::{trainer::{Schedule,Trainer},sha_abstraction::tables::BucketTables};

fn sha(path:&Path)->Result<String,String>{
    let mut file=File::open(path).map_err(|e|e.to_string())?;
    let mut hash=ring::digest::Context::new(&ring::digest::SHA256);let mut buffer=vec![0;4<<20];
    loop {let n=file.read(&mut buffer).map_err(|e|e.to_string())?;if n==0{break;}hash.update(&buffer[..n]);}
    Ok(hash.finish().as_ref().iter().map(|b|format!("{b:02x}")).collect())
}
#[cfg(windows)]
fn cpu()->Result<f64,String>{
    #[derive(Default)] #[repr(C)] struct Ft{lo:u32,hi:u32}
    #[link(name="kernel32")] extern "system"{
        fn GetCurrentProcess()->isize;
        fn GetProcessTimes(handle:isize,created:*mut Ft,exit:*mut Ft,kernel:*mut Ft,user:*mut Ft)->i32;
    }
    let(mut c,mut e,mut k,mut u)=(Ft::default(),Ft::default(),Ft::default(),Ft::default());
    // Read-only OS accounting for the current benchmark process, including all workers.
    if unsafe{GetProcessTimes(GetCurrentProcess(),&mut c,&mut e,&mut k,&mut u)}==0 {
        return Err("GetProcessTimes failed".into());
    }
    let ticks=|f:Ft|((f.hi as u64)<<32)|f.lo as u64;
    Ok((ticks(k)+ticks(u))as f64*1e-7)
}
#[cfg(not(windows))]
fn cpu()->Result<f64,String>{Err("Windows CPU accounting required".into())}

fn run()->Result<Value,String>{
    let args:Vec<_>=std::env::args().collect();
    if args.len()!=4{return Err("capture_bench MANIFEST BUCKETS OUT".into());}
    let manifest=Path::new(&args[1]);let out=Path::new(&args[3]);fs::create_dir_all(out).map_err(|e|e.to_string())?;
    let m:Value=serde_json::from_reader(File::open(manifest).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
    let p:Profile=serde_json::from_value(m["profile"].clone()).map_err(|e|e.to_string())?;
    let boundary=m["completed_boundary"].as_u64().ok_or("boundary")?;
    let raw=Path::new(m["raw_proofs"][boundary.to_string()]["path"].as_str().ok_or("raw path")?);
    let expected=m["raw_proofs"][boundary.to_string()]["sha256"].as_str().ok_or("raw SHA")?;
    if sha(raw)?!=expected{return Err("raw checkpoint changed".into());}
    let config:Value=serde_json::from_reader(File::open(manifest.parent().ok_or("parent")?.join("config.json")).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
    let s=&config["native_schedule"];
    let sched=Schedule{discount_interval:s["discount_interval"].as_u64().ok_or("discount")?,
        lcfr_until:s["lcfr_until"].as_u64().ok_or("LCFR")?,prune_after:s["prune_after"].as_u64().ok_or("prune")?,
        prune_prob:s["prune_prob"].as_f64().ok_or("prune probability")? as f32,
        prune_threshold:s["prune_threshold"].as_i64().ok_or("threshold")? as i32,
        strategy_interval:s["strategy_interval"].as_u64().ok_or("average interval")?,avg_after:s["avg_after"].as_u64().ok_or("average start")?};
    eprintln!("{}",json!({"event":"capture-bench-stage","stage":"loading_checkpoint"}));
    let allocation=m["runtime_allocation_slots"].as_u64().ok_or("arena")? as usize;
    let index=m["runtime_index_max_infosets"].as_u64().unwrap_or((allocation/2)as u64)as usize;
    let store=zoom8_mccfr::io::load_with_fixed_geometry(raw,allocation,index).map_err(|e|e.to_string())?;
    let tables=warmup::Tables(BucketTables::load(Path::new(&args[2])).map_err(|e|e.to_string())?);
    let mut t=Trainer::with_store(p.game.clone(),p.sizing.clone(),sched,&tables,store,p.seed);
    t.extra_average_interval=config["extra_average_interval"].as_u64();
    let parent=p.source_parent.split("|schedule=").next().ok_or("origin")?;
    let available=zoom8_mccfr::cpu_workers::available()?;
    let mut counts=vec![1];counts.extend([5,10,20,40,80].into_iter().filter(|n|*n<=available));
    if !counts.contains(&available){counts.push(available);}
    counts.sort_unstable();counts.dedup();
    let pools:Vec<_>=counts.iter().map(|&n|rayon::ThreadPoolBuilder::new().num_threads(n).build()
        .map_err(|e|e.to_string())).collect::<Result<_,_>>()?;
    let largest=pools.last().ok_or("missing pool")?;
    eprintln!("{}",json!({"event":"capture-bench-stage","stage":"initializing_capture_cache"}));
    let init=Instant::now();let mut cache=largest.install(||CaptureCache::new(&t))?;
    let initialization_seconds=init.elapsed().as_secs_f64();
    let mut records=vec![];let mut fingerprint=None;let mut file_sha=None;
    for trial in 0..3 {
        let mut methods:Vec<_>=counts.iter().enumerate().map(|(i,n)|(format!("cached{n}"),i)).collect();
        methods.push((format!("parallel{}",counts.last().unwrap()),pools.len()-1));
        methods.push(("serial".to_owned(),0));
        if trial%2!=0{methods.reverse();}
        for (method,pool_index) in methods {
            eprintln!("{}",json!({"event":"capture-bench-stage","stage":method,"trial":trial}));
            let pool=&pools[pool_index];
            let (source,seconds,cpu_seconds)=pool.install(||->Result<_,String>{
                let before=cpu()?;let clock=Instant::now();
                let f=if method=="serial"{FrozenPolicy::capture_resumed_serial_reference(&t,boundary,parent,&p,boundary)?}
                    else if method.starts_with("cached"){cache.capture(&t,boundary,parent,&p,boundary)?}
                    else{FrozenPolicy::capture_resumed(&t,boundary,parent,&p,boundary)?};
                Ok((f,clock.elapsed().as_secs_f64(),cpu()?-before))
            })?;
            if fingerprint.as_ref().is_some_and(|f|f!=source.fingerprint()){return Err("capture fingerprint differs".into());}
            fingerprint=Some(source.fingerprint().to_owned());
            let serialization_start=Instant::now();
            let metadata={
                let path=out.join(format!("{method}-{trial}.bin"));
                let meta=pool.install(||save_snapshot_new(&path,&source))?;
                if file_sha.as_ref().is_some_and(|hash|hash!=&meta.sha256){return Err("serialized snapshot differs".into());}
                file_sha=Some(meta.sha256.clone());Some(meta)
            };
            let snapshot_serialization_seconds=serialization_start.elapsed().as_secs_f64();
            let row=json!({"method":method,"trial":trial,"seconds":seconds,"process_cpu_seconds":cpu_seconds,
                "average_active_cores":cpu_seconds/seconds,"pool_workers":pool.current_num_threads(),
                "fingerprint":source.fingerprint(),"metadata":metadata,
                "snapshot_serialization_seconds":snapshot_serialization_seconds});
            println!("{row}");records.push(row);
            if method.starts_with("cached"){cache.recycle(source)?;}
        }
    }
    if sha(raw)?!=expected{return Err("benchmark mutated raw checkpoint".into());}
    let report=json!({"status":"passed","training_iterations":0,"boundary":boundary,"seed":p.seed,
        "manifest_sha256":sha(manifest)?,"raw_unchanged_sha256":expected,"fingerprints_identical":true,
        "serialized_snapshots_identical":true,"snapshot_sha256":file_sha,"records":records,
        "cache_initialization_seconds":initialization_seconds,
        "geometry":{"allocation_slots":allocation,"index_max_infosets":index,"index_capacity":t.store.index_capacity(),"infosets":t.store.infosets()}});
    let file=OpenOptions::new().write(true).create_new(true).open(out.join("result.json")).map_err(|e|e.to_string())?;
    serde_json::to_writer_pretty(&file,&report).map_err(|e|e.to_string())?;file.sync_all().map_err(|e|e.to_string())?;
    Ok(report)
}
fn main(){if let Err(error)=run(){eprintln!("{}",json!({"status":"failed","reason":error}));std::process::exit(1);}}
