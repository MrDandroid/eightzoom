//! Read-only capacity acceptance; deliberately contains no Trainer::run call.
mod warmup;
mod scale_memory;
use std::{fs::{File,OpenOptions},io::{BufRead,BufReader,Read,Write},path::Path,sync::atomic::Ordering::Relaxed,time::Instant};
use serde_json::{json,Value};
use zoom8_mccfr::{io,store::Store,trainer::{Trainer,Schedule},wide_snapshot::ResidentSnapshots};
use zoom8_average_v2::{Profile,FrozenPolicy,lazy_average::temporal::{Archive,Builder}};
fn sha(path:&Path)->Result<String,Box<dyn std::error::Error>>{let mut f=File::open(path)?;let mut h=ring::digest::Context::new(&ring::digest::SHA256);let mut b=[0;65536];loop{let n=f.read(&mut b)?;if n==0{break}h.update(&b[..n]);}Ok(h.finish().as_ref().iter().map(|b|format!("{b:02x}")).collect())}
fn canonical(s:&Store)->String{
    let mut entries:Vec<_>=(0..s.table_len()).filter_map(|i|s.entry_at(i)).collect();entries.sort_unstable_by_key(|e|e.0);
    let mut h=ring::digest::Context::new(&ring::digest::SHA256);h.update(&(entries.len()as u64).to_le_bytes());h.update(&s.used_slots().to_le_bytes());
    for(k,v)in entries{h.update(&k.to_le_bytes());h.update(&v.offset.to_le_bytes());h.update(&[v.n_actions,u8::from(v.with_avg)]);}
    for lo in(0..s.used_slots()as usize).step_by(65536){let hi=(lo+65536).min(s.used_slots()as usize);let mut b=Vec::with_capacity((hi-lo)*4);for x in s.raw(lo as u64,hi-lo){b.extend(x.load(Relaxed).to_le_bytes())}h.update(&b);}
    h.finish().as_ref().iter().map(|b|format!("{b:02x}")).collect()
}
struct Probe{h:u64,b:u32,n:usize,expected:Vec<u32>}
fn queries(s:&Store,probes:&[Probe],mean:bool,expected:bool)->Result<Vec<Vec<u32>>,String>{
    probes.iter().map(|p|{
        let mut out=vec![1./p.n as f32;p.n];
        if let Some(slot)=s.lookup(p.h,p.b){if slot.n_actions as usize!=p.n{return Err("probe action shape changed".into())}if mean{s.average(slot,&mut out)}else{s.strategy(slot,&mut out)}}
        if out.iter().any(|v|!v.is_finite()||*v<0.)||(out.iter().sum::<f32>()-1.).abs()>1e-5{return Err("invalid query probabilities".into())}
        let bits=out.iter().map(|v|v.to_bits()).collect::<Vec<_>>();if expected&&bits!=p.expected{return Err("frozen public-state output differs".into())}Ok(bits)
    }).collect()
}
fn probes(path:&Path,model:&str)->Result<Vec<Probe>,Box<dyn std::error::Error>>{
    let mut out=Vec::new();for line in BufReader::new(File::open(path)?).lines(){let r:Value=serde_json::from_str(&line?)?;
        if r["type"]!="query"||r["model"]!=model||r["street"].as_u64().unwrap_or(0)==0{continue}
        let n=r["menu"].as_array().ok_or("probe menu")?.len();if n==0{return Err("empty probe menu".into())}
        out.push(Probe{h:r["query_history"].as_u64().ok_or("history")?,b:r["bucket"].as_u64().ok_or("bucket")?as u32,n,
            expected:r["probabilities"].as_array().ok_or("probe probabilities")?.iter().map(|x|x.as_f64().map(|x|(x as f32).to_bits()).ok_or("probability")).collect::<Result<_,_>>()?});
    }if out.is_empty(){return Err("no matching frozen postflop probes".into())}Ok(out)
}
fn admitted(slots:usize)->bool{[1<<28,1<<29].contains(&slots)}
fn geometry(path:&Path,slots:usize,saved:Option<&Path>,probes:&[Probe],mean:bool)->Result<Value,Box<dyn std::error::Error>>{
    if !admitted(slots){return Err("unadmitted readonly geometry".into())}
    scale_memory::check(slots,scale_memory::available_bytes()?)?;
    let original=sha(path)?;let start=Instant::now();let base=io::load_with_fixed_geometry(path,1<<28,1<<27)?;
    let control=canonical(&base);let reference=queries(&base,probes,mean,mean)?;let infosets=base.infosets();let used=base.used_slots();drop(base);
    let big=io::load_with_fixed_geometry(path,slots,slots/2)?;let migrated=canonical(&big);let after=queries(&big,probes,mean,mean)?;
    if control!=migrated||reference!=after{return Err("geometry changed semantic state or query bits".into())}
    let mut result=json!({"status":"passed","mode":if mean{"mean"}else{"raw"},"slots":slots,"source_sha256":original,"canonical_source_sha256":control,
        "canonical_migrated_sha256":migrated,"infosets":infosets,"used_slots":used,"index_capacity":big.index_capacity(),
        "visible_postflop_probes":probes.len(),"query_probability_bits_identical":true,"traversals":0});
    if let Some(saved)=saved{
        if saved.exists(){return Err("saved copy exists".into())}io::save(&big,saved)?;drop(big);
        let copy=io::load_with_fixed_geometry(saved,slots,slots/2)?;let reloaded=canonical(&copy);
        if reloaded!=control||queries(&copy,probes,mean,mean)?!=reference{return Err("saved/reloaded state changed".into())}
        result["reloaded_canonical_sha256"]=json!(reloaded);result["saved_sha256"]=json!(sha(saved)?);
    }else{drop(big)}
    if sha(path)?!=original{return Err("source file changed".into())}result["seconds"]=json!(start.elapsed().as_secs_f64());Ok(result)
}
fn live(manifest:&Path,buckets:&Path,slots:usize)->Result<Value,Box<dyn std::error::Error>>{
    if slots!=1<<29{return Err("live restore restricted to tested geometry".into())}scale_memory::check(slots,scale_memory::available_bytes()?)?;
    let m:Value=serde_json::from_reader(File::open(manifest)?)?;if m["completed_boundary"]!=500000{return Err("requires frozen500k".into())}
    let profile:Profile=serde_json::from_value(m["profile"].clone())?;let original=sha(manifest)?;let start=Instant::now();
    for n in["meta.txt","flop.u16","turn.u16","river.u16"]{if sha(&buckets.join(n))?!=m["bucket_sha256"][n].as_str().ok_or("bucket SHA")?{return Err("bucket changed".into())}}
    for r in[&m["raw_proofs"]["500000"],&m["post_sums"],&m["storage_archive"]]{if sha(Path::new(r["path"].as_str().ok_or("path")?))?!=r["sha256"].as_str().ok_or("SHA")?{return Err("restore source changed".into())}}
    let tables=warmup::Tables(zoom8_mccfr::sha_abstraction::tables::BucketTables::load(buckets)?);
    let store=io::load_with_fixed_geometry(Path::new(m["raw_proofs"]["500000"]["path"].as_str().unwrap()),slots,slots/2)?;
    let sched=Schedule{discount_interval:1000,lcfr_until:10000,prune_after:5000,prune_prob:0.95,prune_threshold:-300_000_000,strategy_interval:1000,avg_after:10000};
    let mut t=Trainer::with_store(profile.game.clone(),profile.sizing.clone(),sched,&tables,store,profile.seed);
    t.batch_size=1000;t.atomic_regret_updates=true;t.snapshot_after=10000;t.snapshot_every=10000;
    let mut sums=ResidentSnapshots::load(&t.store,Some(Path::new(m["post_sums"]["path"].as_str().unwrap())))?;
    sums.reserve_arena(slots)?;
    let archive=Archive::load(Path::new(m["storage_archive"]["path"].as_str().unwrap()),&profile,4*1024*1024*1024)?;
    archive.verify_prefix(archive.frame_count())?;let builder=Builder::resume(&archive)?;
    let origin=profile.source_parent.split("|schedule=").next().ok_or("origin")?;
    let frozen=FrozenPolicy::capture_resumed(&t,500000,origin,&profile,500000)?;
    if sums.count()!=50||archive.frame_count()!=500||frozen.fingerprint()!=m["snapshots"][499]["source_fingerprint"].as_str().ok_or("frozen fingerprint")?{return Err("live restore policy/snapshot mismatch".into())}
    if t.iterations.load(Relaxed)!=0||t.nodes.load(Relaxed)!=0||t.regret_updates.iter().any(|x|x.load(Relaxed)!=0){return Err("unexpected learning updates in readonly check".into())}
    // Hold all simultaneously, including source archive and resumed builder.
    std::thread::sleep(std::time::Duration::from_secs(3));
    let row=json!({"status":"passed","slots":slots,"infosets":t.store.infosets(),"used_slots":t.store.used_slots(),"post_snapshots":sums.count(),
        "preflop_snapshots":archive.frame_count(),"archive":archive.report(),"frozen_policy_fingerprint":frozen.fingerprint(),"live_components_held_seconds":3,"snapshot_reserved_slots":sums.reserved_slots(),
        "iterations":0,"traversals":0,"regret_updates":0,"seconds":start.elapsed().as_secs_f64(),"source_manifest_sha256":original});
    drop(builder);drop(archive);drop(sums);drop(frozen);drop(t);drop(tables);
    if sha(manifest)?!=original{return Err("manifest changed".into())}Ok(row)
}
fn main()->Result<(),Box<dyn std::error::Error>>{
    let a:Vec<String>=std::env::args().collect();if a.len()!=8{return Err("capacity_verify raw|mean|live SOURCE SLOTS SAVE_OR_BUCKETS PROBE_FILE MODEL_FILTER REPORT".into())}
    let slots=a[3].parse()?;let out=Path::new(&a[7]);if out.exists(){return Err("report exists".into())}
    let pool=rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
    let result=pool.install(||->Result<Value,String>{
        if a[1]=="live"{live(Path::new(&a[2]),Path::new(&a[4]),slots).map_err(|e|e.to_string())}
        else if a[1]=="raw"||a[1]=="mean"{
            let p=probes(Path::new(&a[5]),&a[6]).map_err(|e|e.to_string())?;
            geometry(Path::new(&a[2]),slots,if a[4]=="-"{None}else{Some(Path::new(&a[4]))},&p,a[1]=="mean").map_err(|e|e.to_string())
        }else{Err("unknown readonly mode".into())}
    })?;
    let mut f=OpenOptions::new().write(true).create_new(true).open(out)?;serde_json::to_writer_pretty(&mut f,&result)?;f.write_all(b"\n")?;f.sync_all()?;Ok(())
}
#[cfg(test)]mod tests{
    use super::*;
    #[test]fn larger_geometry_keeps_every_value_and_query_bit(){
        let a=Store::new(256);let x=a.infoset(11,0,3,1,false);for(i,v)in[-2,6,2].iter().enumerate(){a.regrets(x)[i].store(*v,Relaxed)}
        let b=Store::new(512);let y=b.infoset(11,0,3,1,false);for(i,v)in[-2,6,2].iter().enumerate(){b.regrets(y)[i].store(*v,Relaxed)}
        let p=[Probe{h:11,b:0,n:3,expected:vec![]}];assert_eq!(canonical(&a),canonical(&b));assert_eq!(queries(&a,&p,false,false).unwrap(),queries(&b,&p,false,false).unwrap());
        b.regrets(y)[1].store(7,Relaxed);assert_ne!(canonical(&a),canonical(&b));assert_ne!(queries(&a,&p,false,false).unwrap(),queries(&b,&p,false,false).unwrap());
    }
    #[test]fn query_shape_or_frozen_probability_mismatch_is_fatal(){let s=Store::new(256);s.infoset(11,0,2,1,false);
        assert!(queries(&s,&[Probe{h:11,b:0,n:3,expected:vec![]}],false,false).is_err());
        assert!(queries(&s,&[Probe{h:12,b:0,n:2,expected:vec![0,0]}],true,true).is_err());}
    #[test]fn readonly_capacity_is_bounded(){assert!(admitted(1<<28));assert!(admitted(1<<29));assert!(!admitted(1<<30));}
}
