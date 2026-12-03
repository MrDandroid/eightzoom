//! Independent full-hand evaluation of lazy preflop mean plus frozen legacy postflop.
use std::{collections::BTreeMap,fs::{File,OpenOptions},io::{BufWriter,Read,Write},path::{Path,PathBuf},sync::atomic::Ordering::Relaxed,time::Instant};
use serde_json::{json,Value};
use zoom8_average_v2::{lazy_average::LazyAverage,Profile};
use zoom8_mccfr::{game::{abstract_actions,Action,ActionList,BetSizing,Deal,GameConfig,HistKey,State,Street},sha_abstraction::tables::BucketTables,sha_cards::Rng,store::Store,synthetic::{action_uniform,mix,opponent_index,sample}};
const FIELDS:[&str;3]=["rank_price_tree","categorical_spend_budget","synthetic_stochastic_lag"];
fn sha(path:&Path)->Result<String,Box<dyn std::error::Error>>{let mut f=File::open(path)?;let mut h=ring::digest::Context::new(&ring::digest::SHA256);let mut bytes=[0;65536];loop{let n=f.read(&mut bytes)?;if n==0{break;}h.update(&bytes[..n]);}Ok(h.finish().as_ref().iter().map(|b|format!("{b:02x}")).collect())}
fn row(out:&mut BufWriter<File>,r:Value)->Result<(),Box<dyn std::error::Error>>{serde_json::to_writer(&mut *out,&r)?;out.write_all(b"\n")?;Ok(())}
fn validate_manifest(m:&Value)->Result<(),String>{
    validate_manifest_mode(m,false)
}
fn validate_manifest_mode(m:&Value,live:bool)->Result<(),String>{
    let boundary=m["completed_boundary"].as_u64().ok_or("manifest boundary")?;
    let snapshots=m["snapshots"].as_array().ok_or("snapshots")?;
    if m["format"]!="zoom8-lazy-growth-v1"||m["information_mode"]!="legacy"||m["snapshot_every"]!=1000
        ||!([10000,50000,100000,200000,300000,500000,1000000].contains(&boundary)||(live&&boundary>0&&boundary%1000==0))||snapshots.len()as u64*1000!=boundary
        ||snapshots.iter().enumerate().any(|(i,s)|s["boundary"].as_u64()!=Some((i as u64+1)*1000))
        ||m["post_model"]["verified_native_boundary"].as_u64()!=Some(boundary)||m["post_model"]["scope"]!="postflop only"
        ||m["profile"]["seed"]!=m["seed"] {return Err("growth manifest lineage invalid".into());}
    let proof=&m["raw_proofs"][boundary.to_string()];let hash=proof["sha256"].as_str().ok_or("raw hash")?;
    if proof["boundary"].as_u64()!=Some(boundary)||hash.len()!=64||!hash.bytes().all(|c|c.is_ascii_hexdigit()){return Err("raw proof missing".into());}Ok(())
}
fn bind(path:&Path,expected:&str,consumed:&mut BTreeMap<String,String>)->Result<(),Box<dyn std::error::Error>>{
    let digest=sha(path)?;if digest!=expected{return Err(format!("bound input mismatch: {}",path.display()).into());}
    consumed.insert(path.to_string_lossy().into_owned(),digest);Ok(())
}
fn post_choice(store:&Store,h:u64,b:u32,n:usize,u:f64)->Result<(usize,&'static str),String>{
    match store.lookup(h,b){
        None=>Ok(((u*n as f64)as usize,"missing_uniform")),
        Some(slot)=>{if slot.n_actions as usize!=n{return Err("post action shape mismatch".into());}
            let empty=store.regrets(slot).iter().all(|v|v.load(Relaxed)==0);
            let mut p=vec![0.;n];store.strategy(slot,&mut p);Ok((sample(&p,u),if empty{"empty_uniform"}else{"matched"}))}
    }
}
fn main()->Result<(),Box<dyn std::error::Error>>{
    let a:Vec<String>=std::env::args().collect();if a.len()<6{return Err("evaluate_growth MANIFEST BUCKETS CLUSTERS SEED OUT [--passthrough|--roots-only|--export-post-average] [--live-checkpoint]".into());}
    let passthrough=a.iter().skip(6).any(|s|s=="--passthrough");let roots=a.iter().skip(6).any(|s|s=="--roots-only");
    let live=a.iter().skip(6).any(|s|s=="--live-checkpoint");
    let export = a.iter().skip(6).any(|s|s=="--export-post-average");
    if export && (roots || passthrough) {return Err("conflicting evaluation modes".into());}
    if a.iter().skip(6).any(|s|s!="--passthrough"&&s!="--roots-only"&&s!="--live-checkpoint"&&s!="--export-post-average"){return Err("unknown option".into());}
    let manifest_path=Path::new(&a[1]);let manifest:Value=serde_json::from_reader(File::open(manifest_path)?)?;
    if live{validate_manifest_mode(&manifest,true)?}else{validate_manifest(&manifest)?;}
    let game:GameConfig=serde_json::from_value(manifest["game"].clone())?;game.validate()?;
    let sizing:BetSizing=serde_json::from_value(manifest["sizing"].clone())?;let profile:Profile=serde_json::from_value(manifest["profile"].clone())?;
    if game!=profile.game||sizing!=profile.sizing||game.bb!=200||game.cap_bb!=10{return Err("manifest profile/rules mismatch".into());}
    let paths:Vec<PathBuf>=if manifest.get("storage_archive").is_some(){vec![]}else{manifest["snapshots"].as_array().ok_or("snapshot list")?.iter().map(|r|r["path"].as_str().map(PathBuf::from).ok_or("snapshot path")).collect::<Result<_,_>>()?};
    // Keep this generation readable through the final hash check while live training rotates.
    let _generation_lease = if manifest["post_model"]["storage"]=="derive-from-raw-and-sums-v1" {
        let key=manifest["completed_boundary"].to_string();
        let raw=Path::new(manifest["raw_proofs"][key]["path"].as_str().ok_or("raw path")?);
        let lease=File::open(raw.with_file_name("retention.lock"))?;
        lease.lock_shared()?;
        Some(lease)
    } else { None };
    let mut consumed=BTreeMap::from([(a[1].clone(),sha(manifest_path)?)]);
    for name in ["meta.txt","flop.u16","turn.u16","river.u16"]{
        bind(&Path::new(&a[2]).join(name),manifest["bucket_sha256"][name].as_str().ok_or("bucket hash missing")?,&mut consumed)?;
    }
    for proof in manifest["raw_proofs"].as_object().ok_or("raw proofs")?.values(){
        let expected=proof["sha256"].as_str().ok_or("raw proof SHA")?;
        bind(Path::new(proof["path"].as_str().ok_or("raw proof path")?),expected,&mut consumed)?;

    }
    for (p,r) in paths.iter().zip(manifest["snapshots"].as_array().unwrap()){
        if manifest.get("storage_archive").is_some(){continue;}
        let digest=sha(p)?;if Some(digest.as_str())!=r["sha256"].as_str(){return Err("snapshot SHA mismatch".into());}consumed.insert(p.to_string_lossy().into_owned(),digest);
    }
    let lazy=if let Some(a)=manifest.get("storage_archive"){
        let path=Path::new(a["path"].as_str().ok_or("archive path")?);
        bind(path,a["sha256"].as_str().ok_or("archive SHA")?,&mut consumed)?;
        let hashes=manifest["snapshots"].as_array().unwrap().iter().map(|s|s["sha256"].as_str().map(str::to_owned).ok_or("snapshot SHA")).collect::<Result<Vec<_>,_>>()?;
        LazyAverage::load_bound_history(path,a["sha256"].as_str().ok_or("history SHA")?,a["format"].as_str().ok_or("history format")?,&profile,&hashes,6*1024*1024*1024,zoom8_average_v2::lazy_average::disk_history::CACHE_BYTES)?
    }else{LazyAverage::load(&paths,&profile,6*1024*1024*1024)?};
    for(path,digest)in lazy.history_dependencies(){consumed.insert(path.to_string_lossy().into_owned(),digest);}
    let tables=BucketTables::load(Path::new(&a[2]))?;
    let store = if manifest["post_model"]["storage"]=="derive-from-raw-and-sums-v1" {
        let boundary=manifest["completed_boundary"].as_u64().ok_or("boundary")?;
        let raw=manifest["raw_proofs"][boundary.to_string()]["path"].as_str().ok_or("raw path")?;
        let sums=Path::new(manifest["post_sums"]["path"].as_str().ok_or("sums path")?);
        bind(sums,manifest["post_sums"]["sha256"].as_str().ok_or("sums SHA")?,&mut consumed)?;
        if zoom8_mccfr::wide_snapshot::snapshot_count(sums)? as u64 != boundary/10000 {return Err("snapshot count mismatch".into());}
        let store=zoom8_mccfr::io::load(Path::new(raw),0,0)?;
        zoom8_mccfr::wide_snapshot::export_average_in_place(&store,Some(sums))?;
        store
    } else {
        let post=manifest["post_model"]["path"].as_str().ok_or("proved post-model path required")?;
        let digest=sha(Path::new(post))?;if Some(digest.as_str())!=manifest["post_model"]["sha256"].as_str(){return Err("post model hash mismatch".into());}consumed.insert(post.into(),digest);
        let sidecar=format!("{post}.meta.json");let meta:Value=serde_json::from_reader(File::open(&sidecar)?)?;
        let boundary=manifest["completed_boundary"].as_u64().unwrap();
        if meta["iteration"]!=manifest["completed_boundary"]||meta["checkpoint_sha256"]!=manifest["raw_proofs"][boundary.to_string()]["sha256"]
            ||meta["model_sha256"]!=manifest["post_model"]["sha256"]||meta["config_sha256"]!=manifest["native_config_sha256"]
            ||meta["snapshot_count"].as_u64()!=Some(boundary/10000)||meta["information_mode"].as_str().unwrap_or("legacy")!="legacy" {return Err("post sidecar does not bind proved legacy native boundary".into());}
        consumed.insert(sidecar.clone(),sha(Path::new(&sidecar))?);
        zoom8_mccfr::io::load(Path::new(post),0,0)?
    };
    if export {
        // A new directory keeps both the binary and the writer's .tmp away from existing files.
        let dest = Path::new(&a[5]);
        std::fs::create_dir(dest)?;
        zoom8_mccfr::io::save(&store,&dest.join("average.bin"))?;
        return Ok(());
    }
    let mut out=BufWriter::new(OpenOptions::new().write(true).create_new(true).open(&a[5])?);
    if roots{
        let actor=State::new(&game).to_act().unwrap();
        for bucket in 0..169u8{let q=lazy.query(&[],actor,bucket)?;row(&mut out,json!({"bucket":bucket,"query":q}))?;}
        out.flush()?;out.get_ref().sync_all()?;return Ok(());
    }
    let clusters:u64=a[3].parse()?;let seed:u64=a[4].parse()?;if clusters==0{return Err("positive cluster count".into());}
    row(&mut out,json!({"type":"protocol","version":"zoom8-growth-mean-eval-v1","deck_seed":seed,"clusters_per_field":clusters,"fields":3,"hero_rotations":8,"arm":a[1],"passthrough":passthrough,"live_checkpoint_engineering_mode":live,"consumed_sha256":consumed,
        "game":game,"sizing":sizing,"scope":"deterministic own-reach mean of selected frozen f32 preflop policies; native frozen postflop mean; menu-restricted synthetic stress test; no Teacher or human claim"}))?;
    let mut counts=[[0u64;4];4];let mut latency=Vec::new();let mut low_reach=0u64;let start=Instant::now();
    for field in 0..3{for cluster in 0..clusters{
        let deal=Deal::random(&mut Rng::new(mix(seed^mix(cluster))));let mut returns=[0i64;8];let mut rakes=[0u64;8];
        for hero in 0..8{
            let mut state=State::from_deal(&game,&deal);let mut hist=HistKey::new();let mut path=Vec::new();let mut ordinals=[[0u64;4];8];let mut steps=0;
            while !state.is_terminal(){steps+=1;if steps>4096{return Err("hand length limit".into());}
                let actor=state.to_act().ok_or("actor")?;let street=state.street().idx();let u=action_uniform(seed,cluster,field,hero,actor,street,ordinals[actor][street]);ordinals[actor][street]+=1;
                let mut menu=ActionList::new();abstract_actions(&state,&sizing,&mut menu);let n=menu.len();if n==0{return Err("empty menu".into());}
                let index=if actor!=hero{opponent_index(field,&state,menu.as_slice(),u)}else{
                    let t=Instant::now();let bucket=tables.bucket(state.hand().hole(hero),state.hand().board());counts[street][0]+=1;
                    let (index,source)=if state.street()==Street::Preflop&&!passthrough{
                        let q=lazy.query(&path,hero,u8::try_from(bucket)?)?;
                        if q.probabilities.len()!=n{return Err("lazy shape mismatch".into());}
                        if !q.own_reach_sum.is_finite()||q.own_reach_sum<=0.{low_reach+=1;}
                        let p:Vec<f32>=q.probabilities.iter().map(|&v|v as f32).collect();
                        if p.iter().any(|&v|!v.is_finite()||v<0.)||(p.iter().sum::<f32>()-1.).abs()>1e-5{return Err("lazy probabilities invalid".into());}
                        (sample(&p,u),if q.informed_weight_sum>0.&&q.own_reach_sum>0.{"matched"}else{"empty_uniform"})
                    }else{post_choice(&store,hist.key(),bucket,n,u)?};
                    let category=match source{"matched"=>1,"empty_uniform"=>2,_=>3};counts[street][category]+=1;latency.push(t.elapsed().as_nanos()as u64);index
                };
                if index>=n{return Err("action index out of range".into());}let action=menu.get(index);
                let legal=match action{Action::Fold=>state.hand().to_call()>0,Action::CheckCall=>true,Action::RaiseTo(to)=>state.hand().raise_bounds().is_some_and(|(lo,hi)|to>=lo&&to<=hi)};
                if !legal{return Err("illegal action".into());}state.apply(action);hist=hist.pushed(index);path.push(index);
            }
            let payoffs=state.payoffs(&deal);let rake=state.hand().rake_chips();if payoffs.iter().sum::<i64>()!=-(rake as i64){return Err("settlement conservation failure".into());}returns[hero]=payoffs[hero];rakes[hero]=rake;
        }
        row(&mut out,json!({"type":"cluster","arm":a[1],"field":FIELDS[field],"cluster":cluster,"returns_ticks":returns,"returns_original_bb":returns.map(|r|r as f64/200.),"rake_ticks":rakes,"complete_hands":8,"illegal_count":0,"conservation_failures":0}))?;
    }out.flush()?;}
    latency.sort_unstable();let q=|p:f64|latency.get((latency.len().saturating_sub(1)as f64*p)as usize).copied().unwrap_or(0);
    row(&mut out,json!({"type":"summary","arm":a[1],"complete_hands":clusters*24,"counts":counts,"counter_order":["decisions","informed_or_matched","empty_uniform","missing_uniform"],"low_reach":low_reach,"seconds":start.elapsed().as_secs_f64(),"query_latency_ns":{"p50":q(0.5),"p95":q(0.95),"p99":q(0.99),"max":latency.last()},"illegal_count":0,"conservation_failures":0}))?;
    for (path,digest) in &consumed{if sha(Path::new(path))?!=*digest{return Err("consumed model changed during evaluation".into());}}
    row(&mut out,json!({"type":"model_integrity","arm":a[1],"unchanged_after_evaluation":true,"consumed_sha256":consumed}))?;
    out.flush()?;out.get_ref().sync_all()?;Ok(())
}
#[cfg(test)]mod tests{use super::*;#[test]fn frozen_post_lookup_missing_uses_uniform(){let s=Store::new(64);assert_eq!(post_choice(&s,1,1,3,0.8).unwrap(),(2,"missing_uniform"));}
#[test]fn existing_export_shape_error_is_fatal(){let s=Store::new(64);s.infoset(1,1,2,169,true);assert!(post_choice(&s,1,1,3,0.5).is_err());}
#[test]fn manifest_rejects_unproved_or_cross_boundary_post_reuse(){
    let hash="a".repeat(64);
    let valid=json!({"format":"zoom8-lazy-growth-v1","information_mode":"legacy","completed_boundary":10000,"snapshot_every":1000,"seed":11,"profile":{"seed":11},
        "snapshots":(1..=10).map(|i|json!({"boundary":i*1000})).collect::<Vec<_>>(),
        "post_model":{"verified_native_boundary":10000,"scope":"postflop only"},
        "raw_proofs":{"10000":{"boundary":10000,"matched":true,"sha256":hash,"reference_sha256":hash}}});
    assert!(validate_manifest(&valid).is_ok());
    for (field,value) in [("completed_boundary",json!(50000)),("format",json!("other")),("information_mode",json!("public_state_v1"))]{let mut m=valid.clone();m[field]=value;assert!(validate_manifest(&m).is_err());}
    let mut m=valid.clone();m["profile"]["seed"]=json!(22);assert!(validate_manifest(&m).is_err());
    let mut m=valid.clone();m["post_model"]["verified_native_boundary"]=json!(50000);assert!(validate_manifest(&m).is_err());
}
#[test]fn changed_bound_input_is_rejected(){
    let dir=Path::new("E:/eightzoom/outputs/zoom8-test-temp");std::fs::create_dir_all(dir).unwrap();
    let p=dir.join(format!("zoom8-growth-bound-{}.bin",std::process::id()));
    std::fs::write(&p,b"original table").unwrap();let expected=sha(&p).unwrap();let mut receipt=BTreeMap::new();
    assert!(bind(&p,&expected,&mut receipt).is_ok());std::fs::write(&p,b"different table").unwrap();
    assert!(bind(&p,&expected,&mut receipt).is_err());std::fs::remove_file(p).unwrap();
}
#[test]fn enlarged_growth_boundaries_require_complete_snapshot_lineage(){
    for boundary in [300000u64,500000,1000000]{
        let mut m=json!({"format":"zoom8-lazy-growth-v1","information_mode":"legacy","completed_boundary":boundary,"snapshot_every":1000,"seed":11,"profile":{"seed":11},
            "snapshots":(1..=boundary/1000).map(|i|json!({"boundary":i*1000})).collect::<Vec<_>>(),
            "post_model":{"verified_native_boundary":boundary,"scope":"postflop only"},
            "raw_proofs":{boundary.to_string():{"boundary":boundary,"sha256":"a".repeat(64)}}});
        assert!(validate_manifest(&m).is_ok());
        m["snapshots"].as_array_mut().unwrap().pop();
        assert!(validate_manifest(&m).is_err());
    }
}
#[test]fn live_checkpoint_smoke_does_not_expand_frozen_acceptance_by_default(){
    let m=json!({"format":"zoom8-lazy-growth-v1","information_mode":"legacy","completed_boundary":2000,"snapshot_every":1000,"seed":11,"profile":{"seed":11},"snapshots":[{"boundary":1000},{"boundary":2000}],"post_model":{"verified_native_boundary":2000,"scope":"postflop only"},"raw_proofs":{"2000":{"boundary":2000,"sha256":"a".repeat(64)}}});
    assert!(validate_manifest(&m).is_err());assert!(validate_manifest_mode(&m,true).is_ok());
    let mut bad=m;bad["snapshots"].as_array_mut().unwrap().pop();assert!(validate_manifest_mode(&bad,true).is_err());
}
}
