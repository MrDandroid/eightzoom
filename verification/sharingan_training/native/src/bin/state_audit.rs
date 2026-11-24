//! Diagnostics call the unchanged upstream trainer, checkpoint and snapshot APIs.
use std::{path::Path,sync::{Arc,atomic::Ordering::Relaxed}};
use blueprint::{io,store::Store,trainer::Trainer};
use pluribus::{TableBucketer,scaled_schedule,sizing};
use serde_json::json;

fn equal(a:&Store,b:&Store)->bool{
    if a.infosets()!=b.infosets()||a.used_slots()!=b.used_slots(){return false;}
    let mut x=a.entries();let mut y=b.entries();x.sort_unstable_by_key(|e|e.0);y.sort_unstable_by_key(|e|e.0);
    x==y&&a.raw(0,a.used_slots()as usize).iter().zip(b.raw(0,b.used_slots()as usize)).all(|(x,y)|x.load(Relaxed)==y.load(Relaxed))
}

fn main(){
    let args:Vec<String>=std::env::args().skip(1).collect();
    if args.first().map(String::as_str)==Some("compact"){
        let c=blueprint::compact::Compact::open(Path::new(&args[1])).unwrap();let store=io::load(Path::new(&args[2]),0,0).unwrap();let mut entries=store.entries();entries.sort_unstable_by_key(|e|e.0);assert_eq!(c.len(),entries.len());let mut error=0f64;
        for j in 0..4096{let i=j*(c.len()-1)/4095;let key=c.key_at(i);assert_eq!(c.find(key),Some(i));let at=entries.binary_search_by_key(&key,|e|e.0).unwrap();let slot=entries[at].1;let q=c.entry(i);assert_eq!(q.len(),slot.n_actions as usize);assert_eq!(q.iter().map(|x|*x as u64).sum::<u64>(),255);let mut p=[0f32;24];store.strategy(slot,&mut p[..q.len()]);for a in 0..q.len(){error=error.max((q[a]as f64/255.-p[a]as f64).abs());}}
        assert!(error<=1./255.+1e-6);println!("{}",json!({"infosets":c.len(),"sampled_native_records":4096,"maximum_probability_quantization_error":error,"native_find_entry_consistent":true,"no_dropped_infosets":c.info().dropped==0}));return;
    }
    if args.first().map(String::as_str)==Some("resume"){
        let bucket=TableBucketer(abstraction::tables::BucketTables::load(Path::new(&args[1])).unwrap());
        let pool=rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        pool.install(||{
            let make=||{let mut t=Trainer::new(nlhe::GameConfig::new(6),sizing("medium"),scaled_schedule(20000),&bucket,0,777);t.store=Arc::new(Store::with_index(20_000_000,4_000_000));t};
            let whole=make();whole.run(0,10002,|_,_,_|{});assert!(!whole.store.is_full());
            let mut split=make();split.run(0,10001,|_,_,_|{});io::save(&split.store,Path::new(&args[2])).unwrap();
            split.store=Arc::new(io::load(Path::new(&args[2]),20_000_000,4_000_000).unwrap());
            split.run(10001,10002,|_,_,_|{});assert!(!split.store.is_full());
            let same=equal(&whole.store,&split.store);assert!(same,"checkpoint continuation mismatch");
            println!("{}",json!({"single_thread_exact_resume":same,"seed":777,"continuous_iterations":10002,"split_at":10001,"preflop_phi_update_included":true,"infosets":whole.store.infosets(),"slots":whole.store.used_slots(),"extra_diagnostic_traversals":20004*6}));
        });return;
    }
    assert!(args.len()==2,"CHECKPOINT ROUNDTRIP");
    let source=io::load(Path::new(&args[0]),0,0).unwrap();
    let(mut pos,mut neg,mut zero,mut nonuniform,mut phi_sum,mut phi_infosets)=(0u64,0u64,0u64,0u64,0i64,0u64);
    for(_,s)in source.entries(){
        let mut p=[0f32;24];source.strategy(s,&mut p[..s.n_actions as usize]);
        assert!((p[..s.n_actions as usize].iter().sum::<f32>()-1.).abs()<1e-5);
        if p[..s.n_actions as usize].iter().any(|x|(*x-1./s.n_actions as f32).abs()>1e-4){nonuniform+=1;}
        for x in source.regrets(s){let x=x.load(Relaxed);if x>0{pos+=1;}else if x<0{neg+=1;}else{zero+=1;}}
        if s.with_avg{let mass=source.avg(s).iter().map(|x|x.load(Relaxed)as i64).sum::<i64>();phi_sum+=mass;if mass>0{phi_infosets+=1;}}
    }
    io::save(&source,Path::new(&args[1])).unwrap();let restored=io::load(Path::new(&args[1]),0,0).unwrap();assert!(equal(&source,&restored));
    println!("{}",json!({"infosets":source.infosets(),"slots":source.used_slots(),"regret_positive":pos,"regret_negative":neg,"regret_zero":zero,"nonuniform_infosets":nonuniform,"phi_sum":phi_sum,"phi_positive_infosets":phi_infosets,"semantic_roundtrip_equal":true}));
}
