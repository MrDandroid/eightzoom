//! Read-only actual candidate inference audit. Set ZOOM8_ACTUAL_QUERY_ROOT to
//! the completed campaign root; absent env explicitly skips this optional audit.
use std::{collections::{HashMap, HashSet}, fs::File, io::{BufReader, Read, Seek, SeekFrom}, path::Path, sync::atomic::Ordering::Relaxed};
use serde_json::{json,Value};
use zoom8_mccfr::io;

fn u64le(bytes:&[u8])->u64 {u64::from_le_bytes(bytes.try_into().unwrap())}
fn key(h:u64,b:u32)->u64 {
    let mul=|x:u64,y:u64|(u128::from(x)*u128::from(y))as u64;
    let x=h^mul(u64::from(b)+1,0x9E3779B97F4A7C15);
    let x=mul(x^(x>>30),0xBF58476D1CE4E5B9);
    let x=mul(x^(x>>27),0x94D049BB133111EB);(x^(x>>31))|1
}
fn sha(path:&Path)->String {
    let mut context=ring::digest::Context::new(&ring::digest::SHA256);
    let mut file=File::open(path).unwrap();let mut buf=vec![0;1<<20];
    loop {let n=file.read(&mut buf).unwrap();if n==0{break;}context.update(&buf[..n]);}
    context.finish().as_ref().iter().map(|b|format!("{b:02x}")).collect()
}
#[derive(Debug)]
struct Row {offset:u64,n:usize,avg:bool,regrets:Vec<i32>,phi:Vec<i32>}

#[test]
fn actual_six_candidate_exports_match_independent_plbp4_visible_queries() {
    let Some(root)=std::env::var_os("ZOOM8_ACTUAL_QUERY_ROOT") else {
        println!("SKIPPED optional actual trained export audit: set ZOOM8_ACTUAL_QUERY_ROOT to completed campaign root");return;
    };
    rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap().install(|| {
        let root=Path::new(&root);let trace_path=root.join("state-rake10-trace.json");
        let traces:Vec<Value>=serde_json::from_reader(File::open(&trace_path).unwrap()).unwrap();assert_eq!(traces.len(),279);
        let keys:HashSet<u64>=traces.iter().map(|q|{
            let h=q["history_key"].as_u64().unwrap();let b=q["bucket"].as_u64().unwrap()as u32;
            let expected=key(h,b);assert_eq!(expected,q["infoset_key"].as_u64().unwrap());expected
        }).collect();
        let mut models=Vec::new();let mut query_records=Vec::new();let mut total_hits=0;
        for workers in [1,8] {for seed in [11,22,33] {
            let boundary=if workers==1{10000}else{1000};
            let relative=format!("runs/seed{seed}-workers{workers}-slots24/checkpoint-{boundary}/average.bin");
            let path=root.join(&relative);let before=sha(&path);
            // Independent binary decoder: stream index, retain only target rows,
            // and seek arena bytes directly. Never materialize the full file.
            let mut file=BufReader::with_capacity(1<<20,File::open(&path).unwrap());
            let mut header=[0;24];file.read_exact(&mut header).unwrap();assert_eq!(&header[..8],b"PLBP4\0\0\0");
            let count=u64le(&header[8..16]);let slots=u64le(&header[16..24]);let base=24+18*count;
            assert_eq!(file.get_ref().metadata().unwrap().len(),base+4*slots);
            // Actual geometry plus conservative loader transient allowance below2GiB.
            let estimated_bytes=(count*5/4+32)*16+slots*4+128*1024*1024;
            assert!(estimated_bytes<2*1024*1024*1024,"native inference load estimate exceeds2GiB");
            let mut rows=HashMap::new();let mut record=[0;18];
            for _ in 0..count {
                file.read_exact(&mut record).unwrap();let k=u64le(&record[..8]);
                let offset=u64le(&record[8..16]);let n=record[16]as usize;let avg=record[17];
                assert!(n>0&&n<=24&&avg<=1);assert!(offset+n as u64*(1+u64::from(avg))<=slots);
                if keys.contains(&k){assert!(rows.insert(k,Row{offset,n,avg:avg==1,regrets:vec![],phi:vec![]}).is_none());}
            }
            for row in rows.values_mut(){
                file.seek(SeekFrom::Start(base+4*row.offset)).unwrap();
                let mut bytes=vec![0;4*row.n*if row.avg{2}else{1}];file.read_exact(&mut bytes).unwrap();
                let ints:Vec<i32>=bytes.chunks_exact(4).map(|c|i32::from_le_bytes(c.try_into().unwrap())).collect();
                row.regrets=ints[..row.n].to_vec();if row.avg{row.phi=ints[row.n..].to_vec();}
            }
            drop(file);
            let native=io::load(&path,0,0).unwrap();let mut coverage=[[0usize;4];4];
            // Perstreet counters: matched/nonzero/empty/missing. Empty and missing
            // uniform are explicit unsupported-policy cases, not learned evidence.
            for (query_index,q) in traces.iter().enumerate(){
                let h=q["history_key"].as_u64().unwrap();let b=q["bucket"].as_u64().unwrap()as u32;
                let s=q["street"].as_u64().unwrap()as usize;let k=key(h,b);
                let n=q["exported_weights_reference"].as_array().unwrap().len();
                let mut actual=vec![1./n as f32;n];let mut expected=vec![1./n as f64;n];
                let mut weights=Vec::new();let source;
                match rows.get(&k){
                    None=>{assert!(native.lookup(h,b).is_none());coverage[s][3]+=1;source="missing_uniform";}
                    Some(row)=>{
                        let slot=native.lookup(h,b).expect("independent file index hit missing natively");assert_eq!(row.n,n);
                        assert_eq!((slot.offset,slot.n_actions as usize,slot.with_avg),(row.offset,row.n,row.avg));
                        assert_eq!(native.regrets(slot).iter().map(|x|x.load(Relaxed)).collect::<Vec<_>>(),row.regrets);
                        if row.avg{assert_eq!(native.avg(slot).iter().map(|x|x.load(Relaxed)).collect::<Vec<_>>(),row.phi);}
                        native.average(slot,&mut actual);coverage[s][0]+=1;total_hits+=1;
                        let phi_total=row.phi.iter().map(|&v|i64::from(v)).sum::<i64>();
                        weights=if row.avg&&phi_total>0 {row.phi.clone()}else{row.regrets.iter().map(|&v|v.max(0)).collect()};
                        let sum=weights.iter().map(|&v|i64::from(v)).sum::<i64>();
                        assert!(weights.iter().all(|&v|v>=0));
                        if sum>0 {coverage[s][1]+=1;source=if row.avg&&phi_total>0{"matched_phi_nonzero"}else{"matched_export_weights_nonzero"};expected=weights.iter().map(|&v|v as f64/sum as f64).collect();}
                        else {coverage[s][2]+=1;source="matched_empty_uniform";}
                    }
                }
                assert_eq!(actual.len(),n);assert!(actual.iter().all(|&v|v.is_finite()&&(0.0..=1.0).contains(&v)));
                assert!((actual.iter().map(|&p|p as f64).sum::<f64>()-1.).abs()<2e-6);
                for (&a,&e) in actual.iter().zip(&expected){assert!((f64::from(a)-e).abs()<2e-6);}
                query_records.push(json!({"model":relative,"query_index":query_index,"street":s,"actor":q["actor"],"hole":q["hole"],"board":q["board"],"history_key":h,"bucket":b,"infoset_key":k,"ordered_menu":q["ordered_menu"],"n_actions":n,"source":source,"effective_weights":weights,"independent_probabilities":expected,"native_probabilities":actual}));
            }
            drop(native);let after=sha(&path);assert_eq!(before,after,"read-only model changed");
            let report=json!({"model":relative,"seed":seed,"workers":workers,"boundary":boundary,"model_sha256_before":before,"model_sha256_after":after,"file_infosets":count,"file_slots":slots,"estimated_load_bytes_with_transient":estimated_bytes,"street_order":["preflop","flop","turn","river"],"counter_order":["matched","nonzero","empty","missing"],"coverage":coverage});
            println!("{report}");models.push(report);
        }}
        let report=json!({"status":"PASS","models":models,"queries_per_model":traces.len(),"total_queries":traces.len()*6,"total_hits":total_hits,"trace_source":trace_path,"trace_sha256":sha(&trace_path),"independent_checks":["history/bucket key arithmetic","streamed PLBP4 header/index/arena decoding","arena bounds and exact file length","positive effective weights normalization or explicit uniform","SHA256 unchanged before/after"],"scope":"Actual trained corrected PLBP4 exports queried with279 legal real200-bucket visible-state traces. Ordered menus and their legal-action count come from separately verified current-profile trace; zero phi correctly falls back to exported regret weights. Missing/empty uniform is not learned support. One native model loaded at a time.","limitations":"No new training, no teacher or hidden/future-card query input, no Nash/convergence/strength claim. Native loader and independent file parser share the documented PLBP4 format; menu legality depends on preceding visible-state oracle."});
        std::fs::write(root.join("actual-query-summary.json"),serde_json::to_vec_pretty(&report).unwrap()).unwrap();
        std::fs::write(root.join("actual-query-trace.json"),serde_json::to_vec_pretty(&query_records).unwrap()).unwrap();
        println!("actual trained exports total queries={} hits={total_hits}; missing explicitly uniform",traces.len()*6);
    });
}
