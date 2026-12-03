//! Diagnostic-only frozen-policy factorial replay. Never trains or publishes a policy.
use std::sync::atomic::Ordering::Relaxed;
use zoom8_mccfr::store::Store;
use serde_json::{json,Value};
use std::io::Write;
use zoom8_mccfr::{game::{State,BetSizing},synthetic::sample};
use std::{collections::BTreeMap,fs::{File,OpenOptions},io::{BufWriter,Read},path::Path,time::Instant};
use zoom8_average_v2::{lazy_average::LazyAverage,Profile};
use zoom8_mccfr::{game::{abstract_actions,Action,ActionList,Deal,GameConfig,HistKey,Street},sha_abstraction::tables::BucketTables,sha_cards::Rng,synthetic::{mix,action_uniform,opponent_index}};
type Error=Box<dyn std::error::Error>;
const FIELDS:[&str;3]=["rank_price_tree","categorical_spend_budget","synthetic_stochastic_lag"];
const FACTORS:[&str;3]=["preflop_late","old_informed_post_late","old_uninformed_post_late"];

fn post_action(distribution:&Distribution,u:f64)->usize{
    if distribution.support==Support::Missing{(u*distribution.probabilities.len()as f64)as usize}else{sample(&distribution.probabilities,u)}
}
fn visible_state(state:&State,hero:usize,sizing:&BetSizing)->Value{
    json!({"hero":hero,"hero_hole":state.hand().hole(hero),"board":state.hand().board(),
        "street":state.street().idx(),"to_act":state.to_act(),"pot_ticks":state.hand().pot(),"price_ticks":state.hand().to_call(),
        "contributed_ticks":(0..8).map(|i|state.contributed(i)).collect::<Vec<_>>(),
        "public_witness":zoom8_mccfr::public_state::witness(state,sizing)})
}
fn record_support(transitions:&mut[[u64;3];3],routing:&mut u64,early:&Distribution,late:&Distribution,u:f64){
    let index=|s:Support|match s{Support::Matched=>0,Support::Empty=>1,Support::Missing=>2};
    transitions[index(early.support)][index(late.support)]+=1;
    if early.support!=Support::Matched&&late.support!=Support::Matched&&post_action(early,u)!=post_action(late,u){*routing+=1;}
}

fn valid_sha(s:&Value)->bool{s.as_str().is_some_and(|v|v.len()==64&&v.bytes().all(|c|c.is_ascii_hexdigit()))}
fn validate_pair(early:&Value,late:&Value)->Result<(),String>{
    for(m,boundary)in [(early,500000u64),(late,1000000u64)]{
        let snapshots=m["snapshots"].as_array().ok_or("snapshot metadata missing")?;
        let game=&m["game"];
        if m["format"]!="zoom8-lazy-growth-v1"||m["information_mode"]!="legacy"||m["snapshot_every"]!=1000
            ||m["completed_boundary"].as_u64()!=Some(boundary)||snapshots.len()as u64*1000!=boundary
            ||snapshots.iter().enumerate().any(|(i,s)|s["boundary"].as_u64()!=Some((i as u64+1)*1000)||!valid_sha(&s["sha256"]))
            ||m["seed"]!=m["profile"]["seed"]||m["profile"]["game"]!=*game||m["profile"]["sizing"]!=m["sizing"]
            ||game["players"]!=8||game["sb"]!=100||game["bb"]!=200||game["cap_bb"]!=10||game["rake_bps"]!=500||game["rake_preflop"]!=false
            ||game["stacks"].as_array().is_none_or(|s|s.len()!=8||s.iter().any(|v|*v!=40000))
            ||m["post_model"]["verified_native_boundary"].as_u64()!=Some(boundary)||m["post_model"]["scope"]!="postflop only"
            ||m["storage_archive"]["verified_snapshots"].as_u64()!=Some(boundary/1000)||!valid_sha(&m["native_config_sha256"])
            ||!valid_sha(&m["raw_proofs"][boundary.to_string()]["sha256"]){return Err("frozen pair boundary/profile mismatch".into());}
        for name in ["meta.txt","flop.u16","turn.u16","river.u16"]{if !valid_sha(&m["bucket_sha256"][name]){return Err("invalid bucket binding".into());}}
    }
    for key in ["seed","profile","game","sizing","native_config_sha256","bucket_sha256"]{if early[key]!=late[key]{return Err(format!("pair differs at{key}"));}}
    if early["snapshots"].as_array().unwrap().as_slice()!=&late["snapshots"].as_array().unwrap()[..500]{return Err("frozen first500 frame metadata changed".into());}
    for(k,v)in early["raw_proofs"].as_object().ok_or("early raw lineage missing")?{if late["raw_proofs"].get(k)!=Some(v){return Err("raw lineage changed".into());}}
    Ok(())
}
fn trace_scope(cluster:u64,hero:usize)->bool{cluster<64&&hero==cluster as usize%8}
struct TraceSink<W:Write>{writer:W,bytes:u64,rows:u64,limit:u64}
impl<W:Write> TraceSink<W>{
    fn new(writer:W,limit:u64)->Self{Self{writer,bytes:0,rows:0,limit}}
    fn push(&mut self,value:Value)->Result<(),Box<dyn std::error::Error>>{
        let mut bytes=serde_json::to_vec(&value)?;bytes.push(b'\n');
        let next=self.bytes.checked_add(bytes.len()as u64).ok_or("trace byte overflow")?;
        if next>self.limit{return Err("trace hard byte limit".into());}
        self.writer.write_all(&bytes)?;self.bytes=next;self.rows+=1;Ok(())
    }
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum Support { Matched, Empty, Missing }
#[derive(Clone,Debug)]
struct Distribution { probabilities:Vec<f32>, support:Support }

fn valid_probabilities(p:&[f32])->bool{
    (1..=24).contains(&p.len())&&p.iter().all(|v|v.is_finite()&&*v>=0.)&&(p.iter().sum::<f32>()-1.).abs()<=1e-5
}
fn select_post<'a>(mask:u8,early:&'a Distribution,late:&'a Distribution)->Result<&'a Distribution,String>{
    if mask>=8||early.probabilities.len()!=late.probabilities.len()||!valid_probabilities(&early.probabilities)||!valid_probabilities(&late.probabilities){return Err("invalid factor mask/probability/action shape".into());}
    let use_late=if early.support==Support::Matched{mask&2!=0}else{mask&4!=0};
    Ok(if use_late{late}else{early})
}
fn post_distribution(store:&Store,history:u64,bucket:u32,n:usize)->Result<Distribution,String>{
    if !(1..=24).contains(&n){return Err("invalid legal action count".into());}
    let Some(slot)=store.lookup(history,bucket)else{return Ok(Distribution{probabilities:vec![1./n as f32;n],support:Support::Missing});};
    if slot.n_actions as usize!=n{return Err("frozen post action shape mismatch".into());}
    let weights:Vec<i32>=store.regrets(slot).iter().map(|v|v.load(Relaxed)).collect();
    if weights.iter().any(|&v|v<0){return Err("negative weight in frozen average export".into());}
    let support=if weights.iter().any(|&v|v>0){Support::Matched}else{Support::Empty};
    let mut probabilities=vec![0.;n];store.strategy(slot,&mut probabilities);
    if !valid_probabilities(&probabilities){return Err("invalid frozen post probabilities".into());}
    Ok(Distribution{probabilities,support})
}
fn sha(path:&Path)->Result<String,Error>{
    let mut file=File::open(path)?;let mut h=ring::digest::Context::new(&ring::digest::SHA256);let mut bytes=[0;65536];
    loop{let n=file.read(&mut bytes)?;if n==0{break;}h.update(&bytes[..n]);}
    Ok(h.finish().as_ref().iter().map(|b|format!("{b:02x}")).collect())
}
fn bind(path:&Path,expected:&str,consumed:&mut BTreeMap<String,String>)->Result<(),Error>{
    let key=path.to_string_lossy().into_owned();
    if let Some(old)=consumed.get(&key){if old!=expected{return Err("conflicting frozen component hashes".into());}return Ok(());}
    let actual=sha(path)?;if actual!=expected{return Err(format!("frozen component mismatch:{}",path.display()).into());}
    consumed.insert(key,actual);Ok(())
}
fn bind_record(record:&Value,consumed:&mut BTreeMap<String,String>)->Result<(),Error>{
    bind(Path::new(record["path"].as_str().ok_or("component path missing")?),record["sha256"].as_str().ok_or("component SHA missing")?,consumed)
}
struct Model{lazy:LazyAverage,post:Store}
fn load_model(m:&Value,consumed:&mut BTreeMap<String,String>)->Result<Model,Error>{
    let profile:Profile=serde_json::from_value(m["profile"].clone())?;
    for proof in m["raw_proofs"].as_object().ok_or("raw lineage missing")?.values(){bind_record(proof,consumed)?;}
    bind_record(&m["post_sums"],consumed)?;
    let a=&m["storage_archive"];bind_record(a,consumed)?;
    let frames=m["snapshots"].as_array().ok_or("frames missing")?;
    let hashes=frames.iter().map(|s|s["sha256"].as_str().map(str::to_owned).ok_or("snapshot SHA")).collect::<Result<Vec<_>,_>>()?;
    let lazy=LazyAverage::load_bound_history(Path::new(a["path"].as_str().ok_or("archive path")?),a["sha256"].as_str().ok_or("archive SHA")?,a["format"].as_str().ok_or("history format")?,&profile,&hashes,6*1024*1024*1024,zoom8_average_v2::lazy_average::disk_history::CACHE_BYTES)?;
    for(path,digest)in lazy.history_dependencies(){consumed.insert(path.to_string_lossy().into_owned(),digest);}
    let post_path=Path::new(m["post_model"]["path"].as_str().ok_or("post model path")?);bind_record(&m["post_model"],consumed)?;
    let sidecar=format!("{}.meta.json",post_path.display());let side:Value=serde_json::from_reader(File::open(&sidecar)?)?;
    let boundary=m["completed_boundary"].as_u64().unwrap();
    if side["iteration"]!=m["completed_boundary"]||side["checkpoint_sha256"]!=m["raw_proofs"][boundary.to_string()]["sha256"]
        ||side["model_sha256"]!=m["post_model"]["sha256"]||side["config_sha256"]!=m["native_config_sha256"]
        ||side["snapshot_count"].as_u64()!=Some(zoom8_average_v2::postflop_schedule::expected_count(m)?)||side["information_mode"].as_str().unwrap_or("legacy")!="legacy"{return Err("post metadata binding mismatch".into());}
    consumed.insert(sidecar.clone(),sha(Path::new(&sidecar))?);
    let post=zoom8_mccfr::io::load(post_path,0,0)?;
    Ok(Model{lazy,post})
}
fn row(out:&mut BufWriter<File>,value:Value)->Result<(),Error>{serde_json::to_writer(&mut *out,&value)?;out.write_all(b"\n")?;Ok(())}
fn main()->Result<(),Error>{
    let args:Vec<String>=std::env::args().collect();
    if args.len()!=9{return Err("attribute_growth EARLY_MANIFEST LATE_MANIFEST BUCKETS CLUSTERS DECK OUT TRACE SECONDS".into());}
    let start=Instant::now();let seconds:f64=args[8].parse()?;let n:u64=args[4].parse()?;let deck:u64=args[5].parse()?;
    if !seconds.is_finite()||seconds<=0.||seconds>7200.||!(1..=8192).contains(&n){return Err("invalid diagnostic runtime/cluster bound".into());}
    let time_ok=||->Result<(),Error>{if start.elapsed().as_secs_f64()>=seconds{Err("native diagnostic time budget expired".into())}else{Ok(())}};
    if args[6]==args[7]||Path::new(&args[6]).exists()||Path::new(&args[7]).exists(){return Err("diagnostic output already exists or aliases trace".into());}
    let early_meta:Value=serde_json::from_reader(File::open(&args[1])?)?;
    let late_meta:Value=serde_json::from_reader(File::open(&args[2])?)?;validate_pair(&early_meta,&late_meta)?;
    let game:GameConfig=serde_json::from_value(early_meta["game"].clone())?;game.validate()?;
    let sizing:BetSizing=serde_json::from_value(early_meta["sizing"].clone())?;
    let manifests=json!({"early":sha(Path::new(&args[1]))?,"late":sha(Path::new(&args[2]))?});
    let mut consumed=BTreeMap::from([(args[1].clone(),manifests["early"].as_str().unwrap().to_string()),(args[2].clone(),manifests["late"].as_str().unwrap().to_string())]);
    for name in ["meta.txt","flop.u16","turn.u16","river.u16"]{bind(&Path::new(&args[3]).join(name),early_meta["bucket_sha256"][name].as_str().unwrap(),&mut consumed)?;}
    eprintln!("{}",json!({"event":"loading_early","seconds":start.elapsed().as_secs_f64()}));
    let early=load_model(&early_meta,&mut consumed)?;time_ok()?;
    eprintln!("{}",json!({"event":"loading_late","seconds":start.elapsed().as_secs_f64()}));
    let late=load_model(&late_meta,&mut consumed)?;time_ok()?;
    let tables=BucketTables::load(Path::new(&args[3]))?;time_ok()?;
    let mut out=BufWriter::new(OpenOptions::new().write(true).create_new(true).open(&args[6])?);
    let mut trace=TraceSink::new(BufWriter::new(OpenOptions::new().write(true).create_new(true).open(&args[7])?),128*1024*1024);
    let protocol=json!({"type":"protocol","version":"zoom8-factorial-attribution-v1","seed":early_meta["seed"],"deck_seed":deck,"clusters_per_field":n,
        "fields":FIELDS,"original_bb_ticks":200,"factor_order":FACTORS,"model_manifest_sha256":manifests,
        "game":game,"sizing":sizing,"trace_clusters_per_field":64,"trace_hero":"cluster modulo8","trace_limit_bytes":trace.limit,
        "scope":"diagnostic-only frozen-policy counterfactual; no training, no new blind acceptance; no Teacher","model_load_seconds":start.elapsed().as_secs_f64()});
    row(&mut out,protocol.clone())?;trace.push(protocol)?;
    for arm in 0..8u8{
        let loop_start=Instant::now();let mut counts=[[[0u64;4];4];3];let mut actions=[[[0u64;3];4];3];let mut terminal_counts=[[0u64;4];3];
        let mut transitions=[[[[0u64;3];3];4];3];let mut routing_disagreements=[[0u64;4];3];
        let mut last_street_counts=[[0u64;5];3];let mut last_street_returns=[[0i64;5];3];
        for field in 0..3{for cluster in 0..n{
            time_ok()?;let deal=Deal::random(&mut Rng::new(mix(deck^mix(cluster))));let mut returns=[0i64;8];let mut rakes=[0u64;8];
            for hero in 0..8{
                let mut state=State::from_deal(&game,&deal);let mut hist=HistKey::new();let mut path=Vec::new();let mut ordinals=[[0u64;4];8];let mut step=0;let mut last_hero_street=4;
                let traced=trace_scope(cluster,hero);
                while !state.is_terminal(){
                    step+=1;if step>4096{return Err("diagnostic hand length limit".into());}
                    let actor=state.to_act().ok_or("live actor missing")?;let street=state.street().idx();
                    let u=action_uniform(deck,cluster,field,hero,actor,street,ordinals[actor][street]);ordinals[actor][street]+=1;
                    let mut menu=ActionList::new();abstract_actions(&state,&sizing,&mut menu);let count=menu.len();
                    if count==0{return Err("empty legal action menu".into());}
                    let mut detail=Value::Null;
                    let index=if actor!=hero{opponent_index(field,&state,menu.as_slice(),u)}else{
                        last_hero_street=street;counts[field][street][0]+=1;
                        let bucket=tables.bucket(state.hand().hole(hero),state.hand().board());
                        let selected;
                        if state.street()==Street::Preflop{
                            let model=if arm&1!=0{&late}else{&early};let q=model.lazy.query(&path,hero,u8::try_from(bucket)?)?;
                            selected=Distribution{probabilities:q.probabilities.iter().map(|&v|v as f32).collect(),support:if q.informed_weight_sum>0.&&q.own_reach_sum>0.{Support::Matched}else{Support::Empty}};
                            if traced{detail=json!({"preflop_prefix":if arm&1!=0{1000}else{500},"own_reach_sum":q.own_reach_sum,"informed_weight_sum":q.informed_weight_sum});}
                        }else{
                            let e=post_distribution(&early.post,hist.key(),bucket,count)?;let l=post_distribution(&late.post,hist.key(),bucket,count)?;
                            record_support(&mut transitions[field][street],&mut routing_disagreements[field][street],&e,&l,u);
                            selected=select_post(arm,&e,&l)?.clone();
                            if traced{detail=json!({"early_probabilities":e.probabilities,"late_probabilities":l.probabilities,"early_support":format!("{:?}",e.support),"late_support":format!("{:?}",l.support)});}
                        }
                        if selected.probabilities.len()!=count||!valid_probabilities(&selected.probabilities){return Err("invalid diagnostic policy probabilities".into());}
                        let category=match selected.support{Support::Matched=>1,Support::Empty=>2,Support::Missing=>3};counts[field][street][category]+=1;
                        let chosen=post_action(&selected,u);if chosen>=count{return Err("diagnostic policy index outside legal menu".into());}
                        if traced{detail["selected_probabilities"]=json!(selected.probabilities);detail["selected_support"]=json!(format!("{:?}",selected.support));detail["bucket"]=json!(bucket);}
                        actions[field][street][match menu.get(chosen){Action::Fold=>0,Action::CheckCall=>1,Action::RaiseTo(_)=>2}]+=1;chosen
                    };
                    if index>=count{return Err("diagnostic opponent action index".into());}let action=menu.get(index);
                    let legal=match action{Action::Fold=>state.hand().to_call()>0,Action::CheckCall=>true,Action::RaiseTo(to)=>state.hand().raise_bounds().is_some_and(|(lo,hi)|to>=lo&&to<=hi)};
                    if !legal{return Err("illegal diagnostic action".into());}
                    if traced{trace.push(json!({"type":"action","arm_mask":arm,"field":FIELDS[field],"cluster":cluster,"hero":hero,"actor":actor,"step":step,"history":path,"history_key":hist.key(),"visible":visible_state(&state,hero,&sizing),"menu":menu.as_slice(),"uniform":u,"chosen_index":index,"action":action,"policy_detail":detail}))?;}
                    state.apply(action);hist=hist.pushed(index);path.push(index);
                }
                let payoffs=state.payoffs(&deal);let rake=state.hand().rake_chips();
                if payoffs.iter().sum::<i64>()!=-(rake as i64){return Err("diagnostic settlement conservation failure".into());}
                returns[hero]=payoffs[hero];rakes[hero]=rake;terminal_counts[field][state.street().idx()]+=1;
                last_street_counts[field][last_hero_street]+=1;last_street_returns[field][last_hero_street]+=payoffs[hero];
                if traced{trace.push(json!({"type":"terminal","arm_mask":arm,"field":FIELDS[field],"cluster":cluster,"hero":hero,"steps":step,"return_ticks":payoffs[hero],"rake_ticks":rake}))?;}
            }
            row(&mut out,json!({"type":"cluster","arm_mask":arm,"field":FIELDS[field],"cluster":cluster,"returns_ticks":returns,"returns_original_bb":returns.map(|v|v as f64/200.),"rake_ticks":rakes,"complete_hands":8,"illegal_count":0,"conservation_failures":0}))?;
        }out.flush()?;}
        row(&mut out,json!({"type":"summary","arm_mask":arm,"complete_hands":24*n,"counts":counts,"counter_order":["decisions","matched","empty_uniform","missing_uniform"],"action_counts":actions,"action_order":["fold","check_call","raise"],"support_transitions":transitions,"support_order":["matched","empty_uniform","missing_uniform"],"uninformed_routing_action_disagreements":routing_disagreements,"terminal_engine_street_counts":terminal_counts,"last_hero_street_counts":last_street_counts,"last_hero_street_returns_ticks":last_street_returns,"last_hero_street_order":["preflop","flop","turn","river","no_hero_decision"],"loop_seconds":loop_start.elapsed().as_secs_f64(),"illegal_count":0,"conservation_failures":0}))?;
        eprintln!("{}",json!({"event":"arm_completed","arm_mask":arm,"seconds":start.elapsed().as_secs_f64()}));
    }
    time_ok()?;for(path,digest)in &consumed{if sha(Path::new(path))?!=*digest{return Err("frozen input changed during replay".into());}}
    row(&mut out,json!({"type":"model_integrity","unchanged_after_evaluation":true,"model_manifest_sha256":manifests,"consumed_sha256":consumed,"trace_bytes":trace.bytes,"trace_rows":trace.rows}))?;
    out.flush()?;out.get_ref().sync_all()?;trace.writer.flush()?;trace.writer.get_ref().sync_all()?;time_ok()?;Ok(())
}

#[cfg(test)] mod tests {
    use super::*;
    fn d(probabilities:&[f32],support:Support)->Distribution{Distribution{probabilities:probabilities.to_vec(),support}}
    #[test] fn pure_endpoints_and_existing_support_depend_only_on_reweight_bit(){
        let e=d(&[0.2,0.8],Support::Matched);let l=d(&[0.7,0.3],Support::Matched);
        for mask in 0..8{assert_eq!(select_post(mask,&e,&l).unwrap().probabilities,if mask&2!=0{l.probabilities.clone()}else{e.probabilities.clone()});}
    }
    #[test] fn newly_informed_support_depends_only_on_expansion_bit(){
        for support in [Support::Missing,Support::Empty]{
            let e=d(&[0.5,0.5],support);let l=d(&[0.1,0.9],Support::Matched);
            for mask in 0..8{assert_eq!(select_post(mask,&e,&l).unwrap().probabilities,if mask&4!=0{l.probabilities.clone()}else{e.probabilities.clone()});}
        }
    }
    #[test] fn learned_uniform_and_zero_probability_actions_are_not_missing(){
        let e=d(&[0.5,0.5],Support::Matched);let l=d(&[0.,1.],Support::Matched);
        assert_eq!(select_post(4,&e,&l).unwrap().probabilities,e.probabilities);
        assert_eq!(select_post(2,&e,&l).unwrap().probabilities,l.probabilities);
        let missing=d(&[0.5,0.5],Support::Missing);
        assert_eq!(select_post(7,&l,&missing).unwrap().probabilities,missing.probabilities);
    }
    #[test] fn malformed_probabilities_masks_and_action_shapes_fail_closed(){
        let e=d(&[0.5,0.5],Support::Matched);
        assert!(select_post(8,&e,&e).is_err());
        for p in [vec![1.],vec![f32::NAN,0.5],vec![-0.1,1.1],vec![0.2,0.2]]{
            assert!(select_post(0,&e,&d(&p,Support::Matched)).is_err());
        }
    }
    #[test] fn frozen_store_distinguishes_missing_empty_and_zero_action(){
        let s=Store::new(64);
        assert_eq!(post_distribution(&s,1,1,2).unwrap().support,Support::Missing);
        let slot=s.infoset(1,1,2,169,true);
        assert_eq!(post_distribution(&s,1,1,2).unwrap().support,Support::Empty);
        s.regrets(slot)[0].store(7,Relaxed);
        let p=post_distribution(&s,1,1,2).unwrap();
        assert_eq!(p.support,Support::Matched);assert_eq!(p.probabilities,vec![1.,0.]);
        assert!(post_distribution(&s,1,1,3).is_err());
        s.regrets(slot)[1].store(-1,Relaxed);
        assert!(post_distribution(&s,1,1,2).is_err());
    }
    fn manifests()->(Value,Value){
        let game=json!({"players":8,"sb":100,"bb":200,"stacks":vec![40000;8],"rake_bps":500,"cap_bb":10,"rake_preflop":false});
        let make=|n:u64|json!({"format":"zoom8-lazy-growth-v1","information_mode":"legacy","seed":11,"snapshot_every":1000,
            "completed_boundary":n,"profile":{"seed":11,"game":game,"sizing":{}},"game":game,"sizing":{},
            "native_config_sha256":"a".repeat(64),"bucket_sha256":{"flop.u16":"b".repeat(64),"turn.u16":"b".repeat(64),"river.u16":"b".repeat(64),"meta.txt":"b".repeat(64)},
            "snapshots":(1..=n/1000).map(|i|json!({"boundary":i*1000,"sha256":format!("{i:064x}")})).collect::<Vec<_>>(),
            "raw_proofs":{"500000":{"boundary":500000,"sha256":"c".repeat(64),"path":"early"}},
            "post_model":{"verified_native_boundary":n,"scope":"postflop only"},"storage_archive":{"verified_snapshots":n/1000}});
        let e=make(500000);let mut l=make(1000000);
        l["raw_proofs"]["1000000"]=json!({"boundary":1000000,"sha256":"d".repeat(64),"path":"late"});
        (e,l)
    }
    #[test] fn frozen_pair_requires_same_rules_seed_and_exact_prefix(){
        let(e,l)=manifests();validate_pair(&e,&l).unwrap();
        for defect in 0..5{let mut broken=l.clone();match defect{
            0=>broken["seed"]=json!(22),1=>broken["game"]["cap_bb"]=json!(5),
            2=>broken["snapshots"][0]["sha256"]=json!("d".repeat(64)),
            3=>broken["post_model"]["verified_native_boundary"]=json!(500000),
            _=>broken["storage_archive"]["verified_snapshots"]=json!(999),
        }assert!(validate_pair(&e,&broken).is_err());}
    }
    #[test] fn trace_limit_rejects_before_writing_any_partial_record(){
        let v=json!({"type":"query","public_only":true});let bytes=serde_json::to_vec(&v).unwrap().len()as u64+1;
        let mut t=TraceSink::new(Vec::new(),bytes);t.push(v.clone()).unwrap();let saved=t.writer.clone();
        assert!(t.push(v).is_err());assert_eq!(t.writer,saved);assert_eq!(t.bytes,bytes);assert_eq!(t.rows,1);
    }
    #[test] fn trace_sampling_is_fixed_before_cards_or_outcomes(){
        for c in 0..64{for hero in 0..8{assert_eq!(trace_scope(c,hero),hero==c as usize%8);}}
        assert!(!trace_scope(64,0));assert!(!trace_scope(65,1));
    }
    #[test] fn action_sampling_matches_frozen_direct_missing_and_positive_routes(){
        for support in [Support::Missing,Support::Empty,Support::Matched]{
            let probabilities=if support==Support::Matched{vec![0.,0.3,0.7]}else{vec![1./3.;3]};
            let q=d(&probabilities,support);
            for u in [0.,0.1,1./3.,0.5,0.9,0.999999]{
                let expected=if support==Support::Missing{(u*3.)as usize}else{sample(&probabilities,u)};
                assert_eq!(post_action(&q,u),expected);
            }
        }
    }
    #[test] fn uninformed_sampling_route_change_is_recorded_without_claiming_learning(){
        assert_eq!(FACTORS,["preflop_late","old_informed_post_late","old_uninformed_post_late"]);
        let e=d(&[1./6.;6],Support::Missing);let l=d(&[1./6.;6],Support::Empty);let u=0.8333333333333333;
        assert_eq!(post_action(&e,u),5);assert_eq!(post_action(&l,u),4);
        let mut transitions=[[0;3];3];let mut routing=0;record_support(&mut transitions,&mut routing,&e,&l,u);
        assert_eq!(transitions[2][1],1);assert_eq!(routing,1);
        let informed=d(&[0.,0.,0.,0.,0.,1.],Support::Matched);
        record_support(&mut transitions,&mut routing,&e,&informed,u);
        assert_eq!(transitions[2][0],1);assert_eq!(routing,1);
    }
    #[test] fn visible_trace_ignores_hidden_opponent_cards_and_future_board(){
        use zoom8_mccfr::{game::{Deal,GameConfig},sha_cards::Rng};
        let a=Deal::random(&mut Rng::new(7184));let mut b=a;b.deck.swap(0,17);b.deck.swap(4,38);
        let x=State::from_deal(&GameConfig::default(),&a);let y=State::from_deal(&GameConfig::default(),&b);
        assert_eq!(x.hand().hole(3),y.hand().hole(3));assert_ne!(x.hand().hole(0),y.hand().hole(0));
        let witness=visible_state(&x,3,&BetSizing::default());assert!(witness.is_object());
        assert_eq!(witness,visible_state(&y,3,&BetSizing::default()));
        assert!(witness.get("opponent_holes").is_none());assert!(witness.get("future_board").is_none());
    }
}
