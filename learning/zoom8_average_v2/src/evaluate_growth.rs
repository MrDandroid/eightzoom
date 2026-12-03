//! Independent full-hand evaluation of lazy preflop mean plus frozen legacy postflop.
use std::{fs::{File,OpenOptions},io::{BufWriter,Write},path::Path,sync::atomic::Ordering::Relaxed,time::Instant};
use serde_json::{json,Value};
use zoom8_mccfr::{game::{abstract_actions,Action,ActionList,Deal,HistKey,State,Street},sha_cards::Rng,store::Store,synthetic::{action_uniform,mix,opponent_index,sample}};
const FIELDS:[&str;3]=["rank_price_tree","categorical_spend_budget","synthetic_stochastic_lag"];
fn row(out:&mut BufWriter<File>,r:Value)->Result<(),Box<dyn std::error::Error>>{serde_json::to_writer(&mut *out,&r)?;out.write_all(b"\n")?;Ok(())}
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
    let trace=a.iter().skip(6).any(|s|s=="--decision-trace");
    let live=a.iter().skip(6).any(|s|s=="--live-checkpoint");
    let export = a.iter().skip(6).any(|s|s=="--export-post-average");
    if trace && (export || roots || passthrough) {return Err("trace requires normal paired evaluation".into());}
    if export && (roots || passthrough) {return Err("conflicting evaluation modes".into());}
    if a.iter().skip(6).any(|s|s!="--decision-trace"&&s!="--passthrough"&&s!="--roots-only"&&s!="--live-checkpoint"&&s!="--export-post-average"){return Err("unknown option".into());}
    let checkpoint=zoom8_average_v2::checkpoint_reader::load(Path::new(&a[1]),Path::new(&a[2]),live)?;
    let zoom8_average_v2::checkpoint_reader::Checkpoint { game, sizing, lazy, tables, store, consumed, .. } = &checkpoint;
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
            let mut state=State::from_deal(&game,&deal);let mut hist=HistKey::new();let mut path=Vec::new();let mut ordinals=[[0u64;4];8];let mut steps=0; let mut actions=Vec::new();
            while !state.is_terminal(){steps+=1;if steps>4096{return Err("hand length limit".into());}
                let actor=state.to_act().ok_or("actor")?;let street=state.street().idx();let u=action_uniform(seed,cluster,field,hero,actor,street,ordinals[actor][street]);ordinals[actor][street]+=1;
                let mut menu=ActionList::new();abstract_actions(&state,&sizing,&mut menu);let n=menu.len();if n==0{return Err("empty menu".into());}
                let index=if actor!=hero{opponent_index(field,&state,menu.as_slice(),u)}else{
                    let t=Instant::now();let bucket=tables.bucket(state.hand().hole(hero),state.hand().board());counts[street][0]+=1;
                    let mut expected=Vec::new();
                    let (index,source)=if state.street()==Street::Preflop&&!passthrough{
                        let q=lazy.query(&path,hero,u8::try_from(bucket)?)?;
                        if q.probabilities.len()!=n{return Err("lazy shape mismatch".into());}
                        if !q.own_reach_sum.is_finite()||q.own_reach_sum<=0.{low_reach+=1;}
                        let p:Vec<f32>=q.probabilities.iter().map(|&v|v as f32).collect();
                        if p.iter().any(|&v|!v.is_finite()||v<0.)||(p.iter().sum::<f32>()-1.).abs()>1e-5{return Err("lazy probabilities invalid".into());}
                        if trace { expected=p.clone(); }
                        (sample(&p,u),if q.informed_weight_sum>0.&&q.own_reach_sum>0.{"matched"}else{"empty_uniform"})
                    }else{
                        if trace {
                            expected=vec![1.0/n as f32;n];
                            if let Some(slot)=store.lookup(hist.key(),bucket) {
                                if slot.n_actions as usize!=n{return Err("trace shape mismatch".into());}
                                store.strategy(slot,&mut expected);
                            }
                        }
                        post_choice(store,hist.key(),bucket,n,u)?
                    };
                    if trace {
                        row(&mut out,json!({"type":"decision","field":FIELDS[field],"cluster":cluster,"hero":hero,
                            "step":steps,"hole":state.hand().hole(hero),"board":state.hand().board(),"history":actions,
                            "draw":u,"street":street,"pot":state.hand().pot(),"to_call":state.hand().to_call(),
                            "bucket":bucket,"key":hist.key(),"menu":menu.as_slice(),"probabilities":expected,
                            "source":source,"action":menu.get(index)}))?;
                    }
                    let category=match source{"matched"=>1,"empty_uniform"=>2,_=>3};counts[street][category]+=1;latency.push(t.elapsed().as_nanos()as u64);index
                };
                if index>=n{return Err("action index out of range".into());}let action=menu.get(index);
                let legal=match action{Action::Fold=>state.hand().to_call()>0,Action::CheckCall=>true,Action::RaiseTo(to)=>state.hand().raise_bounds().is_some_and(|(lo,hi)|to>=lo&&to<=hi)};
                if !legal{return Err("illegal action".into());}if trace { actions.push(action); } state.apply(action);hist=hist.pushed(index);path.push(index);
            }
            let payoffs=state.payoffs(&deal);let rake=state.hand().rake_chips();if payoffs.iter().sum::<i64>()!=-(rake as i64){return Err("settlement conservation failure".into());}if trace {row(&mut out,json!({"type":"terminal","field":FIELDS[field],"cluster":cluster,"hero":hero,
                "deck":deal.deck.as_slice(),"history":actions,"payoffs":payoffs,"rake":rake}))?;}
            returns[hero]=payoffs[hero];rakes[hero]=rake;
        }
        row(&mut out,json!({"type":"cluster","arm":a[1],"field":FIELDS[field],"cluster":cluster,"returns_ticks":returns,"returns_original_bb":returns.map(|r|r as f64/200.),"rake_ticks":rakes,"complete_hands":8,"illegal_count":0,"conservation_failures":0}))?;
    }out.flush()?;}
    latency.sort_unstable();let q=|p:f64|latency.get((latency.len().saturating_sub(1)as f64*p)as usize).copied().unwrap_or(0);
    row(&mut out,json!({"type":"summary","arm":a[1],"complete_hands":clusters*24,"counts":counts,"counter_order":["decisions","informed_or_matched","empty_uniform","missing_uniform"],"low_reach":low_reach,"seconds":start.elapsed().as_secs_f64(),"query_latency_ns":{"p50":q(0.5),"p95":q(0.95),"p99":q(0.99),"max":latency.last()},"illegal_count":0,"conservation_failures":0}))?;
    checkpoint.verify_inputs()?;
    row(&mut out,json!({"type":"model_integrity","arm":a[1],"unchanged_after_evaluation":true,"consumed_sha256":consumed}))?;
    out.flush()?;out.get_ref().sync_all()?;Ok(())
}
#[cfg(test)]mod tests{use super::*;#[test]fn frozen_post_lookup_missing_uses_uniform(){let s=Store::new(64);assert_eq!(post_choice(&s,1,1,3,0.8).unwrap(),(2,"missing_uniform"));}
#[test]fn existing_export_shape_error_is_fatal(){let s=Store::new(64);s.infoset(1,1,2,169,true);assert!(post_choice(&s,1,1,3,0.5).is_err());}
}
