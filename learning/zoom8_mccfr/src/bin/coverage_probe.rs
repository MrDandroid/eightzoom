//! Read-only identical visible-state probes across legacy and public-state candidates.
use std::{collections::BTreeMap,fs::{File,OpenOptions},io::{BufRead,BufReader,BufWriter,Read,Write},path::Path,sync::atomic::Ordering::Relaxed};
use serde::Deserialize;
use serde_json::{json,Value};
use zoom8_mccfr::{game::{abstract_actions,ActionList,BetSizing,Deal,GameConfig,HistKey,State},public_state::{self,InformationMode},sha_abstraction::tables::BucketTables};

#[derive(Deserialize)]struct Config {game:GameConfig,sizing:BetSizing}
#[derive(Deserialize)]struct Arm {model:String,information_mode:InformationMode}
struct Probe {state:State,hist:HistKey,hero:usize,hole:[u8;2],board:Vec<u8>,bucket:u32,meta:Value}

fn sha(path:&str)->Result<String,Box<dyn std::error::Error>> {
    let mut file=File::open(path)?;let mut context=ring::digest::Context::new(&ring::digest::SHA256);let mut bytes=[0;65536];
    loop {let n=file.read(&mut bytes)?;if n==0{break;}context.update(&bytes[..n]);}
    Ok(context.finish().as_ref().iter().map(|b|format!("{b:02x}")).collect())
}

fn fill_deal(hero:usize,hole:[u8;2],board:&[u8])->Result<Deal,Box<dyn std::error::Error>> {
    let mut deck=[255u8;52];let mut used=[false;52];
    for (position,card) in [(hero*2,hole[0]),(hero*2+1,hole[1])].into_iter().chain(board.iter().enumerate().map(|(i,&c)|(16+i,c))) {
        if card>=52||used[card as usize]{return Err("duplicate/invalid visible card".into())}used[card as usize]=true;deck[position]=card;
    }
    let mut remaining=(0..52u8).filter(|&c|!used[c as usize]);for c in &mut deck {if *c==255{*c=remaining.next().ok_or("deck fill")?;}}
    Ok(Deal {deck,holes:std::array::from_fn(|p|[deck[2*p],deck[2*p+1]]),board:deck[16..21].try_into()?})
}
fn probes(path:&Path,c:&Config,t:&BucketTables)->Result<Vec<Probe>,Box<dyn std::error::Error>> {
    let mut paths:BTreeMap<String,Vec<usize>>=BTreeMap::new();let mut out=Vec::new();
    for line in BufReader::new(File::open(path)?).lines(){let row:Value=serde_json::from_str(&line?)?;if row["type"]!="decision"{continue;}
        let id=format!("{}:{}:{}:{}",row["arm"],row["field"],row["cluster"],row["hero"]);let path=paths.entry(id).or_default();
        let step=row["step"].as_u64().ok_or("step")? as usize;if step!=path.len()+1{return Err("trace path discontinuity".into());}
        let hero=row["hero"].as_u64().ok_or("hero")? as usize;
        if row["actor"].as_u64()==Some(hero as u64){
            let hole: [u8;2]=serde_json::from_value(row["hero_hole"].clone())?;let board:Vec<u8>=serde_json::from_value(row["board"].clone())?;
            let deal=fill_deal(hero,hole,&board)?;let mut state=State::from_deal(&c.game,&deal);let mut hist=HistKey::new();let mut menu=ActionList::new();
            for &index in path.iter(){abstract_actions(&state,&c.sizing,&mut menu);if index>=menu.len(){return Err("invalid public prefix".into());}state.apply(menu.get(index));hist=hist.pushed(index);}
            abstract_actions(&state,&c.sizing,&mut menu);
            if state.to_act()!=Some(hero)||hist.key()!=row["history"].as_u64().ok_or("history")?||json!(menu.as_slice())!=row["menu"]||state.hand().board()!=board.as_slice()
                ||u64::from(state.hand().pot())!=row["pot"].as_u64().ok_or("pot")?||u64::from(state.hand().to_call())!=row["price_ticks"].as_u64().ok_or("price")? {return Err("visible reconstruction mismatch".into());}
            let bucket=t.bucket(hole,&board);
            out.push(Probe {state,hist,hero,hole,board,bucket,meta:json!({"field":row["field"],"cluster":row["cluster"],"hero":hero,"step":step,"exogenous_arm":row["arm"]})});
        }
        path.push(row["action_index"].as_u64().ok_or("action")? as usize);
    }
    Ok(out)
}
fn main()->Result<(),Box<dyn std::error::Error>> {
    let a:Vec<String>=std::env::args().collect();if a.len()!=6{return Err("coverage_probe CONFIG BUCKETS TRACE_JSONL ARMS_JSON OUT_JSONL".into());}
    let c:Config=serde_json::from_reader(File::open(&a[1])?)?;let t=BucketTables::load(Path::new(&a[2]))?;
    let probes=probes(Path::new(&a[3]),&c,&t)?;let arms:Vec<Arm>=serde_json::from_reader(File::open(&a[4])?)?;
    let mut out=BufWriter::new(OpenOptions::new().write(true).create_new(true).open(&a[5])?);
    for arm in arms {
        let sidecar=format!("{}.meta.json",arm.model);
        let declared=if Path::new(&sidecar).exists(){
            let meta:Value=serde_json::from_reader(File::open(&sidecar)?)?;
            if let Some(expected)=meta["model_sha256"].as_str(){if sha(&arm.model)?!=expected{return Err("probe model metadata hash mismatch".into());}}
            meta["information_mode"].as_str().unwrap_or("legacy").to_string()
        }else{"legacy".to_string()};
        if declared!=arm.information_mode.name(){return Err("probe model information mode mismatch".into());}
        let store=zoom8_mccfr::io::load(Path::new(&arm.model),0,0)?;let mut counts=[[0u64;4];4];
        for (i,p) in probes.iter().enumerate(){let mut menu=ActionList::new();abstract_actions(&p.state,&c.sizing,&mut menu);let n=menu.len();let s=p.state.street().idx();counts[s][0]+=1;
            let h=public_state::history_key(arm.information_mode,&p.state,&p.hist,&c.sizing);let slot=store.lookup(h,p.bucket);let mut probs=vec![1.0/n as f32;n];let source;
            if let Some(slot)=slot {if slot.n_actions as usize!=n{return Err("common probe shape mismatch".into());}
                let weights:Vec<i32>=store.regrets(slot).iter().map(|v|v.load(Relaxed)).collect();if weights.iter().any(|&w|w<0){return Err("negative export weights".into());}
                if weights.iter().any(|&w|w>0){counts[s][1]+=1;source="positive";store.average(slot,&mut probs);}else{counts[s][2]+=1;source="empty_uniform";}
            }else{counts[s][3]+=1;source="missing_uniform";}
            if probs.iter().any(|&v|!v.is_finite()||v<0.)||(probs.iter().sum::<f32>()-1.).abs()>1e-5{return Err("bad probabilities".into());}
            let record=json!({"type":"query","model":arm.model,"mode":arm.information_mode,"probe":i,"meta":p.meta,"street":s,"hole":p.hole,"board":p.board,"bucket":p.bucket,"legacy_history":p.hist.key(),"query_history":h,"menu":menu.as_slice(),"source":source,"probabilities":probs,
                "public_witness":public_state::witness(&p.state,&c.sizing),"pot":p.state.hand().pot(),"price":p.state.hand().to_call(),"hero_invested":p.state.contributed(p.hero)});
            serde_json::to_writer(&mut out,&record)?;out.write_all(b"\n")?;
        }
        serde_json::to_writer(&mut out,&json!({"type":"summary","model":arm.model,"mode":arm.information_mode,"counts":counts,"counter_order":["queries","positive","empty","missing"],"probe_count":probes.len()}))?;out.write_all(b"\n")?;out.flush()?;
    }
    out.get_ref().sync_all()?;Ok(())
}
