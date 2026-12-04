use serde_json::{json, Value};
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::atomic::Ordering::Relaxed;
use zoom8_mccfr::{game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State},
                  io, mixed, sha_abstraction::tables::BucketTables, sha_cards, store::Store, synthetic};

type ResultBox<T> = Result<T, Box<dyn Error>>;
fn read(path: &Path) -> ResultBox<Value> {Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)}

fn short_price(s:&State, menu:&[Action], base:usize) -> ResultBox<[usize;3]> {
    let h=s.hand();
    let actor=h.to_act();
    let cost=h.stack(actor);
    let ceiling=h.hand_commit(actor)+cost;
    let final_eligible=ceiling+(0..8).filter(|&p|p!=actor).map(|p|h.hand_commit(p).min(ceiling)).sum::<u32>();
    let corrected=cost as f64/final_eligible as f64;
    let cap_only=cost as f64/(h.pot()+cost) as f64;
    let gross=h.to_call() as f64/(h.pot()+h.to_call()) as f64;
    let hole=h.hole(actor);
    let strength=if h.board().is_empty() {
        let (a,b)=(sha_cards::rank_of(hole[0]),sha_cards::rank_of(hole[1]));
        let (lo,hi)=(a.min(b) as f64,a.max(b) as f64);
        if lo==hi {0.48+hi/24.0} else {
            (0.10+hi/36.0+lo/60.0+if sha_cards::suit_of(hole[0])==sha_cards::suit_of(hole[1]){0.08}else{0.}
                +if hi-lo<=2.{0.07}else{0.}).min(0.95)
        }
    } else {
        let cards=sha_cards::mask_of(h.board())|sha_cards::mask_of(&hole);
        [0.18,0.43,0.62,0.76,0.85,0.90,0.96,0.99,1.0][sha_cards::category(sha_cards::evaluate(cards)) as usize]
    };
    if menu!=[Action::Fold,Action::CheckCall]{return Err("short caller has unexpected menu".into());}
    let pick=|price| usize::from(strength>=0.30+price*0.60+h.live_count().saturating_sub(2) as f64*0.018);
    if pick(gross)!=base {return Err("reconstructed full-price branch differs from native rank".into());}
    Ok([base,pick(cap_only),pick(corrected)])
}

fn play(game:&GameConfig, menu_cfg:&BetSizing, table:&BucketTables, store:&Store,
        deal:&Deal, seed:u64,c:u64,hero:usize, version:usize)->ResultBox<Value> {
    let mut s=State::from_deal(game,deal);
    let mut ord=[[0;4];8];
    let mut hist=HistKey::new();
    // Opponent, facing price, short price, gross -> cap-only changes, gross -> cap-and-eligible
    // fold to call, reverse, and cap-only -> cap-and-eligible changes.
    let mut counts=[0;7];
    while !s.is_terminal() {
        let h=s.hand();
        let actor=h.to_act();
        let st=s.street().idx();
        let mut list=ActionList::new();
        abstract_actions(&s,menu_cfg,&mut list);
        let acts=list.as_slice();
        let u=synthetic::action_uniform(seed,c,0,hero,actor,st,ord[actor][st]);
        ord[actor][st]+=1;
        let i=if actor==hero {
            let bucket=table.bucket(h.hole(actor),h.board());
            let key=mixed::coarse_history_key(&s,&hist,menu_cfg);
            let uniform=(u*acts.len() as f64) as usize;
            if let Some(slot)=store.lookup(key,bucket) {
                if usize::from(slot.n_actions)!=acts.len(){return Err("wrong menu width".into());}
                if store.regrets(slot).iter().any(|x|x.load(Relaxed)>0){
                    let mut prob=vec![0.;acts.len()];store.strategy(slot,&mut prob);
                    synthetic::sample(&prob,u)
                }else{uniform}
            }else{uniform}
        }else{
            counts[0]+=1;
            let base=synthetic::opponent_index(0,&s,acts,u);
            if h.to_call()>0{counts[1]+=1;}
            if h.to_call()>h.stack(actor){
                counts[2]+=1;
                let options=short_price(&s,acts,base)?;
                if options[1]!=base {counts[3]+=1;}
                if options[2]!=base {counts[if base==0{4}else{5}]+=1;}
                if options[1]!=options[2] {counts[6]+=1;}
                options[version]
            }else{base}
        };
        s.apply(acts[i]); hist=hist.pushed(i);
    }
    let net=s.payoffs(deal);
    let rake=s.hand().rake_chips();
    if net!=s.hand().utilities() || net.iter().sum::<i64>()!=-(rake as i64){return Err("terminal mismatch".into());}
    Ok(json!([net[hero],rake,counts]))
}

fn main()->ResultBox<()>{
    let args:Vec<_>=std::env::args().skip(1).collect();
    if args.len()!=4 {return Err("freeze layouts arm new_output".into());}
    let f=read(Path::new(&args[0]))?;
    let spec=read(Path::new(&args[1]))?;
    let base:GameConfig=serde_json::from_value(f["game"].clone())?;
    let sizing=serde_json::from_value(f["sizing"].clone())?;
    let table=BucketTables::load(Path::new(f["buckets"].as_str().ok_or("buckets")?))?;
    let model=&f["models"][&args[2]];
    if model["rules"]!=mixed::FORMAT_V2{return Err("wrong V2 policy".into());}
    let store=io::load(Path::new(model["file"].as_str().ok_or("model")?),0,0)?;
    let salt=spec["deck_seed"].as_u64().ok_or("seed")?;
    let mut out=BufWriter::new(OpenOptions::new().create_new(true).write(true).open(&args[3])?);
    for (c,row) in spec["stacks"].as_array().ok_or("stacks")?.iter().enumerate() {
        let cfg=GameConfig{stacks:serde_json::from_value(row.clone())?,..base.clone()};
        let deal=Deal::random(&mut sha_cards::Rng::new(synthetic::mix(salt^synthetic::mix(c as u64))));
        let mut arms=[Vec::new(),Vec::new(),Vec::new()];
        for i in 0..8 {
            for (j,arm) in arms.iter_mut().enumerate() {
                arm.push(play(&cfg,&sizing,&table,&store,&deal,salt,c as u64,i,j)?);
            }
        }
        writeln!(out,"{}",json!({"c":c,"arms":arms}))?;
    }
    out.flush()?;
    Ok(())
}
