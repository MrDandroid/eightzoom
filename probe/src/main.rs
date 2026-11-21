#![allow(dead_code)]
mod cards;
mod exact_river;
mod engine;
mod eval;
mod river_range;
mod zoom8policy;
use engine::{Hand, HandConfig, PlayerAction, ZoomRules};
use serde::Deserialize;
use serde_json::{json,Value};
use std::{fs::File, io::{BufRead, BufReader, Read}};
use zoom8policy::StackPolicy;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id:String, hero:usize, hole:[String;2], board:Vec<String>,
    stacks_bb:[f64;8], actions:Vec<Value>,
}

fn chips(amount:f64)->Result<u32,String>{
    let c=amount*200.0;
    if !c.is_finite() || !(0.0..=60000.0).contains(&c) || (c-c.round()).abs()>1e-8 {return Err(format!("invalid BB amount {amount}"))}
    Ok(c.round() as u32)
}

fn probe(policy:&StackPolicy,q:Request, guard:bool, audit:bool)->Result<Value,String>{
    if q.hero>=8 || ![0,3,4,5].contains(&q.board.len()) {return Err("invalid seat/board".into())}
    let mut stacks=[0;8];
    for (i,n) in q.stacks_bb.iter().enumerate(){stacks[i]=chips(*n)?;if stacks[i]<10000{return Err("stack below 50BB".into())}}
    let mut deck=[u8::MAX;52];let mut used=[false;52];
    for (i,s) in q.hole.iter().chain(&q.board).enumerate(){
        let c=cards::parse_card(s).filter(|_|s.len()==2).ok_or("invalid card")?;
        if used[c as usize]{return Err("duplicate card".into())} used[c as usize]=true;
        deck[if i<2 {2*q.hero+i}else{16+i-2}]=c;
    }
    let mut unused=(0..52u8).filter(|c|!used[*c as usize]);
    for x in &mut deck {if *x==u8::MAX{*x=unused.next().unwrap()}}
    let cfg=HandConfig{num_players:8,stack:stacks[0],sb:100,bb:200};
    let mut h=Hand::new_zoom8(&cfg,0,deck,&stacks,&ZoomRules::default());
    for (i,val) in q.actions.iter().enumerate(){
        if h.is_terminal(){return Err(format!("terminal at step {i}"))}
        let a=match val.as_str(){
            Some("fold") if !h.can_check()=> PlayerAction::Fold,
            Some("call") if !h.can_check()=> PlayerAction::CheckCall,
            Some("check") if h.can_check()=>PlayerAction::CheckCall,
            None if val.is_number()=>{
                let n=chips(val.as_f64().ok_or("invalid raise")?)?;
                let (lo,hi)=h.raise_bounds().ok_or_else(||format!("raise rights closed at {i}"))?;
                if !(lo..=hi).contains(&n){return Err(format!("illegal raise {n} at {i}, min {lo} max {hi}"))}
                PlayerAction::RaiseTo(n)
            },
            _=>return Err(format!("invalid action {val} at step {i} seat {}",h.to_act()))
        };h.apply(a);
    }
    if h.is_terminal() || h.to_act()!=q.hero || h.board().len()!=q.board.len(){return Err(format!("prefix ended on {:?}, seat {}, terminal {}",h.street(),h.to_act(),h.is_terminal()))}
    let (base,src)=policy.decide(&h);
    let exact=if guard{exact_river::dominant_action(&h)}else{None};
    let a=exact.unwrap_or(base);
    let label=match a { PlayerAction::RaiseTo(_)=>"raise",PlayerAction::Fold=>"fold",PlayerAction::CheckCall if h.can_check()=>"check",_=>"call"};
    let mut response=json!({"id":q.id,"action":label,"raise_to_bb":if let PlayerAction::RaiseTo(n)=a{Some(n as f64/200.)}else{None},
        "base_action":match base {PlayerAction::Fold=>"fold", PlayerAction::CheckCall if h.can_check()=>"check", PlayerAction::CheckCall=>"call", PlayerAction::RaiseTo(_)=>"raise"},"source":if exact.is_some(){"ExactRiver".to_owned()}else{format!("{src:?}")},"pot_bb":h.pot() as f64/200.,"cost_bb":h.to_call().min(h.stack(q.hero)) as f64/200.,
        "live":h.live_count(),"street":format!("{:?}",h.street()),"details":policy.audit_details(&h)});
    if audit {response["river_range"]=json!(river_range::analyze(&h,a));}
    Ok(response)
}

fn main()->Result<(),Box<dyn std::error::Error>>{
    let mut file=BufReader::new(File::open(std::env::args().nth(1).ok_or("usage: zoom8probe MODEL")?)?);
    let mut magic=[0;8];file.read_exact(&mut magic)?;
    if &magic!=b"NR8MIX01"{return Err("wrong model format".into())}
    let (bps,cap,pre,_seed):(u32,u32,bool,u64)=bincode::deserialize_from(&mut file)?;
    if (bps,cap,pre)!=(500,5,false){return Err("probe requires frozen 5% / 5BB / no flop no drop".into())}
    let policy:StackPolicy=bincode::deserialize_from(file)?;
    let mut guard=false;
    let mut audit=false;
    for arg in std::env::args().skip(2) {
        match arg.as_str() {
            "--exact-river-guard"=>guard=true,
            "--river-range-audit"=>audit=true,
            _=>return Err(format!("unrecognized argument: {arg}").into()),
        }
    }
    for l in std::io::stdin().lock().lines(){
        let line=l?;
        let obj=serde_json::from_str::<Value>(&line);
        let id=obj.as_ref().ok().and_then(|v|v.get("id")).cloned();
        let result=obj.map_err(|e|e.to_string()).and_then(|v|serde_json::from_value::<Request>(v).map_err(|e|e.to_string())).and_then(|q|probe(&policy,q,guard,audit));
        println!("{}",result.unwrap_or_else(|error|json!({"id":id,"error":error})));
    } Ok(())
}
