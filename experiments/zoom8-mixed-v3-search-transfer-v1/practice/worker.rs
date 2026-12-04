use std::io::BufRead;
use zoom8_mccfr::cards::card_str;

fn request(v: &Value, profile: &GameConfig, policy: &Policy) -> Res<Value> {
    let started=Instant::now();
    let deck_seed=v["deck"].as_u64().ok_or("private hand seed missing")?;
    let action_seed=v["coin"].as_u64().ok_or("action seed missing")?;
    let hero=v["hero"].as_u64().ok_or("human seat missing")? as usize;
    if hero>=8 { return Err("invalid human seat".into()); }
    let mut cfg=profile.clone();
    cfg.stacks=serde_json::from_value(v["stacks"].clone())?;
    if cfg.stacks.iter().any(|n| !(10000..=60000).contains(n)) {return Err("stack outside 50-300 BB".into());}
    let path: Vec<usize>=serde_json::from_value(v["path"].clone())?;
    let deal=Deal::random(&mut Rng::new(deck_seed));
    let mut state=State::from_deal(&cfg,&deal);
    let mut history=HistKey::new();
    let mut ord=[[0;4];8];
    let mut events=vec![];
    for (t,&index) in path.iter().enumerate(){
        let actor=state.to_act().ok_or("after terminal")?;
        let street=state.street().idx();
        let mut menu=ActionList::new();
        abstract_actions(&state,&policy.sizing,&mut menu);
        let act=*menu.as_slice().get(index).ok_or("outside the frozen action menu")?;
        let h=state.hand();
        let (label, paid)=match act{
            Action::Fold=>("fold",0),
            Action::CheckCall if h.to_call()==0=>("check",0),
            Action::CheckCall=>("call",h.to_call().min(h.stack(actor))),
            Action::RaiseTo(n)=>("raise_to",n),
        };
        events.push(json!({"id":t,"seat":actor,"street":(["preflop","flop","turn","river"][street]),
                           "action":label,"amount_ticks":paid}));
        ord[actor][street]+=1;
        history=history.pushed(index);
        state.apply(act);
    }
    let h=state.hand();
    let terminal=state.is_terminal();
    let payout=if terminal {Some(state.payoffs(&deal))} else {None};
    if let Some(p)=payout {if p!=h.utilities() || p.iter().sum::<i64>()+h.rake_chips() as i64!=0 {return Err("settlement verification failed".into());}}
    let seats: Vec<_>=(0..8).map(|s|{
        let revealed=s==hero || (terminal && h.live_count()>1 && !h.folded(s));
        let cards=if revealed {Some(h.hole(s).map(card_str))} else {None};
        let stack=if let Some(p)=payout {(cfg.stacks[s] as i64+p[s]) as u32}else{h.stack(s)};
        json!({"seat":s,"name":format!("V3 {:02}",s+1),"position":(["SB","BB","UTG","UTG+1","LJ","HJ","CO","BTN"][s]),
               "stack_ticks":stack,"bet_ticks":if terminal {0}else{h.street_commit(s)},"cards":cards,
               "status":if h.folded(s){"folded"}else if h.all_in(s){"allin"}else{"active"}})
    }).collect();
    let mut options=vec![];
    let mut decision=Value::Null;
    if let Some(actor)=state.to_act(){
        let st=state.street().idx();
        let mut menu=ActionList::new();abstract_actions(&state,&policy.sizing,&mut menu);
        let m=menu.as_slice();
        for act in m {options.push(match *act{
            Action::Fold=>json!({"action":"fold"}),
            Action::CheckCall=>json!({"action":if h.to_call()>0{"call"}else{"check"},"amount_ticks":h.to_call().min(h.stack(actor))}),
            Action::RaiseTo(n)=>json!({"action":"raise_to","amount_ticks":n}),
        });}
        if actor!=hero && v["decide"].as_bool()==Some(true){
            let coin=action_uniform(action_seed,0,0,actor,actor,st,ord[actor][st]);
            let (direct,src)=policy.direct(&state,&history,m,coin)?;
            let mut chosen=direct;
            let mut label="BLUEPRINT";
            let mut status="DIRECT";
            if m.len()>1 && river_search::eligible(&state){
                let result=river_search::choose(&cfg,&policy.sizing,&policy.tables,&policy.store,&policy.store,actor,h.hole(actor),h.board().try_into()?,&path,direct,
                    mix(0xa72c6f149b5e6d31 ^ history.key() ^ 11),started)?;
                chosen=result.index; status=result.status; label="RIVER";
            }
            if !m.get(chosen).is_some_and(|a|legal(&state,*a)){return Err("policy selected an illegal action".into());}
            let elapsed=started.elapsed().as_micros() as u64;
            if label=="RIVER" && elapsed>5_000_000 {
                chosen=direct;status="DEADLINE_FALLBACK";
            }
            decision=json!({"seat":actor,"step":path.len(),"street":st,"stage":label,"support":SUPPORT[src],
                "direct":direct,"chosen":chosen,"status":status,"elapsed_us":elapsed,
                "key":mixed::price_history_key(&state,&history,&policy.sizing),"bucket":policy.tables.bucket(h.hole(actor),h.board())});
        }
    }
    Ok(json!({"hero_seat":hero,"button":h.button(),"to_act":state.to_act(),"hand_over":terminal,"pot_ticks":h.pot(),
        "board":h.board().iter().copied().map(card_str).collect::<Vec<_>>(),"seats":seats,"events":events,
        "street":(["preflop","flop","turn","river"][state.street().idx()]),"options":options,"decision":decision,
        "config":{"stack_mode":"mixed"},"result":payout.map(|p|json!({"hero_net_ticks":p[hero],"net_ticks":p,"rake_ticks":h.rake_chips()}))}))
}

fn main()->Res<()> {
    let args:Vec<_>=std::env::args().collect();
    let meta=read(Path::new(args.get(1).ok_or("missing V3 policy specification")?))?;
    if meta["seed"]!=11 || meta["stage"]!=16_711_680 || meta["rules"]!=mixed::FORMAT_V3 {return Err("wrong strategy".into());}
    let file=Path::new(meta["file"].as_str().ok_or("model file missing")?);
    let expected="f67899507cafb1c26c7a09bbd0b2d7464349c721f53da10e0980864ccac3ca27";
    if sha(file)?!=expected {return Err("model digest changed".into());}
    let buckets=Path::new(meta["buckets"].as_str().ok_or("buckets missing")?);
    for (name,digest) in meta["bucket_hashes"].as_object().ok_or("bucket manifest missing")? {
        if sha(&buckets.join(name))?!=digest.as_str().ok_or("bucket digest missing")? {return Err("bucket hash mismatch".into());}
    }
    let cfg:GameConfig=serde_json::from_value(meta["game"].clone())?;
    if (cfg.players,cfg.sb,cfg.bb,cfg.rake_bps,cfg.cap_bb,cfg.rake_preflop)!=(8,100,200,500,10,false){return Err("unexpected rules".into());}
    let policy=Policy{store:io::load(file,0,0).map_err(|e|e.to_string())?,
        tables:BucketTables::load(buckets).map_err(|e|e.to_string())?,sizing:serde_json::from_value(meta["sizing"].clone())?};
    if args.len()!=2{return Err("expected one frozen model specification".into());}
    for line in std::io::stdin().lock().lines(){
        let v:Value=serde_json::from_str(&line?)?;
        let value=match request(&v,&cfg,&policy){Ok(s)=>s,Err(e)=>json!({"error":e.to_string()})};
        println!("{}",serde_json::to_string(&value)?);std::io::stdout().flush()?;
    }
    Ok(())
}
