// Append to the published judge's state, sampling, model choice, and pure-hand functions.
struct Policies {
    early: Strategy,
    late: Strategy,
    game: GameConfig,
    sizing: BetSizing,
}

fn load_policy(spec: &Value) -> Res<Strategy> {
    let path = Path::new(spec["model"].as_str().ok_or("model path")?);
    let side = doc(Path::new(&format!("{}.export.json",path.display())))?;
    if spec["family"] != "new" || digest(path)? != spec["model_sha256"] ||
        side["policy_sha256"] != spec["model_sha256"] || side["seed"] != spec["training_seed"] ||
        side["iteration"] != spec["stage"] || side["rules"] != "zoom8-fixed-200bb-compact-v2" ||
        side["mode"] != "average_or_uniform" { return Err("incorrect policy binding".into()); }
    let table_path = Path::new(spec["buckets"].as_str().ok_or("buckets path")?);
    Ok(Strategy::New(zoom8_mccfr::io::load(path,0,0)?, BucketTables::load(table_path)?))
}

fn category(action: Action, menu: &[Action], state: &State) -> (&'static str,u32) {
    let h = state.hand();
    let actor = h.to_act();
    match action {
        Action::Fold => ("fold",0),
        Action::CheckCall if h.to_call()==0 => ("check",0),
        Action::CheckCall => ("call",h.to_call().min(h.stack(actor))),
        Action::RaiseTo(to) if to==h.stack(actor)+h.street_commit(actor) => ("all_in",to),
        Action::RaiseTo(to) if !menu.iter().any(|a| matches!(a,Action::RaiseTo(smaller) if *smaller<to)) => ("raise_small",to),
        Action::RaiseTo(to) => ("raise_large",to),
    }
}

struct Schedule<'a> {
    deal: &'a Deal,
    seed: u64,
    cluster: u64,
    field: usize,
    hero: usize,
    late_prefix: bool,
}

struct Branch {
    net: i64,
    rake: u64,
    visits: usize,
    event: Option<Value>,
}

// Execute a whole hand with the first k Hero actions taken from the prefix
// policy and every later Hero action taken from the fixed continuation policy.
fn branch(p:&Policies, s:&Schedule, k:usize) -> Res<Branch> {
    let mut state=State::from_deal(&p.game,s.deal);
    let mut hist=HistKey::new();
    let mut street_coins=[[0;4];8];
    let mut visits=0;
    let mut event=None;
    let trace=s.cluster<32;
    let mut actions=Vec::new();
    let mut steps=0;
    while !state.is_terminal() {
        let actor=state.to_act().ok_or("no actor")?;
        let st=state.street().idx();
        let u=action_uniform(s.seed,s.cluster,s.field,s.hero,actor,st,street_coins[actor][st]);
        street_coins[actor][st]+=1;
        let mut list=ActionList::new();
        abstract_actions(&state,&p.sizing,&mut list);
        let menu=list.as_slice();
        if menu.is_empty() || steps>=4096 {return Err("invalid menu or unterminated hand".into());}
        let h=state.hand();
        let pick=if actor!=s.hero {
            opponent_index(s.field,&state,menu,u)
        } else {
            visits+=1;
            // The compact policy uses only the native compact history key; archival
            // preflop prefix action indices are not consumed by this policy family.
            let choose=|model:&Strategy|choice(model,&state,&hist,&[],&p.sizing,menu.len(),u,false);
            if visits==k {
                let (oi,os,_)=choose(&p.early)?;
                let (ni,ns,_)=choose(&p.late)?;
                let old=*menu.get(oi).ok_or("old boundary index")?;
                let new=*menu.get(ni).ok_or("new boundary index")?;
                if oi!=ni {
                    let (on,ot)=category(old,menu,&state);
                    let (nn,nt)=category(new,menu,&state);
                    let mut value=json!({"hero":actor,"k":k,"street":st,"facing":h.to_call()!=0,
                        "old":on,"new":nn,"old_ticks":ot,"new_ticks":nt,"price_ticks":h.to_call(),
                        "pot_ticks":h.pot(),"raises":h.n_raises(),"old_src":os,"new_src":ns});
                    if trace {
                        let Strategy::New(_,tbl)=&p.early else {return Err("noncompact policy".into());};
                        let menu_labels:Vec<_>=menu.iter().map(|&a|category(a,menu,&state)).collect();
                        value["witness"]=json!({"path":actions,"board":h.board(),"hole":h.hole(actor),"actor":actor,
                            "coin":u,"menu":menu_labels,"old_index":oi,"new_index":ni,
                            "bucket":tbl.bucket(h.hole(actor),h.board()),"key":mixed::coarse_history_key(&state,&hist,&p.sizing)});
                    }
                    event=Some(value);
                }
                if s.late_prefix {ni} else {oi}
            } else {
                let use_late=(visits<=k)==s.late_prefix;
                choose(if use_late {&p.late} else {&p.early})?.0
            }
        };
        let act=*menu.get(pick).ok_or("outside legal menu")?;
        if !match act {Action::Fold=>h.to_call()>0,Action::CheckCall=>true,
            Action::RaiseTo(to)=>h.raise_bounds().is_some_and(|(a,b)|to>=a&&to<=b)} {
            return Err("illegal action".into());
        }
        if trace {actions.push(pick);}
        state.apply(act);
        hist=hist.pushed(pick);
        steps+=1;
    }
    let nets=state.payoffs(s.deal);
    let rake=state.hand().rake_chips();
    if nets!=state.hand().utilities() || nets.iter().sum::<i64>()+rake as i64!=0 ||
        nets.iter().zip(p.game.stacks).any(|(&net,stack)|net < -i64::from(stack)) {
        return Err("settlement mismatch".into());
    }
    Ok(Branch{net:nets[s.hero],rake,visits,event})
}

// A boundary that selects the same actual action has identical outcomes. We replay
// even those switches to check this equality on all deals and both orientations.
fn decompose(p:&Policies,s:&Schedule,events:&mut Vec<Value>) -> Res<(i64,i64,u64,u64,usize)> {
    let initial=branch(p,s,0)?;
    let target=branch(p,s,usize::MAX)?;
    let visits=target.visits;
    let mut previous=(initial.net,initial.rake);
    let mut total=0;
    for k in 1..=visits {
        let next=branch(p,s,k)?;
        if next.visits<k {return Err("unreached prefix decision".into());}
        let (old,new)=if s.late_prefix {(previous.0,next.net)} else {(next.net,previous.0)};
        if let Some(mut event)=next.event {
            event["delta"]=json!(new-old);
            if let Some(w)=event.get_mut("witness") {
                w["early_net"]=json!(old);
                w["late_net"]=json!(new);
            }
            events.push(event);
            total+=new-old;
        } else if previous!=(next.net,next.rake) {
            return Err("unchanged decision altered continuation".into());
        }
        previous=(next.net,next.rake);
    }
    let (early,late)=if s.late_prefix {(&initial,&target)} else {(&target,&initial)};
    if previous!=(target.net,target.rake) || total!=late.net-early.net {
        return Err("endpoint telescope mismatch".into());
    }
    Ok((early.net,late.net,early.rake,late.rake,visits))
}

fn main()->Res<()> {
    let args:Vec<String>=std::env::args().skip(1).collect();
    if args.len()!=5 {return Err("EARLY_SPEC LATE_SPEC PROTOCOL ORIENTATION NEW_OUTPUT".into());}
    let a=doc(Path::new(&args[0]))?;
    let b=doc(Path::new(&args[1]))?;
    if a["stage"]!=25_000_000 || b["stage"]!=100_000_000 ||
        ["training_seed","game","sizing","buckets","bucket_hashes"].iter().any(|k|a[*k]!=b[*k]) {
        return Err("incompatible endpoints".into());
    }
    let late_prefix=match args[3].as_str() {"late_prefix"=>true,"early_prefix"=>false,_=>return Err("orientation".into())};
    let protocol=doc(Path::new(&args[2]))?;
    let seed=protocol["evaluation"]["deck_seed"].as_u64().ok_or("deck seed")?;
    let n=protocol["evaluation"]["clusters"].as_u64().ok_or("clusters")?;
    let p=Policies{early:load_policy(&a)?,late:load_policy(&b)?,game:serde_json::from_value(a["game"].clone())?,
        sizing:serde_json::from_value(a["sizing"].clone())?};
    let mut w=BufWriter::new(OpenOptions::new().create_new(true).write(true).open(&args[4])?);
    row(&mut w,json!({"type":"header","training_seed":a["training_seed"],"orientation":args[3],
        "deck_seed":seed,"clusters":n,"protocol_sha256":digest(Path::new(&args[2]))?,
        "early_sha256":a["model_sha256"],"late_sha256":b["model_sha256"]}))?;
    for cluster in 0..n {
        let deal=Deal::random(&mut Rng::new(mix(seed^mix(cluster))));
        for field in [1,2] {
            let mut early=[0;8];let mut late=[0;8];let mut early_rake=[0;8];let mut late_rake=[0;8];
            let mut visits=[0;8];let mut events=Vec::new();
            for hero in 0..8 {
                let schedule=Schedule{deal:&deal,seed,cluster,field,hero,late_prefix};
                (early[hero],late[hero],early_rake[hero],late_rake[hero],visits[hero])=
                    decompose(&p,&schedule,&mut events)?;
            }
            row(&mut w,json!({"type":"cluster","cluster":cluster,"field":field,"early":early,"late":late,
                "early_rake":early_rake,"late_rake":late_rake,"visits":visits,"events":events}))?;
        }
    }
    row(&mut w,json!({"type":"summary","hands":n*16,"illegal":0,"settlement_errors":0}))?;
    w.flush()?;w.get_ref().sync_all()?;
    Ok(())
}
