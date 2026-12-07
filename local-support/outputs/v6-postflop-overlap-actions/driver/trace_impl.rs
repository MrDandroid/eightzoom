type Error = Box<dyn std::error::Error>;
#[derive(Clone, Copy, Serialize)]
struct Pressure { actor: usize, pot: u32, call: u32, previous: u32, to: u32,
    increment: u32, allin: bool, prior_raises: u8 }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Outcome { net: i64, rake: u64 }

#[derive(Clone)]
struct PathState {
    st: State, hist: HistKey, ord: [[u64; 4]; 8], steps: usize, pressure: Option<Pressure>
}
struct Context<'a> {
    early: &'a Store, late: &'a Store, cfg:&'a Config, tables:&'a BucketTables,
    deal:&'a Deal, seed:u64, cluster:u64, field:usize, hero:usize,
}
struct Selection {
    actor:usize, u:f64, lc:usize, ll:usize, different:Option<(Choice,Choice,u64)>,
}

fn select(ctx:&Context, path:&mut PathState, menu:&[Action]) -> Result<Selection, Error> {
    let st=&path.st;
    let actor=st.to_act().ok_or("no current actor")?;
    let s=st.street().idx();
    let ord=&mut path.ord[actor][s];
    let u=action_uniform(ctx.seed,ctx.cluster,ctx.field,ctx.hero,actor,s,*ord);
    *ord+=1;
    path.steps+=1;
    if path.steps>4096 || menu.is_empty() { return Err("hand exceeds decision limit or empty menu".into()); }
    if actor!=ctx.hero {
        let ix=opponent_index(ctx.field,st,menu,u);
        return Ok(Selection {actor,u,lc:ix,ll:ix,different:None});
    }
    let key=ctx.cfg.key(st,&path.hist);
    let bucket=ctx.tables.bucket(st.hand().hole(actor),st.hand().board());
    let late=model_choice(ctx.late,key,bucket,menu,u,UnknownPolicy::Uniform);
    if matches!(late.source,Source::Shape|Source::NonPositive) {return Err("invalid final model".into());}
    let ll=late.index;
    if s==0 || late.source!=Source::Matched {
        return Ok(Selection{actor,u,lc:ll,ll,different:None});
    }
    let early=model_choice(ctx.early,key,bucket,menu,u,UnknownPolicy::Uniform);
    let both=Support::classify(early.source,late.source)?==Support::Both;
    let lc=if both {early.index} else {ll};
    let different=(lc!=ll).then_some((early,late,key));
    Ok(Selection{actor,u,lc,ll,different})
}
fn apply(path:&mut PathState, menu:&[Action], ix:usize) -> Result<(), Error> {
    let action=*menu.get(ix).ok_or("out-of-menu index")?;
    let old=path.st.street();
    let h=path.st.hand();
    let actor=h.to_act();
    match action {
        Action::Fold if h.to_call()==0 => return Err("free fold".into()),
        Action::RaiseTo(to) => {
            if !h.raise_bounds().is_some_and(|(lo,hi)| (lo..=hi).contains(&to)) {
                return Err("out-of-bounds raise".into());
            }
            path.pressure=Some(Pressure{actor,pot:h.pot(),call:h.to_call().min(h.stack(actor)),
                previous:h.current_bet(),to,increment:to-h.current_bet(),
                allin:to==h.stack(actor)+h.street_commit(actor),prior_raises:h.n_raises()});
        }
        _=>{}
    }
    path.st.apply(action);
    if !path.st.is_terminal() && path.st.street()!=old { path.pressure=None; }
    path.hist=path.hist.pushed(ix);
    Ok(())
}
fn settle(ctx:&Context, path:&PathState) -> Result<Outcome,Error> {
    let net=path.st.payoffs(ctx.deal);
    let rake=path.st.hand().rake_chips();
    if net.iter().sum::<i64>()!=-(rake as i64) {return Err("rake conservation failure".into());}
    Ok(Outcome {net:net[ctx.hero],rake})
}
// Both branches at an event use exactly this same full-hand LC continuation.
fn continue_lc(ctx:&Context, at:&PathState, menu:&[Action], ix:usize)->Result<Outcome,Error>{
    let mut path=at.clone();
    apply(&mut path,menu,ix)?;
    while !path.st.is_terminal() {
        let mut actions=ActionList::new();
        abstract_actions(&path.st,&ctx.cfg.sizing,&mut actions);
        let selected=select(ctx,&mut path,actions.as_slice())?;
        apply(&mut path,actions.as_slice(),selected.lc)?;
    }
    settle(ctx,&path)
}
fn describe(st:&State,action:Action)->(&'static str,u32){
    let h=st.hand();
    let a=h.to_act();
    let c=h.street_commit(a);
    let max=c+h.stack(a);
    match action {
        Action::Fold=>("fold",c),
        Action::CheckCall if h.can_check()=>("check",c),
        Action::CheckCall if h.to_call()>=h.stack(a)=>("call_allin",max),
        Action::CheckCall=>("call",c+h.to_call()),
        Action::RaiseTo(to) => (match (h.current_bet()>0,to==max) {
            (false,false)=>"bet", (false,true)=>"bet_allin",
            (true,false)=>"raise", (true,true)=>"raise_allin"
        },to),
    }
}
fn paired_hand(ctx:&Context,game:&GameConfig,events:&mut Vec<Value>)->Result<(Outcome,Outcome),Error>{
    let mut path=PathState{st:State::from_deal(game,ctx.deal),hist:HistKey::new(),
                           ord:[[0;4];8],steps:0,pressure:None};
    let mut first_lc=None;
    let mut previous_new=None;
    let mut attributed_net=0;
    let mut attributed_rake=0;
    while !path.st.is_terminal() {
        let mut actions=ActionList::new();
        abstract_actions(&path.st,&ctx.cfg.sizing,&mut actions);
        let menu=actions.as_slice();
        let selected=select(ctx,&mut path,menu)?;
        if let Some((early,late,key))=selected.different {
            let a=continue_lc(ctx,&path,menu,selected.lc)?;
            let b=continue_lc(ctx,&path,menu,selected.ll)?;
            if previous_new.is_some_and(|x|x!=a) {return Err("consecutive switch identity failed".into());}
            first_lc.get_or_insert(a);
            previous_new=Some(b);
            attributed_net+=b.net-a.net;
            attributed_rake+=b.rake as i64-a.rake as i64;
            let h=path.st.hand();
            let actor=selected.actor;
            let faced=if h.can_check() {"free"} else {
                let w=path.pressure.ok_or("missing public wager")?;
                if w.actor==actor || w.to!=h.current_bet() {return Err("invalid public wager".into());}
                if w.previous==0 {"bet"} else {"raise"}
            };
            let (old,old_to)=describe(&path.st,menu[selected.lc]);
            let (new,new_to)=describe(&path.st,menu[selected.ll]);
            events.push(json!({"hero":ctx.hero,"step":path.steps,"street":path.st.street().idx(),
                "facing":faced,"pressure":if h.can_check(){None}else{path.pressure},
                "pot":h.pot(),"wager":h.current_bet(),"stack":h.stack(actor),
                "commit":h.street_commit(actor),"price":h.to_call().min(h.stack(actor)),"uncapped_price":h.to_call(),
                "live":h.live_count(),"legal_raise_bounds":h.raise_bounds(),"hero_hole":h.hole(actor),"board":h.board(),
                "old":old,"new":new,"old_to":old_to,"new_to":new_to,"old_index":selected.lc,"new_index":selected.ll,
                "old_probs":early.weights,"new_probs":late.weights,"menu":menu,"u":selected.u,
                "hist":path.hist.key(),"key":key,"bucket":early.bucket,"old_cf_ticks":a.net,"new_cf_ticks":b.net,
                "old_cf_rake":a.rake,"new_cf_rake":b.rake}));
        }
        apply(&mut path,menu,selected.ll)?;
    }
    let ll=settle(ctx,&path)?;
    let lc=first_lc.unwrap_or(ll);
    if previous_new.is_some_and(|x|x!=ll) || ll.net-lc.net!=attributed_net
        || ll.rake as i64-lc.rake as i64!=attributed_rake {return Err("full-hand attribution identity failed".into());}
    Ok((lc,ll))
}
fn run_pairs(out:&mut BufWriter<File>,early:&Store,late:&Store,cfg:&Config,tables:&BucketTables,clusters:u64,seed:u64)->Result<(),Error>{
    let mut pairs=0u64;
    let mut decision_events=0usize;
    for (field,name) in FIELD_NAMES.iter().enumerate(){
        for cluster in 0..clusters {
            let game=cfg.game_for_cluster(seed,cluster);
            let deal=Deal::random(&mut Rng::new(mix(seed^mix(cluster))));
            let mut events=Vec::new();
            let (mut lc,mut ll)=([0i64;8],[0i64;8]);
            let (mut lc_rake,mut ll_rake)=([0u64;8],[0u64;8]);
            for hero in 0..8 {
                let ctx=Context{early,late,cfg,tables,deal:&deal,seed,cluster,field,hero};
                let (a,b)=paired_hand(&ctx,&game,&mut events)?;
                lc[hero]=a.net;ll[hero]=b.net;lc_rake[hero]=a.rake;ll_rake[hero]=b.rake;
                pairs+=1;
            }
            decision_events+=events.len();
            write_row(out,json!({"type":"cluster","field":name,"cluster":cluster,"lc_ticks":lc,"ll_ticks":ll,"lc_rake":lc_rake,"ll_rake":ll_rake,
                                  "events":events,"illegal_count":0,"conservation_failures":0}))?;
        }
    }
    write_row(out,json!({"type":"summary","complete_hand_pairs":pairs,"decision_events":decision_events,"illegal_count":0,"conservation_failures":0,"accepted":true}))?;
    Ok(())
}
