#[derive(Default)]
struct Sum {
    visits:u64, weights:[[f64;3];2], sampled:[[u64;3];3], delta:[[i64;3];3],
    agree_pure_early:u64, multi:u64,
}
fn category(st:&State, a:Action)->usize {
    match describe(st,a).0 {
        "check"=>0, "bet"=>1, "bet_allin"=>2, other=>panic!("unexpected free-flop action {other}")
    }
}
fn record(ctx:&Context, path:&PathState, menu:&[Action], sel:&Selection, sums:&mut BTreeMap<(u64,u32),Sum>) -> Result<(), Error> {
    let st=&path.st;
    if sel.actor!=ctx.hero || st.street()!=Street::Flop || !st.hand().can_check() || menu.len()<2 { return Ok(()); }
    let key=ctx.cfg.key(st,&path.hist);
    let bucket=ctx.tables.bucket(st.hand().hole(ctx.hero),st.hand().board());
    let early=model_choice(ctx.early,key,bucket,menu,sel.u,UnknownPolicy::Uniform);
    let late=model_choice(ctx.late,key,bucket,menu,sel.u,UnknownPolicy::Uniform);
    if Support::classify(early.source,late.source)?!=Support::Both { return Ok(()); }
    assert_eq!(sel.lc,early.index); assert_eq!(sel.ll,late.index);
    let sums=sums.entry((key,bucket)).or_default();
    sums.visits+=1;
    sums.multi+=u64::from(st.hand().live_count()>2);
    let mut raw=[[0.;3];2];
    for (n, choice) in [early,late].iter().enumerate() {
        let weights=choice.weights.as_ref().unwrap();
        let t=weights.iter().map(|v|f64::from(*v)).sum::<f64>();
        assert!((t-1.).abs()<1e-5);
        for (&a,w) in menu.iter().zip(weights) { raw[n][category(st,a)]+=f64::from(*w)/t; }
        for j in 0..3 {sums.weights[n][j]+=raw[n][j];}
    }
    if raw[0].iter().copied().fold(0.0,f64::max)>0.999 {sums.agree_pure_early+=1;}
    let a=category(st,menu[sel.lc]); let b=category(st,menu[sel.ll]);
    sums.sampled[a][b]+=1;
    if (a==1 && b==0) || (b==1 && a==0) {
        let before=continue_lc(ctx,path,menu,sel.lc)?;
        let after=continue_lc(ctx,path,menu,sel.ll)?;
        sums.delta[a][b]+=after.net-before.net;
    }
    Ok(())
}
fn run_pairs(out:&mut BufWriter<File>,early:&Store,late:&Store,cfg:&Config,tables:&BucketTables,clusters:u64,seed:u64)->Result<(),Error>{
    let mut sums=BTreeMap::new();
    let mut fields=[0i64;3];
    let mut n=0;
    for field in 0..3 {
        for cluster in 0..clusters {
            let game=cfg.game_for_cluster(seed,cluster);
            let deal=Deal::random(&mut Rng::new(mix(seed^mix(cluster))));
            let mut returns=[0i64;8];
            let mut rakes=[0u64;8];
            for hero in 0..8 {
                let ctx=Context{early,late,cfg,tables,deal:&deal,seed,cluster,field,hero};
                let mut path=PathState{st:State::from_deal(&game,&deal),hist:HistKey::new(),ord:[[0;4];8],steps:0,pressure:None};
                while !path.st.is_terminal() {
                    let mut acts=ActionList::new(); abstract_actions(&path.st,&cfg.sizing,&mut acts);
                    let menu=acts.as_slice(); let sel=select(&ctx,&mut path,menu)?;
                    record(&ctx,&path,menu,&sel,&mut sums)?;
                    apply(&mut path,menu,sel.ll)?;
                }
                let end=settle(&ctx,&path)?;
                fields[field]+=end.net; returns[hero]=end.net; rakes[hero]=end.rake;n+=1;
            }
            write_row(out,json!({"type":"cluster","cluster":cluster,"field":FIELD_NAMES[field],"ll_ticks":returns,"ll_rake":rakes}))?;
        }
    }
    for ((key,bucket),r) in sums.iter() {
        write_row(out,json!({"type":"probe","key":key,"bucket":bucket,"visits":r.visits,"weights":r.weights,"sampled":r.sampled,"delta":r.delta,"early_pure":r.agree_pure_early,"multi":r.multi}))?;
    }
    write_row(out,json!({"type":"summary","hands":n,"net_ticks_by_field":fields,"keys":sums.len()}))?;
    Ok(())
}
