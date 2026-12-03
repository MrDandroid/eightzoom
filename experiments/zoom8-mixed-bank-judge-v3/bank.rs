// Only the source of the per-hand weights differs from the frozen V2 native hand loop.
fn learned(
    store: &Store, tables: &BucketTables, s: &State, hist: &HistKey, sizing: &BetSizing,
    menu: &[Action], u: f64, key: fn(&State,&HistKey,&BetSizing)->u64,
) -> ResultBox<(usize, usize)> {
    let hand=s.hand();
    let b=tables.bucket(hand.hole(hand.to_act()), hand.board());
    let uniform=(u*menu.len() as f64) as usize;
    let Some(slot)=store.lookup(key(s,hist,sizing), b) else {return Ok((uniform,2))};
    if usize::from(slot.n_actions)!=menu.len() {return Err("raw checkpoint/legal menu shape".into());}
    let mut probs=vec![0.;menu.len()];
    // Store::strategy implements the training-time positive-regret policy and its native
    // all-nonpositive fallback. The deployment source records missing rows separately.
    store.strategy(slot,&mut probs);
    if probs.iter().any(|x| !x.is_finite() || *x<0.) || (probs.iter().sum::<f32>()-1.).abs()>1e-5 {
        return Err("invalid regret-matching distribution".into());
    }
    let positive=store.regrets(slot).iter().any(|r|r.load(Relaxed)>0);
    Ok((sample(&probs,u),if positive {0} else {1}))
}

fn ticket(seed:u64, deal:u64, hero:u64, rep:u64, count:usize)->usize {
    let value=mix((seed^0xd69b50f7f56686d9)^mix(deal+0x51)^mix(hero+0x71)^mix(rep+0x91));
    (value>>(64-count.trailing_zeros())) as usize
}

fn evaluate(f:&Value, base:&Path, phase:&str, n:usize, arm:&str, dest:&Path)->ResultBox<()> {
    let layout=base.join(format!("{phase}.json"));
    let digest=sha(&layout)?;
    if digest!=f["layouts_sha256"][phase].as_str().ok_or("schedule hash")? {return Err("layout mismatch".into());}
    let spec=read(&layout)?;
    let seed=spec["deck_seed"].as_u64().ok_or("deck seed")?;
    let stacks=layouts(&spec)?;
    if n==0 || n>stacks.len() {return Err("schedule size".into());}
    let meta=&f["models"][arm];
    let manifest=Path::new(meta["file"].as_str().ok_or("bank manifest path")?);
    let manifest_digest=sha(manifest)?;
    if Some(manifest_digest.as_str())!=meta["sha256"].as_str() {return Err("bank manifest digest".into());}
    let bank=read(manifest)?;
    let root=manifest.parent().ok_or("manifest directory")?;
    let components=bank["components"].as_array().ok_or("component list")?;
    let k=components.len();
    if !k.is_power_of_two() || k<2 || k>64 || meta["count"].as_u64()!=Some(k as u64) ||
        bank["format"]!="zoom8-instantaneous-bank-v1" || bank["profile"]!=mixed::FORMAT_V2 ||
        bank["seed"]!=meta["seed"] || bank["selection"]!="uniform-per-seat-per-hand" ||
        bank["bucket_hashes"]!=f["bucket_hashes"] {return Err("bank semantics".into());}
    let mut stores=Vec::with_capacity(k);
    for component in components {
        let path=root.join(component["path"].as_str().ok_or("raw path")?);
        if Some(sha(&path)?.as_str())!=component["sha256"].as_str() {return Err("component hash".into());}
        stores.push(io::load(&path,0,0)?);
    }
    let dir=Path::new(f["buckets"].as_str().ok_or("buckets")?);
    for (name,digest) in f["bucket_hashes"].as_object().ok_or("bucket hashes")? {
        if Some(sha(&dir.join(name))?.as_str())!=digest.as_str() {return Err("bucket tables changed".into());}
    }
    let tables=BucketTables::load(dir)?;
    let sizing:BetSizing=serde_json::from_value(f["sizing"].clone())?;
    let mut cfg:GameConfig=serde_json::from_value(f["game"].clone())?;
    let policies:Vec<_>=stores.iter().map(|s| Policy{store:Some(s),tables:&tables,arm,
        sizing:sizing.clone(),public_key:mixed::coarse_history_key}).collect();
    let mut w=output(dest)?;
    emit(&mut w,json!({"type":"header","arm":arm,"model_sha256":manifest_digest,"phase":phase,
        "deals":n,"deck_seed":seed,"schedule_sha256":digest,"game":cfg,"sizing":sizing,"replicates":4,"bank_size":k}))?;
    for (i,layout) in stacks.into_iter().take(n).enumerate() {
        cfg.stacks=layout;
        let c=i as u64;
        let deal=Deal::random(&mut Rng::new(mix(seed^mix(c))));
        for field in 0..3 {
            let mut nets=[[0i64;8];4];let mut rakes=[[0u64;8];4];
            let mut indices=[[0usize;8];4];let mut support=[[0u32;3];4];
            let mut audit=Vec::new();
            for rep in 0..4 {
                let mut traces=Vec::new();
                for seat in 0..8 {
                    let m=ticket(seed,c,seat as u64,rep as u64,k);
                    let (net,rake,visits,trace)=hand(&deal,&cfg,seed,c,field,seat,&policies[m],i<16)?;
                    nets[rep][seat]=net;rakes[rep][seat]=rake;indices[rep][seat]=m;
                    for st in 0..4 {for src in 0..3 {support[st][src]+=visits[st][src];}}
                    if i<16 {traces.push(trace);}
                }
                if i<16 {audit.push(traces);}
            }
            let mut row=json!({"type":"cluster","cluster":c,"field":field,"stacks":layout,"nets":nets,
                "rakes":rakes,"components":indices,"support":support});
            if i<16 {row["audit"]=json!(audit);row["deck"]=json!(deal.deck.as_slice());}
            emit(&mut w,row)?;
        }
    }
    emit(&mut w,json!({"type":"summary","complete_hands":n*3*8*4,"illegal":0,"settlement_errors":0}))?;
    w.flush()?;w.get_ref().sync_all()?;Ok(())
}
fn main()->ResultBox<()> {
    let a:Vec<_>=std::env::args().skip(1).collect();
    if a==["capabilities"] {println!("{{\"format\":\"zoom8-instantaneous-bank-v1\",\"draws_per_hand\":4}}");return Ok(());}
    if a.len()!=6 || a[0]!="eval" {return Err("eval FREEZE PHASE DEALS ARM OUTPUT".into());}
    let f=Path::new(&a[1]);
    evaluate(&read(f)?,f.parent().ok_or("freeze folder")?,&a[2],a[3].parse()?,&a[4],Path::new(&a[5]))
}
