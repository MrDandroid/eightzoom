// Linked to the archived judge's deal, policy sampling, betting and settlement code.
struct Rule {
    street: usize,
    early: String,
    late: String,
}

fn rule_for(value: &Value) -> Res<Option<Rule>> {
    if value.is_null() { return Ok(None); }
    let parts: Vec<_> = value.as_str().ok_or("rule")?.split('/').collect();
    if parts.len() != 3 { return Err("invalid selected cell".into()); }
    let street = ["preflop","flop","turn","river"].iter().position(|x| *x == parts[0]).ok_or("street")?;
    if !parts[1..].iter().all(|x| ["fold","passive","raise"].contains(x)) { return Err("action class".into()); }
    Ok(Some(Rule {street,early:parts[1].into(),late:parts[2].into()}))
}

fn action_class(action: Action) -> &'static str {
    match action {Action::Fold=>"fold",Action::CheckCall=>"passive",Action::RaiseTo(_)=>"raise"}
}

fn policy(spec: &Value) -> Res<Strategy> {
    let file = Path::new(spec["model"].as_str().ok_or("model")?);
    if digest(file)? != spec["model_sha256"] {return Err("model digest mismatch".into());}
    let buckets = Path::new(spec["buckets"].as_str().ok_or("bucket directory")?);
    Ok(Strategy::New(zoom8_mccfr::io::load(file,0,0)?,BucketTables::load(buckets)?))
}

fn main() -> Res<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len()!=5 { return Err("EARLY_SPEC LATE_SPEC SELECTED_RULES OUTPUT".into()); }
    let early_spec=doc(Path::new(&args[1]))?;
    let late_spec=doc(Path::new(&args[2]))?;
    let choices=doc(Path::new(&args[3]))?;
    if early_spec["training_seed"]!=late_spec["training_seed"] ||
       early_spec["game"]!=late_spec["game"] || early_spec["sizing"]!=late_spec["sizing"] ||
       early_spec["stage"]!=25_000_000 || late_spec["stage"]!=100_000_000 {return Err("unmatched policies".into());}
    let game:GameConfig=serde_json::from_value(late_spec["game"].clone())?;
    let sizing:BetSizing=serde_json::from_value(late_spec["sizing"].clone())?;
    let early=policy(&early_spec)?;
    let late=policy(&late_spec)?;
    let deck_seed=choices["deck_seed"].as_u64().ok_or("deck seed")?;
    let clusters=choices["clusters"].as_u64().ok_or("clusters")?;
    let rules=[rule_for(&choices["rules"]["categorical_spend_budget"])?,
               rule_for(&choices["rules"]["synthetic_stochastic_lag"])?];
    let mut writer=BufWriter::new(OpenOptions::new().write(true).create_new(true).open(&args[4])?);
    row(&mut writer,json!({"type":"header","selection_sha256":digest(Path::new(&args[3]))?,
        "seed":late_spec["training_seed"],"deck_seed":deck_seed,"clusters":clusters,
        "early":early_spec["model_sha256"],"late":late_spec["model_sha256"]}))?;
    for c in 0..clusters {
        let deal=Deal::random(&mut Rng::new(mix(deck_seed^mix(c))));
        for (i,rule) in rules.iter().enumerate() {
            let field=i+1;
            let mut net=[[0i64;8];3];
            let mut rake=[[0u64;8];3];
            let mut changes=[0u32;8];
            for seat in 0..8 {
                for (index,(model,edit)) in [(&early,None),(&late,None),(&late,rule.as_ref().map(|rule| (&early,rule)))].into_iter().enumerate() {
                    let outcome=hand(model,&game,&sizing,&deal,deck_seed,c,field,seat,0,false,edit)?;
                    net[index][seat]=outcome.net;
                    rake[index][seat]=outcome.rake;
                    if index==2 {changes[seat]=outcome.changes;}
                }
                if changes[seat]==0 && (net[1][seat]!=net[2][seat] || rake[1][seat]!=rake[2][seat]) {
                    return Err("unchanged trajectory diverged".into());
                }
            }
            row(&mut writer,json!({"c":c,"f":field,"net":net,"rake":rake,"changed":changes}))?;
        }
    }
    row(&mut writer,json!({"type":"summary","hands":clusters*16*3,"illegal":0,"settlement_errors":0}))?;
    writer.flush()?;writer.get_ref().sync_all()?;Ok(())
}
