#[derive(Clone, Copy)]
enum Arm {
    Street(u8),
    Pre { mask:u8, late_post:bool },
    First,
}
impl Arm {
    fn label(self)->String {
        match self {
            Self::Street(m)=>format!("street-{m}"),
            Self::Pre{mask,late_post}=>format!("pre-{mask}-post-{}",u8::from(late_post)),
            Self::First=>"first".to_owned(),
        }
    }
}
fn arms()->Vec<Arm>{
    let mut arms:Vec<_>=(0..16).map(Arm::Street).collect();
    for late_post in [false,true] {
        for mask in 1..15 {arms.push(Arm::Pre{mask,late_post});}
    }
    arms.push(Arm::First);
    arms
}
struct Pair{
    early:Store,late:Store,tables:BucketTables,sizing:BetSizing,
}
fn label(s:&State,a:Action)->&'static str {
    let h=s.hand();
    let hero=h.to_act();
    match a {
        Action::Fold=>"fold",
        Action::CheckCall if h.to_call()==0=>"check",
        Action::CheckCall if h.to_call()>=h.stack(hero)=>"allin_call",
        Action::CheckCall=>"call",
        Action::RaiseTo(to) if to==h.stack(hero)+h.street_commit(hero)=>"shove",
        Action::RaiseTo(_)=>"raise",
    }
}
fn paid(s:&State,a:Action)->u32{
    let h=s.hand();
    match a {
        Action::Fold=>0,
        Action::CheckCall=>h.to_call().min(h.stack(h.to_act())),
        Action::RaiseTo(target)=>target-h.street_commit(h.to_act()),
    }
}
fn factor(a:&str,b:&str,q1:usize,q2:usize)->u8{
    if (a=="shove" && b=="raise") || (a=="raise" && b=="shove"){0}
    else if a=="shove" || b=="shove"{1}
    else if q1==0 && q2==0{2}
    else {3}
}
fn load_version(meta:&Value)->ResultBox<Store>{
    let file=Path::new(meta["file"].as_str().ok_or("export path")?);
    let mut name=file.as_os_str().to_owned();
    name.push(".export.json");
    let source=Path::new(&name);
    let side=read(source)?;
    if sha(file)?!=meta["sha256"].as_str().ok_or("model checksum absent")? ||
        sha(source)?!=meta["export_sidecar_sha256"].as_str().ok_or("export sidecar checksum absent")? ||
        side["rules"]!=mixed::FORMAT_V2 || side["mode"]!="average_or_uniform" ||
        side["policy_sha256"]!=meta["sha256"] || side["iteration"]!=meta["stage"]{return Err("wrong export binding".into());}
    Ok(io::load(file,0,0)?)
}
fn walk(deal:&Deal,cfg:&GameConfig,deck_seed:u64,c:u64,field:usize,hero:usize,policy:&Pair,arm:Arm)
    ->ResultBox<(i64,u64,Option<Value>)>{
    let mut state=State::from_deal(cfg,deal);let mut hist=HistKey::new();
    let mut ord=[[0u64;4];8];let mut first=None;let mut steps=0;
    while !state.is_terminal(){
        let actor=state.to_act().ok_or("absent actor")?;
        let st=state.street().idx();
        let mut actions=ActionList::new();
        abstract_actions(&state,&policy.sizing,&mut actions);
        let menu=actions.as_slice();
        let u=action_uniform(deck_seed,c,field,hero,actor,st,ord[actor][st]);
        ord[actor][st]+=1;
        let pick=|is_late|learned(if is_late{&policy.late}else{&policy.early},&policy.tables,
            &state,&hist,&policy.sizing,menu,u,mixed::coarse_history_key);
        let index=if actor!=hero{opponent_index(field,&state,menu,u)} else {
            match arm {
                Arm::Street(mask)=>pick(mask&(1<<st)!=0)?.0,
                Arm::Pre{late_post,..} if st>0=>pick(late_post)?.0,
                Arm::First if st>0=>pick(true)?.0,
                Arm::First if first.is_some()=>pick(false)?.0,
                _=>{
                    let (p1,src1)=pick(false)?;
                    let (p2,src2)=pick(true)?;
                    if p1==p2{p1}else{
                        let a=menu[p1];let b=menu[p2];
                        let l1=label(&state,a);let l2=label(&state,b);
                        let k=factor(l1,l2,src1,src2);
                        match arm {
                            Arm::Pre{mask,..}=>if mask&(1<<k)!=0{p2}else{p1},
                            Arm::First=>{
                                let h=state.hand();
                                let context=if h.n_raises()>0{"facing_raise"}else if h.pot()>cfg.sb+3*cfg.bb{"limped"}else{"unopened"};
                                first=Some(json!({"factor":k,"context":context,"from":l1,"to":l2,"from_paid":paid(&state,a),
                                    "to_paid":paid(&state,b),"price":h.to_call(),"pot":h.pot(),"current_bet":h.current_bet(),
                                    "hero_stack":h.stack(hero),"initial_stack":cfg.stacks[hero],"early_source":src1,"late_source":src2}));
                                p2
                            }
                            _=>unreachable!(),
                        }
                    }
                }
            }
        };
        let a=*menu.get(index).ok_or("outside menu")?;let h=state.hand();
        if !match a{Action::Fold=>h.to_call()>0,Action::CheckCall=>true,
           Action::RaiseTo(to)=>h.raise_bounds().is_some_and(|(lo,hi)|(lo..=hi).contains(&to))}{return Err("illegal".into());}
        state.apply(a);hist=hist.pushed(index);steps+=1;
        if steps>4096{return Err("failed to finish".into());}
    }
    let u=state.payoffs(deal);let r=state.hand().rake_chips();
    if u!=state.hand().utilities() || u.iter().sum::<i64>()+r as i64!=0 ||
        u.iter().zip(cfg.stacks).any(|(&net,stack)|net < -i64::from(stack)){
        return Err("terminal validation".into());
    }
    Ok((u[hero],r,first))
}
fn run(f:&Value,base:&Path,seed:u64,dest:&Path)->ResultBox<()>{
    let path=base.join("dev.json");let schedule=read(&path)?;
    let h=sha(&path)?;
    if Some(h.as_str())!=f["layouts_sha256"]["dev"].as_str(){return Err("wrong dev schedule checksum".into());}
    let stacks=layouts(&schedule)?;
    let orbits:HashSet<_>=stacks.iter().copied().map(orbit).collect();
    if orbits.len()!=stacks.len(){return Err("reused layout in diagnostic".into());}
    let horizon=f["late_iteration"].as_u64().ok_or("horizon")?;
    for t in 0..horizon{
        if orbits.contains(&orbit(mixed::sample_stacks(seed,t))){return Err("diagnostic layout appeared in training".into());}
    }
    let early=&f["models"][format!("early-{seed}")];let late=&f["models"][format!("late-{seed}")];
    let bucket_path=Path::new(f["buckets"].as_str().ok_or("buckets")?);
    for (file,digest) in f["bucket_hashes"].as_object().ok_or("bucket checksums")? {
        if sha(&bucket_path.join(file))?!=digest.as_str().ok_or("bucket sha256")?{return Err("bucket files changed".into());}
    }
    let pair=Pair{early:load_version(early)?,late:load_version(late)?,tables:BucketTables::load(bucket_path)?,
        sizing:serde_json::from_value(f["sizing"].clone())?};
    let mut cfg:GameConfig=serde_json::from_value(f["game"].clone())?;
    let deck_seed=schedule["deck_seed"].as_u64().ok_or("deal seed")?;let n=stacks.len();let mut w=output(dest)?;
    emit(&mut w,json!({"type":"header","seed":seed,"clusters":n,"deck_seed":deck_seed,"early_sha256":early["sha256"],
        "late_sha256":late["sha256"],"layout_sha256":h,"training_layouts_scanned":horizon}))?;
    let arms=arms();
    for (idx,layout) in stacks.into_iter().enumerate(){
        cfg.stacks=layout;
        let c=idx as u64;let deal=Deal::random(&mut Rng::new(mix(deck_seed^mix(c))));
        for field in 0..3 {
            let mut net=serde_json::Map::new();
            let mut re=[0u64;8];let mut rl=[0u64;8];let mut details=Vec::new();
            for &arm in &arms{
                let mut pays=[0i64;8];
                for hero in 0..8{
                    let (u,r,first)=walk(&deal,&cfg,deck_seed,c,field,hero,&pair,arm)?;
                    pays[hero]=u;
                    match arm {
                        Arm::Street(0)=>re[hero]=r,
                        Arm::Street(15)=>rl[hero]=r,
                        Arm::First=>details.push(first),
                        _=>{}
                    }
                }
                net.insert(arm.label(),json!(pays));
            }
            emit(&mut w,json!({"type":"cluster","cluster":c,"field":field,"stacks":layout,"arms":net,
                "rake_early":re,"rake_late":rl,"first_context":details}))?;
        }
    }
    emit(&mut w,json!({"type":"summary","clusters":n,"full_hands":n*3*8*arms.len(),
        "illegal":0,"settlement_errors":0}))?;w.flush()?;w.get_ref().sync_all()?;Ok(())
}
fn main()->ResultBox<()>{
    let a:Vec<_>=std::env::args().skip(1).collect();
    if a.len()!=3{return Err("FREEZE TRAINING_SEED OUTPUT".into());}
    let freeze=Path::new(&a[0]);let f=read(freeze)?;
    run(&f,freeze.parent().ok_or("source folder")?,a[1].parse()?,Path::new(&a[2]))
}
