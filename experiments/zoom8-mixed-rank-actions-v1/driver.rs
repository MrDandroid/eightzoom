#[derive(Clone,Copy)]
enum Probe { Passive, SmallJam, PaidCall, FreeBet, PricedRaise }
#[derive(Clone,Copy)]
struct Arm { label:&'static str, streets:u8, source:u8, probe:Probe }
fn arms()->Vec<Arm> {
    let mut a=Vec::new();
    const MASK:[&str;16]=["late","pass-1","pass-2","pass-3","pass-4","pass-5","pass-6","pass-7","pass-8",
        "pass-9","pass-10","pass-11","pass-12","pass-13","pass-14","pass-all"];
    for (m,label) in MASK.iter().enumerate() { a.push(Arm{label,streets:m as u8,source:0,probe:Probe::Passive}); }
    for (label,streets,source,probe) in [
        ("matched-pass",15,1,Probe::Passive),("unsupported-pass",15,2,Probe::Passive),
        ("pre-matched-pass",1,1,Probe::Passive),("pre-unsupported-pass",1,2,Probe::Passive),
        ("post-matched-pass",14,1,Probe::Passive),("post-unsupported-pass",14,2,Probe::Passive),
        ("pre-jam-small",1,0,Probe::SmallJam),("pre-matched-jam-small",1,1,Probe::SmallJam),
        ("pre-unsupported-jam-small",1,2,Probe::SmallJam),("flop-jam-small",2,0,Probe::SmallJam),
        ("turn-jam-small",4,0,Probe::SmallJam),("river-jam-small",8,0,Probe::SmallJam),
        ("pre-call-fold",1,0,Probe::PaidCall),("flop-call-fold",2,0,Probe::PaidCall),
        ("turn-call-fold",4,0,Probe::PaidCall),("river-call-fold",8,0,Probe::PaidCall),
        ("flop-freebet-check",2,0,Probe::FreeBet),("turn-freebet-check",4,0,Probe::FreeBet),
        ("river-freebet-check",8,0,Probe::FreeBet),
        ("pre-raise-call",1,0,Probe::PricedRaise),("flop-raise-call",2,0,Probe::PricedRaise),
        ("turn-raise-call",4,0,Probe::PricedRaise),("river-raise-call",8,0,Probe::PricedRaise),
    ] {a.push(Arm{label,streets,source,probe});} a
}
fn changed(a:Arm,s:&State,menu:&[Action],original:usize,src:usize)->usize{
    if a.streets&(1<<s.street().idx())==0 || (a.source==1 && src!=0) || (a.source==2 && src==0) {return original;}
    let h=s.hand();let call=menu.iter().position(|&x|x==Action::CheckCall).unwrap();
    let max=h.stack(h.to_act())+h.street_commit(h.to_act());
    match (a.probe,menu[original]) {
        (Probe::Passive,_)=>fold_or_check(menu),
        (Probe::SmallJam,Action::RaiseTo(to)) if to==max=>menu.iter().position(|a|matches!(a,Action::RaiseTo(z) if *z<max)).unwrap_or(original),
        (Probe::PaidCall,Action::CheckCall) if h.to_call()>0=>fold_or_check(menu),
        (Probe::FreeBet,Action::RaiseTo(_)) if h.to_call()==0=>call,
        (Probe::PricedRaise,Action::RaiseTo(_)) if h.to_call()>0=>call,
        _=>original,
    }
}
#[derive(Default)]
struct Ledger {
    forced:i64, paid:[i64;4], action_paid:[[i64;6];4], act:[[[u32;6];3];4],
    refund:i64,award:i64,ended:[i64;4],count:[u32;4],folded_on:[i64;5],fold_count:[u32;5],
}
fn run(f:&Value,base:&Path,seed:u64,dest:&Path)->ResultBox<()>{
    let path=base.join("dev.json");let schedule=read(&path)?;
    if sha(&path)?!=f["layouts_sha256"]["dev"].as_str().ok_or("layout sha")?{return Err("layout identity".into());}
    let stacks=layouts(&schedule)?;let orbits:HashSet<_>=stacks.iter().copied().map(orbit).collect();
    if orbits.len()!=stacks.len(){return Err("repeated stack multiset".into());}
    for t in 0..262144{if orbits.contains(&orbit(mixed::sample_stacks(seed,t))){return Err("test/train overlap".into());}}
    let meta=&f["models"][format!("late-{seed}")];
    let export=Path::new(meta["file"].as_str().ok_or("model path")?);
    let sidepath=std::path::PathBuf::from(format!("{}.export.json",export.display()));
    let side=read(&sidepath)?;
    if sha(export)?!=meta["sha256"] || sha(&sidepath)?!=meta["export_sidecar_sha256"] ||
        side["mode"]!="average_or_uniform" || side["rules"]!=mixed::FORMAT_V2 || side["iteration"]!=262144{return Err("model identity".into());}
    let buckets=Path::new(f["buckets"].as_str().ok_or("buckets")?);
    for (name,sum) in f["bucket_hashes"].as_object().unwrap(){if sha(&buckets.join(name))?!=*sum{return Err("buckets changed".into());}}
    let tables=BucketTables::load(buckets)?;let store=io::load(export,0,0)?;
    let sizing:BetSizing=serde_json::from_value(f["sizing"].clone())?;
    let mut cfg:GameConfig=serde_json::from_value(f["game"].clone())?;
    let ds=schedule["deck_seed"].as_u64().ok_or("deck seed")?;
    let variants=arms();let mut out=output(dest)?;
    emit(&mut out,json!({"type":"header","seed":seed,"names":variants.iter().map(|v|v.label).collect::<Vec<_>>(),"model_sha256":meta["sha256"]}))?;
    let n=stacks.len();
    for (c,layout) in stacks.into_iter().enumerate(){
        let deal=Deal::random(&mut Rng::new(mix(ds^mix(c as u64))));cfg.stacks=layout;
        let mut all=Vec::new();let mut ledger=Ledger::default();let mut baseline_rake=[0;8];let mut passive_rake=[0;8];
        for (variant,arm) in variants.iter().enumerate(){
            let mut net=[0i64;8];let mut changed_hands=0;let mut changed_actions=0;
            for hero in 0..8{
                let mut s=State::from_deal(&cfg,&deal);let mut hist=HistKey::new();let mut ord=[[0u64;4];8];
                let mut last=0;let mut folded_on=4;let mut replacements=0;let forced=s.contributed(hero);let mut gross=forced;
                while !s.is_terminal(){
                    let actor=s.to_act().ok_or("no actor")?;let st=s.street().idx();last=st;
                    let mut actions=ActionList::new();abstract_actions(&s,&sizing,&mut actions);let menu=actions.as_slice();
                    let u=action_uniform(ds,c as u64,0,hero,actor,st,ord[actor][st]);ord[actor][st]+=1;
                    let index=if actor!=hero{opponent_index(0,&s,menu,u)}else{
                        let(p,src)=learned(&store,&tables,&s,&hist,&sizing,menu,u,mixed::coarse_history_key)?;
                        let selected=changed(*arm,&s,menu,p,src);replacements+=usize::from(p!=selected);
                        let h=s.hand();let (k,chips)=match menu[selected]{
                            Action::Fold=>{folded_on=st;(0,0)}
                            Action::CheckCall if h.to_call()==0=>(1,0),
                            Action::CheckCall if h.to_call()>=h.stack(actor)=>(3,h.stack(actor)),
                            Action::CheckCall=>(2,h.to_call()),
                            Action::RaiseTo(to)=>(if to==h.stack(actor)+h.street_commit(actor){5}else{4},to-h.street_commit(actor)),
                        };gross+=i64::from(chips);
                        if variant==0 {ledger.act[st][src][k]+=1;ledger.paid[st]+=i64::from(chips);ledger.action_paid[st][k]+=i64::from(chips);}
                        selected
                    };
                    let action=menu[index];let h=s.hand();
                    if !match action{Action::Fold=>h.to_call()>0,Action::CheckCall=>true,Action::RaiseTo(x)=>h.raise_bounds().is_some_and(|(lo,hi)|(lo..=hi).contains(&x))}{return Err("illegal action".into());}
                    s.apply(action);hist=hist.pushed(index);
                    if ord[actor][st]>64{return Err("nonterminating".into());}
                }
                let pay=s.payoffs(&deal);let h=s.hand();let rake=h.rake_chips();
                if pay!=h.utilities() || pay.iter().sum::<i64>()+rake as i64!=0 || gross!=s.contributed(hero) ||
                    pay.iter().zip(cfg.stacks).any(|(&u,stack)|u < -i64::from(stack)){return Err("settlement/ledger error".into());}
                net[hero]=pay[hero];
                if variant==0{
                    let other=(0..8).filter(|p|*p!=hero).map(|p|s.contributed(p)).max().unwrap();
                    let refund=(gross-other).max(0);
                    let award=pay[hero]+gross-refund;
                    if award<0{return Err("negative pot award".into());}
                    ledger.forced+=forced;ledger.refund+=refund;ledger.award+=award;
                    ledger.ended[last]+=pay[hero];ledger.count[last]+=1;ledger.folded_on[folded_on]+=pay[hero];ledger.fold_count[folded_on]+=1;
                    baseline_rake[hero]=rake;
                }else if variant==15{passive_rake[hero]=rake;}
                changed_actions+=replacements;changed_hands+=usize::from(replacements>0);
            }
            all.push(json!([net,changed_hands,changed_actions]));
        }
        emit(&mut out,json!({"type":"cluster","c":c,"arms":all,"late_rake":baseline_rake,"passive_rake":passive_rake,
            "ledger":{"forced":ledger.forced,"paid":ledger.paid,"by_action_paid":ledger.action_paid,"act":ledger.act,
                "refund":ledger.refund,"award":ledger.award,"ending":ledger.ended,"end_count":ledger.count,
                "fold_or_survive":ledger.folded_on,"fold_count":ledger.fold_count}}))?;
    }
    emit(&mut out,json!({"type":"summary","clusters":n,"hands":n*8*variants.len(),"illegal":0,"terminal_errors":0}))?;
    out.flush()?;out.get_ref().sync_all()?;Ok(())
}
fn main()->ResultBox<()>{
    let a:Vec<_>=std::env::args().skip(1).collect();if a.len()!=3{return Err("freeze seed out".into());}
    let path=Path::new(&a[0]);run(&read(path)?,path.parent().unwrap(),a[1].parse()?,Path::new(&a[2]))
}
