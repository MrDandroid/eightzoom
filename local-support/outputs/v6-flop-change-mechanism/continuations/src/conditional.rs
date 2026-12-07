type ErrBox=Box<dyn std::error::Error>;
struct Models<'a> { avg:[Store;2], current:[Store;2], cfg:&'a Config, tables:&'a BucketTables }
#[derive(Clone)]
struct Node {st:State, hist:HistKey, ord:[[u64;4];8], steps:u32}
#[derive(Default)]
struct SupportCounts {current_queries:u64, missing:u64, checked_terminals:u64}
struct Deck { seed:u64, i:u64, field:usize, hero:usize, deal:Deal }
fn advance(n:&mut Node,m:&[Action],j:usize) {
    if let Action::RaiseTo(t)=m[j] { let (lo,hi)=n.st.hand().raise_bounds().unwrap();assert!((lo..=hi).contains(&t));}
    n.hist=n.hist.pushed(j); n.st.apply(m[j]);
}
fn uniform(d:&Deck,n:&mut Node)->f64{
    let a=n.st.to_act().unwrap(); let s=n.st.street().idx();
    let v=action_uniform(d.seed,d.i,d.field,d.hero,a,s,n.ord[a][s]);n.ord[a][s]+=1;n.steps+=1;
    assert!(n.steps<4096);v
}
fn choices(models:&Models,n:&Node,a:usize,menu:&[Action],u:f64)->(Choice,Choice) {
    let k=models.cfg.key(&n.st,&n.hist);
    let b=models.tables.bucket(n.st.hand().hole(a),n.st.hand().board());
    let f=|s:&Store| {let c=model_choice(s,k,b,menu,u,UnknownPolicy::Uniform);assert!(!matches!(c.source,Source::Shape|Source::NonPositive));c};
    (f(&models.avg[0]),f(&models.avg[1]))
}
fn choose(models:&Models,n:&Node,d:&Deck,menu:&[Action],u:f64,mode:usize,cnt:&mut SupportCounts,base:bool)->usize{
    let a=n.st.to_act().unwrap();
    if a==d.hero && mode<3 {
        let (e,l)=choices(models,n,a,menu,u);
        if !base && n.st.street()!=Street::Preflop && e.source==Source::Matched && l.source==Source::Matched {return e.index;}
        return l.index;
    }
    if mode==0 { return opponent_index(d.field.min(2),&n.st,menu,u); }
    let b=models.tables.bucket(n.st.hand().hole(a),n.st.hand().board());
    let store=&models.current[(mode-1)%2]; cnt.current_queries+=1;
    let Some(slot)=store.lookup(models.cfg.key(&n.st,&n.hist),b) else {cnt.missing+=1;return (u*menu.len() as f64) as usize;};
    assert_eq!(slot.n_actions as usize,menu.len());let mut w=[0.;64];store.strategy(slot,&mut w[..menu.len()]);
    sample(&w[..menu.len()],u)
}
fn finish(models:&Models,root:&Node,d:&Deck,menu:&[Action],ix:usize,policy:usize,cnt:&mut SupportCounts)->i64{
    let mut n=root.clone();advance(&mut n,menu,ix);
    while !n.st.is_terminal(){
        let mut m=ActionList::new();abstract_actions(&n.st,&models.cfg.sizing,&mut m);
        let u=uniform(d,&mut n);let a=choose(models,&n,d,m.as_slice(),u,policy,cnt,false);advance(&mut n,m.as_slice(),a);
    }
    let pay=n.st.payoffs(&d.deal);assert_eq!(pay.iter().sum::<i64>(),-i64::try_from(n.st.hand().rake_chips()).unwrap());
    cnt.checked_terminals+=1;pay[d.hero]
}
// Row 0 all joint-hit free flop opportunities, 1 early bet to late check, 2 reverse.
// Cells 1..5 contain after-rake late minus early ticks. Denominators include unchanged nodes.
fn hand(models:&Models,game:&GameConfig,d:&Deck,origin:usize,rows:&mut [[i64;6];3],cnt:&mut SupportCounts){
    let mut n=Node{st:State::from_deal(game,&d.deal),hist:HistKey::new(),ord:[[0;4];8],steps:0};
    while !n.st.is_terminal() && n.st.street().idx()<2 {
        let mut m=ActionList::new();abstract_actions(&n.st,&models.cfg.sizing,&mut m);let menu=m.as_slice();let u=uniform(d,&mut n);
        let actor=n.st.to_act().unwrap();
        if n.st.street()==Street::Flop && n.st.hand().can_check() && actor==d.hero {
            let (e,l)=choices(models,&n,actor,menu,u);
            if e.source==Source::Matched && l.source==Source::Matched {
                rows[0][0]+=1;
                if e.index!=l.index{
                    let h=n.st.hand();let max=h.stack(actor)+h.street_commit(actor);
                    let nonjam=|a:Action|matches!(a,Action::RaiseTo(x) if x<max);
                    let gr=if nonjam(menu[e.index]) && menu[l.index]==Action::CheckCall {1}
                        else if menu[e.index]==Action::CheckCall && nonjam(menu[l.index]) {2}else{0};
                    if gr!=0{rows[gr][0]+=1;}
                    for mode in 0..5 {
                        let va=finish(models,&n,d,menu,e.index,mode,cnt);
                        let vb=finish(models,&n,d,menu,l.index,mode,cnt);
                        rows[0][1+mode]+=vb-va;if gr!=0{rows[gr][1+mode]+=vb-va;}
                    }
                }
            }
        }
        let mode=if origin<3{0}else{origin};let ix=choose(models,&n,d,menu,u,mode,cnt,true);advance(&mut n,menu,ix);
    }
}
fn main()->Result<(),ErrBox>{
    let s:Vec<String>=std::env::args().collect();assert_eq!(s.len(),10);
    let config:Config=serde_json::from_reader(File::open(&s[1])?)?;config.check_inputs(Path::new(&s[2]))?;
    let tables=BucketTables::load(Path::new(&s[2]))?;let n:u64=s[3].parse()?;let seed:u64=s[4].parse()?;
    for j in 0..2{let path=Path::new(&s[6+j]);let hash=file_hash(path)?;config.check_export(path,&hash)?;
        let meta:Value=serde_json::from_reader(File::open(format!("{}.export.json",s[6+j]))?)?;
        assert_eq!(meta["checkpoint_sha256"].as_str().unwrap(),file_hash(Path::new(&s[8+j]))?);}
    let load=|i:usize|model_io::load(Path::new(&s[i]),0,0);
    let models=Models{avg:[load(6)?,load(7)?],current:[load(8)?,load(9)?],cfg:&config,tables:&tables};
    let mut w=BufWriter::new(OpenOptions::new().create_new(true).write(true).open(&s[5])?);
    let mut cnt=SupportCounts::default();
    for i in 0..n{
        let game=config.game_for_cluster(seed,i);let deal=Deal::random(&mut Rng::new(mix(seed^mix(i))));
        for origin in 0..5{
            let mut rows=[[0i64;6];3];
            for hero in 0..8 {let d=Deck{seed,i,field:if origin<3{origin}else{0},hero,deal:deal.clone()};hand(&models,&game,&d,origin,&mut rows,&mut cnt);}
            for row in rows {for v in row {w.write_all(&v.to_le_bytes())?;}}
        }
    }
    w.flush()?;println!("{{\"clusters\":{},\"current_queries\":{},\"current_missing\":{},\"checked_terminals\":{}}}",n,cnt.current_queries,cnt.missing,cnt.checked_terminals);
    Ok(())
}

