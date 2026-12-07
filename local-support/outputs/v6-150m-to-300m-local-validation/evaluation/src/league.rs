use rayon::prelude::*;
use zoom8_mccfr::game::MAX_ACTIONS;

#[derive(Default)]
struct Report {
    // [hero=0 or opponent=1][model][street][positive,empty,missing]
    queries: [[[[u64;3];4];6];2],
    outcomes:u64, taxed:u64, steps:u64,
    // [Hero arm A,B,H][street][neither, only future, only parent, both]
    hero_support:[[[u64;4];4];3],
}
impl Report {
    fn merge(&mut self, rhs:&Self) {
        for r in 0..2 { for m in 0..6 { for s in 0..4 { for c in 0..3 {
            self.queries[r][m][s][c]+=rhs.queries[r][m][s][c];
        }}}}
        for arm in 0..3 {for street in 0..4 {for kind in 0..4 {
            self.hero_support[arm][street][kind]+=rhs.hero_support[arm][street][kind];
        }}}
        self.outcomes+=rhs.outcomes;self.taxed+=rhs.taxed;self.steps+=rhs.steps;
    }
}
fn lineup(hseed:usize, layout:usize, hero:usize, age:usize)->[usize;8] {
    let others:Vec<_>=(0..3).filter(|i|*i!=hseed).collect();
    std::array::from_fn(|seat|{
        let dist=(seat+8-hero)%8;
        if dist==0 { return hseed*2+age; }
        let j=dist-1;
        assert!(layout<2);
        others[(j+layout)%2]*2
    })
}
struct DeckQuery<'a>{
    seed:u64, i:u64, deal:Deal, game:GameConfig, cfg:&'a Config,
    stores:&'a [Store], tables:&'a BucketTables, buckets:[[Option<u32>;4];8]
}
impl DeckQuery<'_>{
 fn hand(&mut self, hero:usize, matrix:[usize;8], arm:usize, report:&mut Report)->[i32;2] {
    let mut ord=[[0;4];8]; let mut steps=0;
    let mut state=State::from_deal(&self.game,&self.deal); let mut hist=HistKey::new();
    while let Some(actor)=state.to_act(){
        let street=state.street().idx(); let hand=state.hand();

        let mut actions=ActionList::new(); abstract_actions(&state,&self.cfg.sizing,&mut actions);
        let n=actions.len(); assert!((1..=MAX_ACTIONS).contains(&n));
        let u=action_uniform(self.seed,self.i,0,hero,actor,street,ord[actor][street]);
        ord[actor][street]+=1;
        let bucket=*self.buckets[actor][street].get_or_insert_with(||self.tables.bucket(hand.hole(actor),hand.board()));
        let key=self.cfg.key(&state,&hist);
        let mut model=matrix[actor];
        if actor==hero {
            let positive=|index:usize| -> bool {
                let store=&self.stores[index];
                let Some(slot)=store.lookup(key,bucket) else {return false;};
                assert_eq!(slot.n_actions as usize,n);
                assert!(store.regrets(slot).iter().all(|r|r.load(Relaxed)>=0));
                store.regrets(slot).iter().any(|r|r.load(Relaxed)>0)
            };
            let parent=model-(model%2);
            let common=2*usize::from(positive(parent))+usize::from(positive(parent+1));
            report.hero_support[arm][street][common]+=1;
            if arm==2 && common==3 {model=parent;}
        }
        let samples=&mut report.queries[usize::from(actor!=hero)][model][street];
        let store=&self.stores[model];
        let ix=if let Some(slot)=store.lookup(key,bucket) {
            assert_eq!(slot.n_actions as usize,n);
            let mut weights=[0f32;MAX_ACTIONS];
            let mut sum=0f32;
            for (weight,r) in weights[..n].iter_mut().zip(store.regrets(slot)){
                let v=r.load(Relaxed);assert!(v>=0,"negative average weight");
                *weight=v as f32;sum+=*weight;
            }
            if sum>0. { samples[0]+=1; for w in &mut weights[..n] {*w/=sum;} }
            else { samples[1]+=1; weights[..n].fill(1.0/n as f32); }
            sample(&weights[..n],u)
        } else { samples[2]+=1; (u*n as f64) as usize };
        assert!(ix<n);let action=actions.get(ix);
        match action { Action::Fold=>assert!(!hand.can_check()),Action::RaiseTo(t)=>{let (lo,hi)=hand.raise_bounds().unwrap();assert!(lo<=t && t<=hi);},Action::CheckCall=>{} }
        hist=hist.pushed(ix);state.apply(action);steps+=1;assert!(steps<=4096);
    }
    let pay=state.payoffs(&self.deal);let rake=state.hand().rake_chips() as i64;
    assert_eq!(pay.iter().sum::<i64>(),-rake);
    assert!((0..=1000).contains(&rake));
    for i in 0..8 {assert!(pay[i]>=-i64::from(self.game.stacks[i]));}
    report.steps+=steps;report.outcomes+=1; report.taxed+=u64::from(rake>0);
    [i32::try_from(pay[hero]).unwrap(),i32::try_from(rake).unwrap()]
 }
}
fn main()->Result<(),Box<dyn std::error::Error>> {
    let args:Vec<_>=std::env::args().collect();
    assert_eq!(args.len(),6);
    let input:Value=serde_json::from_reader(File::open(&args[1])?)?;
    let clusters:u64=args[2].parse()?;let seed:u64=args[3].parse()?;let out=Path::new(&args[4]);let threads:usize=args[5].parse()?;
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    let config:Config=serde_json::from_reader(File::open(input["config"].as_str().unwrap())?)?;
    let directory=Path::new(input["buckets"].as_str().unwrap());
    config.check_inputs(directory)?; assert_eq!(config.format,mixed::FORMAT_V6);
    let tables=BucketTables::load(directory)?;
    let mut stores=vec![];let mut hashes=vec![];
    for (j,item) in input["models"].as_array().unwrap().iter().enumerate(){
        let path=Path::new(item["path"].as_str().unwrap());let hash=file_hash(path)?;
        assert_eq!(hash,item["sha256"].as_str().unwrap());config.check_export(path,&hash)?;
        let meta:Value=serde_json::from_reader(File::open(format!("{}.export.json",path.display()))?)?;
        assert_eq!(meta["seed"],[11u64,22,33][j/2]);
        assert_eq!(meta["iteration"],item["stage"]);
        assert_ne!(meta["diagnostic_only"],true);
        if input["mode"]=="final" {assert_eq!(item["stage"],[150000000u64,300000000][j%2]);}
        stores.push(model_io::load(path,0,0)?);hashes.push(hash);
    }
    assert_eq!(stores.len(),6);
    let mut file=BufWriter::new(OpenOptions::new().create_new(true).write(true).open(out.join("data.bin"))?);
    let mut total=Report::default();let start=Instant::now();
    for begin in (0..clusters).step_by(256){
        let end=(begin+256).min(clusters);
        let block:Vec<_>=(begin..end).into_par_iter().map(|i|{
            let mut ctx=DeckQuery{seed,i,game:config.game_for_cluster(seed,i),deal:Deal::random(&mut Rng::new(mix(seed^mix(i)))),cfg:&config,stores:&stores,tables:&tables,buckets:[[None;4];8]};
            let mut report=Report::default();let mut records=Vec::with_capacity(1152);
            for hseed in 0..3 {for layout in 0..2 {for hero in 0..8 {for age in 0usize..3 {
                let row=ctx.hand(hero,lineup(hseed,layout,hero,age.min(1)),age,&mut report);
                for x in row {records.extend_from_slice(&x.to_le_bytes());}
            }}}}
            (records,report)
        }).collect();
        for (records,report) in block {file.write_all(&records)?;total.merge(&report);}
        if end%8192==0 || end==clusters{eprintln!("finished {end} of {clusters} after {:.2} s",start.elapsed().as_secs_f64());}
    }
    file.flush()?;file.get_ref().sync_all()?;drop(file);
    for (j,item) in input["models"].as_array().unwrap().iter().enumerate(){assert_eq!(file_hash(Path::new(item["path"].as_str().unwrap()))?,hashes[j]);}
    assert_eq!(total.outcomes,clusters*144);assert_eq!(std::fs::metadata(out.join("data.bin"))?.len(),clusters*1152);
    let layouts:Vec<_>=(0..3).map(|s|(0..2).map(|l|lineup(s,l,0,0)).collect::<Vec<_>>()).collect();
    let meta=json!({"clusters":clusters,"deck_seed":seed,"hands":total.outcomes,"after_rake":true,"taxed_hands":total.taxed,"decisions":total.steps,"bb_ticks":200,"model_hashes":hashes,"input":input,"lineups_hero_seat_0_parent":layouts,"policy_axis":["A","B","H"],"hero_support_arm_street_neither_gained_lost_both":total.hero_support,"data_layout":"<i4 [deal,hero_seed_index,layout,hero_seat,arm,{net_ticks,rake_ticks}]","queries_hero_opp_model_street_positive_empty_missing":total.queries,"illegal_moves":0,"settlement_errors":0,"seconds":start.elapsed().as_secs_f64(),"data_sha256":file_hash(&out.join("data.bin"))?,"elapsed_excludes_setup":true,"threads":threads});
    serde_json::to_writer_pretty(File::create_new(out.join("run.json"))?,&meta)?;
    Ok(())
}

