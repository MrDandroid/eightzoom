use rayon::prelude::*;
use zoom8_mccfr::game::MAX_ACTIONS;

const SEEDS: [u64; 3] = [11, 22, 33];
const FIELDS: [&str; 5] = ["rank_price_tree", "categorical_budget", "stochastic_aggression",
    "foreign_seeds_layout_0", "foreign_seeds_layout_1"];
const ROW_BYTES: usize = 28;

#[derive(Clone)]
struct PathState {
    state: State, hist: HistKey, ordinal: [[u64;4];8], last_raiser: Option<usize>, steps: usize,
}
impl PathState {
    fn new(game: &GameConfig, deal: &Deal) -> Self {
        Self {state:State::from_deal(game,deal),hist:HistKey::new(),ordinal:[[0;4];8],last_raiser:None,steps:0}
    }
    fn apply(&mut self, menu: &[Action], index: usize) {
        let action=menu[index];
        let hand=self.state.hand();
        match action {
            Action::RaiseTo(amount) => {
                let (lo,hi)=hand.raise_bounds().expect("illegal raise");
                assert!((lo..=hi).contains(&amount));
                if self.state.street()==Street::Preflop {self.last_raiser=self.state.to_act();}
            },
            Action::Fold => assert!(!hand.can_check()),
            Action::CheckCall=>{}
        }
        self.hist=self.hist.pushed(index);
        self.state.apply(action);
        self.steps+=1;
        assert!(self.steps<4096);
    }
}

struct Deck<'a> {
    cfg: &'a Config, stores: &'a [Store], tables: &'a BucketTables,
    game: GameConfig, deal: Deal, seed: u64, cluster:u64,
    bucket_cache:[[Option<u32>;4];8],
}

#[derive(Clone,Copy)]
struct Seats {hero:usize,hero_model:usize,field:usize}
impl Seats {
    fn foreign_model(self, actor:usize) -> usize {
        assert!(self.field>=3 && actor!=self.hero);
        let others=match self.hero_model {0=>[1,2],1=>[0,2],2=>[0,1],_=>unreachable!()};
        others[((actor+8-self.hero)-1+self.field-3)%2]
    }
}
struct Decision { index:usize, positive:bool, key:u64, bucket:u32 }
struct Row {key:u64,bucket:u32,raiser:u8,base:u8,positive:u8,pays:[i32;3]}
impl Row {
    fn write(&self, out:&mut Vec<u8>){
        out.extend_from_slice(&self.key.to_le_bytes());
        out.extend_from_slice(&self.bucket.to_le_bytes());
        out.extend_from_slice(&[self.raiser,self.base,self.positive,0]);
        for pay in self.pays {out.extend_from_slice(&pay.to_le_bytes());}
    }
}
fn target(n:&PathState,menu:&[Action])->Option<(usize,usize)> {
    let h=n.state.hand();
    if n.state.street()!=Street::Flop || !h.can_check() || h.current_bet()!=0 || h.n_raises()!=0 {
        return None;
    }
    let (min,max)=h.raise_bounds()?;
    // Same nearest-tick rounding as the native 50% first-bet slot.
    let half=(u64::from(h.pot())+1)/2;
    if half<=u64::from(min) || half>=u64::from(max) {return None;}
    let check=menu.iter().position(|x|*x==Action::CheckCall)?;
    let bet=menu.iter().position(|x|*x==Action::RaiseTo(half as u32))?;
    Some((check,bet))
}
impl Deck<'_>{
    fn choice(&mut self,n:&mut PathState,seats:Seats,menu:&[Action])->Decision{
        let a=n.state.to_act().unwrap();
        let s=n.state.street().idx();
        let ordinal=n.ordinal[a][s];n.ordinal[a][s]+=1;
        let u=action_uniform(self.seed,self.cluster,seats.field,seats.hero,a,s,ordinal);
        if a!=seats.hero && seats.field<3 {
            return Decision{index:opponent_index(seats.field,&n.state,menu,u),key:0,bucket:0,positive:false};
        }
        let model=if a==seats.hero {seats.hero_model}else{seats.foreign_model(a)};
        let hand=n.state.hand();
        let bucket=*self.bucket_cache[a][s].get_or_insert_with(||self.tables.bucket(hand.hole(a),hand.board()));
        let key=self.cfg.key(&n.state,&n.hist);
        let store=&self.stores[model];
        let Some(slot)=store.lookup(key,bucket) else{
            return Decision{index:(u*menu.len() as f64) as usize,positive:false,key,bucket};
        };
        assert_eq!(slot.n_actions as usize,menu.len());
        let mut weights=[0f32;MAX_ACTIONS];let mut sum=0f32;
        for (w,r) in weights[..menu.len()].iter_mut().zip(store.regrets(slot)){
            let v=r.load(Relaxed);assert!(v>=0);*w=v as f32;sum+=*w;
        }
        if sum>0.0 {for w in &mut weights[..menu.len()]{*w/=sum;}}
        else {weights[..menu.len()].fill(1.0/menu.len() as f32);}
        Decision{index:sample(&weights[..menu.len()],u),positive:sum>0.,key,bucket}
    }
    fn payoff(&self,state:&State,hero:usize)->i32{
        let pay=state.payoffs(&self.deal);
        let rake=state.hand().rake_chips() as i64;
        assert_eq!(pay.iter().sum::<i64>(),-rake);
        assert!((0..=1000).contains(&rake));
        for (seat,&p) in pay.iter().enumerate(){assert!(p>=-i64::from(self.game.stacks[seat]));}
        pay[hero].try_into().unwrap()
    }
    fn finish(&mut self,n:&PathState,seats:Seats,menu:&[Action],index:usize)->i32{
        let mut n=n.clone();
        n.apply(menu,index);
        while !n.state.is_terminal(){
            let mut m=ActionList::new();abstract_actions(&n.state,&self.cfg.sizing,&mut m);
            let d=self.choice(&mut n,seats,m.as_slice());n.apply(m.as_slice(),d.index);
        }
        self.payoff(&n.state,seats.hero)
    }
    fn hand(&mut self,seats:Seats)->Row{
        let mut n=PathState::new(&self.game,&self.deal);
        while let Some(a)=n.state.to_act(){
            let mut m=ActionList::new();abstract_actions(&n.state,&self.cfg.sizing,&mut m);
            let menu=m.as_slice();let d=self.choice(&mut n,seats,menu);
            if a==seats.hero && d.positive {
                if let Some((check,bet))=target(&n,menu) {
                    let raiser=n.last_raiser.map_or(8,|r|((r+8-seats.hero)%8) as u8);
                    let c=self.finish(&n,seats,menu,check);
                    let b=self.finish(&n,seats,menu,bet);
                    let (base,out)=if d.index==check {(0,c)}else if d.index==bet {(1,b)}
                        else {(2,self.finish(&n,seats,menu,d.index))};
                    return Row{key:d.key,bucket:d.bucket,raiser,base,positive:1,pays:[out,c,b]};
                }
            }
            n.apply(menu,d.index);
        }
        let pay=self.payoff(&n.state,seats.hero);
        Row{key:0,bucket:0,raiser:255,base:255,positive:0,pays:[pay;3]}
    }
}
fn main()->Result<(),Box<dyn std::error::Error>> {
    let args:Vec<_>=std::env::args().collect();
    assert_eq!(args.len(),6,"usage: models.json clusters deck_seed outdir threads");
    let input:Value=serde_json::from_reader(File::open(&args[1])?)?;
    let clusters:u64=args[2].parse()?;let seed:u64=args[3].parse()?;
    let out=Path::new(&args[4]);let threads:usize=args[5].parse()?;
    assert!(clusters>0 && threads>0);
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    let config:Config=serde_json::from_reader(File::open(input["config"].as_str().unwrap())?)?;
    let directory=Path::new(input["buckets"].as_str().unwrap());
    config.check_inputs(directory)?;assert_eq!(config.format,mixed::FORMAT_V6);
    assert_eq!(config.sizing.formal_menu.as_ref().unwrap().postflop_first_bet_pct,[33,50,75,120]);
    let tables=BucketTables::load(directory)?;
    let mut stores=vec![];let mut hashes=vec![];
    for (j,item) in input["models"].as_array().unwrap().iter().enumerate(){
        let path=Path::new(item["path"].as_str().unwrap());let hash=file_hash(path)?;
        assert_eq!(hash,item["sha256"].as_str().unwrap());config.check_export(path,&hash)?;
        let meta:Value=serde_json::from_reader(File::open(format!("{}.export.json",path.display()))?)?;
        assert_eq!(meta["seed"],SEEDS[j]);assert_eq!(item["seed"],SEEDS[j]);
        assert_eq!(meta["iteration"],150000000u64);assert_eq!(item["stage"],150000000u64);
        assert_ne!(meta["diagnostic_only"],true);
        stores.push(model_io::load(path,0,0)?);hashes.push(hash);
    }
    assert_eq!(stores.len(),3);
    let mut file=BufWriter::new(File::create_new(out.join("data.bin"))?);
    let start=Instant::now();let mut active=0u64;let mut simulated=0u64;
    for first in (0..clusters).step_by(256) {
        let end=(first+256).min(clusters);
        let block:Vec<_>=(first..end).into_par_iter().map(|cluster|{
            let mut ctx=Deck{seed,cluster,game:config.game_for_cluster(seed,cluster),
                deal:Deal::random(&mut Rng::new(mix(seed^mix(cluster)))),cfg:&config,stores:&stores,
                tables:&tables,bucket_cache:[[None;4];8]};
            let mut data=Vec::with_capacity(3*5*8*ROW_BYTES);let mut eligible=0;let mut terminals=0;
            for hero_model in 0..3 {for field in 0..5 {for hero in 0..8 {
                let row=ctx.hand(Seats{hero,hero_model,field});
                eligible+=u64::from(row.positive);
                terminals+=1+u64::from(row.positive)+u64::from(row.base==2);
                row.write(&mut data);
            }}}
            (data,eligible,terminals)
        }).collect();
        for (data,count,terminals) in block{file.write_all(&data)?;active+=count;simulated+=terminals;}
        if end%8192==0 || end==clusters {eprintln!("{end}/{clusters} clusters in {:.2}s",start.elapsed().as_secs_f64());}
    }
    file.flush()?;file.get_ref().sync_all()?;drop(file);
    assert_eq!(std::fs::metadata(out.join("data.bin"))?.len(),clusters*3*5*8*28);
    let meta=json!({"clusters":clusters,"deck_seed":seed,"inputs":input,"hashes":hashes,
        "seeds":SEEDS,"fields":FIELDS,"shape":[clusters,3,5,8],"record_bytes":28,
        "record":"little-endian packed u64 public_key,u32 private_bucket,u8 last_raiser,u8 base_choice,u8 positive,u8 reserved,i32 v6_ticks,i32 check_ticks,i32 halfpot_ticks",
        "field_description":"3 & 4 use the two other 150M seed models alternating clockwise from Hero; field 4 swaps those model seats",
        "eligible":"first positive V6 Hero flop key with check available and genuine half-pot strictly inside native stake bounds",
        "raiser":"relative clockwise to Hero, 0 Hero, 1..7 others, 8 limped pot, 255 ineligible",
        "base_choice":"0=check,1=halfpot,2=other native action,255=ineligible",
        "bb_ticks":200,"eligible_hands":active,"hands":clusters*120,"checked_terminal_outcomes":simulated,
        "illegal_actions":0,"settlement_errors":0,"synthetic_price_version":zoom8_mccfr::synthetic::PRICE_VERSION,
        "seconds_without_setup":start.elapsed().as_secs_f64(),"threads":threads,"data_sha256":file_hash(&out.join("data.bin"))?});
    serde_json::to_writer_pretty(File::create_new(out.join("run.json"))?,&meta)?;
    Ok(())
}
