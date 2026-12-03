mod batch;
use std::error::Error;
use zoom8_average_v2::checkpoint_reader::{load_for_play, Checkpoint};
type ResultBox<T> = Result<T, Box<dyn Error>>;

fn allin(state: &State) -> u32 {
    let actor = state.to_act().unwrap();
    state.hand().stack(actor) + state.hand().street_commit(actor)
}

fn name(state: &State, action: Action) -> &'static str {
    match action {
        Action::Fold => "fold",
        Action::CheckCall if state.hand().to_call() == 0 => "check",
        Action::CheckCall => "call",
        Action::RaiseTo(target) if target == allin(state) => "allin_raise",
        Action::RaiseTo(_) => "raise",
    }
}

fn substitute(state: &State, menu: &[Action], chosen: usize, mode: usize) -> Option<usize> {
    let label = name(state, menu[chosen]);
    match (mode, label) {
        (1, "fold") | (4, "raise" | "allin_raise") =>
            menu.iter().position(|action| matches!(action, Action::CheckCall)),
        (3, "call") => menu.iter().position(|action| matches!(action, Action::Fold)),
        (2, "check") | (5, "allin_raise") => {
            let cap = allin(state);
            menu.iter().enumerate().filter_map(|(i, a)| match a {
                Action::RaiseTo(target) if *target < cap => Some((*target,i)),
                _ => None,
            }).min().map(|(_,index)| index)
        }
        _ => None,
    }
}

fn paid(state: &State, actor: usize, action: Action) -> u32 {
    match action {
        Action::Fold => 0,
        Action::CheckCall => state.hand().to_call().min(state.hand().stack(actor)),
        Action::RaiseTo(target) => target - state.hand().street_commit(actor),
    }
}

fn target(action: Action) -> Option<u32> {
    match action { Action::RaiseTo(v) => Some(v), _ => None }
}

struct Model {
    checkpoint: Checkpoint,
    cache: batch::Cache,
    manifest: String,
    training_seed: u64,
    stage: u64,
}

struct HandId { seed:u64, cluster:u64, hero:usize }
struct Turn { actor:usize, menu:ActionList, u:f64 }
#[derive(Clone)]
struct Walk {
    state:State,
    hist:HistKey,
    pre_path:Vec<usize>,
    ord:[[u64;4];8],
    steps:usize,
    last_street:usize,
    audit_path:Option<Vec<usize>>,
}

impl Walk {
    fn new(m:&Model, deal:&Deal, audit:bool) -> Self {
        Self {state:State::from_deal(&m.checkpoint.game,deal), hist:HistKey::new(),
            pre_path:Vec::new(), ord:[[0;4];8], steps:0, last_street:0, audit_path:audit.then(Vec::new)}
    }
    fn turn(&mut self, id:&HandId, model:&Model) -> ResultBox<Turn> {
        if self.steps>=4096 {return Err("hand length limit".into());}
        let actor=self.state.to_act().ok_or("no decision actor")?;
        let street=self.state.street().idx();
        let ord=&mut self.ord[actor][street];
        let u=action_uniform(id.seed,id.cluster,0,id.hero,actor,street,*ord);
        *ord+=1;
        let mut menu=ActionList::new();
        abstract_actions(&self.state,&model.checkpoint.sizing,&mut menu);
        if menu.is_empty() {return Err("empty action menu".into());}
        Ok(Turn{actor,menu,u})
    }
    fn choose(&self, id:&HandId, model:&Model, t:&Turn, trace:bool) -> ResultBox<(usize,&'static str,Value)> {
        if t.actor!=id.hero {
            return Ok((opponent_index(0,&self.state,t.menu.as_slice(),t.u),"opponent",Value::Null));
        }
        let n=t.menu.len();
        let h=self.state.hand();
        let bucket=model.checkpoint.tables.bucket(h.hole(id.hero),h.board());
        let mut probabilities=Vec::new();
        let (index,source)=if self.state.street()==Street::Preflop {
            let q=model.cache.get(&self.pre_path,id.hero,u8::try_from(bucket)?)?;
            let p:Vec<f32>=q.probabilities.iter().map(|&x| x as f32).collect();
            if p.len()!=n || p.iter().any(|x|!x.is_finite() || *x<0.) || (p.iter().sum::<f32>()-1.).abs()>1e-5 {
                return Err("preflop probability validation failed".into());
            }
            let index=sample(&p,t.u);
            if trace {probabilities=p;}
            (index,if q.informed_weight_sum>0. && q.own_reach_sum>0. {"matched"}else{"empty_uniform"})
        } else {
            if trace {
                probabilities=vec![1.0/n as f32;n];
                if let Some(slot)=model.checkpoint.store.lookup(self.hist.key(),bucket) {
                    if slot.n_actions as usize!=n {return Err("trace shape mismatch".into());}
                    model.checkpoint.store.strategy(slot,&mut probabilities);
                }
            }
            post_choice(&model.checkpoint.store,self.hist.key(),bucket,n,t.u)?
        };
        let extra=if trace {json!({"step":self.steps,"hist_key":self.hist.key(),"bucket":bucket,
            "draw":t.u,"menu":t.menu.as_slice(),"probs":probabilities,"index":index})} else {Value::Null};
        Ok((index,source,extra))
    }
    fn advance(&mut self,t:&Turn,index:usize) -> ResultBox<()> {
        let action=*t.menu.as_slice().get(index).ok_or("invalid action menu index")?;
        let h=self.state.hand();
        let legal=match action {
            Action::Fold=>h.to_call()>0,
            Action::CheckCall=>true,
            Action::RaiseTo(to)=>h.raise_bounds().is_some_and(|(lo,hi)| (lo..=hi).contains(&to)),
        };
        if !legal {return Err("illegal action".into());}
        self.last_street=self.state.street().idx();
        if self.last_street==0 {self.pre_path.push(index);}
        if let Some(path)=&mut self.audit_path {path.push(index);}
        self.state.apply(action);
        self.hist=self.hist.pushed(index);
        self.steps+=1;
        Ok(())
    }
    fn complete(mut self,id:&HandId,m:&Model,deal:&Deal,variant:usize) -> ResultBox<Terminal> {
        while !self.state.is_terminal() {
            let t=self.turn(id,m)?;
            let (mut index,source,_)=self.choose(id,m,&t,false)?;
            if t.actor==id.hero && self.state.street()!=Street::Preflop {
                let affected=match variant {1|3=>source!="matched",2=>source=="matched",_=>false};
                if affected {
                    let checkcall=variant==3 || self.state.hand().to_call()==0;
                    index=t.menu.as_slice().iter().position(|a| if checkcall {matches!(a,Action::CheckCall)}
                        else {matches!(a,Action::Fold)}).ok_or("missing legal passive action")?;
                }
            }
            self.advance(&t,index)?;
        }
        self.settle(id,deal)
    }
    fn settle(self,id:&HandId,deal:&Deal) -> ResultBox<Terminal> {
        let net=self.state.payoffs(deal);
        let h=self.state.hand();
        let rake=h.rake_chips();
        if net.iter().sum::<i64>()!=-(rake as i64) {return Err("nonconserving settlement".into());}
        let c:[i64;8]=std::array::from_fn(|s| self.state.contributed(s));
        let f:[bool;8]=std::array::from_fn(|s| self.state.is_folded(s));
        let committed=c[id.hero];
        let refund=(committed-(0..8).filter(|s|*s!=id.hero).map(|s|c[s]).max().unwrap()).max(0);
        let pot_award=net[id.hero]+committed-refund;
        if pot_award<0 {return Err("negative contested award".into());}
        Ok(Terminal {net:net[id.hero],rake,live:h.live_count() as usize,folded:f[id.hero],
            last_street:self.last_street,committed,refund,pot_award,
            audit:self.audit_path.map(|p|json!({"audit_path":p,"audit_committed":c,
                "audit_folded":f,"audit_board_count":h.board().len()}))})
    }
}

struct Terminal {
    net:i64,rake:u64,live:usize,folded:bool,last_street:usize,committed:i64,
    refund:i64,pot_award:i64,audit:Option<Value>,
}

fn audit_fields(out:&mut Value, detail:Option<Value>) {
    if let Some(Value::Object(fields))=detail {out.as_object_mut().unwrap().extend(fields);}
}

fn alternative_out(node:&Walk,t:&Turn,index:usize,id:&HandId,m:&Model,deal:&Deal) -> ResultBox<Value> {
    let act=t.menu.get(index);
    let mut branch=node.clone();
    branch.advance(t,index)?;
    let z=branch.complete(id,m,deal,0)?;
    let mut out=json!({"action":name(&node.state,act),"paid":paid(&node.state,id.hero,act),
        "raise_to":target(act),"index":index,"net":z.net,"rake":z.rake,"live":z.live,
        "last_street":z.last_street,"hero_folded":z.folded});
    audit_fields(&mut out,z.audit);
    Ok(out)
}

fn hand(id:&HandId,model:&Model,deal:&Deal) -> ResultBox<Value> {
    let audit=id.cluster<32;
    let mut w=Walk::new(model,deal,audit);
    let forced=w.state.contributed(id.hero);
    let mut investment=forced;
    let mut events=Vec::new();
    let mut seen=[[false;6];4];
    let mut fold_street=None;
    let mut last_hero_street=None;
    let mut fallback:[Option<i64>;3]=[None;3];
    while !w.state.is_terminal() {
        let turn=w.turn(id,model)?;
        let (i,source,trace)=w.choose(id,model,&turn,audit)?;
        if turn.actor==id.hero {
            let st=w.state.street().idx();
            let act=turn.menu.get(i);
            let family=name(&w.state,act);
            let price=w.state.hand().to_call();
            let amount=paid(&w.state,id.hero,act);
            investment+=i64::from(amount);
            last_hero_street=Some(st);
            if family=="fold" {fold_street=Some(st);}
            let mut event=json!({"street":st,"family":family,"source":source,"paid":amount,
                "price":price,"pot":w.state.hand().pot(),"stack":w.state.hand().stack(id.hero),
                "raise_to":target(act),"alt":Value::Null,"size_alt":Value::Null});
            if trace.is_object() {audit_fields(&mut event,Some(trace));}
            let group=match family {"fold"=>1,"check"=>2,"call"=>3,_=>4};
            for mode in [group,5] {
                if seen[st][mode] {continue;}
                if let Some(j)=substitute(&w.state,turn.menu.as_slice(),i,mode) {
                    seen[st][mode]=true;
                    event[if mode==5 {"size_alt"}else{"alt"}]=alternative_out(&w,&turn,j,id,model,deal)?;
                }
            }
            if st>0 {
                for mode in 1..=3 {
                    if fallback[mode-1].is_some() || (source=="matched")!=(mode==2) {continue;}
                    let use_cc=price==0 || mode==3;
                    let j=turn.menu.as_slice().iter().position(|a| if use_cc {matches!(a,Action::CheckCall)}
                        else {matches!(a,Action::Fold)}).ok_or("no fallback action")?;
                    if j!=i {
                        let mut branch=w.clone();
                        branch.audit_path=None;
                        branch.advance(&turn,j)?;
                        fallback[mode-1]=Some(branch.complete(id,model,deal,mode)?.net);
                    }
                }
            }
            events.push(event);
        }
        w.advance(&turn,i)?;
    }
    let z=w.settle(id,deal)?;
    if investment!=z.committed || z.folded!=fold_street.is_some() {return Err("baseline ledger mismatch".into());}
    let mut out=json!({"hero":id.hero,"net":z.net,"rake":z.rake,"forced":forced,
        "award":z.refund+z.pot_award,"pot_award":z.pot_award,"refund":z.refund,
        "committed":z.committed,"last_street":z.last_street,"last_hero_street":last_hero_street,
        "fold_street":fold_street,"hero_folded":z.folded,"live":z.live,"events":events,
        "fallback":fallback.map(|r|r.unwrap_or(z.net))});
    if audit {out["audit_deck"]=json!(deal.deck.as_slice());}
    audit_fields(&mut out,z.audit);
    Ok(out)
}

fn output(path:&Path) -> ResultBox<BufWriter<File>> {
    Ok(BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?))
}
fn flush(out:&mut BufWriter<File>) -> ResultBox<()> {out.flush()?;out.get_ref().sync_all()?;Ok(())}

fn phase(m:&mut Model,dir:&Path,name:&str,n:u64,seed:u64) -> ResultBox<()> {
    if n==0 {return Err("empty phase".into());}
    let start=Instant::now();
    eprintln!("Preparing {} {} {} caches: {} clusters",m.training_seed,m.stage,name,n);
    m.cache.prepare(&m.checkpoint,n,seed)?;
    let mut out=output(&dir.join(format!("{name}.jsonl")))?;
    row(&mut out,json!({"type":"protocol","version":"zoom8-rank-loss-attribution-v1","phase":name,
        "arm":m.manifest,"training_seed":m.training_seed,"stage":m.stage,"deck_seed":seed,
        "clusters":n,"hero_rotations":8,"field_index":0,"field_name":FIELDS[0],
        "consumed_sha256":m.checkpoint.consumed,"game":m.checkpoint.game,"sizing":m.checkpoint.sizing}))?;
    for cluster in 0..n {
        let deal=Deal::random(&mut Rng::new(mix(seed^mix(cluster))));
        let mut hands=Vec::with_capacity(8);
        for hero in 0..8 {hands.push(hand(&HandId {seed,cluster,hero},m,&deal)?);}
        row(&mut out,json!({"type":"cluster","cluster":cluster,"field":0,"hands":hands}))?;
        if (cluster+1)%2048==0 {
            out.flush()?;
            eprintln!("{} {} {name}: {}/{}",m.training_seed,m.stage,cluster+1,n);
        }
    }
    row(&mut out,json!({"type":"summary","clusters":n,"hands":n*8,"illegal_count":0,
        "conservation_failures":0,"elapsed_seconds":start.elapsed().as_secs_f64()}))?;
    flush(&mut out)?;
    eprintln!("Completed {name} {n} clusters");
    Ok(())
}

fn main() -> ResultBox<()> {
    let a:Vec<_>=std::env::args().collect();
    if a.len()!=6 && a.len()!=8 {return Err("MANIFEST BUCKETS N DECK_SEED NEW_OUT_DIR [SECOND_N SECOND_DECK]".into());}
    let dir=Path::new(&a[5]);
    std::fs::create_dir(dir)?;
    let manifest=&a[1];
    eprintln!("Binding frozen checkpoint {manifest}");
    let checkpoint=load_for_play(Path::new(manifest),Path::new(&a[2]),false)?;
    let hash=checkpoint.consumed.get(manifest).ok_or("unbound checkpoint")?;
    let &(training_seed,stage,_)=MATCHED.iter().find(|r|r.2==hash).ok_or("unknown checkpoint")?;
    let mut m=Model{cache:batch::Cache::new(manifest)?,checkpoint,manifest:manifest.clone(),training_seed,stage};
    phase(&mut m,dir,"replay",a[3].parse()?,a[4].parse()?)?;
    if a.len()==8 {phase(&mut m,dir,"fresh",a[6].parse()?,a[7].parse()?)?;}
    eprintln!("Rechecking inputs {} {}",training_seed,stage);
    m.checkpoint.verify_inputs()?;
    let mut out=output(&dir.join("integrity.json"))?;
    row(&mut out,json!({"arm":manifest,"unchanged_after_evaluation":true,"consumed_sha256":m.checkpoint.consumed}))?;
    flush(&mut out)
}
