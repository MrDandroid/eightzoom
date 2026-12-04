mod batch;
mod interventions;
use std::{error::Error,io::Read};
use zoom8_average_v2::checkpoint_reader::{load_for_play,Checkpoint};
use zoom8_mccfr::{game::{BetSizing,GameConfig},mixed,sha_abstraction::tables::BucketTables};
type Res<T>=Result<T,Box<dyn Error>>;

fn doc(p:&Path)->Res<Value>{Ok(serde_json::from_reader(File::open(p)?)?)}
fn digest(p:&Path)->Res<String>{
    let mut hash=ring::digest::Context::new(&ring::digest::SHA256);
    let mut f=File::open(p)?;let mut buf=[0u8;65536];
    loop {let n=f.read(&mut buf)?;if n==0{break;}hash.update(&buf[..n]);}
    Ok(hash.finish().as_ref().iter().map(|b|format!("{b:02x}")).collect())
}
enum Strategy{Old(Checkpoint,batch::Cache),New(Store,BucketTables),Fold}
fn choice(model:&Strategy,state:&State,hist:&HistKey,prefix:&[usize],sizing:&BetSizing,
          n:usize,u:f64,trace:bool)->Res<(usize,usize,Value)>{
    let hand=state.hand();
    let h=hand.to_act();
    let (tbl,store)=match model {
        Strategy::Old(c,_)=>(&*c.tables,&c.store),Strategy::New(s,t)=>(t,s),
        Strategy::Fold=>return Ok((0,0,Value::Null)),
    };
    let b=tbl.bucket(hand.hole(h),hand.board());
    if let Strategy::Old(_,cache)=model {
        if state.street()==Street::Preflop{
            let q=cache.get(prefix,h,b.try_into()?)?;
            let p:Vec<_>=q.probabilities.iter().map(|&x|x as f32).collect();
            if p.len()!=n || p.iter().any(|x|!x.is_finite()||*x<0.) || (p.iter().sum::<f32>()-1.).abs()>1e-5 {
                return Err("invalid archival own-reach distribution".into());
            }
            let src=usize::from(q.own_reach_sum<=0. || q.informed_weight_sum<=0.);
            let pick=sample(&p,u);
            return Ok((pick,src,if trace{json!({"bucket":b,"key":hist.key(),"probs":p,
                "own_reach_sum":q.own_reach_sum,"informed_weight_sum":q.informed_weight_sum})}else{Value::Null}));
        }
    }
    let key=if matches!(model,Strategy::Old(..)){hist.key()}else{mixed::coarse_history_key(state,hist,sizing)};
    let (index,source)=post_choice(store,key,b,n,u)?;
    let src=match source{"matched"=>0,"empty_uniform"=>1,"missing_uniform"=>2,_=>return Err("unknown row type".into())};
    let item=if trace{
        let weights=store.lookup(key,b).map(|s| store.regrets(s).iter().map(|n|n.load(Relaxed)).collect::<Vec<_>>());
        json!({"bucket":b,"key":key,"weights":weights})
    }else{Value::Null};
    Ok((index,src,item))
}
struct Outcome{net:i64,rake:u64,support:[[u32;3];4],shove:bool,optional:bool,changes:u32,audit:Value}
fn hand(model:&Strategy,game:&GameConfig,sizing:&BetSizing,deal:&Deal,seed:u64,c:u64,field:usize,
        hero:usize,mode:usize,trace:bool)->Res<Outcome>{
    let mut state=State::from_deal(game,deal);let mut hist=HistKey::new();let mut prefix=Vec::new();
    let mut counts=[[0;4];8];let mut support=[[0u32;3];4];let mut changed=false;let mut changes=0;
    let mut shove=false;let mut optional=false;let mut path=Vec::new();let mut witnesses=Vec::new();let mut step=0;
    while !state.is_terminal(){
        let actor=state.to_act().ok_or("no actor")?;let st=state.street().idx();
        let u=action_uniform(seed,c,field,hero,actor,st,counts[actor][st]);counts[actor][st]+=1;
        let mut list=ActionList::new();abstract_actions(&state,sizing,&mut list);let menu=list.as_slice();
        if menu.is_empty() || step>=4096{return Err("empty menu or unterminated hand".into());}
        let h=state.hand();let cap=h.stack(actor)+h.street_commit(actor);let price=h.to_call();
        let pick=if actor!=hero{opponent_index(field,&state,menu,u)}else{
            let (raw,src,mut evidence)=choice(model,&state,&hist,&prefix,sizing,menu.len(),u,trace)?;
            if raw>=menu.len(){return Err("out of range raw action".into());}
            if !matches!(model,Strategy::Fold){support[st][src]+=1;}
            if st==0 && matches!(menu[raw],Action::RaiseTo(to) if to==cap) {
                shove=true;
                optional|=menu.iter().any(|a|matches!(a,Action::RaiseTo(to) if *to<cap));
            }
            let applied=interventions::decide(mode,&mut changed,st,true,raw,menu,cap,price,src==0);
            changes+=u32::from(applied!=raw);
            if trace && !matches!(model,Strategy::Fold){
                evidence["step"]=json!(step);evidence["source"]=json!(src);evidence["raw"]=json!(raw);
                witnesses.push(evidence);
            }
            applied
        };
        let act=*menu.get(pick).ok_or("outside legal menu")?;
        if !match act {Action::Fold=>price>0,Action::CheckCall=>true,
            Action::RaiseTo(to)=>h.raise_bounds().is_some_and(|(a,b)|to>=a&&to<=b)}{return Err("illegal action".into());}
        if trace{path.push(pick);}
        if st==0{prefix.push(pick);}
        state.apply(act);hist=hist.pushed(pick);step+=1;
    }
    let nets=state.payoffs(deal);let rake=state.hand().rake_chips();
    if nets!=state.hand().utilities() || nets.iter().sum::<i64>()+rake as i64!=0 ||
        nets.iter().zip(game.stacks).any(|(&n,stack)|n < -i64::from(stack)){return Err("settlement failed".into());}
    Ok(Outcome{net:nets[hero],rake,support,shove,optional,changes,
        audit:if trace{json!({"path":path,"hero":witnesses,"net_all":nets})}else{Value::Null}})
}
fn play(model:&mut Strategy,cfg:&GameConfig,sizing:&BetSizing,f:&Value,seed:u64,n:u64,path:&Path,variants:bool)->Res<()>{
    if let Strategy::Old(c,cache)=model{cache.prepare(c,n,seed,variants)?;}
    let mut w=BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
    row(&mut w,json!({"type":"header","arm":f["arm"],"family":f["family"],"stage":f["stage"],"training_seed":f["training_seed"],
        "model_sha256":f["model_sha256"],"protocol_sha256":f["protocol_sha256"],"deck_seed":seed,"clusters":n,
        "game":cfg,"sizing":sizing,"fields":FIELDS}))?;
    for cluster in 0..n{
        let deal=Deal::random(&mut Rng::new(mix(seed^mix(cluster))));
        for field in 0..3 {
            let trace=cluster<16;
            let mut net=[0;8];let mut rake=[0;8];let mut shove=[false;8];let mut optional=[false;8];
            let mut count=[[0;3];4];let mut extra=[[0;8];2];let mut rr=[[0;8];2];let mut changes=[[0;8];2];
            let mut baseline=Vec::new();let mut audit=[Vec::new(),Vec::new()];
            for hero in 0..8{
                let z=hand(model,cfg,sizing,&deal,seed,cluster,field,hero,0,trace)?;
                net[hero]=z.net;rake[hero]=z.rake;shove[hero]=z.shove;optional[hero]=z.optional;
                for st in 0..4{for src in 0..3{count[st][src]+=z.support[st][src];}}
                if trace{baseline.push(z.audit);}
                if variants && field==0{
                    for k in 0..2 {
                        let z=hand(model,cfg,sizing,&deal,seed,cluster,field,hero,k+1,trace)?;
                        if z.changes==0 && (z.net!=net[hero] || z.rake!=rake[hero]){return Err("unchanged decision path diverged".into());}
                        if k==0 && (z.changes!=u32::from(optional[hero])){return Err("optional shove opportunity mismatch".into());}
                        extra[k][hero]=z.net;rr[k][hero]=z.rake;changes[k][hero]=z.changes;
                        if trace{audit[k].push(z.audit);}
                    }
                }
            }
            let mut r=json!({"type":"cluster","cluster":cluster,"field":field,"net":net,"rake":rake,
                "shoved":shove,"optional_shove":optional,"support":count});
            if variants && field==0{r["rank_arms"]=json!(extra);r["rank_rakes"]=json!(rr);r["rank_changed"]=json!(changes);
                if trace{r["rank_audit"]=json!(audit);}}
            if trace{r["audit"]=json!(baseline);r["deck"]=json!(deal.deck.as_slice());}
            row(&mut w,r)?;
        }
    }
    row(&mut w,json!({"type":"summary","complete_hands":n*24,"intervention_hands":if variants {n*16} else {0},"illegal":0,"settlement_errors":0}))?;
    w.flush()?;w.get_ref().sync_all()?;Ok(())
}
fn main()->Res<()>{
    let a:Vec<_>=std::env::args().skip(1).collect();
    if a.len()!=3{return Err("ARM_SPEC PARITY_IF_OLD_OUTPUT OUTPUT".into());}
    let f=doc(Path::new(&a[0]))?;
    let p=Path::new(f["protocol"].as_str().ok_or("protocol")?);let protocol=doc(p)?;
    if digest(p)?!=f["protocol_sha256"]{return Err("changed experimental protocol".into());}
    let cfg:GameConfig=serde_json::from_value(f["game"].clone())?;let sizing:BetSizing=serde_json::from_value(f["sizing"].clone())?;
    let buckets=Path::new(f["buckets"].as_str().ok_or("bucket directory")?);
    let stage=f["stage"].as_u64().ok_or("stage")?;
    let model_path=Path::new(f["model"].as_str().unwrap_or(""));
    let mut model=match f["family"].as_str(){
        Some("fold")=>Strategy::Fold,
        Some("old")=>{
            if digest(model_path)?!=f["model_sha256"]{return Err("old checkpoint manifest".into());}
            let c=load_for_play(model_path,buckets,false)?;
            if c.game!=cfg || c.sizing!=sizing{return Err("legacy training rules/menu mismatch".into());}
            Strategy::Old(c,batch::Cache::new(model_path.to_str().unwrap())?)
        }
        Some("new")=>{
            let provenance=doc(Path::new(&format!("{}.export.json",model_path.display())))?;
            if provenance["rules"]!="zoom8-fixed-200bb-compact-v2" || provenance["mode"]!="average_or_uniform" ||
                provenance["policy_sha256"]!=f["model_sha256"] || digest(model_path)?!=f["model_sha256"] ||
                provenance["iteration"]!=stage || provenance["seed"]!=f["training_seed"]{return Err("unbound compact export".into());}
            Strategy::New(zoom8_mccfr::io::load(model_path,0,0)?,BucketTables::load(buckets)?)
        }
        _=>return Err("unknown family".into())
    };
    if matches!(model,Strategy::Old(..)){play(&mut model,&cfg,&sizing,&f,15413238842335260825,32,Path::new(&a[1]),false)?;}
    let eval=&protocol["evaluation"];
    play(&mut model,&cfg,&sizing,&f,eval["deck_seed"].as_u64().ok_or("deck")?,eval["clusters"].as_u64().ok_or("clusters")?,
         Path::new(&a[2]),stage==1000000)?;
    if let Strategy::Old(c,_)=&model{c.verify_inputs()?;}
    Ok(())
}
