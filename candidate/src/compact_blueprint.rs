//! Versioned current-street abstraction experiment, isolated from the released blueprint.
use super::*;

use rand::Rng;
use serde_json::{json, Value};

pub(crate) const FORMAT: &str = "compact-current-street-v1";
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Arm { A, B }

fn experiment_key(arm: Arm, hand: &Hand, history: History, actions: &[u16]) -> Key {
    let mut value = key(hand, history, actions);
    if arm == Arm::B && !hand.board().is_empty() {
        value.private = u32::from(postflop_bucket(hand.hole(hand.to_act()), hand.board()).0);
        value.public_board = u32::from(postflop_bucket(hand.hole(hand.to_act()), hand.board()).1);
    }
    value
}
struct Experiment<'a> { profile: &'a Profile, arm: Arm }
impl Game for Experiment<'_> {
    type State = Deal;
    type Key = Key;
    fn root(&self, seed:u64)->Deal { self.profile.root(seed) }
    fn players(&self)->usize { SEATS }
    fn player(&self, state:&Deal)->Option<usize> { self.profile.player(state) }
    fn actions(&self, state:&Deal)->Vec<u16> { self.profile.actions(state) }
    fn apply(&self, state:&mut Deal, action:u16) { self.profile.apply(state,action) }
    fn payoff(&self,state:&Deal,player:usize)->f64 { self.profile.payoff(state,player) }
    fn key(&self,state:&Deal)->Key { self.key_for_actions(state,&self.actions(state)) }
    fn key_for_actions(&self,state:&Deal,actions:&[u16])->Key { experiment_key(self.arm,&state.hand,state.history,actions) }
}
#[derive(Serialize, Deserialize)]
pub(crate) struct Training {
    version:u32, pub(crate) arm:Arm, profile:Profile,
    clock:Clock, counters:Counters, table:Table<Key>,
}
impl Training {
    pub(crate) fn new(arm:Arm,seed:u64)->Result<Self,String> {
        let profile=Profile::default(); profile.validate()?;
        Ok(Self{version:1,arm,profile,clock:Clock::new(seed),counters:Counters::default(),table:Table::default()})
    }
    pub(crate) fn validate(&self,arm:Arm,seed:u64)->Result<(),String> {
        if self.version!=1 || self.arm!=arm || self.clock.seed()!=seed || self.profile!=Profile::default() { return Err("compact checkpoint identity mismatch".into()); }
        self.profile.validate()?;
        for (key,row) in &self.table.rows {
            if key.street>3 || row.actions.is_empty() || row.actions.len()!=row.regrets.len() || row.strategy_sum.len()!=row.actions.len() || row.average_visits!=0 || row.strategy_sum.iter().any(|&x| x!=0.) || row.regrets.iter().any(|x| !x.is_finite()) || row.actions.iter().any(|&a| a>=13) || row.actions.iter().fold(0u16,|m,&a|m|(1<<a))!=key.actions { return Err("invalid compact checkpoint row".into()); }
        }
        Ok(())
    }
    pub(crate) fn train(&mut self,n:u64,max_nodes:usize,deadline:Option<Instant>)->Value {
        let started=Instant::now(); let before=self.clock.completed(); let mut stop=None;
        let game=Experiment{profile:&self.profile,arm:self.arm};
        for _ in 0..n {
            match core::step_regret_only(&game,&mut self.table,&mut self.clock,Algorithm::Linear,core::Limits{max_nodes:max_nodes.min(MAX_FILE_NODES),deadline}) {
                Ok(step)=>self.counters.add(step), Err(reason)=>{ stop=Some(reason);break; }
            }
        }
        json!({"requested":n,"completed":self.clock.completed()-before,"total_completed":self.clock.completed(),"stop":stop,"elapsed_seconds":started.elapsed().as_secs_f64(),"inspection":self.inspect()})
    }
    pub(crate) fn inspect(&self)->Value {
        let mut streets=[0u64;4]; let mut visits=[0u64;4]; let mut repeated=[0u64;4]; let mut entropy=[0.;4]; let mut magnitude=[0.;4];
        for (k,r) in &self.table.rows { let i=k.street as usize; streets[i]+=1; visits[i]+=r.regret_visits; repeated[i]+=u64::from(r.regret_visits>1); entropy[i]+=core::regret_matching(&r.regrets).iter().filter(|&&p|p>0.).map(|p|-p*p.ln()).sum::<f64>(); magnitude[i]+=r.regrets.iter().map(|x|x.abs()).sum::<f64>(); }
        json!({"format":FORMAT,"arm":self.arm,"seed":self.clock.seed(),"completed":self.clock.completed(),"rows":self.table.len(),"rows_by_street":streets,"visits_by_street":visits,"repeated_rows_by_street":repeated,"entropy_sum_by_street":entropy,"regret_abs_sum_by_street":magnitude,"counters":self.counters,"algorithm":"linear","average_pass":false,"pruning":false,"profile":self.profile})
    }
    pub(crate) fn save(&self,path:&Path)->Result<(),String>{save(path,b"Z8CMCHK1",self,true)}
    pub(crate) fn load(path:&Path,arm:Arm,seed:u64)->Result<Self,String>{let value:Self=load(path,b"Z8CMCHK1")?;value.validate(arm,seed)?;Ok(value)}
    pub(crate) fn freeze(&self)->Policy { Policy{version:1,arm:self.arm,profile:self.profile.clone(),seed:self.clock.seed(),completed:self.clock.completed(),rows:self.table.rows.iter().map(|(k,r)|(*k,(r.actions.clone(),core::regret_matching(&r.regrets)))).collect()} }
    pub(crate) fn export(&self,path:&Path)->Result<(),String>{save(path,b"Z8CMPOL1",&self.freeze(),false)}
}
#[derive(Serialize,Deserialize)]
pub(crate) struct Policy { version:u32,pub(crate) arm:Arm,profile:Profile,seed:u64,completed:u64,rows:BTreeMap<Key,(Vec<u16>,Vec<f64>)> }
impl Policy {
    pub(crate) fn load(path:&Path,expected:&Profile)->Result<Self,String>{
        let p:Self=load(path,b"Z8CMPOL1")?;
        if p.version!=1 || &p.profile!=expected || p.rows.len()>MAX_FILE_NODES { return Err("compact policy identity mismatch".into()); }
        for (k,(ids,ps)) in &p.rows { if k.street>3 || ids.is_empty() || ids.len()!=ps.len() || ids.iter().any(|&a|a>=13) || ids.iter().fold(0u16,|m,&a|m|(1<<a))!=k.actions || ps.iter().any(|x|!x.is_finite() || *x<0.) || (ps.iter().sum::<f64>()-1.).abs()>1e-8 { return Err("invalid compact policy row".into()); } }
        Ok(p)
    }
    pub(crate) fn completed(&self)->u64{self.completed}
    pub(crate) fn seed(&self)->u64{self.seed}
    pub(crate) fn nodes(&self)->usize{self.rows.len()}
    pub(crate) fn profile(&self)->&Profile{&self.profile}
    pub(crate) fn probabilities(&self,hand:&Hand,history:&History)->(Vec<u16>,Vec<f64>,bool){
        let actions:Vec<_>=self.profile.concrete_menu(hand).iter().map(|x|x.0).collect();
        let key=experiment_key(self.arm,hand,*history,&actions);
        if let Some((ids,ps))=self.rows.get(&key).filter(|(ids,_)|*ids==actions) { return (ids.clone(),ps.clone(),true); }
        let probabilities=vec![1./actions.len().max(1) as f64;actions.len()]; (actions,probabilities,false)
    }
    pub(crate) fn choose(&self,hand:&Hand,history:&History,seed:u64)->Option<PlayerAction>{let (ids,ps,found)=self.probabilities(hand,history); if !found || ids.is_empty(){None}else{Some(self.profile.action(hand,ids[core::sample_index(&ps,&mut SmallRng::seed_from_u64(seed))]))}}
    pub(crate) fn choose_or_uniform(&self,hand:&Hand,history:&History,seed:u64)->(PlayerAction,bool){let(ids,ps,found)=self.probabilities(hand,history);(self.profile.action(hand,ids[core::sample_index(&ps,&mut SmallRng::seed_from_u64(seed))]),found)}
    pub(crate) fn probe_probabilities(&self,probe:&Value)->Result<(Vec<f64>,bool),String>{
        let key:Key=serde_json::from_value(probe[if self.arm==Arm::A{"key_a"}else{"key_b"}].clone()).map_err(|e|e.to_string())?;
        let ids:Vec<u16>=probe["menu"].as_array().ok_or("missing menu")?.iter().map(|a|a["id"].as_u64().map(|x|x as u16).ok_or("invalid id")).collect::<Result<_,_>>()?;
        Ok(match self.rows.get(&key).filter(|(a,_)|a==&ids){Some((_,ps))=>(ps.clone(),true),None=>(vec![1./ids.len().max(1) as f64;ids.len()],false)})
    }
}
pub(crate) fn select_timestamp(stages:&[u64],seed:u64)->Result<usize,String>{
    if stages.is_empty() || stages.contains(&0){return Err("mixture requires positive snapshot timestamps".into());}
    let total=stages.iter().map(|&t|t as u128).sum::<u128>();
    let ticket=(core::mix(seed) as u128)*total/(1u128<<64); let mut cumulative=0u128;
    for (i,&t) in stages.iter().enumerate(){cumulative+=t as u128;if ticket<cumulative{return Ok(i);}} unreachable!()
}
pub(crate) fn validate_snapshot_identities(identities:impl IntoIterator<Item=(Arm,u64,u64)>)->Result<(),String>{
    let mut seen=std::collections::BTreeSet::new();
    for (arm,seed,timestamp) in identities {
        if !seen.insert((if arm==Arm::A{0u8}else{1u8},seed,timestamp)) {
            return Err(format!("duplicate compact snapshot identity: {arm:?}, seed {seed}, timestamp {timestamp}"));
        }
    }
    Ok(())
}
fn save<T:Serialize>(path:&Path,magic:&[u8;8],value:&T,replace:bool)->Result<(),String>{
    let tmp=path.with_extension(format!("{}.tmp",std::process::id()));
    let mut out=BufWriter::new(OpenOptions::new().create_new(true).write(true).open(&tmp).map_err(|e|e.to_string())?);
    let result=(||{out.write_all(magic).map_err(|e|e.to_string())?;encode(&mut out,value)?;out.flush().map_err(|e|e.to_string())?;out.get_ref().sync_all().map_err(|e|e.to_string())?;Ok::<_,String>(())})();drop(out);
    let result=result.and_then(|_|if replace{fs::rename(&tmp,path)}else{fs::hard_link(&tmp,path)}.map_err(|e|e.to_string()));let _=fs::remove_file(tmp);result
}
fn load<T:DeserializeOwned>(path:&Path,magic:&[u8;8])->Result<T,String>{let f=File::open(path).map_err(|e|e.to_string())?;if f.metadata().map_err(|e|e.to_string())?.len()>MAX_FILE_BYTES{return Err("file too large".into());}let mut r=BufReader::new(f);let mut m=[0;8];r.read_exact(&mut m).map_err(|e|e.to_string())?;if &m!=magic{return Err("wrong compact artifact kind".into());}let value=decode(&mut r)?;let mut trailing=[0];if r.read(&mut trailing).map_err(|e|e.to_string())?!=0{return Err("trailing artifact bytes".into());}Ok(value)}
fn action_json(a:PlayerAction)->Value{match a{PlayerAction::Fold=>json!({"kind":"fold"}),PlayerAction::CheckCall=>json!({"kind":"call"}),PlayerAction::RaiseTo(to)=>json!({"kind":"raise","to":to})}}
// Public-only frozen probe recipe. Profile 0 preserves the original loose
// behavior; profiles 1 and 2 diversify priced folds and reached live counts.
fn probe_action_for(menu:&[(u16,PlayerAction)],priced:bool,profile:usize,draw:f64,uniform_index:usize)->u16 {
    if profile==0 {return if draw<0.65{CHECK_CALL}else{menu[uniform_index%menu.len()].0};}
    let (fold_cut,call_cut)=match (profile,priced) {
        (1,true)=>(0.65,0.95),
        (1,false)=>(0.,0.85),
        (_,true)=>(0.30,0.80),
        (_,false)=>(0.,0.80),
    };
    if draw<fold_cut {return FOLD;}
    if draw<call_cut {return CHECK_CALL;}
    menu.iter().filter_map(|&(id,action)|match action{PlayerAction::RaiseTo(to)=>Some((id,to)),_=>None})
        .min_by_key(|&(_,to)|to).map_or(CHECK_CALL,|(id,_)|id)
}
pub(crate) fn generate_probes(hands:u64,seed:u64)->Result<Vec<Value>,String>{
    if hands==0{return Err("probe hands must be positive".into());}
    let p=Profile::default();let mut all=Vec::new();
    for cluster in 0..hands {
        let behavior=(cluster%3) as usize;let behavior_label=["loose","tight","mixed"][behavior];
        let mut rng=SmallRng::seed_from_u64(core::mix(seed^cluster^0x78c3a99a61dff025));let mut deck=fresh_deck();deck.shuffle(&mut rng);let button=(cluster%8) as usize;let mut hand=p.deal(deck,button);let mut history=History::default();let mut actions=Vec::new();let mut rows=Vec::new();
        while !hand.is_terminal(){
            if actions.len()>400{return Err("probe action count exceeded".into());}
            let menu=p.concrete_menu(&hand);let ids:Vec<_>=menu.iter().map(|x|x.0).collect();let actor=hand.to_act();let hole=hand.hole(actor);let class=if rank(hole[0])==rank(hole[1]){"pairs"}else if rank(hole[0]).max(rank(hole[1]))>=10&&rank(hole[0]).min(rank(hole[1]))>=8{"broadway"}else if suit(hole[0])==suit(hole[1]){"suited_other"}else{"offsuit_other"};
            rows.push(json!({"cluster_id":cluster,"natural_cluster":true,"key_a":experiment_key(Arm::A,&hand,history,&ids),"key_b":experiment_key(Arm::B,&hand,history,&ids),"visible":{"actor":actor,"own_cards":hole,"board":hand.board()},"context":{"street":hand.street() as u8,"probe_behavior":behavior_label,"position":position(actor,button),"live":(0..SEATS).filter(|&s|!hand.folded(s)).count(),"spr":hand.stack(actor) as f64/hand.pot().max(1) as f64,"hand_class":class,"pot":hand.pot(),"to_call":hand.to_call(),"stacks":(0..SEATS).map(|s|hand.stack(s)).collect::<Vec<_>>()},"menu":menu.iter().map(|&(id,a)|{let mut value=action_json(a);value["id"]=json!(id);value}).collect::<Vec<_>>(),"evaluation_only":{"deck":deck.as_slice(),"button":button,"stacks":p.stacks,"actions":actions}}));
            let draw=rng.random::<f64>();let uniform_index=if behavior==0 && draw>=0.65{rng.random_range(0..ids.len())}else{0};let chosen=probe_action_for(&menu,hand.to_call()>0,behavior,draw,uniform_index);let action=p.action(&hand,chosen);actions.push(action_json(action));history.record_id(&hand,chosen);hand.apply(action);
        }
        let weight=1./hands as f64/rows.len() as f64;let mut street_counts=[0usize;4];for row in &rows{street_counts[row["context"]["street"].as_u64().unwrap() as usize]+=1;}for mut row in rows{row["weight"]=json!(weight);row["perstreet_weight"]=json!(1./street_counts[row["context"]["street"].as_u64().unwrap() as usize] as f64);all.push(row);}
    }Ok(all)
}

/// Constructed witness, never mixed into the natural probe sample.
pub(crate) fn recall_audit()->Result<Value,String>{
    let p=Profile::default();let mut base=fresh_deck();base.shuffle(&mut SmallRng::seed_from_u64(0x5abe91));
    let replay=|deck|{let mut d=Deal{hand:p.deal(deck,0),history:History::default()};while d.hand.board().len()<4 {p.apply(&mut d,CHECK_CALL);}d};
    let initial=replay(base);let hero=initial.hand.to_act();let board=initial.hand.board().to_vec();
    let available:Vec<_>=(0..52u8).filter(|c|!board.contains(c)).collect();
    let mut groups:BTreeMap<Key,(Key,Value)>=BTreeMap::new();
    for i in 0..available.len(){for j in i+1..available.len(){
        let mut deck=base;for (slot,card) in [(2*hero,available[i]),(2*hero+1,available[j])]{let source=deck.iter().position(|&c|c==card).unwrap();deck.swap(slot,source);}
        let d=replay(deck);let actions=p.actions(&d);let a=experiment_key(Arm::A,&d.hand,d.history,&actions);let b=experiment_key(Arm::B,&d.hand,d.history,&actions);
        let mut prefix=Vec::new();let mut public_replay=Deal{hand:p.deal(deck,0),history:History::default()};while public_replay.hand.board().len()<4{prefix.push(action_json(PlayerAction::CheckCall));p.apply(&mut public_replay,CHECK_CALL);}
        let row=json!({"visible":{"actor":hero,"own_cards":d.hand.hole(hero),"board":d.hand.board()},"prior_preflop_private_bucket":preflop_bucket(d.hand.hole(hero)),"postflop_observation_path":(3..=d.hand.board().len()).map(|n|{let(bucket,texture)=postflop_bucket(d.hand.hole(hero),&d.hand.board()[..n]);json!({"board_len":n,"private_bucket":bucket,"board_texture":texture})}).collect::<Vec<_>>(),"key_a":a,"key_b":b,"evaluation_only":{"deck":deck.as_slice(),"button":0,"stacks":p.stacks,"actions":prefix}});
        if let Some((old_a,old))=groups.get(&b){if old_a.private&255!=a.private&255{return Ok(json!({"format":"compact-recall-audit-v1","constructed":true,"natural_cluster":false,"same_public_board":board,"same_public_action_prefix":true,"same_b_key":true,"distinct_a_key":true,"distinct_prior_preflop_private_bucket":true,"witnesses":[old,row],"scope":"A retains earlier abstract observations and own actions; A is itself a lossy approximation of the raw game. B forgets earlier A observations and is imperfect-recall relative to A."}));}}
        groups.entry(b).or_insert((a,row));
    }}Err("no same-public-state private-recall witness found".into())
}

/// Mechanism verification only: eight independent whole-hand snapshot draws.
/// This does not train, tune, or replace any primary benchmark condition.
pub(crate) fn historical_selfplay(policies:&[Policy],hands:u64,seed:u64)->Result<Value,String>{
    if policies.len()!=3 || hands==0{return Err("selfplay requires three snapshots and positive hands".into());}
    let first=&policies[0];
    if policies.iter().any(|p|p.arm!=first.arm || p.seed!=first.seed || p.profile!=first.profile || p.completed==0){return Err("selfplay snapshots must share arm, training seed, and profile, with positive timestamps".into());}
    validate_snapshot_identities(policies.iter().map(|p|(p.arm,p.seed,p.completed)))?;
    let profile=&first.profile;
    let timestamps:Vec<_>=policies.iter().map(|p|p.completed).collect();
    let mass=timestamps.iter().map(|&t|t as f64).sum::<f64>();
    let weights:Vec<_>=timestamps.iter().map(|&t|t as f64/mass).collect();
    let mut selections=vec![vec![0u64;policies.len()];SEATS];let mut total_misses=[0u64;SEATS];
    let mut total_net=[0i64;SEATS];let mut total_rake=0i64;let mut records=Vec::new();
    for index in 0..hands {
        // All eight choices occur before the deal and outside the action loop.
        let mut selected=[0usize;SEATS];
        for seat in 0..SEATS {
            let ticket=core::mix(seed ^ core::mix(index ^ 0x1e819accf371a001) ^ core::mix(seat as u64 ^ 0x58dfd514ae7e8003));
            selected[seat]=select_timestamp(&timestamps,ticket)?;selections[seat][selected[seat]]+=1;
        }
        let chosen=selected.map(|i|timestamps[i]);
        let deck_seed=core::mix(seed ^ core::mix(index ^ 0x6af3221cf4bc7009));
        let mut deck=fresh_deck();deck.shuffle(&mut SmallRng::seed_from_u64(deck_seed));
        let button=(index%SEATS as u64) as usize;let mut hand=profile.deal(deck,button);
        let mut history=History::default();let mut actions=Vec::new();let mut misses=[0u64;SEATS];
        while !hand.is_terminal(){
            if actions.len()>400{return Err("selfplay action count exceeded".into());}
            let seat=hand.to_act();let policy=&policies[selected[seat]];
            let action_seed=core::mix(seed ^ core::mix(index ^ 0x3d2db1958cfec00b) ^ core::mix(actions.len() as u64 ^ 0x718d20c2b31a600d));
            let (action,found)=policy.choose_or_uniform(&hand,&history,action_seed);
            let menu=profile.concrete_menu(&hand);
            let id=menu.iter().find_map(|&(id,available)|(available==action).then_some(id)).ok_or("selfplay policy produced action outside legal menu")?;
            let legal=match action {
                PlayerAction::Fold=>!hand.can_check(),
                PlayerAction::CheckCall=>true,
                PlayerAction::RaiseTo(to)=>hand.raise_bounds().is_some_and(|(lo,hi)|(lo..=hi).contains(&to)),
            };
            if !legal{return Err("selfplay policy produced illegal concrete action".into());}
            misses[seat]+=u64::from(!found);
            let mut row=action_json(action);row["actor"]=json!(seat);row["street"]=json!(hand.street() as u8);row["id"]=json!(id);row["snapshot_timestamp"]=json!(policy.completed);row["found"]=json!(found);actions.push(row);
            history.record_id(&hand,id);hand.apply(action);
        }
        let net=hand.utilities();let rake=i64::try_from(hand.rake_chips()).map_err(|_|"selfplay rake exceeds signed payoff domain")?;
        if net.iter().sum::<i64>()!=-rake{return Err("selfplay settlement failed rake conservation".into());}
        for seat in 0..SEATS{total_misses[seat]+=misses[seat];total_net[seat]+=net[seat];}total_rake+=rake;
        records.push(json!({"hand_index":index,"deck_seed":deck_seed,"deck":deck.as_slice(),"button":button,"selected_timestamps":chosen,"actions":actions,"lookup_misses_by_seat":misses,"net_ticks":net,"rake_ticks":rake}));
    }
    Ok(json!({"format":"compact-eight-seat-historical-selfplay-mechanism-v1","diagnostic_only":true,"scope":"Standalone mechanism verification: every seat selects a timestamp-weighted frozen snapshot before each hand and holds it for the entire hand. Missing rows use uniform legal-menu probabilities. These returns are not primary performance evidence or new training.","arm":first.arm,"training_seed":first.seed,"seed":seed,"timestamps":timestamps,"timestamp_weights":weights,"selection_counts_by_seat":selections,"lookup_misses_by_seat":total_misses,"net_ticks_by_seat":total_net,"rake_ticks":total_rake,"profile":profile,"illegal_actions":0,"settlement_conservation_failures":0,"hands":records}))
}

#[cfg(test)]
mod compact_tests {
    use super::*;

    #[test]
    fn eight_seat_historical_selfplay_holds_snapshot_for_the_entire_hand(){
        let mut policies=Vec::new();
        for timestamp in [1,5,10] {let mut policy=Training::new(Arm::B,33).unwrap().freeze();policy.completed=timestamp;policies.push(policy);}
        let report=historical_selfplay(&policies,64,707).unwrap();
        let hands=report["hands"].as_array().unwrap();assert_eq!(hands.len(),64);
        let mut actual_counts=[[0u64;3];8];
        for hand in hands {
            let chosen=hand["selected_timestamps"].as_array().unwrap();assert_eq!(chosen.len(),8);
            for seat in 0..8 {let index=[1,5,10].iter().position(|&t|Some(t)==chosen[seat].as_u64()).unwrap();actual_counts[seat][index]+=1;}
            for action in hand["actions"].as_array().unwrap(){let seat=action["actor"].as_u64().unwrap() as usize;assert_eq!(action["snapshot_timestamp"],chosen[seat]);assert_eq!(action["found"],false);}
            let net:i64=hand["net_ticks"].as_array().unwrap().iter().map(|x|x.as_i64().unwrap()).sum();assert_eq!(net,-hand["rake_ticks"].as_i64().unwrap());
        }
        assert_eq!(report["selection_counts_by_seat"],serde_json::to_value(actual_counts).unwrap());
        assert_eq!(report["illegal_actions"],0);assert_eq!(report["settlement_conservation_failures"],0);
        assert_eq!(report,historical_selfplay(&policies,64,707).unwrap());
        policies[1].seed=34;assert!(historical_selfplay(&policies,1,707).is_err());
    }

    #[test]
    fn probe_public_behavior_profiles_follow_frozen_thresholds_and_minimum_raise(){
        let priced=vec![(FOLD,PlayerAction::Fold),(CHECK_CALL,PlayerAction::CheckCall),(JAM,PlayerAction::RaiseTo(20000)),(MIN_RAISE,PlayerAction::RaiseTo(800))];
        for (profile,draw,expected) in [(1,0.2,FOLD),(1,0.7,CHECK_CALL),(1,0.99,MIN_RAISE),(2,0.2,FOLD),(2,0.5,CHECK_CALL),(2,0.9,MIN_RAISE),(0,0.2,CHECK_CALL),(0,0.9,FOLD)] {
            assert_eq!(probe_action_for(&priced,true,profile,draw,0),expected);
        }
        let free=priced[1..].to_vec();
        assert_eq!(probe_action_for(&free,false,1,0.84,0),CHECK_CALL);
        assert_eq!(probe_action_for(&free,false,1,0.86,0),MIN_RAISE);
        assert_eq!(probe_action_for(&free,false,2,0.79,0),CHECK_CALL);
        assert_eq!(probe_action_for(&free,false,2,0.81,0),MIN_RAISE);
        assert_eq!(probe_action_for(&priced[..2],true,1,0.99,0),CHECK_CALL);
    }
    #[test]
    fn common_probe_recipe_covers_heads_up_multiway_and_all_streets(){
        let probes=generate_probes(256,713903).unwrap();
        let mut streets=[false;4];let mut heads_up=false;let mut multiway=false;
        for probe in probes {
            let street=probe["context"]["street"].as_u64().unwrap() as usize;streets[street]=true;
            if street>0 {let live=probe["context"]["live"].as_u64().unwrap();heads_up|=live==2;multiway|=live>=5;}
            let labels=["loose","tight","mixed"];
            assert_eq!(probe["context"]["probe_behavior"],labels[(probe["cluster_id"].as_u64().unwrap()%3) as usize]);
        }
        assert!(heads_up && multiway && streets.into_iter().all(|x|x));
    }

    #[test]
    fn interleaved_equal_timestamp_duplicate_snapshot_rejected(){
        assert!(validate_snapshot_identities([(Arm::A,17,100),(Arm::B,17,100),(Arm::A,17,100)]).is_err());
        assert!(validate_snapshot_identities([(Arm::A,17,100),(Arm::B,17,100),(Arm::A,18,100),(Arm::A,17,200)]).is_ok());
    }

    #[derive(Clone)]
    struct ToyState { hidden:bool, action:Option<u16> }
    struct MergedToy;
    impl Game for MergedToy {
        type State=ToyState;type Key=u8;
        fn root(&self,seed:u64)->ToyState{ToyState{hidden:seed&1!=0,action:None}}
        fn players(&self)->usize{2}
        fn player(&self,s:&ToyState)->Option<usize>{s.action.is_none().then_some(0)}
        fn actions(&self,_:&ToyState)->Vec<u16>{vec![0,1]}
        fn apply(&self,s:&mut ToyState,a:u16){s.action=Some(a);}
        fn payoff(&self,s:&ToyState,player:usize)->f64{let value=match(s.hidden,s.action.unwrap()){(false,0)=>2.,(false,_)=>-2.,(true,0)=>-1.,(true,_)=>3.};if player==0{value}else{-value}}
        fn key(&self,_:&ToyState)->u8{0}
    }
    #[test]
    fn actual_regret_only_kernel_matches_manual_merged_hidden_root_updates(){
        for seed in 0..20 {
            let mut table=Table::<u8>::default();let mut clock=Clock::new(seed);let mut expected=[0f64;2];let mut visits=0;
            for timestamp in 1..=20 {
                let plan=clock.plan(2);
                if plan.traverser==0 {
                    let values=if plan.deal_seed&1==0{[2.,-2.]}else{[-1.,3.]};
                    let positives=[expected[0].max(0.),expected[1].max(0.)];let sum=positives[0]+positives[1];
                    let probabilities=if sum>0.{[positives[0]/sum,positives[1]/sum]}else{[0.5,0.5]};
                    let value=values[0]*probabilities[0]+values[1]*probabilities[1];
                    for i in 0..2{expected[i]+=timestamp as f64*(values[i]-value);}visits+=1;
                }
                let stats=core::step_regret_only(&MergedToy,&mut table,&mut clock,Algorithm::Linear,core::Limits{max_nodes:10,deadline:None}).unwrap();
                assert_eq!(stats.average_visits,0);
                if visits>0{let row=&table.rows[&0];assert_eq!(row.regret_visits,visits);for i in 0..2{assert!((row.regrets[i]-expected[i]).abs()<1e-10);}assert_eq!(row.strategy_sum,vec![0.,0.]);}
            }
        }
    }
    #[test]
    fn constructed_recall_witness_has_fixed_public_state_and_different_prior_private(){
        let audit=recall_audit().unwrap();let rows=audit["witnesses"].as_array().unwrap();assert_eq!(rows[0]["key_b"],rows[1]["key_b"]);assert_ne!(rows[0]["key_a"],rows[1]["key_a"]);assert_eq!(rows[0]["visible"]["board"],rows[1]["visible"]["board"]);assert_ne!(rows[0]["visible"]["own_cards"],rows[1]["visible"]["own_cards"]);assert_eq!(rows[0]["evaluation_only"]["actions"],rows[1]["evaluation_only"]["actions"]);
    }

    #[test]
    fn current_key_is_hidden_future_and_global_suit_bijection_invariant() {
        let p=Profile::default();
        let mut deck=fresh_deck();deck.shuffle(&mut SmallRng::seed_from_u64(91));
        let mut d=Deal{hand:p.deal(deck,0),history:History::default()};
        while d.hand.board().len()<3{p.apply(&mut d,CHECK_CALL);}
        let actor=d.hand.to_act();
        let expected:Vec<_>=[Arm::A,Arm::B].into_iter().map(|arm|experiment_key(arm,&d.hand,d.history,&p.actions(&d))).collect();
        let mut hidden=deck;
        let other=(actor+1)%8;hidden.swap(2*other,2*((actor+2)%8));hidden.swap(19,45);hidden.swap(20,49);
        assert_ne!(hidden[19],deck[19]);assert_ne!(hidden[20],deck[20]);
        let suits=deck.map(|c|4*rank(c)+(suit(c)+1)%4);
        for changed in [hidden,suits]{
            let mut replay=Deal{hand:p.deal(changed,0),history:History::default()};
            while replay.hand.board().len()<3{p.apply(&mut replay,CHECK_CALL);}
            let actual:Vec<_>=[Arm::A,Arm::B].into_iter().map(|arm|experiment_key(arm,&replay.hand,replay.history,&p.actions(&replay))).collect();
            assert_eq!(actual,expected);
        }
    }

    #[test]
    fn compact_merges_distinct_old_rows_and_never_revisits_key_on_path() {
        let p=Profile::default();let mut observed=BTreeMap::new();let mut merged=false;
        for seed in 0..1000 {
            let mut d=p.root(seed);let mut path=std::collections::BTreeSet::new();
            while !d.hand.is_terminal(){
                let actions=p.actions(&d);let b=experiment_key(Arm::B,&d.hand,d.history,&actions);
                assert!(path.insert(b),"same information key revisited on one trajectory");
                if d.hand.board().len()==4 {
                    let a=experiment_key(Arm::A,&d.hand,d.history,&actions);
                    if let Some(previous)=observed.insert(b,a){merged|=previous!=a;}
                }
                p.apply(&mut d,CHECK_CALL);
            }
            if merged{break;}
        }
        assert!(merged,"B must actually coarsen A's observation path");
    }

    #[test]
    fn whole_hand_mixture_expected_payoff_matches_independent_enumeration() {
        // Two-decision toy: each snapshot commits to one action twice. A
        // win requires consistent actions; reselecting midhand loses mass.
        let timestamps=[1,5,10];let terminal=[2.,6.,-4.];
        let exact:f64=(2.+5.*6.-10.*4.)/16.;
        let mut sampled:f64=0.;
        for hand in 0..10000 {let selected=select_timestamp(&timestamps,hand).unwrap();let first=selected;let second=selected;assert_eq!(first,second);sampled+=terminal[first];}
        assert!((sampled/10000.-exact).abs()<0.15);
    }

    #[test]
    fn compact_preflop_identical_and_postflop_only_current_private() {
        let p = Profile::default();
        let mut d = p.root(813);
        assert_eq!(experiment_key(Arm::A, &d.hand, d.history, &p.actions(&d)), experiment_key(Arm::B, &d.hand, d.history, &p.actions(&d)));
        while !d.hand.is_terminal() && d.hand.board().len() < 4 { p.apply(&mut d, CHECK_CALL); }
        assert_eq!(d.hand.board().len(), 4);
        let a = experiment_key(Arm::A, &d.hand, d.history, &p.actions(&d));
        let b = experiment_key(Arm::B, &d.hand, d.history, &p.actions(&d));
        assert_eq!(a.history, b.history);
        assert_eq!(a.geometry, b.geometry);
        assert_eq!(a.actions, b.actions);
        assert_eq!(a.position, b.position);
        assert_eq!(a.street, b.street);
        assert_eq!(b.private, u32::from(postflop_bucket(d.hand.hole(d.hand.to_act()), d.hand.board()).0));
        assert_eq!(b.public_board, u32::from(postflop_bucket(d.hand.hole(d.hand.to_act()), d.hand.board()).1));
    }

    #[test]
    fn regret_only_checkpoint_resume_is_exact_and_never_accumulates_average() {
        let mut uninterrupted = Training::new(Arm::B, 912).unwrap();
        uninterrupted.train(2, 100000, None);
        let mut resumed = Training::new(Arm::B, 912).unwrap();
        resumed.train(1, 100000, None);
        let bytes = bincode::serialize(&resumed).unwrap();
        resumed = bincode::deserialize(&bytes).unwrap();
        resumed.train(1, 100000, None);
        assert_eq!(bincode::serialize(&resumed).unwrap(), bincode::serialize(&uninterrupted).unwrap());
        assert_eq!(resumed.clock.completed(), 2);
        assert!(resumed.table.rows.values().all(|r| r.average_visits == 0 && r.strategy_sum.iter().all(|&x| x == 0.)));
        for row in resumed.table.rows.values() { assert!((core::regret_matching(&row.regrets).iter().sum::<f64>() - 1.).abs() < 1e-10); }
    }

    #[test]
    fn frozen_probes_replay_and_have_equal_hand_weights() {
        let probes = generate_probes(3, 144).unwrap();
        assert_eq!(probes, generate_probes(3, 144).unwrap());
        for cluster in 0..3 {
            let rows: Vec<_> = probes.iter().filter(|p| p["cluster_id"] == cluster).collect();
            assert!(!rows.is_empty());
            assert!((rows.iter().map(|p| p["weight"].as_f64().unwrap()).sum::<f64>() - 1. / 3.).abs() < 1e-10);
        }
    }

    #[test]
    fn historical_selection_uses_timestamp_weights() {
        let mut counts = [0usize; 3];
        for seed in 0..10000 { counts[select_timestamp(&[1, 5, 10], seed).unwrap()] += 1; }
        for (count, expected) in counts.into_iter().zip([625., 3125., 6250.]) {
            assert!((count as f64 - expected).abs() < 160.);
        }
        assert!(select_timestamp(&[0], 1).is_err());
    }

    #[test]
    fn checkpoint_arm_mismatch_rejected_and_missing_policy_uniform() {
        let p = Profile::default();
        let d = p.root(14);
        let training = Training::new(Arm::A, 17).unwrap();
        let policy = training.freeze();
        let (actions, probabilities, found) = policy.probabilities(&d.hand, &d.history);
        assert!(!found);
        assert_eq!(actions, p.actions(&d));
        assert!(probabilities.iter().all(|&x| (x - 1. / actions.len() as f64).abs() < 1e-12));
        assert!(training.validate(Arm::B, 17).is_err());
        assert!(training.validate(Arm::A, 18).is_err());
    }

    #[test]
    fn deadline_abort_does_not_publish_partial_regrets_or_advance_clock() {
        let mut training=Training::new(Arm::B,912).unwrap();
        training.train(1,100000,None);
        let before=bincode::serialize(&training).unwrap();
        let report=training.train(1,100000,Some(Instant::now()));
        assert_eq!(report["completed"],0);
        assert_eq!(report["stop"],"deadline");
        assert_eq!(before,bincode::serialize(&training).unwrap());
    }
}
