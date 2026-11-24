//! Executes pinned upstream interaction machinery with genuine cached data only.
use abstraction::tables::BucketTables;
use blueprint::compact::Compact;
use cards::Rng;
use nlhe::abstraction::{abstract_actions,ActionList,Shadow,TrackOpts};
use nlhe::{Action,Deal,GameConfig,State};
use runtime_bench::bp::{BlueprintPolicy,Source,TableBucketer};
use runtime_bench::policy::{Event,PolicyFactory,View};
use serde_json::{json,Value};
use std::{fs::File,io::{self,BufRead,Read,Seek,SeekFrom,Write},path::{Path,PathBuf},sync::{Arc,Mutex},time::Instant};
fn bad(s:impl Into<String>)->io::Error{io::Error::new(io::ErrorKind::InvalidData,s.into())}
include!("cache_guard.rs");
fn emit(row:Value)->io::Result<()>{println!("{row}");io::stdout().flush()}
fn action(a:Action)->Value{match a{Action::Fold=>json!({"kind":"fold"}),Action::Check=>json!({"kind":"check"}),Action::Call=>json!({"kind":"call"}),Action::RaiseTo(t)=>json!({"kind":"raise","to":t})}}
fn legal(s:&State,a:Action)->bool{let l=s.legal();match a{Action::Fold=>l.can_fold,Action::Check=>l.can_check,Action::Call=>!l.can_check&&l.call_amount>0,Action::RaiseTo(t)=>l.can_raise&&t>=l.min_raise_to&&t<=l.max_raise_to}}
struct NativeSource{path:PathBuf,ready:Mutex<Option<Value>>,last:Mutex<Option<Value>>}
impl Source for NativeSource{
    fn probs(&self,hist:u64,bucket:u32,out:&mut[f32])->bool{
        let ready=self.ready.lock().unwrap().clone().expect("source called without authenticated preparation");
        assert_eq!(hist,ready["history"].as_u64().unwrap());assert_eq!(bucket,ready["bucket"].as_u64().unwrap()as u32);
        let ranges:Vec<(u64,u64)>=ready["ranges"].as_array().unwrap().iter().map(|r|(r[0].as_u64().unwrap(),r[1].as_u64().unwrap())).collect();
        let key=blueprint::store::infoset_key(hist,bucket);
        let proof=prove(&self.path,&ranges,key).expect("unverified or invalid access");
        let c=Compact::open(&self.path).unwrap();let begin=Instant::now();let index=c.find(key);let find_ns=begin.elapsed().as_nanos();
        assert_eq!(index,proof.index);
        let (raw,entry_ns)=if let Some(i)=index{let begin=Instant::now();let bytes=c.entry(i).to_vec();(Some(bytes),Some(begin.elapsed().as_nanos()))}else{(None,None)};
        let before=out.to_vec();let begin=Instant::now();let found=c.probs(hist,bucket,out);let probs_ns=begin.elapsed().as_nanos();
        if found{assert_eq!(raw.as_ref().unwrap(),&proof.q);assert_eq!(proof.q.len(),out.len());assert_eq!(proof.q.iter().map(|&x|x as u64).sum::<u64>(),255);}
        else{assert_eq!(out,before);}
        *self.last.lock().unwrap()=Some(json!({"found":found,"index":index,"raw_q":proof.q,"offsets":proof.offsets,"native_find_ns":find_ns,"native_entry_read_ns":entry_ns,"native_probs_ns":probs_ns,"model_probs":if found{Some(out.to_vec())}else{None}}));found
    }
}
fn get_ready(row:&Value)->io::Result<Value>{
    emit(json!({"event":"request","request":row}))?;
    let mut line=String::new();io::stdin().lock().read_line(&mut line)?;
    serde_json::from_str(&line).map_err(|e|bad(e.to_string()))
}
fn nonmenu_raise(s:&State,desired:i32)->Option<Action>{
    let l=s.legal();if !l.can_raise{return None;}
    let mut menu=ActionList::new();abstract_actions(s,&runtime_bench::bp::sizing_by_name("medium").unwrap(),&mut menu);
    let mut to=desired.clamp(l.min_raise_to,l.max_raise_to);
    for _ in 0..32{if !menu.as_slice().contains(&Action::RaiseTo(to)){return Some(Action::RaiseTo(to));}if to<l.max_raise_to{to+=1;}else if to>l.min_raise_to{to-=1;}else{return None;}}
    None
}
fn scripted(s:&State,pattern:usize,raises:&mut[usize;4],plays:&mut[usize;4])->(Action,&'static str){
    let st=s.street()as usize;let l=s.legal();plays[st]+=1;
    let target=match pattern{0=>3,1=>0,2=>0,3=>2,4=>1,5=>2,6=>3,_=>st.max(1)};
    let do_raise=st==target&&raises[st]==0&&s.to_act()==Some(2)&&(pattern!=7||st>0);
    if do_raise{
        if pattern==2{let mut m=ActionList::new();abstract_actions(s,&runtime_bench::bp::sizing_by_name("medium").unwrap(),&mut m);if let Some(&a)=m.as_slice().iter().find(|a|matches!(a,Action::RaiseTo(t)if *t<l.max_raise_to)){raises[st]+=1;return(a,"external_menu_open_then_cold_calls");}}
        let amount=s.cur_bet()+((s.pot()+l.call_amount)as f64*if pattern==1{0.271}else{0.413})as i32+1;
        if let Some(a)=nonmenu_raise(s,amount){raises[st]+=1;return(a,"external_nonmenu_raise");}
    }
    (if l.can_check{Action::Check}else{Action::Call},if st==0{"external_limp_or_cold_call"}else{"external_check_or_call"})
}
fn run()->io::Result<()>{
    let args:Vec<String>=std::env::args().skip(1).collect();if args.len()!=3{return Err(bad("MODE POLICY BUCKETDIR"));}
    let mode=&args[0];let cfg=GameConfig::new(6);let sizing=runtime_bench::bp::sizing_by_name("medium").unwrap();
    let source=Arc::new(NativeSource{path:PathBuf::from(&args[1]),ready:Mutex::new(None),last:Mutex::new(None)});
    let factory=BlueprintPolicy::from_source("actual-compact-interaction",source.clone(),Arc::new(TableBucketer(BucketTables::load(Path::new(&args[2]))?)),sizing.clone());
    let tables=BucketTables::load(Path::new(&args[2]))?;
    let count=if mode=="probes"{8}else if mode=="trajectories"{40}else{return Err(bad("bad mode"));};
    for id in 0..count{
        let deal=Deal::random(&mut Rng::new(0x5348_4152_494e_4700+id as u64));let mut state=State::new(&cfg);
        let mut players:Vec<_>=(0..6).map(|s|factory.new_player(s,&cfg,1000+id as u64*8+s as u64)).collect();
        let mut tracks:Vec<_>=(0..6).map(|_|Shadow::new(&state,TrackOpts::default())).collect();let mut rng=Rng::new(77+id as u64);
        let mut history=Vec::<Event>::new();let mut ply=0;let mut raises=[0usize;4];let mut plays=[0usize;4];
        while !state.is_terminal(){
            if ply>=128{return Err(bad("trajectory ply guard"));}
            let seat=state.to_act().unwrap();let street=state.street();let reason=tracks[seat].sync_reason(&state);let mut menu=ActionList::new();
            if reason==0{tracks[seat].actions(&state,&sizing,&mut menu);}else{abstract_actions(&state,&sizing,&mut menu);}
            let bucket=tables.bucket(deal.holes[seat],&deal.board[..street.board_len()]);
            let before_key=tracks[seat].key();
            let row=json!({"id":format!("{id}:{ply}"),"mode":mode,"trajectory":id,"pattern":if mode=="probes"{8}else{id/5},"ply":ply,"street":street as u8,"seat":seat,
                "hole":deal.holes[seat],"board":&deal.board[..street.board_len()],"history":before_key,"bucket":bucket,"key":blueprint::store::infoset_key(before_key,bucket),
                "actions":menu.as_slice().iter().copied().map(action).collect::<Vec<_>>(),"public_history":history.iter().map(|e|json!({"seat":e.seat,"street":e.street as u8,"action":action(e.action)})).collect::<Vec<_>>(),
                "pot":state.pot(),"stacks":(0..6).map(|s|state.stack(s)).collect::<Vec<_>>(),"street_bets":(0..6).map(|s|state.street_bet(s)).collect::<Vec<_>>(),
                "active_players":(0..6).filter(|&s|!state.is_folded(s)).count(),"shadow_sync_reason":reason,"off_tree":tracks[seat].off_tree()});
            let ready=if mode=="trajectories"&&seat==2{json!({"status":"EXTERNAL_SEAT_NO_POLICY"})}else if reason==0{get_ready(&row)?}else{json!({"status":"SHADOW_DESYNC"})};
            let status=ready["status"].as_str().unwrap_or("INVALID_ACK");
            let mut result=row.clone();result["event"]=json!("result");result["cache_status"]=json!(status);
            *source.last.lock().unwrap()=None;
            if status!="DATA_UNAVAILABLE"&&status!="EXTERNAL_SEAT_NO_POLICY"{
                let mut prep=ready.clone();prep["history"]=json!(before_key);prep["bucket"]=json!(bucket);*source.ready.lock().unwrap()=Some(prep);
                let v=View{cfg:&cfg,state:&state,board:&deal.board[..street.board_len()],history:&history,seat};let started=Instant::now();
                let dist=players[seat].dist(&v,deal.holes[seat]);let elapsed=started.elapsed().as_nanos();
                if dist.is_empty(){return Err(bad("empty upstream distribution"));}
                for a in dist.actions(){if !legal(&state,*a){return Err(bad("upstream emitted illegal action"));}}
                let call=source.last.lock().unwrap().clone();
                if reason==0&&call.is_none(){return Err(bad("synced player skipped actual Source"));}
                result["native_source"]=json!(call);result["wrapper_ns"]=json!(elapsed);
                result["wrapper_actions"]=json!(dist.actions().iter().copied().map(action).collect::<Vec<_>>());
                result["wrapper_probs"]=json!((0..dist.len()).map(|i|dist.prob(i)).collect::<Vec<_>>());
                result["wrapper_origin"]=json!(if reason!=0{"UPSTREAM_HEURISTIC_DESYNC"}else if status=="FOUND"{"REAL_BLUEPRINT"}else if status=="MISSING_KEY"{"UPSTREAM_HEURISTIC_MISSING"}else{"UPSTREAM_HEURISTIC_ACTION_COUNT_MISMATCH"});
            }else{result["wrapper_origin"]=json!(if status=="DATA_UNAVAILABLE"{"NOT_EVALUATED_UNFETCHED_DATA"}else{"EXTERNAL_HUMAN_SEAT"});result["model_probs"]=Value::Null;}
            let (chosen,action_origin)=if mode=="probes"{(if state.legal().can_check{Action::Check}else{Action::Call},"external_original_passive_probe")}else{scripted(&state,id/5,&mut raises,&mut plays)};
            if !legal(&state,chosen){return Err(bad("script illegal action"));}
            result["executed_action"]=action(chosen);result["executed_origin"]=json!(action_origin);
            let is_model_zero=if let Some(ref call)=*source.last.lock().unwrap(){
                call["raw_q"].as_array().and_then(|q|menu.as_slice().iter().position(|a|*a==chosen).map(|i|q.get(i).and_then(Value::as_u64)==Some(0))).unwrap_or(false)
            }else{false};result["external_chose_zero_probability_model_action"]=json!(is_model_zero);
            let mut mapping=vec![];
            for s in 0..6{if tracks[s].desynced()||tracks[s].sync_reason(&state)!=0{players[s].observe(&state,seat,chosen);tracks[s].observe(&state,&sizing,chosen,s==seat,&mut rng);mapping.push(json!({"observer":s,"translation_skipped_desync":true,"post_history":tracks[s].key(),"post_desync":tracks[s].desynced(),"post_desync_reason":tracks[s].desync_reason(),"post_off_tree":tracks[s].off_tree()}));continue;}
                let mut list=ActionList::new();tracks[s].actions(&state,&sizing,&mut list);let (j,exact)=tracks[s].translate(&state,&list,chosen,s==seat,&mut rng);let mapped=list.get(j);
                tracks[s].observe(&state,&sizing,chosen,s==seat,&mut rng);players[s].observe(&state,seat,chosen);
                mapping.push(json!({"observer":s,"own":s==seat,"preliminary_index":j,"preliminary_action":action(mapped),"preliminary_exact":exact,"post_history":tracks[s].key(),"post_desync":tracks[s].desynced(),"post_desync_reason":tracks[s].desync_reason(),"post_off_tree":tracks[s].off_tree()}));}
            result["observer_mapping"]=json!(mapping);emit(result)?;
            history.push(Event{seat:seat as u8,street,action:chosen});state.apply(chosen);ply+=1;
            if (0..6).map(|s|state.stack(s)+state.contributed(s)).sum::<i32>()!=60000{return Err(bad("chip conservation"));}
        }
        let p=state.payoffs(&deal);if p.iter().sum::<i32>()!=0{return Err(bad("settlement conservation"));}
        emit(json!({"event":"settlement","mode":mode,"trajectory":id,"pattern":if mode=="probes"{8}else{id/5},"actions":ply,"sum_payoffs":0,"payoffs":&p[..6],"showdown":state.showdown(),"external_scripts":true}))?;
    }
    emit(json!({"event":"summary","mode":mode,"completed":count,"teacher_actions":0,"synthetic_policy_records":0,"external_script_actions_are_not_model_decisions":true,"factory_report":factory.report()}))
}
fn main(){if let Err(e)=run(){let _=emit(json!({"event":"error","error":e.to_string()}));std::process::exit(1);}}

#[cfg(test)]mod tests{
 use super::*;
 #[test]fn nonmenu_raises_are_legal_and_off_menu(){let s=State::new(&GameConfig::new(6));let a=nonmenu_raise(&s,237).unwrap();assert!(legal(&s,a));let mut m=ActionList::new();abstract_actions(&s,&runtime_bench::bp::sizing_by_name("medium").unwrap(),&mut m);assert!(!m.as_slice().contains(&a));}
 #[test]fn deterministic_mapping_stays_legal(){let mut s=State::new(&GameConfig::new(6));let sizing=runtime_bench::bp::sizing_by_name("medium").unwrap();let mut sh=Shadow::new(&s,TrackOpts::default());let a=nonmenu_raise(&s,237).unwrap();sh.observe(&s,&sizing,a,false,&mut Rng::new(8));s.apply(a);if sh.synced(&s){let mut m=ActionList::new();sh.actions(&s,&sizing,&mut m);for i in 0..m.len(){assert!(legal(&s,sh.real_action(&s,&m,i)));}}}
 #[test]fn legal_repeated_minraises_can_desync_and_latch(){let mut s=State::new(&GameConfig::new(6));let sizing=runtime_bench::bp::sizing_by_name("medium").unwrap();let mut sh=Shadow::new(&s,TrackOpts::default());let mut rng=Rng::new(9);for _ in 0..40{let l=s.legal();if !l.can_raise||s.is_terminal(){break;}let a=Action::RaiseTo(l.min_raise_to);assert!(legal(&s,a));sh.observe(&s,&sizing,a,false,&mut rng);s.apply(a);if sh.desynced(){let reason=sh.desync_reason();let key=sh.key();assert_eq!(reason,4);for _ in 0..6{if s.is_terminal(){break;}let a=if s.legal().can_check{Action::Check}else{Action::Call};sh.observe(&s,&sizing,a,false,&mut rng);s.apply(a);assert!(sh.desynced());assert_eq!(sh.key(),key);}return;}}panic!("expected representability limit not reached");}
}
