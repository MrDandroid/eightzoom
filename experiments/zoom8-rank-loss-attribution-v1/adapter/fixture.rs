use zoom8_mccfr::game::{GameConfig,BetSizing};
type ResultBox<T> = Result<T, Box<dyn std::error::Error>>;
struct Model {checkpoint:Rule}
struct Rule {game:GameConfig,sizing:BetSizing}

// Fixed, mixed action generator. It has enough support to exercise every alternative.
// Alternating support labels allow the three source-replacement arms to disagree.
fn fixture_choice(state:&State, t:&Turn, hero:usize, step:usize) -> (usize,&'static str) {
    if t.actor!=hero {return (opponent_index(0,state,t.menu.as_slice(),t.u),"opponent");}
    let source=["matched","empty_uniform","missing_uniform"][(step+hero+state.street().idx())%3];
    ((t.u*t.menu.len() as f64) as usize,source)
}

// CHOICE BEGIN
    fn choose(&self,id:&HandId,_model:&Model,t:&Turn,_trace:bool) -> ResultBox<(usize,&'static str,Value)> {
        let (i,s)=fixture_choice(&self.state,t,id.hero,self.steps);
        Ok((i,s,Value::Null))
    }
// CHOICE END

// Each arm independently starts at the original deal. No cloned Walk, adapter menu
// selector, ledger, terminal, or fallback implementation participates in this reference.
fn independent(id:&HandId,model:&Model,deal:&Deal,variant:usize,forced:Option<(usize,usize)>)
    -> (i64,u64,Vec<Value>) {
    let mut state=State::from_deal(&model.checkpoint.game,deal);
    let mut ord=[[0;4];8];
    let mut events=Vec::new();
    let mut steps=0;
    while !state.is_terminal() {
        let actor=state.to_act().unwrap();
        let street=state.street().idx();
        let draw=action_uniform(id.seed,id.cluster,0,id.hero,actor,street,ord[actor][street]);
        ord[actor][street]+=1;
        let mut menu=ActionList::new();
        abstract_actions(&state,&model.checkpoint.sizing,&mut menu);
        let t=Turn{actor,menu,u:draw};
        let (mut index,source)=fixture_choice(&state,&t,id.hero,steps);
        if actor==id.hero {
            let price=state.hand().to_call();
            let max_to=state.hand().stack(actor)+state.hand().street_commit(actor);
            let cc=t.menu.as_slice().iter().position(|a|matches!(a,Action::CheckCall)).unwrap();
            let fold=t.menu.as_slice().iter().position(|a|matches!(a,Action::Fold));
            let min_raise=t.menu.as_slice().iter().enumerate().filter_map(|(j,a)|match a {
                Action::RaiseTo(to) if *to<max_to=>Some((*to,j)),_=>None
            }).min().map(|p|p.1);
            let (family,primary,size)=match t.menu.get(index) {
                Action::Fold=>("fold",Some(cc),None),
                Action::CheckCall if price==0=>("check",min_raise,None),
                Action::CheckCall=>("call",fold,None),
                Action::RaiseTo(to) if to==max_to=>("allin_raise",Some(cc),min_raise),
                Action::RaiseTo(_)=>("raise",Some(cc),None),
            };
            events.push(json!({"step":steps,"street":street,"index":index,"family":family,
                "primary":primary,"size":size,"source":source}));
            if let Some((step,replacement))=forced {
                if steps==step {index=replacement;}
            }
            if street>0 {
                let next=match (source,variant,price) {
                    ("matched",2,0)=>Some(cc), ("matched",2,_)=>fold,
                    ("empty_uniform"|"missing_uniform",1,_)=>Some(fold.unwrap_or(cc)),
                    ("empty_uniform"|"missing_uniform",3,_)=>Some(cc),
                    _=>None,
                };
                if let Some(replacement)=next {index=replacement;}
            }
        }
        state.apply(t.menu.get(index));
        steps+=1;
    }
    let awards=state.hand().utilities();
    assert_eq!(&awards[..8],&state.payoffs(deal)[..8]);
    (awards[id.hero],state.hand().rake_chips(),events)
}

fn main() {
    let model=Model {checkpoint:Rule {game:GameConfig {cap_bb:10,..GameConfig::default()},sizing:BetSizing::default()}};
    let seed=765027193;
    let mut counts=[0usize;5];
    let mut changed=[0usize;3];
    let mut street_probes=[0usize;4];
    let mut unsupported_calls=0;
    let mut overlap=0;
    let mut baseline_hands=0;
    for cluster in 0..256 {
        let deal=Deal::random(&mut Rng::new(mix(seed^mix(cluster))));
        for hero in 0..8 {
            let id=HandId{hero,cluster,seed};
            let actual=hand(&id,&model,&deal).unwrap();
            let (net,rake,events)=independent(&id,&model,&deal,0,None);
            assert_eq!((actual["net"].as_i64(),actual["rake"].as_u64()),(Some(net),Some(rake)));
            let observed=actual["events"].as_array().unwrap();
            assert_eq!(observed.len(),events.len());
            let mut handled=[[false;5];4];
            for (event,expected) in observed.iter().zip(events.iter()) {
                assert_eq!(event["family"],expected["family"]);
                assert_eq!(event["source"],expected["source"]);
                assert_eq!(event["street"],expected["street"]);
                let street=event["street"].as_u64().unwrap() as usize;
                let group=match event["family"].as_str().unwrap() {
                    "fold"=>0,"check"=>1,"call"=>2,"raise"|"allin_raise"=>3,_=>unreachable!()
                };
                if street>0 && group==2 && event["source"]!="matched" {unsupported_calls+=1;}
                for (key,expect,category) in [("alt","primary",group),("size_alt","size",4)] {
                    let expected_index=expected[expect].as_u64();
                    if handled[street][category]||expected_index.is_none() {assert!(event[key].is_null());continue;}
                    handled[street][category]=true;
                    counts[category]+=1;
                    street_probes[street]+=1;
                    let j=expected_index.unwrap() as usize;
                    assert_eq!(event[key]["index"],j);
                    let fork=Some((expected["step"].as_u64().unwrap() as usize,j));
                    let (payoff,fee,_)=independent(&id,&model,&deal,0,fork);
                    assert_eq!((event[key]["net"].as_i64(),event[key]["rake"].as_u64()),(Some(payoff),Some(fee)));
                }
                if !event["alt"].is_null() && !event["size_alt"].is_null() {
                    overlap+=1;assert_eq!(event["family"],"allin_raise");
                    assert_ne!(event["alt"]["index"],event["size_alt"]["index"]);
                }
            }
            for variant in 1..=3 {
                let (reference,_,_)=independent(&id,&model,&deal,variant,None);
                assert_eq!(actual["fallback"][variant-1],reference);
                if reference!=net {changed[variant-1]+=1;}
            }
            baseline_hands+=1;
        }
    }
    assert!(counts.iter().all(|&v|v>0) && street_probes.iter().all(|&v|v>0) && changed.iter().all(|&v|v>0));
    assert!(overlap>0 && unsupported_calls>0);
    println!("{}",json!({"hands":baseline_hands,"single_decision_forks":counts,"forks_by_street":street_probes,
        "whole_postflop_comparisons":3*baseline_hands,"whole_postflop_changed_returns":changed,
        "same_allin_compared_passively_and_with_small_raise":overlap,"unsupported_post_calls":unsupported_calls,
        "illegal_or_mismatched":0}));
}
