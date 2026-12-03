use zoom8_mccfr::{game::{BetSizing, GameConfig},store::infoset_key};
type Res<T> = Result<T, Box<dyn std::error::Error>>;
struct Tables;
impl Tables { fn bucket(&self, _: [u8;2], _: &[u8]) -> u32 { 0 } }
struct Tiny { game: GameConfig, sizing: BetSizing, store: Store, tables: Tables }
struct Policy { passive: bool, checkpoint: Tiny }
struct Answer { probabilities: Vec<f64>, own_reach_sum: f64, informed_weight_sum: f64 }
impl Policy {
    fn new(passive: bool) -> Self {
        let game = GameConfig { cap_bb:10, ..GameConfig::default() };
        Self { passive, checkpoint:Tiny { game, sizing:BetSizing::default(),store:Store::new(64),tables:Tables } }
    }
    fn pre_action(&self,node:&Walk,_:usize,_:f64,n:usize) -> Res<(usize,Answer,u8)> {
        let mut menu=ActionList::new();
        abstract_actions(&node.state,&self.checkpoint.sizing,&mut menu);
        let check_or_call=menu.as_slice().iter().position(|a|matches!(a,Action::CheckCall)).unwrap();
        let raise=menu.as_slice().iter().position(|a|matches!(a,Action::RaiseTo(_))).unwrap_or(check_or_call);
        let index=if self.passive { check_or_call } else { raise };
        let mut probabilities=vec![0.;n];
        probabilities[index]=1.;
        Ok((index,Answer { probabilities, own_reach_sum:1., informed_weight_sum:1. },0))
    }
}

#[derive(Clone,Copy)]
enum MaxChanges { None, One, All }
// Independent implementation from the original deal for each lane. No Walk, no cloned
// point-in-time state, no positional group tags, no serving cache, no fork record access.
fn from_start(id:&HandId,deal:&Deal,how_many:MaxChanges) -> ((i64,u64),usize) {
    let cfg = GameConfig { cap_bb:10,..GameConfig::default() };
    let mut state=State::from_deal(&cfg,deal);
    let mut tape=[[0u64;4];8];
    let mut seen=0;
    while let Some(actor)=state.to_act() {
        let street=state.street().idx();
        let u=action_uniform(id.seed,id.cluster,id.field,id.hero,actor,street,tape[actor][street]);
        tape[actor][street]+=1;
        let mut menu=ActionList::new();
        abstract_actions(&state,&BetSizing::default(),&mut menu);
        let pick=if actor!=id.hero {
            opponent_index(id.field,&state,menu.as_slice(),u)
        } else if street==0 {
            let call=menu.as_slice().iter().position(|a|matches!(a,Action::CheckCall)).unwrap();
            let raise=menu.as_slice().iter().position(|a|matches!(a,Action::RaiseTo(_))).unwrap_or(call);
            let replace=match how_many { MaxChanges::None=>false,MaxChanges::One=>seen==0,MaxChanges::All=>true };
            if call!=raise { seen+=1; }
            if replace { call } else { raise }
        } else { (u*menu.len() as f64) as usize };
        state.apply(menu.get(pick));
    }
    ((state.payoffs(deal)[id.hero],state.hand().rake_chips()),seen)
}

#[test]
fn matched_or_single_fork_with_common_late_continuation() {
    let early=Policy::new(true);
    let late=Policy::new(false);
    let mut second_forks=0;
    let mut distinguish_all=0;
    let mut same=0;
    let mut changed=0;
    for cluster in 0..32 {
        let seed=812346;
        let deal=Deal::random(&mut Rng::new(mix(seed^mix(cluster))));
        for field in 0..3 {for hero in 0..8 {
            let id=HandId { seed,cluster,field,hero };
            let (expected, opportunities)=from_start(&id,&deal,MaxChanges::None);
            let (one, following_opportunities)=from_start(&id,&deal,MaxChanges::One);
            let (all,_)=from_start(&id,&deal,MaxChanges::All);
            let (raw,fork,applied)=hand(&id,&deal,&early,&late,None).unwrap();
            assert_eq!((raw["late_ticks"].as_i64().unwrap(),raw["late_rake_ticks"].as_u64().unwrap()),expected);
            assert_eq!((raw["early_ticks"].as_i64().unwrap(),raw["early_rake_ticks"].as_u64().unwrap()),one);
            assert_eq!(fork,opportunities>0);
            assert_eq!(fork,applied);
            if following_opportunities>1 {second_forks+=1;}
            if one!=all {distinguish_all+=1;}
            if fork {
                changed+=1;
                let other=GROUPS.iter().copied().find(|g|Some(*g)!=raw["group"].as_str()).unwrap();
                let (excluded,_,applied)=hand(&id,&deal,&early,&late,Some(other)).unwrap();
                assert!(!applied);
                assert_eq!(excluded["early_ticks"],raw["late_ticks"]);
                assert_eq!(excluded["early_rake_ticks"],raw["late_rake_ticks"]);
            } else {same+=1;}
        }}
    }
    assert!(same>0 && changed>0 && distinguish_all>0 && second_forks>0);
    eprintln!("768 native rule fixtures: forks={changed}, no forks={same}, later fork opportunities={second_forks}, one vs all distinguishable={distinguish_all}");
}
