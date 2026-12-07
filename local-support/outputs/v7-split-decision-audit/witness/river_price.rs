//! Isolated fixed-range terminal counterexample. No training or strategy lookup.
use serde_json::{json, Value};
use zoom8_mccfr::{cards::parse_cards, game::{abstract_actions,Action,ActionList,BetSizing,Deal,GameConfig,HistKey,State,Street},mixed,sha_abstraction::tables::BucketTables};
const HERO:usize=7;
const VILLAIN:usize=2;
fn role(s:&State,m:&ActionList,idx:usize)->usize{
    let p=(s.to_act().unwrap()+8-s.hand().button())%8;
    let fields=(s.street().idx()<<27)|(p<<24)|(idx<<16);
    let h=HistKey::new();
    let actual=mixed::advance_menu_history(mixed::FORMAT_V7,s,h,m,idx).key();
    let mut matches=(1..=u16::MAX as usize).filter(|role|h.pushed(fields|role).key()==actual);
    let tag=matches.next().unwrap(); assert!(matches.next().is_none());tag
}

fn deal(villain_hand:&str)->Deal {
    let mut deck=[255;52];
    let hero=parse_cards("Ah Qh").unwrap();
    let board=parse_cards("2c 5d 8h Ts Qc").unwrap();
    let weak=parse_cards("Ad Jd").unwrap();
    let strong=parse_cards("Td Th").unwrap();
    let tied=parse_cards("As Qd").unwrap(); // rank-equivalent with the hero
    deck[14..16].copy_from_slice(&hero);
    deck[16..21].copy_from_slice(&board);
    deck[4..6].copy_from_slice(&parse_cards(villain_hand).unwrap());
    let mut used=[false;52];
    for &card in hero.iter().chain(&board).chain(&weak).chain(&strong).chain(&tied){used[card as usize]=true;}
    // Folded holes are identical across both range members.
    for pos in (0..16).filter(|i|deck[*i]==255).collect::<Vec<_>>(){
        let c=used.iter().position(|v|!*v).unwrap(); used[c]=true;deck[pos]=c as u8;
    }
    let remaining=(0..52u8).filter(|c|!deck.contains(c)).collect::<Vec<_>>();
    deck[21..].copy_from_slice(&remaining);
    Deal{deck,holes:std::array::from_fn(|p|[deck[2*p],deck[2*p+1]]),board:board.try_into().unwrap()}
}
fn witness(cfg:&GameConfig,z:&BetSizing,b:&BucketTables,depth:u32,hero_depth:u32)->Value{
    let d=deal("Ad Jd");let value_deal=deal("Td Th");let tie_deal=deal("As Qd");
    let mut stacks=cfg.stacks;stacks[HERO]=hero_depth;stacks[VILLAIN]=depth;
    let mut s=State::from_deal(&GameConfig{stacks,..cfg.clone()},&d);
    let mut trace=HistKey::new(); let mut history=vec![];
    // Button opens to 10.25BB; straddle defends, check/calls half pot, checks through turn.
    // Raise roles and ordinals including all-in are asserted equal across the two histories.
    let sequence=["fold","fold","fold","fold","open","fold","fold","cc","cc","half","cc","cc","cc","jam"];
    for choice in sequence {
        let mut a=ActionList::new();abstract_actions(&s,z,&mut a);
        let idx=match choice {
            "cc"=>a.as_slice().iter().position(|act|*act==Action::CheckCall).unwrap(),
            "fold"=>a.as_slice().iter().position(|act|*act==Action::Fold).unwrap(),
            "open"=>a.as_slice().iter().position(|act|*act==Action::RaiseTo(2050)).unwrap(),
            "half"=>a.as_slice().iter().position(|act|*act==Action::RaiseTo(s.hand().pot()/2)).unwrap(),
            "jam"=>a.len()-1,_=>unreachable!()};
        history.push(json!([s.street().idx(),s.to_act().unwrap(),idx,role(&s,&a,idx)]));
        trace=mixed::advance_menu_history(mixed::FORMAT_V7,&s,trace,&a,idx);
        s.apply(a.get(idx));
    }
    assert_eq!(s.to_act(),Some(HERO));assert_eq!(s.street(),Street::River);
    assert_eq!(s.hand().board(),d.board.as_slice());
    let mut menu=ActionList::new();abstract_actions(&s,z,&mut menu);
    assert_eq!(menu.as_slice(),&[Action::Fold,Action::CheckCall]);
    let roles:Vec<_>=(0..menu.len()).map(|i|role(&s,&menu,i)).collect();
    let pot=s.hand().pot();let call=s.hand().to_call();
    let hero_before=s.hand().hand_commit(HERO) as i64;
    let mut f=s.clone();f.apply(Action::Fold);
    let mut c=s.clone();c.apply(Action::CheckCall);
    assert!(f.is_terminal() && c.is_terminal());
    let fold=f.payoffs(&d)[HERO];
    let win=c.payoffs(&d)[HERO];let loss=c.payoffs(&value_deal)[HERO];
    let tie=c.payoffs(&tie_deal)[HERO];
    // Independent arithmetic. All river chips are matched on a call, no ties,
    // sole survivor on a win. Standard rake is capped at five original BB.
    let gross=(pot+call) as i64;
    let rake=(gross*5/100).min(5*cfg.bb as i64);
    assert_eq!(fold,-hero_before); assert_eq!(loss,fold-call as i64);
    assert_eq!(win,loss+gross-rake);
    assert_eq!(tie,loss+(gross-rake)/2);
    let call_vs_fold_100ticks=42*(win-fold)+58*(loss-fold);
    let k=mixed::history_key_v7(&s,&trace,z);
    json!({"opponent_start_bb":depth/cfg.bb,"hero_start_bb":stacks[HERO]/cfg.bb,"public_action_tokens":history,
         "history_hash":format!("{:016x}",trace.key()),"v7_before_private_bucket":format!("{:016x}",k),
         "native_bucket":b.bucket(d.holes[HERO],s.hand().board()),"current_menu_roles":roles,
         "pot_before_call_bb":pot as f64/200.0,"call_bb":call as f64/200.0,"gross_after_call_bb":gross as f64/200.0,
         "rake_on_call_bb":rake as f64/200.0,"breakeven_equity_after_rake":call as f64/(gross-rake) as f64,
         "fine_price_band":20*call/(pot+call),"coarse_current_key_for_crosscheck":format!("{:016x}",mixed::coarse_history_key(&s,&trace,z)),"call_minus_fold_bb":call_vs_fold_100ticks as f64/20_000.0,
         "fold_whole_hand_ticks":fold,"call_if_bluff_ticks":win,"call_if_value_ticks":loss,"call_if_tie_ticks":tie})
}
fn main(){
    let cfg:Value=serde_json::from_slice(&std::fs::read(std::env::args().nth(1).unwrap()).unwrap()).unwrap();
    let rules=serde_json::from_value(cfg["game"].clone()).unwrap();
    let z=serde_json::from_value(cfg["sizing"].clone()).unwrap();
    let b=BucketTables::load(std::path::Path::new(cfg["buckets"].as_str().unwrap())).unwrap();
    let pair=[witness(&rules,&z,&b,18_000,60_000),witness(&rules,&z,&b,54_000,60_000)];
    for label in ["public_action_tokens","history_hash","native_bucket","current_menu_roles","coarse_current_key_for_crosscheck"] {assert_eq!(pair[0][label],pair[1][label]);}
    assert_ne!(pair[0]["v7_before_private_bucket"],pair[1]["v7_before_private_bucket"]);
    assert!(pair[0]["call_minus_fold_bb"].as_f64().unwrap()>0.0 && pair[1]["call_minus_fold_bb"].as_f64().unwrap()<0.0);
    let matched=witness(&rules,&z,&b,18_000,18_000);
    for label in ["public_action_tokens","history_hash","native_bucket","call_bb","gross_after_call_bb","fold_whole_hand_ticks","call_if_bluff_ticks","call_if_value_ticks","call_if_tie_ticks","call_minus_fold_bb"] {
        assert_eq!(pair[0][label],matched[label],"terminal equality fails: {label}");
    }
    assert_ne!(matched["current_menu_roles"],pair[0]["current_menu_roles"]);
    assert_ne!(matched["v7_before_private_bucket"],pair[0]["v7_before_private_bucket"]);
    println!("{}",serde_json::to_string_pretty(&json!({"scope":"Constructed legal states, one explicit conditional two-combo river range, engine full settlements plus independent direct arithmetic. No frequency or whole-table profit estimated.","hero":"Ah Qh","board":"2c 5d 8h Ts Qc","opponent_range":[{"hand":"Ad Jd","weight":0.42},{"hand":"Td Th","weight":0.58}],"states":pair,"terminal_equivalence":{"comparison_state_index":0,"matched_stack_state":matched,"condition":"Identical opponent shove, matched amount, eligible pot, blockers and conditional range. No further actions; only spare chips behind the covering caller change. Fold and showdown payoffs coincide for every winner class."}})).unwrap());
}
