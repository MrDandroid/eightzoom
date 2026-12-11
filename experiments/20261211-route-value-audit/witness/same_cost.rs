use serde_json::{json,Value};
use std::path::Path;
use zoom8_mccfr::{cards::parse_cards,game::{Action,ActionList,BetSizing,Deal,GameConfig,HistKey,State,Street,abstract_actions},mixed,sha_abstraction::tables::BucketTables,store::infoset_key};

const THIRD:usize=3;
const VIL:usize=4;
const HERO:usize=5;
fn deal(opp:&str)->Deal {
    let keys=[(THIRD,"3s 6s"),(HERO,"Ah Qh"),(VIL,opp)];
    let mut deck=[255u8;52];
    for (p,c) in keys { deck[2*p..2*p+2].copy_from_slice(&parse_cards(c).unwrap()); }
    let board=parse_cards("2c 5d 8h Ts Qc").unwrap();
    deck[16..21].copy_from_slice(&board);
    let mut reserved=parse_cards("3s 6s Ah Qh Ad Jd Td Th 2c 5d 8h Ts Qc").unwrap();
    for i in 0..16 { if deck[i]==255 { let c=(0..52).find(|x|!reserved.contains(x)).unwrap(); reserved.push(c); deck[i]=c; } }
    let rest=(0..52).filter(|x|!deck.contains(x)).collect::<Vec<_>>();
    deck[21..].copy_from_slice(&rest);
    Deal{deck,holes:std::array::from_fn(|p|[deck[2*p],deck[2*p+1]]),board:board.try_into().unwrap()}
}
fn role(s:&State,m:&ActionList,idx:usize)->usize{
    let p=(s.to_act().unwrap()+8-s.hand().button())%8;
    let fields=(s.street().idx()<<27)|(p<<24)|(idx<<16);
    let h=HistKey::new();
    let actual=mixed::advance_menu_history(mixed::FORMAT_V7,s,h,m,idx).key();
    let mut matches=(1..=u16::MAX as usize).filter(|role|h.pushed(fields|role).key()==actual);
    let tag=matches.next().unwrap(); assert!(matches.next().is_none());tag
}
fn scenario(cfg:&GameConfig,z:&BetSizing,b:&BucketTables,pre_bb:u32,hero_bb:u32)->Value{
    let mut conf=cfg.clone();
    conf.stacks[THIRD]=pre_bb*conf.bb;
    conf.stacks[VIL]=(pre_bb+40)*conf.bb;
    conf.stacks[HERO]=hero_bb*conf.bb;
    let weak=deal("Ad Jd");let strong=deal("Td Th");
    let mut s=State::from_deal(&conf,&weak);
    let mut h=HistKey::new();
    let mut tokens=vec![];
    let mut amounts=vec![];
    for _ in 0..32 {
        let p=s.to_act().unwrap(); let st=s.street();
        if st==Street::River && p==HERO {break}
        let mut m=ActionList::new(); abstract_actions(&s,z,&mut m);
        let jam=(st==Street::Preflop && p==THIRD) || (st==Street::River && p==VIL);
        let ix=if jam {
            assert!(matches!(m.get(m.len()-1),Action::RaiseTo(_)));
            assert_eq!(s.hand().street_commit(p)+s.hand().stack(p),match m.get(m.len()-1){Action::RaiseTo(t)=>t,_=>unreachable!()});
            m.len()-1
        }else{
            let choice=if (p==VIL || p==HERO) && st==Street::Preflop || st!=Street::Preflop {Action::CheckCall}else{Action::Fold};
            m.as_slice().iter().position(|a|*a==choice).unwrap()
        };
        let pay=match m.get(ix){Action::Fold=>0,Action::CheckCall=>s.hand().to_call().min(s.hand().stack(p)),Action::RaiseTo(t)=>t-s.hand().street_commit(p)};
        tokens.push([st.idx(),p,ix,role(&s,&m,ix)]); amounts.push(pay);
        h=mixed::advance_menu_history(mixed::FORMAT_V7,&s,h,&m,ix);
        s.apply(m.get(ix));
    }
    assert_eq!(s.street(),Street::River);assert_eq!(s.to_act(),Some(HERO));
    let mut m=ActionList::new(); abstract_actions(&s,z,&mut m); assert_eq!(m.as_slice(),&[Action::Fold,Action::CheckCall]);
    let price=s.hand().to_call().min(s.hand().stack(HERO));
    assert_eq!(price,40*conf.bb);let pot=s.hand().pot();let before=s.hand().hand_commit(HERO);
    let menu=vec![(role(&s,&m,0),0),(role(&s,&m,1),price)];
    let bucket=b.bucket(weak.holes[HERO],s.hand().board());
    let pubkey=mixed::history_key_v7(&s,&h,z);
    let mut f=s.clone();let mut c=s;
    f.apply(Action::Fold);c.apply(Action::CheckCall);assert!(f.is_terminal() && c.is_terminal());
    let fold=f.payoffs(&weak)[HERO]; assert_eq!(fold,f.payoffs(&strong)[HERO]);
    let win=c.payoffs(&weak)[HERO];let loss=c.payoffs(&strong)[HERO];
    let gross=pot+price;let rake=(gross/20).min(5*conf.bb);
    assert_eq!(fold,-i64::from(before));assert_eq!(loss-fold,-i64::from(price));
    assert_eq!(win-loss,i64::from(gross-rake));
    let ev=(14*(win-fold)+86*(loss-fold)) as f64/(100.*f64::from(conf.bb));
    json!({"third_start_bb":pre_bb,"hero_start_bb":hero_bb,"river_bettor_start_bb":pre_bb+40,"hero_cards":"Ah Qh","board":"2c 5d 8h Ts Qc","third_hand":"3s 6s","river_bettor_range":[["Ad Jd",14],["Td Th",86]],"abstract_routeStreetSeatOrdinalRole":tokens,"historical_payments_ticks":amounts,
    "hash":format!("{:016x}",h.key()),"bucket":bucket,"v7_key":format!("{:016x}",infoset_key(pubkey,bucket)),"menuRoleAndPaymentTicks":menu,"pot_before_bb":pot as f64/200.,"price_bb":price as f64/200.,"pot_after_bb":gross as f64/200.,"rake_bb":rake as f64/200.,
    "fold_whole_hand_ticks":fold,"call_win_whole_hand_ticks":win,"call_lose_whole_hand_ticks":loss,"call_minus_fold_bb":ev})
}
fn main(){
    let cfg:Value=serde_json::from_slice(&std::fs::read(std::env::args().nth(1).unwrap()).unwrap()).unwrap();
    let rules=serde_json::from_value(cfg["game"].clone()).unwrap();
    let z=serde_json::from_value(cfg["sizing"].clone()).unwrap();
    let b=BucketTables::load(Path::new(cfg["buckets"].as_str().unwrap())).unwrap();
    let a=scenario(&rules,&z,&b,50,280);let d=scenario(&rules,&z,&b,100,280);
    let e=scenario(&rules,&z,&b,50,152);
    for field in ["abstract_routeStreetSeatOrdinalRole","hash","bucket","menuRoleAndPaymentTicks","hero_cards","board","river_bettor_range","price_bb"] {assert_eq!(a[field],d[field],"{field}");assert_eq!(a[field],e[field],"{field}");}
    assert_ne!(a["v7_key"],d["v7_key"]);
    assert!(a["call_minus_fold_bb"].as_f64().unwrap()<0. && d["call_minus_fold_bb"].as_f64().unwrap()>0.);
    for k in ["historical_payments_ticks","pot_before_bb","fold_whole_hand_ticks","call_win_whole_hand_ticks","call_lose_whole_hand_ticks","call_minus_fold_bb"]{assert_eq!(a[k],e[k],"{k}");}
    println!("{}",serde_json::to_string_pretty(&json!({"scope":"Constructed witness. No checkpoint-hit or natural-frequency claim. Uses the V7 engine and bucket tables. Weak/strong ranges fixed in both states.","small_main":a,"large_main":d,"equivalent_conditional_spare_chips":e})).unwrap());
}
