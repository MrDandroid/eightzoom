use serde_json::{json,Value};
use zoom8_mccfr::{game::{Action,ActionList,abstract_actions,Deal,State,GameConfig,BetSizing,HistKey,Street},mixed,store::infoset_key,sha_cards::{self as cards,Rng},sha_abstraction::tables::BucketTables};
fn realise(t:&BucketTables,bucket:u32)->([u8;2],[u8;5],[u8;2],[u8;2],[u8;2]){
    let mut rng=Rng::new(0x011696fe);
    for _ in 0..500000 {
        let d=Deal::random(&mut rng); let board=d.board; let hero=d.holes[0]; if t.bucket(hero,&board)!=bucket{continue}
        let bm=cards::mask_of(&board); let hm=cards::mask_of(&hero); let rv=cards::evaluate(bm|hm);
        let mut losses=Vec::new(); let mut wins=Vec::new();
        for i in 0..52 {for j in i+1..52 {
            let c=[i,j]; let m=cards::mask_of(&c);if m&(bm|hm)!=0{continue}
            let r=cards::evaluate(bm|m);if r<rv {wins.push((r,c,m));}if r>rv{losses.push((r,c,m));}
        }}
        wins.sort_by_key(|v|v.0);for (r,third,tm) in &wins {
            for (q,weak,wm) in &wins {if *r>=*q || (*wm & *tm)!=0 {continue}
                if let Some((_,strong,_))=losses.iter().find(|(_,_,m)|(*m & *tm)==0){
                    return (hero,board,*third,*weak,*strong)
                }
            }
        }
    } panic!("could not realise the bucket and fixed showdown ranking")
}
fn deal(board:[u8;5],h:(usize,[u8;2]),third:(usize,[u8;2]),vil:(usize,[u8;2]),other:[u8;2])->Deal {
    let mut d=[255;52];d[16..21].copy_from_slice(&board);for (p,c) in [h,third,vil]{d[2*p..2*p+2].copy_from_slice(&c)}
    let mut used=d.iter().filter(|&&x|x<52).copied().collect::<Vec<_>>();used.extend(other);
    for i in 0..16 {if d[i]==255{let c=(0..52).find(|c|!used.contains(c)).unwrap();d[i]=c;used.push(c);}}
    let rest=(0..52).filter(|x|!d.contains(x)).collect::<Vec<_>>();d[21..].copy_from_slice(&rest);
    Deal{deck:d,holes:std::array::from_fn(|p|[d[2*p],d[2*p+1]]),board}
}
fn main(){
    let args:Vec<String>=std::env::args().collect();let cfg:Value=serde_json::from_slice(&std::fs::read(&args[1]).unwrap()).unwrap();
    let text=std::fs::read_to_string(&args[2]).unwrap();let scan:Value=serde_json::from_str(text.trim_start_matches('\u{feff}')).unwrap();
    let pair=scan["positive_pairs"].as_array().unwrap().iter().find(|p|p["a"]["v7_key"]=="56afbe037dc82c13" && p["b"]["v7_key"]=="a79769acecc06587" && p["a"]["ticks"].is_null() && p["a"]["call_ticks"]==12000).unwrap();
    let z:BetSizing=serde_json::from_value(cfg["sizing"].clone()).unwrap();let mut g:GameConfig=serde_json::from_value(cfg["game"].clone()).unwrap();
    let tabs=BucketTables::load(std::path::Path::new(cfg["buckets"].as_str().unwrap())).unwrap();let bucket=pair["bucket"].as_u64().unwrap() as u32;
    let (h,board,t,w,v)=realise(&tabs,bucket);
    let mut result=Vec::new();
    for label in ["a","b"] {
        let x=&pair[label];let u=|key:&str|x[key].as_u64().unwrap() as usize;
        let third=u("third");let hero=u("hero");let vil=u("bettor");
        g.stacks[third]=u("pre") as u32*g.bb;g.stacks[vil]=g.stacks[third]+u("call_ticks") as u32;g.stacks[hero]=300*g.bb;
        let dw=deal(board,(hero,h),(third,t),(vil,w),v);let ds=deal(board,(hero,h),(third,t),(vil,v),w);
        let mut s=State::from_deal(&g,&dw);let mut hist=HistKey::new();
        for tok in pair["route_tokens"].as_array().unwrap(){
            let idx=tok[2].as_u64().unwrap() as usize;let mut m=ActionList::new();abstract_actions(&s,&z,&mut m);
            assert_eq!((s.street().idx(),s.to_act().unwrap()),(tok[0].as_u64().unwrap() as usize,tok[1].as_u64().unwrap() as usize));
            assert_eq!(mixed::advance_menu_history(mixed::FORMAT_V7,&s,HistKey::new(),&m,idx).key(),tok[3].as_u64().unwrap());
            hist=mixed::advance_menu_history(mixed::FORMAT_V7,&s,hist,&m,idx);s.apply(m.get(idx));
        }
        assert_eq!(s.street(),Street::River);assert_eq!(s.to_act(),Some(hero));let mut m=ActionList::new();abstract_actions(&s,&z,&mut m);
        assert_eq!(m.as_slice(),&[Action::Fold,Action::CheckCall]);assert_eq!(s.hand().to_call(),u("call_ticks") as u32);
        assert_eq!(s.hand().pot(),u("pot_ticks") as u32);assert_eq!(tabs.bucket(h,s.hand().board()),bucket);
        assert_eq!(format!("{:016x}",infoset_key(mixed::history_key_v7(&s,&hist,&z),bucket)),x["v7_key"].as_str().unwrap());
        let mut f=s.clone();let mut c=s;f.apply(Action::Fold);c.apply(Action::CheckCall);
        assert!(f.is_terminal()&&c.is_terminal());let fold=f.payoffs(&dw)[hero];assert_eq!(fold,f.payoffs(&ds)[hero]);
        let win=c.payoffs(&dw)[hero];let loss=c.payoffs(&ds)[hero];let delta=(14*(win-fold)+86*(loss-fold)) as f64/(100.*g.bb as f64);
        let pot_after=(u("call_ticks")+u("pot_ticks")) as i64;
        assert_eq!(loss-fold,-(u("call_ticks") as i64));assert_eq!(win-loss,pot_after-(pot_after/20).min(1000));
        let q=pair["call_weights"][usize::from(label=="b")].as_f64().unwrap();let shared=(pair["call_weights"][0].as_f64().unwrap()+pair["call_weights"][1].as_f64().unwrap())/2.;
        result.push(json!({"state":x,"weights_fold_call":pair["raw"][usize::from(label=="b")],"payoffs_whole_hand_fold_win_lose_ticks":[fold,win,loss],"delta_call_fold":delta,"conditional_pooled_minus_individual_bb":(shared-q)*delta}));
    }
    println!("{}",serde_json::to_string_pretty(&json!({"scope":"Two real positive-weight A11 policy rows, engine-constructed legal states, restricted specified conditional opponent distribution at this decision. Mixture is stipulated; no population or frequency claim.","bucket":bucket,"hero":h.map(cards::card_str),"board":board.map(cards::card_str),"third_always_loses":t.map(cards::card_str),"opponent_weak_14pct":w.map(cards::card_str),"opponent_strong_86pct":v.map(cards::card_str),"states":result,"conditional_unweighted_mean_pooled_minus_individual_bb":result.iter().map(|s|s["conditional_pooled_minus_individual_bb"].as_f64().unwrap()).sum::<f64>()/result.len() as f64})).unwrap())
}
