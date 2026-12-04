use serde_json::{json, Value};
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;
use zoom8_mccfr::game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State};
use zoom8_mccfr::{mixed, sha_abstraction::tables::BucketTables, sha_cards, synthetic};

type ResultBox<T> = Result<T, Box<dyn Error>>;

fn read(path: &str) -> ResultBox<Value> {
    Ok(serde_json::from_reader(BufReader::new(File::open(path)?))?)
}

fn visible_category(s: &State) -> Option<u8> {
    let h=s.hand();
    if h.board().is_empty() { return None; }
    let mask=sha_cards::mask_of(&h.hole(h.to_act())) | sha_cards::mask_of(h.board());
    Some(sha_cards::category(sha_cards::evaluate(mask)) as u8)
}

fn run_hand(cfg: &GameConfig, sizing: &BetSizing, deal: &Deal, table: &BucketTables, forced: Option<&[usize]>) -> ResultBox<Value> {
    let mut state=State::from_deal(cfg,deal);
    let mut training_root=State::new(cfg);
    let mut history=HistKey::new();
    let mut path=Vec::new();
    let mut categories=Vec::new();
    let mut positive_prices=0;
    let mut over_stack=0;
    while !state.is_terminal() {
        let hand=state.hand();
        let actor=state.to_act().ok_or("missing actor")?;
        let mut list=ActionList::new();
        let mut training_menu=ActionList::new();
        abstract_actions(&state,sizing,&mut list);
        abstract_actions(&training_root,sizing,&mut training_menu);
        let key=mixed::coarse_history_key(&state,&history,sizing);
        let mask=list.as_slice();
        let known=state.street().board_len();
        let trainer_bucket=table.bucket(deal.holes[actor],&deal.board[..known]);
        let judge_bucket=table.bucket(hand.hole(actor),hand.board());
        if training_root.to_act()!=Some(actor) || state.street()!=training_root.street() ||
            mixed::coarse_history_key(&training_root,&history,sizing)!=key ||
            mask!=training_menu.as_slice() || trainer_bucket!=judge_bucket || deal.holes[actor]!=hand.hole(actor)
            || hand.board()!=&deal.board[..known] { return Err("training/judge state transport mismatch".into()); }
        let chosen=synthetic::opponent_index(0,&state,mask,0.);
        if chosen!=synthetic::opponent_index(0,&state,mask,0.999999) {return Err("rank policy changed with RNG".into());}
        if let Some(prefix)=forced {
            if path.len()==prefix.len() {
                return Ok(json!({"actor":actor,"street":state.street().idx(),"bucket":judge_bucket,"key":key,
                    "category":visible_category(&state),"call":hand.to_call(),"stack":hand.stack(actor),"pot":hand.pot(),
                    "live":hand.live_count(),"hole":hand.hole(actor),"board":hand.board(),"net_committed":hand.hand_commit(actor),
                    "menu":mask,"rank_choice":chosen,"path":path}));
            }
        }
        let i=forced.map(|p|p[path.len()]).unwrap_or(chosen);
        let action:Action=*mask.get(i).ok_or("illegal prefix action")?;
        categories.push(visible_category(&state));
        if hand.to_call()>0 {positive_prices+=1;}
        if hand.to_call()>hand.stack(actor) {over_stack+=1;}
        path.push(i);
        history=history.pushed(i);
        state.apply(action);
        training_root.apply(action);
    }
    if forced.is_some_and(|p|p.len()!=path.len()){return Err("prefix continued after terminal".into());}
    let net=state.payoffs(deal);
    let rake=state.hand().rake_chips();
    if net!=state.hand().utilities() || net!=training_root.payoffs(deal) ||
        net.iter().sum::<i64>()!=-(rake as i64) {return Err("settlement/dummy chance mismatch".into());}
    Ok(json!({"path":path,"categories":categories,"rake":rake,"net":net,"over_stack":over_stack,"facing_price":positive_prices}))
}

fn main() -> ResultBox<()> {
    let args:Vec<_>=std::env::args().skip(1).collect();
    if args.len()!=4 {return Err("freeze schedule fixtures new-output".into());}
    let freeze=read(&args[0])?;
    let layout=read(&args[1])?;
    let fixtures=read(&args[2])?;
    let config:GameConfig=serde_json::from_value(freeze["game"].clone())?;
    let sizing:BetSizing=serde_json::from_value(freeze["sizing"].clone())?;
    if config.cap_bb!=10 || config.bb!=200 {return Err("wrong stakes".into());}
    let table=BucketTables::load(Path::new(freeze["buckets"].as_str().ok_or("buckets")?))?;
    let mut out=BufWriter::new(OpenOptions::new().create_new(true).write(true).open(&args[3])?);
    let seed=layout["deck_seed"].as_u64().ok_or("deck seed")?;
    let n=freeze["audit_confirm_count"].as_u64().ok_or("audit length")? as usize;
    for c in (0..n).filter(|i|i%4<2) {
        let mut cfg=config.clone();
        cfg.stacks=serde_json::from_value(layout["stacks"][c].clone())?;
        let deck=Deal::random(&mut sha_cards::Rng::new(synthetic::mix(seed^synthetic::mix(c as u64))));
        let r=run_hand(&cfg,&sizing,&deck,&table,None)?;
        writeln!(out,"{}",json!({"c":c,"result":r}))?;
    }
    for fix in fixtures.as_array().ok_or("fixtures")? {
        let mut cfg=config.clone();
        cfg.stacks=serde_json::from_value(fix["stacks"].clone())?;
        let cards:Vec<u8>=serde_json::from_value(fix["deck"].clone())?;
        let deck:[u8;52]=cards.try_into().map_err(|_|"deck length")?;
        let deal=Deal{deck,holes:std::array::from_fn(|p|[deck[p*2],deck[p*2+1]]),board:deck[16..21].try_into()?};
        let path:Vec<usize>=serde_json::from_value(fix["prefix"].clone())?;
        writeln!(out,"{}",json!({"fixture":fix["id"],"result":run_hand(&cfg,&sizing,&deal,&table,Some(&path))?}))?;
    }
    out.flush()?;
    Ok(())
}
