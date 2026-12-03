//! Audit-only adapter. All actions, state transitions and utilities go through the real engine.
use std::io::{self, BufRead, BufWriter, Write};
use serde::Deserialize;
use serde_json::{json, Value};
use zoom8_mccfr::{
    engine::{Hand, HandConfig, PlayerAction, ZoomRules},
    game::{Deal, GameConfig, State},
};

#[derive(Deserialize)]
struct Request {
    id: String,
    deck: Vec<u8>,
    stacks: [u32; 8],
    button: usize,
    actions: Vec<PlayerAction>,
}

fn observation(h: &Hand) -> Value {
    let a = h.to_act();
    json!({
        "street":h.street() as usize, "actor":a,"price":h.to_call(), "bounds":h.raise_bounds(),
        "rights":h.raise_rights_mask(), "pot":h.pot(), "board":h.board(), "current_bet":h.current_bet(),
        "total":(0..8).map(|p|h.hand_commit(p)).collect::<Vec<_>>(),
        "paid":(0..8).map(|p|h.street_commit(p)).collect::<Vec<_>>(),
        "stacks":(0..8).map(|p|h.stack(p)).collect::<Vec<_>>(),
        "folded":(0..8).map(|p|h.folded(p)).collect::<Vec<_>>()
    })
}

fn evaluate(r: Request) -> Result<Value,String> {
    let deck: [u8;52] = r.deck.try_into().map_err(|_|"deck length")?;
    let mut sorted = deck;
    sorted.sort_unstable();
    if r.button >= 8 || sorted.iter().copied().ne(0..52) || !r.stacks.iter().all(|s|(10000..=60000).contains(s)) {
        return Err("case outside configured domain".into());
    }
    let rules = ZoomRules{rake_bps:500,cap_bb:10,rake_preflop:false};
    let cfg = HandConfig{num_players:8,sb:100,bb:200,stack:r.stacks[0]};
    let mut hand = Hand::new_zoom8(&cfg,r.button,deck,&r.stacks,&rules);
    // The training wrapper fixes the button at 7. Rotate stacks AND private hands covariantly.
    let orig = |p:usize|(p+r.button+1)%8;
    let stacks = std::array::from_fn(|p|r.stacks[orig(p)]);
    let holes = std::array::from_fn::<_,8,_>(|p|[deck[2*orig(p)],deck[2*orig(p)+1]]);
    let mut rotated = deck;
    for (pair, cards) in rotated[..16].chunks_exact_mut(2).zip(&holes) {pair.copy_from_slice(cards);}
    let deal = Deal{deck:rotated,holes,board:deck[16..21].try_into().unwrap()};
    let game = GameConfig{players:8,sb:100,bb:200,stacks,rake_bps:500,cap_bb:10,rake_preflop:false};
    game.validate()?;
    let mut training = State::from_deal(&game,&deal);
    let mut states = Vec::new();
    for &action in &r.actions {
        if hand.is_terminal() || training.is_terminal() {return Err("action after terminal".into());}
        if orig(training.to_act().unwrap())!=hand.to_act() || training.hand().to_call()!=hand.to_call()
            || training.hand().raise_bounds()!=hand.raise_bounds() {return Err("training state and engine differ".into());}
        let legal = match action {
            PlayerAction::Fold => !hand.can_check(),
            PlayerAction::CheckCall => true,
            PlayerAction::RaiseTo(to) => hand.raise_bounds().is_some_and(|(lo,hi)| (lo..=hi).contains(&to)),
        };
        if !legal {return Err(format!("illegal replay at decision {}",states.len()));}
        states.push(observation(&hand));
        hand.apply(action);
        training.apply(action);
    }
    if !hand.is_terminal() || !training.is_terminal() {return Err("incomplete hand".into());}
    let payoff = hand.utilities();
    let trained = training.payoffs(&deal);
    if (0..8).any(|p|trained[p]!=payoff[orig(p)]) ||
        training.hand().rake_chips()!=hand.rake_chips() {return Err("training payoff and engine differ".into());}
    Ok(json!({"id":r.id,"states":states,"payout":payoff,"rake":hand.rake_chips(),
        "board":hand.board(), "total":(0..8).map(|p|hand.hand_commit(p)).collect::<Vec<_>>(),
        "folded":(0..8).map(|p|hand.folded(p)).collect::<Vec<_>>() }))
}

fn main() -> Result<(),Box<dyn std::error::Error>> {
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let request = serde_json::from_str(&line?)?;
        let trace = evaluate(request)?;
        serde_json::to_writer(&mut out,&trace)?;
        writeln!(out)?;
    }
    Ok(())
}
