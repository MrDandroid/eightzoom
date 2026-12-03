//! Engineering fixtures precede the fixed, complete-hand, paired pilot.
use super::online::{self, Mode};
use super::*;
use std::{
    fs::OpenOptions,
    path::Path,
    time::{Duration, Instant},
};
use zoom8_mccfr::{
    game::Deal,
    sha_cards::Rng,
    synthetic::{action_uniform, mix, opponent_index},
};
const SEED: u64 = 0x58385f5345415243;
const CLUSTERS: u64 = 64;
const FIELDS: [&str; 3] = [
    "rank_price_tree",
    "categorical_spend_budget",
    "synthetic_stochastic_lag",
];

fn decision(state: &State, hist: &[PlayerAction], draw: f64) -> Request {
    let h = state.hand();
    let hero = h.to_act();
    Request::Decide {
        hero,
        hole: h.hole(hero),
        board: h.board().to_vec(),
        history: hist.to_vec(),
        draw,
    }
}
fn certified(p: bool, message: &str) -> Result<(), String> {
    if p {
        Ok(())
    } else {
        Err(message.into())
    }
}
fn checks(model: &Checkpoint) -> Result<Value, String> {
    use PlayerAction::{CheckCall as C, Fold as F, RaiseTo as R};
    // Public royal flush. With 8,300 ticks already in the pot the ten-BB cap
    // leaves calling strictly better even after all remaining money goes in.
    let history = vec![R(4000), F, F, F, F, F, F, C, C, C, C, C, R(36000)];
    let board = vec![32, 36, 40, 44, 48];
    let hero = 3;
    let query = || Request::Decide {
        hero,
        hole: [1, 2],
        board: board.clone(),
        history: history.clone(),
        draw: 0.5,
    };
    let run = |q| online::handle(model, q, Mode::Postflop, Instant::now());
    let v = run(query())?;
    certified(
        v["searched"] == true && v["probabilities"][1].as_f64().unwrap_or(0.) > 0.90,
        "royal flush call not learned",
    )?;
    let deck = visible_deck(hero, [1, 2], &board)?;
    let mut exact = vec![];
    for a in [F, C] {
        let mut line = history.clone();
        line.push(a);
        exact.push(online::make_hand(&model.game, deck, &line).utilities()[hero]);
    }
    // Folding recovers the uncontested part of villain's shove and still rakes
    // the matched pot. Hero receives nothing on fold.
    certified(
        exact == [-4000, -850],
        "independent royal pot utility mismatch",
    )?;
    let timeout = online::handle(
        model,
        query(),
        Mode::Postflop,
        Instant::now() - Duration::from_secs(3),
    )?;
    certified(
        timeout["timeout"] == true && timeout["searched"] == false,
        "expired decision did not safely return",
    )?;
    let multi = vec![C, C, F, F, F, F, F, C, R(1050)];
    let m = run(Request::Decide {
        hero: 3,
        hole: [1, 2],
        board: vec![8, 14, 23],
        history: multi.clone(),
        draw: 0.41,
    })?;
    certified(
        m["pot"] == 2550 && m["to_call"] == 1050 && m["translated"].as_u64().unwrap_or(0) > 0,
        "off-menu price mismatch",
    )?;
    // Two played deals have different opponents and future board, but identical query bytes.
    let a = visible_deck(3, [1, 2], &[8, 14, 23])?;
    let mut b = a;
    b.swap(0, 21);
    b.swap(18 + 1, 27);
    let mut outputs = vec![];
    for deck in [a, b] {
        let deal = Deal {
            deck,
            holes: std::array::from_fn(|i| [deck[2 * i], deck[2 * i + 1]]),
            board: deck[16..21].try_into().unwrap(),
        };
        let mut s = State::from_deal(&model.game, &deal);
        for &a in &multi {
            s.apply(online::native(a));
        }
        outputs.push(run(decision(&s, &multi, 0.41))?);
    }
    certified(
        outputs.iter().all(|r| r["searched"] == true)
            && outputs[0]["probabilities"] == outputs[1]["probabilities"]
            && outputs[0]["action"] == outputs[1]["action"],
        "private/future information invariance failed",
    )?;
    // AA takes main pot; KK takes side pot. Main gross 4500, side gross
    // 4200. After 5% rake winners receive 4275 and 3990 respectively.
    let mut game = model.game.clone();
    game.stacks[2] = 1400;
    let mut d = crate::cards::fresh_deck();
    let assignments = [
        (4, 48),
        (5, 49),
        (6, 40),
        (7, 41),
        (8, 44),
        (9, 45),
        (16, 0),
        (17, 5),
        (18, 14),
        (19, 23),
        (20, 28),
    ];
    for (pos, c) in assignments {
        let i = d.iter().position(|x| *x == c).unwrap();
        d.swap(pos, i);
    }
    let side = vec![R(2000), C, F, F, F, F, F, C, R(1500), C, C, C, C, C];
    let hand = online::make_hand(&game, d, &side);
    certified(
        hand.is_terminal()
            && hand.rake_chips() == 435
            && hand.utilities() == [-100, -200, 2875, -3500, 490, 0, 0, 0],
        "side pot fixture failed",
    )?;
    Ok(
        json!({"type":"engineering","royal_fold_call_ticks":exact,"royal":v,"off_menu":m,"expired_return":timeout,
        "hidden_future_same_distribution":true,"side_pot_net_ticks":hand.utilities(),"side_pot_rake":435}),
    )
}

pub(super) fn run(model: &Checkpoint, path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut out = io::BufWriter::new(OpenOptions::new().create_new(true).write(true).open(path)?);
    let emit = |w: &mut io::BufWriter<std::fs::File>, v: Value| -> io::Result<()> {
        serde_json::to_writer(&mut *w, &v)?;
        w.write_all(b"\n")
    };
    emit(&mut out, checks(model)?)?;
    out.flush()?;
    for c in 0..CLUSTERS {
        let deal = Deal::random(&mut Rng::new(mix(SEED ^ mix(c))));
        for (field, name) in FIELDS.iter().enumerate() {
            for hero in 0..8 {
                for mode in [Mode::Off, Mode::TurnRiver, Mode::Postflop] {
                    let mut s = State::from_deal(&model.game, &deal);
                    let mut hist = vec![];
                    let mut ord = [[0u64; 4]; 8];
                    let mut decisions = vec![];
                    while let Some(seat) = s.to_act() {
                        let st = s.street().idx();
                        let u = action_uniform(SEED, c, field, hero, seat, st, ord[seat][st]);
                        ord[seat][st] += 1;
                        let mut menu = ActionList::new();
                        abstract_actions(&s, &model.sizing, &mut menu);
                        let act = if seat != hero {
                            menu.get(opponent_index(field, &s, menu.as_slice(), u))
                        } else {
                            let start = Instant::now();
                            let req = decision(&s, &hist, u);
                            let v = if mode == Mode::Off {
                                super::handle(model, req)?
                            } else {
                                online::handle(model, req, mode, start)?
                            };
                            let a = online::native(serde_json::from_value(v["action"].clone())?);
                            let us = start.elapsed().as_micros();
                            decisions.push(json!({"street":st,"source":v["source"],"searched":v["searched"]==true,"timeout":v["timeout"]==true,
                        "us":us,"ess":v["public_range_ess"],"action":a,"eligible":v["search_enabled"]==true}));
                            certified(
                                menu.as_slice().contains(&a),
                                "search emitted illegal or off-menu action",
                            )?;
                            certified(us <= 3_000_000, "3 second end-to-end limit exceeded")?;
                            a
                        };
                        hist.push(concrete(act));
                        s.apply(act);
                    }
                    let pay = s.payoffs(&deal);
                    certified(
                        pay.iter().sum::<i64>() == -(s.hand().rake_chips() as i64),
                        "settlement conservation error",
                    )?;
                    emit(
                        &mut out,
                        json!({"cluster":c,"field":name,"hero":hero,"mode":format!("{mode:?}"),"ticks":pay[hero],
                "rake":s.hand().rake_chips(),"decisions":decisions}),
                    )?;
                }
            }
        }
        out.flush()?;
    }
    Ok(())
}
