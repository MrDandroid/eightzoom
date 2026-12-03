//! Eight-seat checkpoint backend for the search table. The baseline mode
//! consumes concrete actions, never legacy six-seat abstraction tokens.
use crate::engine::{Hand, HandConfig, PlayerAction, ZoomRules};
use crate::table::Table;
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::Ordering::Relaxed;
use zoom8_average_v2::checkpoint_reader::{load_for_play, Checkpoint};
use zoom8_mccfr::game::{
    abstract_actions, Action, ActionList, BetSizing, GameConfig, HistKey, State,
};
use zoom8_mccfr::synthetic::sample;
mod online;
mod paired;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long)]
    manifest: PathBuf,
    #[arg(long)]
    buckets: PathBuf,
    /// Also admit versioned checkpoints published by the continuous trainer.
    #[arg(long)]
    live_checkpoint: bool,
    #[arg(long,value_enum,default_value="off")]
    search: online::Mode,
    /// Run the frozen engineering comparison; write one record per complete hand.
    #[arg(long)]
    paired_output: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    Decide {
        hero: usize,
        hole: [u8; 2],
        board: Vec<u8>,
        history: Vec<PlayerAction>,
        draw: f64,
    },
    /// Post-hand replay only. This path never calls the policy.
    Settlement {
        deck: Vec<u8>,
        history: Vec<PlayerAction>,
    },
}

fn check_cards(cards: impl IntoIterator<Item = u8>) -> Result<(), String> {
    let mut seen = 0u64;
    for c in cards {
        if c >= 52 || seen & (1 << c) != 0 {
            return Err("invalid or duplicate card".into());
        }
        seen |= 1 << c;
    }
    Ok(())
}

/// Fill unobserved deck positions for the rules engine. Only the acting seat's
/// cards and the revealed board can be read by the blueprint lookup.
fn visible_deck(hero: usize, hole: [u8; 2], board: &[u8]) -> Result<[u8; 52], String> {
    if hero >= 8 || !matches!(board.len(), 0 | 3 | 4 | 5) {
        return Err("invalid seat or board length".into());
    }
    check_cards(hole.into_iter().chain(board.iter().copied()))?;
    let mut deck = [52; 52];
    deck[hero * 2..hero * 2 + 2].copy_from_slice(&hole);
    deck[16..16 + board.len()].copy_from_slice(board);
    let reserved = deck;
    let mut rest = (0..52).filter(|c| !reserved.contains(c));
    for c in &mut deck {
        if *c == 52 {
            *c = rest.next().unwrap();
        }
    }
    Ok(deck)
}

fn concrete(action: Action) -> PlayerAction {
    match action {
        Action::Fold => PlayerAction::Fold,
        Action::CheckCall => PlayerAction::CheckCall,
        Action::RaiseTo(ticks) => PlayerAction::RaiseTo(ticks),
    }
}

struct CheckpointTable {
    table: Table,
    menu_state: State,
    path: Vec<usize>,
    key: HistKey,
}

impl CheckpointTable {
    fn replay(
        game: &GameConfig,
        sizing: &BetSizing,
        deck: [u8; 52],
        history: &[PlayerAction],
    ) -> Result<Self, String> {
        let hand = Hand::new_zoom8(
            &HandConfig {
                num_players: game.players,
                stack: game.stacks[0],
                sb: game.sb,
                bb: game.bb,
            },
            7,
            deck,
            &game.stacks,
            &ZoomRules {
                rake_bps: game.rake_bps,
                cap_bb: game.cap_bb,
                rake_preflop: game.rake_preflop,
            },
        );
        let mut s = Self {
            table: Table::from_hand(hand),
            menu_state: State::new(game),
            path: Vec::with_capacity(history.len()),
            key: HistKey::new(),
        };
        for &action in history {
            let menu = s.menu(sizing)?;
            let index = menu
                .as_slice()
                .iter()
                .position(|&a| concrete(a) == action)
                .ok_or_else(|| {
                    format!(
                        "action {action:?} outside frozen menu at step {}",
                        s.path.len()
                    )
                })?;
            s.table.apply_checkpoint_action(index as u8, action);
            s.menu_state.apply(menu.get(index));
            s.path.push(index);
            s.key = s.key.pushed(index);
        }
        Ok(s)
    }

    fn menu(&self, sizing: &BetSizing) -> Result<ActionList, String> {
        let hand = &self.table.real;
        let model = self.menu_state.hand();
        if hand.is_terminal() || model.is_terminal() {
            return Err("action after terminal state".into());
        }
        if hand.to_act() != model.to_act()
            || hand.street() as usize != self.menu_state.street().idx()
            || hand.pot() != model.pot()
            || hand.to_call() != model.to_call()
            || hand.raise_bounds() != model.raise_bounds()
        {
            return Err("search table and training menu state disagree".into());
        }
        let mut menu = ActionList::new();
        abstract_actions(&self.menu_state, sizing, &mut menu);
        if menu.is_empty() {
            return Err("empty action menu".into());
        }
        Ok(menu)
    }

    fn blueprint_decision(&self, model: &Checkpoint, draw: f64) -> Result<Value, String> {
        if !(0.0..1.0).contains(&draw) {
            return Err("draw must be in [0,1)".into());
        }
        let menu = self.menu(&model.sizing)?;
        let hand = &self.table.real;
        let hero = hand.to_act();
        let bucket = model.tables.bucket(hand.hole(hero), hand.board());
        let key = self.key.key();
        let n = menu.len();
        let (probabilities, source) = if hand.street() == crate::engine::Street::Preflop {
            let q = model.lazy.query(
                &self.path,
                hero,
                u8::try_from(bucket).map_err(|_| "bad preflop bucket")?,
            )?;
            let informed = q.informed_weight_sum > 0. && q.own_reach_sum > 0.;
            (
                q.probabilities
                    .into_iter()
                    .map(|p| p as f32)
                    .collect::<Vec<_>>(),
                if informed { "matched" } else { "empty_uniform" },
            )
        } else if let Some(slot) = model.store.lookup(key, bucket) {
            if usize::from(slot.n_actions) != n {
                return Err("stored action count differs from menu".into());
            }
            let mut p = vec![0.; n];
            model.store.strategy(slot, &mut p);
            let empty = model
                .store
                .regrets(slot)
                .iter()
                .all(|w| w.load(Relaxed) == 0);
            (p, if empty { "empty_uniform" } else { "matched" })
        } else {
            (vec![1.0 / n as f32; n], "missing_uniform")
        };
        if probabilities.len() != n
            || probabilities.iter().any(|p| !p.is_finite() || *p < 0.)
            || (probabilities.iter().map(|p| f64::from(*p)).sum::<f64>() - 1.).abs() > 1e-5
        {
            return Err("invalid checkpoint distribution".into());
        }
        // Preserve the frozen evaluator's exact interval boundaries for an absent row.
        let index = if source == "missing_uniform" {
            (draw * n as f64) as usize
        } else {
            sample(&probabilities, draw)
        };
        Ok(
            json!({"hero":hero,"street":hand.street() as usize,"bucket":bucket,"key":key,
            "pot":hand.pot(),"to_call":hand.to_call(),"menu":menu.as_slice(),"action":concrete(menu.get(index)),
            "probabilities":probabilities,"source":source,"search_enabled":false}),
        )
    }
}

fn handle(model: &Checkpoint, request: Request) -> Result<Value, String> {
    match request {
        Request::Decide {
            hero,
            hole,
            board,
            history,
            draw,
        } => {
            let deck = visible_deck(hero, hole, &board)?;
            let s = CheckpointTable::replay(&model.game, &model.sizing, deck, &history)?;
            if s.table.real.is_terminal()
                || s.table.real.to_act() != hero
                || s.table.real.board() != board
            {
                return Err("seat or visible board does not match the action history".into());
            }
            s.blueprint_decision(model, draw)
        }
        Request::Settlement { deck, history } => {
            check_cards(deck.iter().copied())?;
            let deck = deck
                .try_into()
                .map_err(|_| "settlement requires full deck")?;
            let s = CheckpointTable::replay(&model.game, &model.sizing, deck, &history)?;
            if !s.table.real.is_terminal() {
                return Err("settlement before terminal state".into());
            }
            Ok(json!({"payoffs":s.table.real.utilities(),"rake":s.table.real.rake_chips()}))
        }
    }
}

pub fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let mut model = load_for_play(&args.manifest, &args.buckets, args.live_checkpoint)?;
    if args.paired_output.is_some() || args.search != online::Mode::Off {
        let staged = model.lazy.stage_midpoint_frames(online::RANGE_FRAMES, 3 << 30)?;
        eprintln!("Staged {staged} bytes of verified range history.");
    }
    if let Some(path)=args.paired_output {
        paired::run(&model,&path)?;
        return model.verify_inputs();
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (i, line) in io::stdin().lock().lines().enumerate() {
        let line=line?;
        let start=std::time::Instant::now();
        let req=serde_json::from_str(&line)?;
        let result = if args.search==online::Mode::Off {handle(&model,req)} else {online::handle(&model,req,args.search,start)}
            .map_err(|e| format!("request {}: {e}", i + 1))?;
        serde_json::to_writer(&mut out, &result)?;
        writeln!(out)?;
        out.flush()?;
    }
    model.verify_inputs()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seventy_percent_bet_keeps_real_price_and_player_behind() {
        use PlayerAction::{CheckCall as C, Fold as F, RaiseTo as R};
        let game=GameConfig{cap_bb:10,..Default::default()};
        // Seats 3 and 4 limp, straddler checks; dead blinds contribute 300 ticks.
        let history=[C,C,F,F,F,F,F,C,R(1050)];
        let pos=online::Position::replay(&game,&BetSizing::default(), &history).unwrap();
        assert_eq!(pos.real.hand().pot(),2550);
        assert_eq!(pos.real.hand().to_call(),1050);
        assert_eq!(pos.real.to_act(),Some(3));
        assert!(!pos.real.is_folded(4));
        assert!(pos.translated>0);
        assert_eq!(pos.shadow.unwrap().hand().to_call(),750);
    }
    #[test]
    fn public_query_rejects_hidden_cards_and_wrong_card_layout() {
        assert!(
            serde_json::from_value::<Request>(json!({"type":"decide","hero":3,"hole":[0,1],
            "board":[],"history":[],"draw":0.5,"deck":[]}))
            .is_err()
        );
        assert!(visible_deck(8, [0, 1], &[]).is_err());
        assert!(visible_deck(3, [0, 1], &[2, 0, 3]).is_err());
        let deck = visible_deck(3, [51, 3], &[2, 1, 4]).unwrap();
        check_cards(deck).unwrap();
        assert_eq!(&deck[6..8], &[51, 3]);
        assert_eq!(&deck[16..19], &[2, 1, 4]);
    }
    #[test]
    fn off_menu_raise_is_not_silently_translated() {
        let game = GameConfig {
            cap_bb: 10,
            ..Default::default()
        };
        assert!(CheckpointTable::replay(
            &game,
            &BetSizing::default(),
            crate::cards::fresh_deck(),
            &[PlayerAction::RaiseTo(901)]
        )
        .is_err());
    }
}
