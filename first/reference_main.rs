use crate::cards::{fresh_deck, rank, suit, parse_card};
use crate::engine::{Hand, HandConfig, PlayerAction, Street, ZoomRules};
use crate::eval::eval7;
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};

mod cards;
mod engine;
mod eval;
const BB: u32 = 200;
include!("frozen_opponents.rs");

fn fixed_hand(seat: usize, seed: u64, hole: [&str;2], depth: u32) -> Hand {
    let mut deck = fresh_deck();
    deck.shuffle(&mut SmallRng::seed_from_u64(seed));
    for (i, card) in hole.iter().enumerate() {
        let target = parse_card(card).unwrap();
        let idx = deck.iter().position(|c| *c == target).unwrap();
        deck.swap(2*seat+i, idx);
    }
    let stack = depth * BB;
    Hand::new_zoom8(&HandConfig {num_players: 8, stack, sb:100, bb:BB}, 0,
                    deck, &[stack;8], &ZoomRules {rake_bps:500,cap_bb:5,rake_preflop:false})
}

fn rollout(mut h: Hand, seat: usize, pool: usize, seed:u64, intervention: PlayerAction,
           mut ordinals: [[u16;8];4]) -> f64 {
    ordinals[0][seat] += 1;
    h.apply(intervention);
    while !h.is_terminal() {
        let p=h.to_act(); let s=h.street() as usize;
        let mut rng=seat_rng(seed,s,p,ordinals[s][p]);
        ordinals[s][p]+=1;
        let style=if p==seat {Style::Tight} else {opponent(pool,p)};
        let action=script(&h,style,&mut rng);
        h.apply(action);
    }
    let pay=h.utilities();
    assert_eq!(pay.iter().sum::<i64>(),-(h.rake_chips() as i64));
    pay[seat] as f64 / f64::from(BB)
}

fn main() {
    let followup = std::env::args().nth(1).as_deref() == Some("--followup");
    let mut jobs = Vec::new();
    if followup {
        for (i,(name,hole)) in [("QTs",["Qh","Th"]),("J9s",["Jh","9h"])].into_iter().enumerate() {
            jobs.push((name,hole,150,0,428_994_827 ^ ((i as u64)<<54),4096));
        }
        println!("hand,depth,seat,pool,accept,attempt,fold,limp,raise4,raise5");
    } else {
        for seat in [4,7,0] {
            jobs.push(("JTs",["Jh","Th"],100,seat,91_084_415,2048));
        }
        println!("seat,pool,accept,attempt,fold,limp,raise4,raise5");
    }
    for (name,hole,depth,seat,master_seed,n) in jobs {
        for pool in [0,1] {
            let mut accepted=0;
            for attempt in 1u64.. {
                let seed=scramble(master_seed ^ ((seat as u64)<<50) ^ ((pool as u64)<<47) ^ attempt);
                let mut h=fixed_hand(seat,seed,hole,depth);
                let mut ord=[[0u16;8];4];
                while h.to_act()!=seat {
                    let p=h.to_act(); let mut rng=seat_rng(seed,0,p,ord[0][p]);
                    if script(&h,opponent(pool,p),&mut rng)!=PlayerAction::Fold {break;}
                    ord[0][p]+=1;
                    h.apply(PlayerAction::Fold);
                }
                if h.to_act()!=seat {continue;}
                assert_eq!((h.pot(),h.to_call(),h.street()),(700,400,Street::Preflop));
                let actions=[PlayerAction::Fold,PlayerAction::CheckCall,
                             PlayerAction::RaiseTo(4*BB),PlayerAction::RaiseTo(5*BB)];
                let pay=actions.map(|action| rollout(h.clone(),seat,pool,seed,action,ord));
                assert_eq!(pay[0],0.0);
                accepted+=1;
                if followup {print!("{name},{depth},");}
                println!("{seat},{pool},{accepted},{attempt},{},{},{},{}",pay[0],pay[1],pay[2],pay[3]);
                if accepted==n {break;}
            }
        }
    }
}
