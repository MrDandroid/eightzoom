//! Frozen synthetic mechanisms; no model or Teacher access.
use zoom8_mccfr::game::{Action, State, Street};
use sha_cards::{category, evaluate, mask_of, rank_of, suit_of};

pub fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}
pub fn action_uniform(
    seed: u64,
    cluster: u64,
    field: usize,
    hero: usize,
    actor: usize,
    street: usize,
    ordinal: u64,
) -> f64 {
    // No arm identifier: paired arms receive the same random variate at matching decisions.
    let key = seed
        ^ mix(cluster)
        ^ mix(field as u64 + 100)
        ^ mix(hero as u64 + 200)
        ^ mix(actor as u64 + 300)
        ^ mix(street as u64 + 400)
        ^ mix(ordinal + 500);
    ((mix(key) >> 11) as f64) / ((1u64 << 53) as f64)
}
pub fn sample(weights: &[f32], u: f64) -> usize {
    let total: f64 = weights.iter().map(|x| x.max(0.0) as f64).sum();
    if total <= 0.0 {
        return ((u * weights.len() as f64) as usize).min(weights.len() - 1);
    }
    let mut target = u * total;
    for (i, &w) in weights.iter().enumerate() {
        target -= w.max(0.0) as f64;
        if target < 0.0 {
            return i;
        }
    }
    weights.len() - 1
}

/// The synthetic policies receive only this visible observation, never a Deal or State.
struct Observation {
    hole: [u8; 2],
    board: Vec<u8>,
    call: u32,
    pot: u32,
    committed: u32,
    street_commit: u32,
    bb: u32,
    seat: usize,
    button: usize,
    live: usize,
}
fn observation(state: &State, actor: usize) -> Observation {
    let h = state.hand();
    Observation {
        hole: h.hole(actor),
        board: h.board().to_vec(),
        call: h.to_call(),
        pot: h.pot(),
        committed: h.hand_commit(actor),
        street_commit: h.street_commit(actor),
        bb: h.big_blind(),
        seat: actor,
        button: h.button(),
        live: h.live_count(),
    }
}
fn preflop_score(hole: [u8; 2]) -> f64 {
    let hi = rank_of(hole[0]).max(rank_of(hole[1])) as f64;
    let lo = rank_of(hole[0]).min(rank_of(hole[1])) as f64;
    if hi == lo {
        return 0.48 + hi / 24.0;
    }
    (0.10
        + hi / 36.0
        + lo / 60.0
        + if suit_of(hole[0]) == suit_of(hole[1]) {
            0.08
        } else {
            0.0
        }
        + if hi - lo <= 2.0 { 0.07 } else { 0.0 })
    .min(0.95)
}
fn visible_category(o: &Observation) -> usize {
    let mut cards = o.board.clone();
    cards.extend_from_slice(&o.hole);
    category(evaluate(mask_of(&cards))) as usize
}
fn passive(menu: &[Action]) -> usize {
    menu.iter()
        .position(|a| matches!(a, Action::CheckCall))
        .expect("menu lacks call")
}
pub fn fold_or_check(menu: &[Action]) -> usize {
    menu.iter()
        .position(|a| matches!(a, Action::Fold))
        .unwrap_or_else(|| passive(menu))
}

/// Three deliberately different fixed mechanisms, synthetic and uncalibrated.
fn opponent(field: usize, o: &Observation, menu: &[Action], u: f64) -> usize {
    let call = passive(menu);
    let fold = fold_or_check(menu);
    let raises: Vec<usize> = menu
        .iter()
        .enumerate()
        .filter_map(|(i, a)| matches!(a, Action::RaiseTo(_)).then_some(i))
        .collect();
    let price = o.call as f64 / (o.pot as f64 + o.call as f64).max(1.0);
    match field {
        0 => {
            // Rank/price decision tree, no random bluffing.
            let strength = if o.board.is_empty() {
                preflop_score(o.hole)
            } else {
                [0.18, 0.43, 0.62, 0.76, 0.85, 0.90, 0.96, 0.99, 1.0][visible_category(o)]
            };
            let hurdle = 0.30 + price * 0.60 + o.live.saturating_sub(2) as f64 * 0.018;
            if o.call > 0 && strength < hurdle {
                fold
            } else if strength > 0.78 && !raises.is_empty() {
                raises[0]
            } else {
                call
            }
        }
        1 => {
            // Categorical total-hand spend budget in original BB, no rank/price threshold.
            let budget_bb = if o.board.is_empty() {
                let a = rank_of(o.hole[0]);
                let b = rank_of(o.hole[1]);
                if a == b && a >= 8 {
                    200
                } else if a == b || (a >= 10 && b >= 10) {
                    24
                } else if suit_of(o.hole[0]) == suit_of(o.hole[1]) {
                    8
                } else {
                    4
                }
            } else {
                [4, 14, 40, 90, 200, 200, 200, 200, 200][visible_category(o)]
            };
            let remaining = (budget_bb * o.bb).saturating_sub(o.committed);
            if o.call > remaining {
                return fold;
            }
            // Raise only when the budget fully covers its incremental cost.
            raises
                .iter()
                .rev()
                .copied()
                .find(|&i| match menu[i] {
                    Action::RaiseTo(to) => to.saturating_sub(o.street_commit) <= remaining / 2,
                    _ => false,
                })
                .unwrap_or(call)
        }
        _ => {
            // Stochastic loose/aggressive positional style, not a calibrated human model.
            let position = ((o.seat + 8 - o.button) % 8) as f64 / 7.0;
            let base = if o.board.is_empty() {
                preflop_score(o.hole)
            } else {
                [0.24, 0.48, 0.68, 0.80, 0.88, 0.93, 0.98, 1.0, 1.0][visible_category(o)]
            };
            let fold_p = if o.call == 0 {
                0.0
            } else {
                (0.58 - base * 0.55 + price * 0.65 - position * 0.08).clamp(0.02, 0.90)
            };
            let raise_p = (0.10 + base * 0.26 + position * 0.10 - price * 0.08).clamp(0.04, 0.58);
            if u < fold_p {
                fold
            } else if u < fold_p + raise_p && !raises.is_empty() {
                raises[((u * raises.len() as f64) as usize).min(raises.len() - 1)]
            } else {
                call
            }
        }
    }
}

/// Exact frozen mechanisms shared by independent and Teacher comparisons.
pub fn opponent_index(field: usize, state: &State, menu: &[Action], u: f64) -> usize {
    assert!(field < 3);
    opponent(
        field,
        &observation(state, state.to_act().expect("live actor")),
        menu,
        u,
    )
}


pub fn audited_opponent(field:usize, st:&State, menu:&[Action], u:f64, corrected:bool, counts:&mut [[u64;5];3])->usize {
    let who=st.to_act().unwrap();
    let mut obs=observation(st,who);
    let original=opponent(field,&obs,menu,u);
    if st.street()==Street::Preflop || obs.call==0 {return original;}
    let hand=st.hand();
    let payable=obs.call.min(hand.stack(who));
    let ceiling=obs.committed+payable;
    let eligible=(0..8).map(|s| hand.hand_commit(s).min(ceiling)).sum::<u32>();
    let c=&mut counts[field];
    c[0]+=1;
    c[1]+=u64::from(obs.call!=payable);
    c[2]+=u64::from(obs.pot!=eligible);
    let prev=obs.call;
    obs.call=payable;
    let capped=opponent(field,&obs,menu,u);
    c[3]+=u64::from(capped!=original);
    obs.pot=eligible;
    let adjusted=opponent(field,&obs,menu,u);
    c[4]+=u64::from(adjusted!=original);
    debug_assert!(prev>=payable && eligible<=hand.pot());
    if corrected {adjusted} else {original}
}
