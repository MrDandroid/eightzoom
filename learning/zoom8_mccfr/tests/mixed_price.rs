use zoom8_mccfr::game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State, Street};
use zoom8_mccfr::mixed::{coarse_history_key, price_history_key};

const BOARD: [u8; 5] = [0, 21, 30, 39, 40];
const RIVALS: [[u8; 2]; 5] = [[44, 45], [32, 33], [41, 42], [36, 37], [28, 29]];

fn deal(rival: [u8; 2]) -> Deal {
    let mut cards = [u8::MAX; 52];
    cards[6..8].copy_from_slice(&rival);
    cards[8..10].copy_from_slice(&[48,49]);
    cards[16..21].copy_from_slice(&BOARD);
    let fixed = cards;
    let mut unused = (0..52u8).filter(|id| !fixed.contains(id));
    for card in &mut cards {
        if *card == u8::MAX { *card = unused.next().unwrap(); }
    }
    Deal { deck: cards, holes: std::array::from_fn(|s| [cards[s*2], cards[s*2+1]]), board: BOARD }
}

fn legal(state: &mut State, action: Action) {
    let mut list = ActionList::new();
    abstract_actions(state, &BetSizing::default(), &mut list);
    assert!(list.as_slice().contains(&action));
    state.apply(action);
}

fn river(stacks: [u32; 8], cards: &Deal) -> State {
    let rules = GameConfig { stacks, cap_bb: 10, ..GameConfig::default() };
    let mut state = State::from_deal(&rules, cards);
    legal(&mut state, Action::RaiseTo(1200));
    legal(&mut state, Action::RaiseTo(4300));
    for _ in 0..6 { legal(&mut state, Action::Fold); }
    for _ in 0..5 { legal(&mut state, Action::CheckCall); }
    assert_eq!((state.street(),state.to_act()), (Street::River,Some(3)));
    legal(&mut state, Action::RaiseTo(stacks[3]-4300));
    assert_eq!(state.to_act(), Some(4));
    state
}

fn check_layout(mut stacks: [u32; 8], short: u32, long: u32) -> [i64; 2] {
    let sizing = BetSizing::default();
    let hist = HistKey::new();
    let mut old = [0; 2];
    let mut new = [0; 2];
    let mut ev = [0; 2];
    for (j, depth) in [short, long].into_iter().enumerate() {
        stacks[3] = depth;
        let cost = i64::from(depth)-4300;
        let pot = 9300 + cost*2;
        let rake = (pot/20).min(2000);
        for (i, rival) in RIVALS.into_iter().enumerate() {
            let cards = deal(rival);
            let s = river(stacks, &cards);
            let keys = (coarse_history_key(&s,&hist,&sizing), price_history_key(&s,&hist,&sizing));
            if i == 0 {
                (old[j], new[j]) = keys;
            } else {
                assert_eq!((old[j],new[j]), keys, "hidden rival cards changed public key");
            }
            let mut fold = s.clone();
            legal(&mut fold, Action::Fold);
            let mut call = s;
            legal(&mut call, Action::CheckCall);
            let delta = call.payoffs(&cards)[4] - fold.payoffs(&cards)[4];
            // On this board AA beats KK, TT, loses to sets of queens, jacks and nines.
            assert_eq!(delta, if i < 2 {pot-rake-cost} else {-cost});
            ev[j] += delta;
        }
    }
    assert_eq!(old, [12961275162080287132; 2]);
    assert_ne!(new[0], new[1], "opposite fixed-range best actions must be distinguishable");
    assert!(ev[0] > 0 && ev[1] < 0);
    println!("{}", serde_json::json!({"opponent_stack_ticks":[short,long],
        "v2_keys":old, "v3_keys":new, "call_minus_fold_bb":ev.map(|value| value as f64 / 1000.0)}));
    ev
}

#[test]
fn archived_price_alias_and_opposite_call_values_on_unseen_mixed_layouts() {
    // Equal weights on the five rival hands: summed ticks / 1000 gives mean original BB.
    assert_eq!(check_layout([40000;8],16000,30000), [3630,-11100]);
    assert_eq!(check_layout([11001,15571,27771,30021,58801,21231,49991,30039],15025,33067), [4801,-14167]);
    assert_eq!(check_layout([52571,19001,21933,29431,49991,30513,17271,25007],16438,38889), [3106,-19989]);
    assert_eq!(check_layout([10000,24001,49999,36013,60000,10000,27513,59001],16000,30000), [3630,-11100]);
}

#[test]
fn pot_odds_exclude_uncallable_chips_and_include_dead_money() {
    let mut stacks=[40000;8];
    stacks[3]=30000;
    stacks[4]=10000;
    let state=river(stacks,&deal(RIVALS[0]));
    let hand=state.hand();
    assert_eq!(hand.to_call(),25700);
    assert_eq!(hand.stack(4),5700);
    // Caller can win up to 10000 from each live seat plus 700 in folded forced bets.
    let expected_band=20u64*5700/20700;
    assert_ne!(expected_band, 20*5700/(u64::from(hand.pot())+5700));
    let hist=HistKey::new();
    let sizing=BetSizing::default();
    let base=coarse_history_key(&state,&hist,&sizing);
    assert_eq!(price_history_key(&state,&hist,&sizing),(base^expected_band).wrapping_mul(0x100000001b3));
}

#[test]
fn preflop_and_free_postflop_share_the_existing_compact_keys() {
    let mut state=State::new(&GameConfig {cap_bb:10,..GameConfig::default()});
    let sizing=BetSizing::default();
    let hist=HistKey::new();
    assert_eq!(price_history_key(&state,&hist,&sizing),coarse_history_key(&state,&hist,&sizing));
    for _ in 0..8 { legal(&mut state,Action::CheckCall); }
    assert_eq!(state.street(),Street::Flop);
    assert_eq!(state.hand().to_call(),0);
    assert_eq!(price_history_key(&state,&hist,&sizing),coarse_history_key(&state,&hist,&sizing));
}
