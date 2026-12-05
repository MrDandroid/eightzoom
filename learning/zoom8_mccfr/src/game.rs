pub use sha_nlhe::abstraction::{HistKey, MAX_ACTIONS};
pub use sha_nlhe::{Step, Street};
pub const MAX_PLAYERS: usize = 8;
pub type Action = crate::engine::PlayerAction;

use crate::engine::{Hand, HandConfig, ZoomRules};
use serde::{Deserialize, Serialize};

/// All chip amounts are ticks of 0.01 chip; the original big blind is 200 ticks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameConfig {
    pub players: usize,
    pub stacks: [u32; MAX_PLAYERS],
    pub sb: u32,
    pub bb: u32,
    pub rake_bps: u32,
    pub cap_bb: u32,
    pub rake_preflop: bool,
}

impl Default for GameConfig {
    fn default() -> Self {
        Self {
            players: 8,
            stacks: [40_000; 8],
            sb: 100,
            bb: 200,
            rake_bps: 500,
            cap_bb: 5,
            rake_preflop: false,
        }
    }
}

impl GameConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.players != 8 {
            return Err("exactly eight seats required".into());
        }
        if self.sb != 100 || self.bb != 200 {
            return Err("1/2/4 game requires sb=100, bb=200 ticks (0.01 chip)".into());
        }
        if self.stacks.contains(&0)
            || self.stacks.iter().map(|&s| u64::from(s)).sum::<u64>() > u64::from(u32::MAX)
        {
            return Err("positive stacks with total fitting u32 required".into());
        }
        if self.rake_bps > 10_000 {
            return Err("rake must not exceed 10000 bps".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Deal {
    pub deck: [u8; 52],
    pub holes: [[u8; 2]; MAX_PLAYERS],
    pub board: [u8; 5],
}

impl Deal {
    pub fn random(rng: &mut sha_cards::Rng) -> Self {
        let deck = rng.deck();
        let holes = std::array::from_fn(|p| [deck[2 * p], deck[2 * p + 1]]);
        Self {
            deck,
            holes,
            board: deck[16..21].try_into().unwrap(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct State {
    hand: Hand,
}

impl State {
    pub fn new(cfg: &GameConfig) -> Self {
        Self::with_deck(cfg, crate::cards::fresh_deck())
    }
    pub fn from_deal(cfg: &GameConfig, deal: &Deal) -> Self {
        Self::with_deck(cfg, deal.deck)
    }
    fn with_deck(cfg: &GameConfig, deck: [u8; 52]) -> Self {
        cfg.validate().expect("invalid Zoom8 game config");
        let hc = HandConfig {
            num_players: cfg.players,
            stack: cfg.stacks[0],
            sb: cfg.sb,
            bb: cfg.bb,
        };
        let rules = ZoomRules {
            rake_bps: cfg.rake_bps,
            cap_bb: cfg.cap_bb,
            rake_preflop: cfg.rake_preflop,
        };
        Self {
            hand: Hand::new_zoom8(&hc, 7, deck, &cfg.stacks, &rules),
        }
    }
    pub fn hand(&self) -> &Hand {
        &self.hand
    }
    pub fn is_terminal(&self) -> bool {
        self.hand.is_terminal()
    }
    pub fn is_folded(&self, p: usize) -> bool {
        self.hand.folded(p)
    }
    pub fn contributed(&self, p: usize) -> i64 {
        i64::from(self.hand.hand_commit(p))
    }
    pub fn to_act(&self) -> Option<usize> {
        (!self.is_terminal()).then(|| self.hand.to_act())
    }
    pub fn street(&self) -> Street {
        match self.hand.street() {
            crate::engine::Street::Preflop => Street::Preflop,
            crate::engine::Street::Flop => Street::Flop,
            crate::engine::Street::Turn => Street::Turn,
            crate::engine::Street::River => Street::River,
        }
    }
    pub fn apply(&mut self, action: Action) -> Step {
        assert!(!self.is_terminal(), "apply on terminal state");
        let old = self.street();
        self.hand.apply(action);
        if self.is_terminal() {
            Step::Terminal
        } else if self.street() != old {
            Step::NewStreet(self.street())
        } else {
            Step::Continue
        }
    }
    /// Betting may use dummy cards; ranks always come from this traversal's actual deal.
    pub fn payoffs(&self, deal: &Deal) -> [i64; MAX_PLAYERS] {
        assert!(self.is_terminal(), "payoffs requires terminal state");
        let board = sha_cards::mask_of(&deal.board);
        let ranks = std::array::from_fn(|p| {
            if self.is_folded(p) {
                0
            } else {
                sha_cards::evaluate(board | sha_cards::mask_of(&deal.holes[p]))
            }
        });
        self.hand.utilities_with_ranks(ranks)
    }
}

/// Finite action abstraction; caps describe the abstract game, not production rules.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BetSizing {
    #[serde(default, skip_serializing_if = "no_legacy_opens")]
    pub preflop_open_bb: [u32; 2],
    pub max_raises: [u8; 4],
    pub fractions: [[u32; 2]; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formal_menu: Option<FormalMenu>,
}

fn no_legacy_opens(opens: &[u32; 2]) -> bool {
    *opens == [0, 0]
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormalMenu {
    #[serde(flatten)]
    pub open: FormalOpen,
    pub preflop_three_bet_pct: [u16; 3],
    pub postflop_first_bet_pct: [u16; 4],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FormalOpen {
    #[serde(rename = "preflop_open_to_half_bb")]
    FixedHalfBb([u16; 5]),
    /// Always also offers the engine's legal minimum raise.
    #[serde(rename = "preflop_open_pot_after_call_pct")]
    MinAndPotPercent([u16; 4]),
}

impl BetSizing {
    pub fn formal_v4() -> Self {
        Self::formal(FormalOpen::FixedHalfBb([8, 9, 10, 12, 16]))
    }
    pub fn formal_v5() -> Self {
        Self::formal(FormalOpen::MinAndPotPercent([50, 75, 100, 150]))
    }
    fn formal(open: FormalOpen) -> Self {
        Self {
            preflop_open_bb: [0; 2],
            // Three ordinary preflop raise levels; postflop has no menu limit.
            max_raises: [3, u8::MAX, u8::MAX, u8::MAX],
            fractions: [[1, 2], [1, 1]],
            formal_menu: Some(FormalMenu {
                open,
                preflop_three_bet_pct: [50, 100, 150],
                postflop_first_bet_pct: [33, 50, 75, 120],
            }),
        }
    }
}
impl Default for BetSizing {
    fn default() -> Self {
        Self {
            preflop_open_bb: [4, 6],
            max_raises: [3, 2, 2, 2],
            fractions: [[1, 2], [1, 1]],
            formal_menu: None,
        }
    }
}
#[derive(Clone, Debug)]
pub struct ActionList {
    actions: [Action; MAX_ACTIONS],
    roles: [u16; MAX_ACTIONS],
    len: usize,
}
impl Default for ActionList {
    fn default() -> Self {
        Self {
            actions: [Action::Fold; MAX_ACTIONS],
            roles: [0; MAX_ACTIONS],
            len: 0,
        }
    }
}
impl ActionList {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn clear(&mut self) {
        self.len = 0;
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn get(&self, i: usize) -> Action {
        self.as_slice()[i]
    }
    pub fn push(&mut self, action: Action) {
        self.push_with_role(action, 0);
    }
    fn push_with_role(&mut self, action: Action, role: u16) {
        assert!(self.len() < MAX_ACTIONS);
        self.actions[self.len] = action;
        self.roles[self.len] = role;
        self.len += 1;
    }
    pub(crate) fn role(&self, index: usize) -> u16 {
        self.roles[..self.len][index]
    }
    pub fn as_slice(&self) -> &[Action] {
        &self.actions[..self.len]
    }
}

pub fn abstract_actions(state: &State, sizing: &BetSizing, out: &mut ActionList) {
    out.clear();
    if state.is_terminal() {
        return;
    }
    if let Some(menu) = &sizing.formal_menu {
        formal_actions(state, sizing, menu, |action, role| out.push_with_role(action, role));
        return;
    }
    let h = state.hand();
    if !h.can_check() {
        out.push(Action::Fold);
    }
    out.push(Action::CheckCall);
    if h.n_raises() >= sizing.max_raises[state.street().idx()] {
        return;
    }
    let Some((min, max)) = h.raise_bounds() else {
        return;
    };
    let mut raises = [0u64; 3];
    if state.street() == Street::Preflop && h.n_raises() == 0 {
        for (i, bb) in sizing.preflop_open_bb.into_iter().enumerate() {
            raises[i] = u64::from(bb) * u64::from(h.big_blind());
        }
    } else {
        let called_pot = u64::from(h.pot()) + u64::from(h.to_call().min(h.stack(h.to_act())));
        for (i, [num, den]) in sizing.fractions.into_iter().enumerate() {
            assert!(den > 0, "pot fraction denominator must be positive");
            raises[i] = u64::from(h.current_bet()) + called_pot * u64::from(num) / u64::from(den);
        }
    }
    raises[2] = u64::from(max);
    let mut raises = raises.map(|x| x.clamp(u64::from(min), u64::from(max)) as u32);
    raises.sort_unstable();
    let mut previous = None;
    for amount in raises {
        if previous != Some(amount) {
            out.push(Action::RaiseTo(amount));
        }
        previous = Some(amount);
    }
}

/// Emit the play menu and its information-set labels from the same calculation.
/// The label retains all proposals merged by a minimum-raise or stack clamp.
pub(crate) fn formal_actions(
    state: &State,
    sizing: &BetSizing,
    menu: &FormalMenu,
    mut emit: impl FnMut(Action, u16),
) {
    let hand = state.hand();
    if !hand.can_check() { emit(Action::Fold, 1); }
    let call_role = if hand.can_check() { 2 }
        else if hand.to_call() >= hand.stack(hand.to_act()) { 5 } else { 3 };
    emit(Action::CheckCall, call_role);
    let Some((min, max)) = hand.raise_bounds() else { return; };
    let pot_after_call = u64::from(hand.pot()) + u64::from(hand.to_call().min(hand.stack(hand.to_act())));
    let highest = u64::from(hand.current_bet());
    let raise_to = |num: u64, den: u64| highest + (pot_after_call * num + den / 2) / den;

    // Every frozen series is ascending. Distinct proposals resolving to the
    // same chip amount occupy one action slot with all of their origin bits.
    let mut last: Option<(u32, u16)> = None;
    let mut proposal = |raw: u64, origin: u16| {
        let amount = raw.clamp(u64::from(min), u64::from(max)) as u32;
        let role = 4 | if amount == min { 8 } else { 0 }
            | if amount == max { 16 } else { 0 } | origin;
        if let Some((previous, flags)) = last.as_mut() {
            if *previous == amount { *flags |= role; return; }
            debug_assert!(*previous < amount);
            emit(Action::RaiseTo(*previous), *flags);
        }
        last = Some((amount, role));
    };
    let street = state.street();
    let depth = hand.n_raises();
    if street != Street::Preflop || depth < sizing.max_raises[Street::Preflop.idx()] {
        if street == Street::Preflop && depth == 0 {
            match &menu.open {
                FormalOpen::FixedHalfBb(sizes) => {
                    for (i, &half_bb) in sizes.iter().enumerate() {
                        proposal((u64::from(hand.big_blind()) * u64::from(half_bb) + 1) / 2, 32 << i);
                    }
                }
                FormalOpen::MinAndPotPercent(sizes) => {
                    proposal(u64::from(min), 32);
                    for (i, &percent) in sizes.iter().enumerate() {
                        proposal(raise_to(u64::from(percent), 100), 64 << i);
                    }
                }
            }
        } else if depth == 0 || (street == Street::Preflop && depth == 1) {
            let fractions: &[u16] = if depth == 0 { &menu.postflop_first_bet_pct }
                else { &menu.preflop_three_bet_pct };
            for (i, &percent) in fractions.iter().enumerate() {
                proposal(raise_to(u64::from(percent), 100), 32 << i);
            }
        } else {
            for (i, &[num, den]) in sizing.fractions.iter().enumerate() {
                proposal(raise_to(u64::from(num), u64::from(den)), 32 << i);
            }
        }
    }
    // All-in remains available whenever the engine allows raising.
    proposal(u64::from(max), 0);
    if let Some((amount, flags)) = last { emit(Action::RaiseTo(amount), flags); }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v5_menu(s: &State) -> Vec<Action> {
        let mut list = ActionList::new();
        abstract_actions(s, &BetSizing::formal_v5(), &mut list);
        list.as_slice().to_vec()
    }

    #[test]
    fn formal_v5_first_raise_updates_after_limpers_and_uses_only_the_blinds_call_difference() {
        use crate::engine::PlayerAction::{CheckCall, Fold, RaiseTo};
        let mut s = State::new(&GameConfig::default());
        assert_eq!(s.hand().to_call(), 400);
        assert_eq!(v5_menu(&s), [Fold, CheckCall, RaiseTo(800), RaiseTo(950), RaiseTo(1225),
            RaiseTo(1500), RaiseTo(2050), RaiseTo(40_000)]);
        for _ in 0..3 { s.apply(CheckCall); }
        assert_eq!(v5_menu(&s), [Fold, CheckCall, RaiseTo(800), RaiseTo(1550), RaiseTo(2125),
            RaiseTo(2700), RaiseTo(3850), RaiseTo(40_000)]);
        s.apply(Fold);
        s.apply(Fold);
        // Three limpers left 1900 ticks in the pot. The small blind owes only 300.
        assert_eq!(s.hand().pot(), 1900);
        assert_eq!(s.hand().to_call(), 300);
        assert_eq!(v5_menu(&s), [Fold, CheckCall, RaiseTo(800), RaiseTo(1500), RaiseTo(2050),
            RaiseTo(2600), RaiseTo(3700), RaiseTo(40_000)]);
        s.apply(CheckCall);
        assert_eq!(s.hand().to_call(), 200);
        assert_eq!(v5_menu(&s), [Fold, CheckCall, RaiseTo(800), RaiseTo(1600), RaiseTo(2200),
            RaiseTo(2800), RaiseTo(4000), RaiseTo(40_000)]);
        s.apply(CheckCall);
        assert_eq!(s.hand().to_call(), 0);
        assert_eq!(v5_menu(&s), [CheckCall, RaiseTo(800), RaiseTo(1600), RaiseTo(2200),
            RaiseTo(2800), RaiseTo(4000), RaiseTo(40_000)]);
    }

    #[test]
    fn formal_v5_open_clips_at_all_in_and_rounds_half_ticks_once() {
        use crate::engine::PlayerAction::{CheckCall, Fold, RaiseTo};
        let mut cfg = GameConfig::default();
        cfg.stacks[3] = 950;
        assert_eq!(v5_menu(&State::new(&cfg)), [Fold, CheckCall, RaiseTo(800), RaiseTo(950)]);
        cfg.stacks[3] = 650;
        assert_eq!(v5_menu(&State::new(&cfg)), [Fold, CheckCall, RaiseTo(650)]);
        cfg.stacks[3] = 300;
        assert_eq!(v5_menu(&State::new(&cfg)), [Fold, CheckCall]);
        cfg.stacks[3] = 40_000;
        cfg.stacks[0] = 99;
        // Pot after call is 1099 ticks. A 0.5-tick result rounds up.
        assert_eq!(v5_menu(&State::new(&cfg)), [Fold, CheckCall, RaiseTo(800), RaiseTo(950),
            RaiseTo(1224), RaiseTo(1499), RaiseTo(2049), RaiseTo(40_000)]);
    }

    #[test]
    fn formal_v5_reraises_and_postflop_match_v4_on_the_same_state() {
        let mut root = State::new(&GameConfig::default());
        while !root.is_terminal() {
            let mut paid = root.clone();
            let mut v4 = ActionList::new();
            // Check each street through several levels of aggression.
            while !paid.is_terminal() && paid.street() == root.street() {
                abstract_actions(&paid, &BetSizing::formal_v4(), &mut v4);
                if paid.street() != Street::Preflop || paid.hand().n_raises() > 0 {
                    assert_eq!(v5_menu(&paid), v4.as_slice());
                }
                if let Some(&action) = v4.as_slice().iter().find(|a| matches!(a, Action::RaiseTo(_))) {
                    paid.apply(action);
                } else { break; }
            }
            let street = root.street();
            while !root.is_terminal() && root.street() == street { root.apply(Action::CheckCall); }
        }
    }

    fn formal_raises(s: &State) -> Vec<u32> {
        let mut list = ActionList::new();
        abstract_actions(s, &BetSizing::formal_v4(), &mut list);
        list.as_slice().iter().filter_map(|a| match a {
            Action::RaiseTo(amount) => Some(*amount),
            _ => None,
        }).collect()
    }

    #[test]
    fn formal_v4_preflop_opens_reraises_and_allin_only_depth() {
        let mut s = State::new(&GameConfig::default());
        assert_eq!(formal_raises(&s), [800, 900, 1000, 1200, 1600, 40_000]);
        let mut limped = s.clone();
        limped.apply(Action::CheckCall);
        assert_eq!(formal_raises(&limped), formal_raises(&s));
        s.apply(Action::RaiseTo(1200));
        assert_eq!(formal_raises(&s), [2750, 4300, 5850, 40_000]);
        s.apply(Action::RaiseTo(2750));
        assert_eq!(formal_raises(&s), [6450, 10_150, 40_000]);
        s.apply(Action::RaiseTo(6450));
        assert_eq!(formal_raises(&s), [40_000]);
    }

    #[test]
    fn formal_v4_three_streets_share_exact_percentages_and_price_basis() {
        let cfg = GameConfig { stacks: [60_000; 8], ..GameConfig::default() };
        let mut s = State::new(&cfg);
        while s.street() == Street::Preflop { s.apply(Action::CheckCall); }
        for street in [Street::Flop, Street::Turn, Street::River] {
            assert_eq!(s.street(), street);
            assert_eq!(s.hand().pot(), 3200);
            assert_eq!(formal_raises(&s), [1056, 1600, 2400, 3840, 59_600]);
            let mut paid = s.clone();
            paid.apply(Action::RaiseTo(1056));
            assert_eq!(formal_raises(&paid), [3712, 6368, 59_600]);
            paid.apply(Action::RaiseTo(3712));
            assert_eq!(formal_raises(&paid), [9552, 15392, 59_600]);
            paid.apply(Action::RaiseTo(9552));
            // Fourth aggression still has both ordinary raises and a separate jam.
            assert_eq!(formal_raises(&paid), [23_088, 36_624, 59_600]);
            paid.apply(Action::RaiseTo(23_088));
            // On the fifth aggression the pot-sized raise exceeds the actor's stack.
            assert_eq!(formal_raises(&paid), [54_936, 59_600]);
            while !s.is_terminal() && s.street() == street { s.apply(Action::CheckCall); }
        }
    }

    #[test]
    fn formal_v4_rounds_half_ticks_and_merges_stack_clamps() {
        // One short blind brings an extra odd number of ticks into the flop.
        let mut cfg = GameConfig::default();
        cfg.stacks[0] = 51;
        let mut s = State::new(&cfg);
        while s.street() == Street::Preflop { s.apply(Action::CheckCall); }
        assert_eq!(s.hand().pot(), 2851);
        assert_eq!(formal_raises(&s), [941, 1426, 2138, 3421, 39_600]);
        cfg.stacks[3] = 950;
        s = State::new(&cfg);
        assert_eq!(formal_raises(&s), [800, 900, 950]);
    }

    #[test]
    fn formal_v4_config_roundtrip_keeps_legacy_wire_shape() {
        let legacy = r#"{"preflop_open_bb":[4,6],"max_raises":[3,2,2,2],"fractions":[[1,2],[1,1]]}"#;
        assert_eq!(serde_json::to_string(&BetSizing::default()).unwrap(), legacy);
        assert_eq!(serde_json::from_str::<BetSizing>(legacy).unwrap(), BetSizing::default());
        let sizing = BetSizing::formal_v4();
        let encoded = serde_json::to_string(&sizing).unwrap();
        assert_eq!(encoded, r#"{"max_raises":[3,255,255,255],"fractions":[[1,2],[1,1]],"formal_menu":{"preflop_open_to_half_bb":[8,9,10,12,16],"preflop_three_bet_pct":[50,100,150],"postflop_first_bet_pct":[33,50,75,120]}}"#);
        assert_eq!(serde_json::from_str::<BetSizing>(&encoded).unwrap(), sizing);
        let pot_sizing = BetSizing::formal_v5();
        let encoded = serde_json::to_value(&pot_sizing).unwrap();
        let open_menu = &encoded["formal_menu"];
        assert!(open_menu.get("preflop_open_to_half_bb").is_none());
        assert_eq!(open_menu["preflop_open_pot_after_call_pct"], serde_json::json!([50,75,100,150]));
        assert_eq!(serde_json::from_value::<BetSizing>(encoded).unwrap(), pot_sizing);
    }
    #[test]
    fn production_straddle_actor_is_seat_three() {
        let s = State::new(&GameConfig::default());
        assert_eq!(s.to_act(), Some(3));
        assert_eq!(s.contributed(0), 100);
        assert_eq!(s.contributed(1), 200);
        assert_eq!(s.contributed(2), 400);
    }

    #[test]
    fn deal_uses_eight_private_blocks_then_five_board_cards() {
        let deal = Deal::random(&mut sha_cards::Rng::new(14));
        let used: Vec<_> = deal
            .holes
            .iter()
            .flatten()
            .chain(deal.board.iter())
            .copied()
            .collect();
        assert_eq!(used.len(), 21);
        assert_eq!(
            used.iter().collect::<std::collections::HashSet<_>>().len(),
            21
        );
        assert_eq!(deal.board, deal.deck[16..21]);
        let s = State::from_deal(&GameConfig::default(), &deal);
        for p in 0..8 {
            assert_eq!(s.hand().hole(p), deal.holes[p]);
        }
    }

    fn finish_calling(s: &mut State) {
        let mut steps = 0;
        while !s.is_terminal() {
            s.apply(Action::CheckCall);
            steps += 1;
            assert!(steps < 100);
        }
    }

    fn check_settlement(s: &State, deal: &Deal) {
        assert!(s.is_terminal());
        assert_eq!(s.payoffs(deal), s.hand().utilities());
        assert_eq!(
            s.payoffs(deal).iter().sum::<i64>(),
            -(s.hand().rake_chips() as i64)
        );
    }

    #[test]
    fn formal_v6_rakes_only_after_board_is_dealt_and_refunds_unmatched_flop_bet() {
        use crate::engine::PlayerAction::{CheckCall, Fold, RaiseTo};
        let cfg = GameConfig {
            cap_bb: crate::mixed::profile_rake_cap_bb(crate::mixed::FORMAT_V6),
            ..GameConfig::default()
        };
        let deal = Deal::random(&mut sha_cards::Rng::new(70));
        let mut open = State::from_deal(&cfg, &deal);
        open.apply(RaiseTo(1225)); // 6.125 BB, legal V6 opening size.
        let mut foldout = open.clone();
        while !foldout.is_terminal() { foldout.apply(Fold); }
        assert!(foldout.hand().board().is_empty());
        assert_eq!(foldout.hand().rake_chips(), 0);
        check_settlement(&foldout, &deal);

        open.apply(CheckCall);
        while open.street() == Street::Preflop { open.apply(Fold); }
        assert_eq!(open.hand().board().len(), 3);
        assert_eq!(open.hand().pot(), 3150); // 1225 from each active seat, plus dead forced bets
        let mut showdown = open.clone();
        finish_calling(&mut showdown);
        assert_eq!(showdown.hand().rake_chips(), 157); // 157.5 rounded down to whole ticks
        check_settlement(&showdown, &deal);

        open.apply(RaiseTo(1040)); // 33% pot, rounded to one tick.
        open.apply(Fold);
        assert_eq!(open.hand().rake_chips(), 157);
        assert_eq!(open.payoffs(&deal), [-100, -200, -400, 1768, -1225, 0, 0, 0]);
        check_settlement(&open, &deal);
    }

    #[test]
    fn formal_rake_cap_once_across_main_and_side_pot_after_preflop_allins() {
        use crate::engine::PlayerAction::{Fold, RaiseTo};
        // Seats 3, 4 and 5 hold AA, KK and QQ. Neither the main nor side pot ties.
        let mut cards = crate::cards::parse_cards(
            "2d 3d 4d 5d 6d 7d As Ah Ks Kh Qs Qh 8d 9d Td Jd 2c 4h 7s 9c Jh",
        )
        .unwrap();
        let tail: Vec<_> = (0..52).filter(|card| !cards.contains(card)).collect();
        cards.extend(tail);
        let deck: [u8; 52] = cards.try_into().unwrap();
        let deal = Deal {
            holes: std::array::from_fn(|p| [deck[p * 2], deck[p * 2 + 1]]),
            board: deck[16..21].try_into().unwrap(),
            deck,
        };
        for (profile, expected_rake, expected_aa, expected_kk) in [
            (crate::mixed::FORMAT_V6, 1000, 20095, -395),
            (crate::mixed::FORMAT_V5, 2000, 19489, -789),
        ] {
            let cfg = GameConfig {
                stacks: [40000, 40000, 40000, 10000, 20000, 30000, 40000, 40000],
                cap_bb: crate::mixed::profile_rake_cap_bb(profile),
                ..GameConfig::default()
            };
            let mut state = State::from_deal(&cfg, &deal);
            state.apply(RaiseTo(10000));
            state.apply(RaiseTo(20000));
            state.apply(RaiseTo(30000));
            while !state.is_terminal() { state.apply(Fold); }
            assert_eq!(state.hand().board().len(), 5);
            assert_eq!(state.hand().pot(), 60700);
            // 30700-tick main pot, 20000-tick side pot, 10000-tick untaxed refund to QQ.
            assert_eq!(state.hand().rake_chips(), expected_rake);
            assert_eq!(state.payoffs(&deal), [-100, -200, -400, expected_aa, expected_kk, -20000, 0, 0]);
            check_settlement(&state, &deal);
        }
    }

    #[test]
    fn calls_checks_reveal_streets_and_charge_one_hand_fee() {
        let deal = Deal::random(&mut sha_cards::Rng::new(200));
        let mut s = State::from_deal(&GameConfig::default(), &deal);
        for _ in 0..7 {
            assert_eq!(s.apply(Action::CheckCall), Step::Continue);
        }
        assert_eq!(s.to_act(), Some(2)); // straddler retains its option
        assert_eq!(s.apply(Action::CheckCall), Step::NewStreet(Street::Flop));
        assert_eq!(s.to_act(), Some(0));
        assert_eq!(s.hand().board(), &deal.board[..3]);
        finish_calling(&mut s);
        assert_eq!(s.to_act(), None);
        assert_eq!(s.hand().board(), deal.board);
        assert_eq!(s.hand().rake_chips(), 160); // 5% of eight 400-tick calls
        check_settlement(&s, &deal);
    }

    #[test]
    fn preflop_foldout_refunds_uncalled_raise_without_rake() {
        let deal = Deal::random(&mut sha_cards::Rng::new(29));
        let mut s = State::from_deal(&GameConfig::default(), &deal);
        s.apply(Action::RaiseTo(40_000));
        while !s.is_terminal() {
            s.apply(Action::Fold);
        }
        let expected = [-100, -200, -400, 700, 0, 0, 0, 0];
        assert_eq!(s.payoffs(&deal), expected);
        assert_eq!(s.hand().rake_chips(), 0);
        check_settlement(&s, &deal);
    }

    #[test]
    fn showdown_refunds_uncalled_excess_before_raking_matched_pot() {
        let mut cfg = GameConfig::default();
        cfg.stacks[4] = 1000;
        let deal = Deal::random(&mut sha_cards::Rng::new(45));
        let mut s = State::from_deal(&cfg, &deal);
        s.apply(Action::RaiseTo(40_000));
        s.apply(Action::CheckCall);
        while !s.is_terminal() {
            s.apply(Action::Fold);
        }
        assert_eq!(s.hand().rake_chips(), 135); // (1000+1000+700) * 5%
        assert!(s.payoffs(&deal)[3] >= -1000);
        check_settlement(&s, &deal);
    }

    #[test]
    fn unequal_allins_settle_sidepots_with_single_capped_rake() {
        let mut cfg = GameConfig::default();
        cfg.stacks = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000];
        let deal = Deal::random(&mut sha_cards::Rng::new(24));
        let mut s = State::from_deal(&cfg, &deal);
        while !s.is_terminal() {
            let action = s
                .hand()
                .raise_bounds()
                .map_or(Action::CheckCall, |(_, max)| Action::RaiseTo(max));
            s.apply(action);
        }
        assert_eq!(s.hand().rake_chips(), 1000);
        for p in 0..8 {
            assert!(s.payoffs(&deal)[p] >= -(cfg.stacks[p] as i64));
        }
        check_settlement(&s, &deal);
    }

    #[test]
    fn tied_board_splits_identically_with_odd_tick_commitments() {
        let mut deal = Deal::random(&mut sha_cards::Rng::new(33));
        let board = [32, 36, 40, 44, 48]; // royal flush on board
        let other: Vec<_> = (0..52u8).filter(|c| !board.contains(c)).collect();
        deal.deck[..16].copy_from_slice(&other[..16]);
        deal.deck[16..21].copy_from_slice(&board);
        deal.deck[21..].copy_from_slice(&other[16..]);
        deal.holes = std::array::from_fn(|p| [deal.deck[2 * p], deal.deck[2 * p + 1]]);
        deal.board = board;
        let mut cfg = GameConfig::default();
        cfg.stacks = [1001, 2003, 3007, 4009, 5003, 6007, 7001, 8009];
        let mut s = State::from_deal(&cfg, &deal);
        while !s.is_terminal() {
            let a = s
                .hand()
                .raise_bounds()
                .map_or(Action::CheckCall, |(_, max)| Action::RaiseTo(max));
            s.apply(a);
        }
        check_settlement(&s, &deal);
    }

    #[test]
    fn random_legal_menus_and_external_ranks_match_production_settlement() {
        check_random_menu(&BetSizing::default());
    }

    #[test]
    fn formal_v4_random_legal_menus_and_external_ranks_match_production_settlement() {
        check_random_menu(&BetSizing::formal_v4());
    }

    #[test]
    fn formal_v5_random_legal_menus_and_external_ranks_match_production_settlement() {
        check_random_menu(&BetSizing::formal_v5());
    }

    fn check_random_menu(sizing: &BetSizing) {
        let mut rng = sha_cards::Rng::new(0x8324);
        for trial in 0..500 {
            let mut cfg = GameConfig::default();
            if trial % 2 == 0 {
                cfg.stacks = std::array::from_fn(|_| 1 + rng.below(60_000));
            }
            let deal = Deal::random(&mut rng);
            let mut real = State::from_deal(&cfg, &deal);
            let mut dummy = State::new(&cfg);
            let mut steps = 0;
            while !real.is_terminal() {
                let mut list = ActionList::new();
                abstract_actions(&real, sizing, &mut list);
                assert!(!list.is_empty());
                assert_eq!(
                    list.as_slice()
                        .iter()
                        .filter(|&&a| a == Action::Fold)
                        .count(),
                    usize::from(!real.hand().can_check())
                );
                assert_eq!(
                    list.as_slice()
                        .iter()
                        .filter(|&&a| a == Action::CheckCall)
                        .count(),
                    1
                );
                let raises: Vec<_> = list
                    .as_slice()
                    .iter()
                    .filter_map(|a| {
                        if let Action::RaiseTo(t) = a {
                            Some(*t)
                        } else {
                            None
                        }
                    })
                    .collect();
                assert!(raises.windows(2).all(|w| w[0] < w[1]));
                for &t in &raises {
                    let (min, max) = real.hand().raise_bounds().unwrap();
                    assert!((min..=max).contains(&t));
                }
                if let Some(last) = raises.last() {
                    assert_eq!(*last, real.hand().raise_bounds().unwrap().1);
                }
                let a = list.get(rng.below(list.len() as u32) as usize);
                assert_eq!(real.apply(a), dummy.apply(a));
                steps += 1;
                assert!(steps < 200);
            }
            check_settlement(&real, &deal);
            assert_eq!(dummy.payoffs(&deal), real.payoffs(&deal));
        }
    }

    #[test]
    fn default_menu_normalizes_sizes_and_respects_configured_raise_caps() {
        let mut s = State::new(&GameConfig::default());
        let mut list = ActionList::new();
        let sizing = BetSizing::default();
        abstract_actions(&s, &sizing, &mut list);
        assert_eq!(
            list.as_slice(),
            &[
                Action::Fold,
                Action::CheckCall,
                Action::RaiseTo(800),
                Action::RaiseTo(1200),
                Action::RaiseTo(40_000)
            ]
        );
        for _ in 0..3 {
            let (min, _) = s.hand().raise_bounds().unwrap();
            s.apply(Action::RaiseTo(min));
        }
        abstract_actions(&s, &sizing, &mut list);
        assert_eq!(list.as_slice(), &[Action::Fold, Action::CheckCall]);
    }

    #[test]
    fn validates_units_but_allows_variable_effective_depth_and_serializes() {
        let mut cfg = GameConfig::default();
        cfg.stacks = [100, 500, 1000, 2000, 40_000, 80_000, 100_000, 200_000];
        assert!(cfg.validate().is_ok());
        let restored: GameConfig =
            serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(restored.stacks, cfg.stacks);
        cfg.bb = 100;
        assert!(cfg.validate().is_err());
        cfg.bb = 200;
        cfg.players = 6;
        assert!(cfg.validate().is_err());
        cfg.players = 8;
        cfg.stacks[7] = 0;
        assert!(cfg.validate().is_err());
    }
}
