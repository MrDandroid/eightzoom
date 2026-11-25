//! Visible-only imperfect-recall experiment. Public action history is discarded after preflop.
//! Monetary quantities use powers-of-two bands; exact monetary values and earlier actions
//! are intentionally lost. No perfect-recall CFR convergence claim applies.
use crate::game::{
    abstract_actions, Action, ActionList, BetSizing, HistKey, State, Street, MAX_ACTIONS,
};
use serde::{Deserialize, Serialize};
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InformationMode {
    #[default]
    Legacy,
    PublicStateV1,
}
impl InformationMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::PublicStateV1 => "public_state_v1",
        }
    }
}
/// Serializable collision/audit witness; cards are supplied separately by the unchanged bucketer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicStateWitness {
    pub street: u8,
    pub actor: u8,
    pub button: u8,
    pub folded: u8,
    pub all_in: u8,
    pub raise_rights: u8,
    pub raises: u8,
    pub pot_bb: u8,
    pub price_pot: u8,
    pub effective_spr: u8,
    pub current_bet_pot: u8,
    pub min_raise_pot: u8,
    pub stacks_pot: [u8; 8],
    pub street_commit_pot: [u8; 8],
    pub hand_commit_pot: [u8; 8],
    /// Per seat: matched current bet, positive street commitment, price >= remaining stack.
    pub seat_relations: [u8; 8],
    pub n_actions: u8,
    /// Fold=1, call/check=2. Raises encode origins: minimum=4, fraction0=8,
    /// fraction1=16, maximum/all-in=32. Clamped aliases retain every origin.
    pub menu_schema: [u8; MAX_ACTIONS],
    pub sizing: BetSizing,
}
/// Zero is separate. Positive x/den bands: (0,1/16),[1/16,1/8),...,[16,32),[32,infinity).
fn ratio_band(x: u32, den: u32) -> u8 {
    if x == 0 {
        return 0;
    }
    let x = u64::from(x) * 16;
    let den = u64::from(den.max(1));
    let mut edge = den;
    for band in 1..=10 {
        if x < edge {
            return band;
        }
        edge *= 2;
    }
    11
}
pub fn witness(state: &State, sizing: &BetSizing) -> PublicStateWitness {
    assert!(
        !state.is_terminal(),
        "public-state key requires a decision state"
    );
    assert!(
        sizing.fractions.iter().all(|f| f[1] > 0),
        "positive sizing denominator required"
    );
    let h = state.hand();
    let actor = h.to_act();
    let pot = h.pot().max(1);
    let effective = (0..8)
        .filter(|&p| p != actor && !h.folded(p))
        .map(|p| h.stack(p))
        .max()
        .unwrap_or(0)
        .min(h.stack(actor));
    let mut list = ActionList::new();
    abstract_actions(state, sizing, &mut list);
    let mut schema = [0; MAX_ACTIONS];
    for (i, &a) in list.as_slice().iter().enumerate() {
        schema[i] = match a {
            Action::Fold => 1,
            Action::CheckCall => 2,
            Action::RaiseTo(to) => {
                let (min, max) = h.raise_bounds().unwrap();
                let mut tag = if to == min { 4 } else { 0 };
                if to == max {
                    tag |= 32;
                }
                let called = u64::from(h.pot()) + u64::from(h.to_call().min(h.stack(actor)));
                for (j, [num, den]) in sizing.fractions.iter().copied().enumerate() {
                    let raw = u64::from(h.current_bet()) + called * u64::from(num) / u64::from(den);
                    if raw.clamp(u64::from(min), u64::from(max)) == u64::from(to) {
                        tag |= 8 << j;
                    }
                }
                tag
            }
        };
    }
    let mask = |f: fn(&crate::engine::Hand, usize) -> bool| {
        (0..8).fold(0, |a, p| a | ((f(h, p) as u8) << p))
    };
    PublicStateWitness {
        street: state.street().idx() as u8,
        actor: actor as u8,
        button: h.button() as u8,
        folded: mask(crate::engine::Hand::folded),
        all_in: mask(crate::engine::Hand::all_in),
        raise_rights: h.raise_rights_mask(),
        raises: h.n_raises(),
        pot_bb: ratio_band(h.pot(), h.big_blind()),
        price_pot: ratio_band(h.to_call(), pot),
        effective_spr: ratio_band(effective, pot),
        current_bet_pot: ratio_band(h.current_bet(), pot),
        min_raise_pot: ratio_band(
            h.raise_bounds()
                .map_or(0, |(lo, _)| lo.saturating_sub(h.current_bet())),
            pot,
        ),
        stacks_pot: std::array::from_fn(|p| ratio_band(h.stack(p), pot)),
        street_commit_pot: std::array::from_fn(|p| ratio_band(h.street_commit(p), pot)),
        hand_commit_pot: std::array::from_fn(|p| ratio_band(h.hand_commit(p), pot)),
        seat_relations: std::array::from_fn(|p| {
            u8::from(h.street_commit(p) == h.current_bet())
                | (u8::from(h.street_commit(p) > 0) << 1)
                | (u8::from(h.current_bet().saturating_sub(h.street_commit(p)) >= h.stack(p)) << 2)
        }),
        n_actions: list.len() as u8,
        menu_schema: schema,
        sizing: sizing.clone(),
    }
}
impl PublicStateWitness {
    /// Fixed endian independent encoding, no platform/hash-map/serde dependency in key identity.
    pub fn key(&self) -> u64 {
        let mut hash = 0xcbf29ce484222325u64;
        let mut add = |v: u8| {
            hash ^= u64::from(v);
            hash = hash.wrapping_mul(0x100000001b3);
        };
        for &b in b"zoom8-public-state-v1" {
            add(b);
        }
        for b in [
            self.street,
            self.actor,
            self.button,
            self.folded,
            self.all_in,
            self.raise_rights,
            self.raises,
            self.pot_bb,
            self.price_pot,
            self.effective_spr,
            self.current_bet_pot,
            self.min_raise_pot,
            self.n_actions,
        ] {
            add(b);
        }
        for &b in self
            .stacks_pot
            .iter()
            .chain(&self.street_commit_pot)
            .chain(&self.hand_commit_pot)
            .chain(&self.seat_relations)
            .chain(&self.menu_schema)
        {
            add(b);
        }
        for n in self
            .sizing
            .preflop_open_bb
            .iter()
            .chain(self.sizing.fractions.iter().flatten())
        {
            for b in n.to_le_bytes() {
                add(b);
            }
        }
        for b in self.sizing.max_raises {
            add(b);
        }
        hash
    }
}
pub fn history_key(
    mode: InformationMode,
    state: &State,
    hist: &HistKey,
    sizing: &BetSizing,
) -> u64 {
    if mode == InformationMode::Legacy || state.street() == Street::Preflop {
        hist.key()
    } else {
        witness(state, sizing).key()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{Action, GameConfig};
    #[test]
    fn postflop_drops_history_while_legacy_and_preflop_remain_exact() {
        let mut s = State::new(&GameConfig::default());
        let a = HistKey::new().pushed(1);
        let b = HistKey::new().pushed(2);
        let z = BetSizing::default();
        assert_ne!(
            history_key(InformationMode::PublicStateV1, &s, &a, &z),
            history_key(InformationMode::PublicStateV1, &s, &b, &z)
        );
        for _ in 0..8 {
            s.apply(Action::CheckCall);
        }
        assert_eq!(history_key(InformationMode::Legacy, &s, &a, &z), a.key());
        assert_eq!(
            history_key(InformationMode::PublicStateV1, &s, &a, &z),
            history_key(InformationMode::PublicStateV1, &s, &b, &z)
        );
    }
}

#[cfg(test)]
mod audit_tests {
    use super::*;
    use crate::game::{Deal, GameConfig};
    fn flop(mut s: State) -> State {
        for _ in 0..8 {
            s.apply(Action::CheckCall);
        }
        s
    }
    #[test]
    fn two_actual_preflop_histories_merge_at_same_flop_geometry() {
        let z = BetSizing::default();
        let mut a = State::new(&GameConfig::default());
        let mut b = a.clone();
        let mut ha = HistKey::new();
        let mut hb = HistKey::new();
        for (s, h, opener) in [(&mut a, &mut ha, 3), (&mut b, &mut hb, 4)] {
            while s.street() == Street::Preflop {
                let mut list = ActionList::new();
                abstract_actions(s, &z, &mut list);
                let action = if s.to_act() == Some(opener) && s.hand().n_raises() == 0 {
                    Action::RaiseTo(800)
                } else {
                    Action::CheckCall
                };
                let index = list.as_slice().iter().position(|&x| x == action).unwrap();
                s.apply(action);
                *h = h.pushed(index);
            }
        }
        assert_ne!(ha.key(), hb.key());
        assert_eq!(a.hand().pot(), 6400);
        assert_eq!(b.hand().pot(), 6400);
        assert_eq!(witness(&a, &z), witness(&b, &z));
        assert_eq!(
            history_key(InformationMode::PublicStateV1, &a, &ha, &z),
            history_key(InformationMode::PublicStateV1, &b, &hb, &z)
        );
    }
    #[test]
    fn ignores_all_cards_and_retains_street_actor_status_price_and_spr() {
        let cfg = GameConfig::default();
        let z = BetSizing::default();
        let da = Deal::random(&mut sha_cards::Rng::new(77));
        let db = Deal::random(&mut sha_cards::Rng::new(88));
        let a = flop(State::from_deal(&cfg, &da));
        let b = flop(State::from_deal(&cfg, &db));
        assert_eq!(
            witness(&a, &z),
            witness(&b, &z),
            "public key has no card inputs; own real200 bucket remains separate"
        );
        let base = witness(&a, &z);
        assert_eq!(base.actor, 0);
        assert_eq!(base.button, 7);
        assert_eq!(base.price_pot, 0);
        assert_eq!(base.n_actions, 4);
        let mut checked = a.clone();
        checked.apply(Action::CheckCall);
        assert_ne!(base.key(), witness(&checked, &z).key());
        let mut priced = a.clone();
        priced.apply(Action::RaiseTo(1600));
        let price = witness(&priced, &z);
        assert!(price.price_pot > 0);
        assert_ne!(base.key(), price.key());
        priced.apply(Action::Fold);
        assert_ne!(price.folded, witness(&priced, &z).folded);
        let mut turn = a.clone();
        for _ in 0..8 {
            turn.apply(Action::CheckCall);
        }
        assert_ne!(base.key(), witness(&turn, &z).key());
        let mut short = cfg.clone();
        short.stacks = [8000; 8];
        assert_ne!(
            base.effective_spr,
            witness(&flop(State::new(&short)), &z).effective_spr
        );
        let mut no_raise = z.clone();
        no_raise.max_raises[1] = 0;
        assert_ne!(base.key(), witness(&a, &no_raise).key());
    }
    #[test]
    fn deterministic_serialization_bands_and_decision_boundaries() {
        assert_eq!(
            (
                ratio_band(0, 16),
                ratio_band(1, 16),
                ratio_band(2, 16),
                ratio_band(16, 16),
                ratio_band(32, 16)
            ),
            (0, 2, 3, 6, 7)
        );
        assert_eq!(ratio_band(u32::MAX, 1), 11);
        let s = flop(State::new(&GameConfig::default()));
        let w = witness(&s, &BetSizing::default());
        let restored: PublicStateWitness =
            serde_json::from_str(&serde_json::to_string(&w).unwrap()).unwrap();
        assert_eq!(restored.key(), w.key());
        let mut terminal = s;
        while !terminal.is_terminal() {
            terminal.apply(Action::CheckCall);
        }
        assert!(std::panic::catch_unwind(|| witness(&terminal, &BetSizing::default())).is_err());
        let mut invalid = BetSizing::default();
        invalid.fractions[0][1] = 0;
        assert!(std::panic::catch_unwind(|| witness(
            &flop(State::new(&GameConfig::default())),
            &invalid
        ))
        .is_err());
    }
    #[test]
    fn shared_keys_have_same_witness_and_ordered_action_semantics_on_random_paths() {
        let z = BetSizing::default();
        let mut rng = sha_cards::Rng::new(0x8ab71);
        let mut seen = std::collections::HashMap::new();
        let mut merges = 0;
        for _ in 0..1500 {
            let mut s = State::new(&GameConfig::default());
            let mut h = HistKey::new();
            while !s.is_terminal() {
                let mut actions = ActionList::new();
                abstract_actions(&s, &z, &mut actions);
                if s.street() != Street::Preflop {
                    let w = witness(&s, &z);
                    assert_eq!(w.n_actions as usize, actions.len());
                    for (i, a) in actions.as_slice().iter().enumerate() {
                        match a {
                            Action::Fold => assert_eq!(w.menu_schema[i], 1),
                            Action::CheckCall => assert_eq!(w.menu_schema[i], 2),
                            Action::RaiseTo(_) => assert_ne!(w.menu_schema[i] & 60, 0),
                        }
                    }
                    if let Some((old, old_hist)) = seen.insert(w.key(), (w.clone(), h.key())) {
                        assert_eq!(old, w, "64-bit hash collision");
                        if old_hist != h.key() {
                            merges += 1;
                        }
                    }
                }
                let index = rng.below(actions.len() as u32) as usize;
                s.apply(actions.get(index));
                h = h.pushed(index);
            }
        }
        assert!(
            merges > 0,
            "abstraction must actually discard cumulative action histories"
        );
    }
}
