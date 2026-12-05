//! Mixed-depth public chance + imperfect-recall strategy key. Money is always in 0.01-chip ticks.
//! A separate chance stream leaves the native deal and traversal streams untouched.
use crate::game::{abstract_actions,Action,ActionList,BetSizing,GameConfig,HistKey,State,Street,MAX_ACTIONS,MAX_PLAYERS};
use crate::synthetic::mix;

pub const FORMAT:&str="zoom8-mixed-depth-v1";
pub const SAMPLER:&str="iid-seat-uniform-ticks-10000-60000-splitmix64-v1";
pub const REPRESENTATION:&str="public-position-short-mask-active-stakes-menu-v1";
pub const FORMAT_V2:&str="zoom8-mixed-depth-v2";
pub const FORMAT_V3:&str="zoom8-mixed-depth-v3";
pub const FORMAT_V4:&str="zoom8-mixed-depth-v4";
pub const FORMAT_V5:&str="zoom8-mixed-depth-v5";
pub const FORMAT_V6:&str="zoom8-mixed-depth-v6";
pub const FORMAT_V7:&str="zoom8-mixed-depth-v7";
pub const FORMAT_FIXED200:&str="zoom8-fixed-200bb-compact-v2";
pub const REPRESENTATION_V2:&str="coarse-position-price-effective-spr-menu-v2";
pub const REPRESENTATION_V3:&str="coarse-v2-postflop-eligible-call-price-5pct-v3";
pub const REPRESENTATION_V4:&str="coarse-eligible-call-price-5pct-formal-menu-v4";
pub const REPRESENTATION_V5:&str="coarse-eligible-call-price-5pct-pot-open-menu-v5";
pub const REPRESENTATION_V7:&str="v6-public-state-and-ordered-abstract-actions-v7";
pub fn formal_representation(format: &str) -> Option<&'static str> {
    match format {
        FORMAT_V4 => Some(REPRESENTATION_V4),
        FORMAT_V5 | FORMAT_V6 => Some(REPRESENTATION_V5),
        FORMAT_V7 => Some(REPRESENTATION_V7),
        _ => None,
    }
}
pub fn formal(format: &str) -> bool { formal_representation(format).is_some() }
/// All earlier mixed/fixed200 profiles used a 10-original-BB cap. V6 changes
/// only settlement; its V5 action slots and public information keys stay valid.
pub fn profile_rake_cap_bb(format: &str) -> u32 {
    if matches!(format, FORMAT_V6 | FORMAT_V7) { 5 } else { 10 }
}
pub fn formal_sizing(format: &str) -> Option<BetSizing> {
    match format {
        FORMAT_V4 => Some(BetSizing::formal_v4()),
        FORMAT_V5 | FORMAT_V6 | FORMAT_V7 => Some(BetSizing::formal_v5()),
        _ => None,
    }
}
pub fn supported(format:&str)->bool { matches!(format,FORMAT|FORMAT_V2|FORMAT_V3) || formal(format) }
pub const MIN_TICKS:u32=10_000;
pub const MAX_TICKS:u32=60_000;

/// Paired starting-depth experiment. The original V7 sampler is left intact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PilotStacks { Continuous, Five }

impl PilotStacks {
    pub fn id(self) -> &'static str {
        match self {
            Self::Continuous => "v7-paired-continuous-excluding-75-180-260bb-v1",
            Self::Five => "v7-paired-five-depths-50-100-150-220-300bb-v1",
        }
    }

    pub fn sample(self, seed: u64, iteration: u64) -> [u32; 8] {
        // Both arms map the same independent seat quantile. There are exactly
        // 49,998 allowed continuous values and 5 equally likely discrete depths.
        const POINTS: u64 = 49_998 * 5;
        let domain = mix(seed ^ 0x845137e9712ae035) ^ mix(iteration ^ 0x32c3d013398ee726);
        std::array::from_fn(|seat| {
            let mut stream = domain ^ mix((seat as u64) ^ 0xc02dc5457afe2219);
            loop {
                let draw = mix(stream);
                if draw >= POINTS.wrapping_neg() % POINTS {
                    return self.from_quantile(draw % POINTS);
                }
                stream = stream.wrapping_add(0x9e3779b97f4a7c15);
            }
        })
    }

    fn from_quantile(self, value: u64) -> u32 {
        match self {
            Self::Five => [10000, 20000, 30000, 44000, 60000][(value / 49998) as usize],
            Self::Continuous => {
                let mut ticks = MIN_TICKS + (value / 5) as u32;
                for skipped in [15000, 36000, 52000] {
                    if ticks >= skipped { ticks += 1; }
                }
                ticks
            }
        }
    }
}

pub fn pilot_deal_seed(seed: u64, iteration: u64, seat: usize, average: bool) -> u64 {
    mix(seed ^ 0x8763bdb353ad03ab ^ mix(iteration) ^ mix(0xcc27e850153f6011 ^ (2 * seat as u64 + u64::from(average))))
}

pub fn pilot_deck_fingerprint(seed: u64, deck: &[u8; 52]) -> u64 {
    deck.iter().fold(seed, |h, &c| (h ^ u64::from(c)).wrapping_mul(0x100000001b3))
}

#[cfg(test)]
#[test]
fn pilot_quantiles_give_exact_uniform_marginals_and_exclude_every_holdout() {
    let mut continuous_counts = vec![0u32; (MAX_TICKS - MIN_TICKS + 1) as usize];
    let mut tier_counts = std::collections::BTreeMap::new();
    for u in 0..249990 {
        let continuous = PilotStacks::Continuous.from_quantile(u);
        continuous_counts[(continuous - MIN_TICKS) as usize] += 1;
        *tier_counts.entry(PilotStacks::Five.from_quantile(u)).or_insert(0) += 1;
    }
    for (i, count) in continuous_counts.iter().enumerate() {
        let ticks = MIN_TICKS + i as u32;
        assert_eq!(*count, if [15000, 36000, 52000].contains(&ticks) { 0 } else { 5 });
    }
    assert_eq!(tier_counts.into_iter().collect::<Vec<_>>(),
               [(10000,49998),(20000,49998),(30000,49998),(44000,49998),(60000,49998)]);
}

/// Rejection removes the bias of reducing a 64-bit draw modulo the number of legal tick values.
/// Independent counter streams are keyed by (training seed, absolute iteration, seat).
pub fn sample_stacks(seed:u64,iteration:u64)->[u32;8] {
    let domain=mix(seed^0x845137e9712ae035)^mix(iteration^0x32c3d013398ee726);
    let span=u64::from(MAX_TICKS-MIN_TICKS+1);
    let reject=span.wrapping_neg()%span;
    std::array::from_fn(|seat| {
        let mut stream=domain ^ mix((seat as u64)^0xc02dc5457afe2219);
        loop {
            let v=mix(stream);
            if v>=reject {break MIN_TICKS+(v%span) as u32;}
            stream=stream.wrapping_add(0x9e3779b97f4a7c15);
        }
    })
}
pub fn root(game:&GameConfig,seed:u64,iteration:u64)->State {
    State::new(&GameConfig {stacks:sample_stacks(seed,iteration),..game.clone()})
}

/// Each byte identifies a legal action index and all its merged proposals. Check and paid
/// call, minimum-size clamps and all-in clamps are distinct even when menu lengths match.
pub fn menu_schema(state:&State,sizing:&BetSizing)->[u8;MAX_ACTIONS] {
    let mut list=ActionList::new();
    abstract_actions(state,sizing,&mut list);
    let mut schema=[0;MAX_ACTIONS];
    let h=state.hand();
    let open=state.street()==Street::Preflop && h.n_raises()==0;
    for (i,&act) in list.as_slice().iter().enumerate() {
        schema[i]=match act {
            Action::Fold=>1,
            Action::CheckCall if h.to_call()==0=>2,
            Action::CheckCall if h.to_call()>=h.stack(h.to_act())=>5,
            Action::CheckCall=>3,
            Action::RaiseTo(to)=>{
                let (lo,hi)=h.raise_bounds().unwrap();
                let mut tag=4 | if to==lo {8}else{0} | if to==hi {16}else{0};
                let called=u64::from(h.pot())+u64::from(h.to_call().min(h.stack(h.to_act())));
                for j in 0..2 {
                    let raw=if open {u64::from(sizing.preflop_open_bb[j])*u64::from(h.big_blind())}
                        else {let [num,den]=sizing.fractions[j];
                            u64::from(h.current_bet())+called*u64::from(num)/u64::from(den)};
                    if raw.clamp(u64::from(lo),u64::from(hi))==u64::from(to) {tag|=32<<j;}
                }
                tag
            }
        };
    }
    schema
}

/// The actor sees all stacks but shares a table with strategically similar configurations.
/// Preserve which remaining opponents are materially shorter (at/under half actor's
/// remaining stack), who is folded/all-in, who has matched the live bet, and raise rights.
/// Coarse SPR, price and contribution geometry summarise the rest. Exact earlier actions,
/// individual monetary amounts and fine side-pot differences are deliberately merged.
pub fn history_key(state:&State,_hist:&HistKey,sizing:&BetSizing)->u64 {
    let h=state.hand();
    let hero=h.to_act();
    let stack=h.stack(hero);
    let bb=h.big_blind();
    let pot=h.pot().max(1);
    let mut folded=0u8; let mut allin=0u8; let mut short=0u8; let mut matched_bet=0u8;
    let mut largest=0u32; let mut opponent_commit=0u32;
    for p in 0..8 {
        if h.folded(p) {folded|=1<<p;continue;}
        if h.all_in(p) {allin|=1<<p;}
        if p!=hero {
            largest=largest.max(h.stack(p));
            opponent_commit=opponent_commit.max(h.hand_commit(p));
            if u64::from(h.stack(p))*2<=u64::from(stack) {short|=1<<p;}
        }
        if h.current_bet()>0 && h.street_commit(p)==h.current_bet() {matched_bet|=1<<p;}
    }
    let band=|x:u32,cuts:&[u32]| cuts.partition_point(|&v|x>=v) as u8;
    let depth=band(stack.saturating_add(h.hand_commit(hero)), &[100*bb,175*bb,250*bb]);
    let pot_band=band(pot,&[8*bb,24*bb,64*bb,160*bb]);
    let spr=|s:u32|band(s.saturating_mul(2)/pot,&[1,2,4,8,16]);
    let price=band(h.to_call().min(stack).saturating_mul(100)/pot,&[1,15,35,65,110]);
    let committed=band(h.hand_commit(hero).saturating_mul(4)/pot,&[1,2,3]);
    let lead=h.hand_commit(hero).cmp(&opponent_commit) as i8;
    let mut hash=0x934dfb6437c258bf_u64;
    let schema=menu_schema(state,sizing);
    for byte in [state.street().idx() as u8,hero as u8,h.button() as u8,h.n_raises(),folded,
        allin,short,matched_bet,h.raise_rights_mask(),depth,pot_band,spr(stack.min(largest)),
        price,committed,lead as u8].into_iter().chain(schema) {
        hash=(hash^u64::from(byte)).wrapping_mul(0x100000001b3);
    }
    hash
}

/// A separate experimental key, deliberately pooling exact seat masks, earlier action
/// sequences, exact money and opponent stack permutations. All eight real stacks still
/// determine betting, eligibility, side pots, legal menu and the sampled terminal value.
pub fn coarse_history_key(state:&State,_hist:&HistKey,sizing:&BetSizing)->u64 {
    coarse_features(state).into_iter().chain(menu_schema(state,sizing)).fold(0x4190365d589cf037,
        |key,byte|(key^u64::from(byte)).wrapping_mul(0x100000001b3))
}

fn coarse_features(state: &State) -> [u8; 8] {
    let hand=state.hand();
    let hero=hand.to_act();
    let pre=state.street()==Street::Preflop;
    let first=(hand.button()+if pre {4}else{1})%8;
    let order=|seat| (seat+8-first)%8;
    let mut later=0usize;
    let mut largest=0u32;
    let mut any_allin=false;
    for p in 0..8 {
        if p==hero || hand.folded(p) {continue;}
        largest=largest.max(hand.stack(p));
        any_allin|=hand.all_in(p);
        if !hand.all_in(p) && order(p)>order(hero) {later+=1;}
    }
    let forced_blind=hero==(hand.button()+1)%8 || hero==(hand.button()+2)%8;
    let position=match later {0=>0,_ if pre && forced_blind=>1,1=>3,_=>2};
    let live=match hand.live_count() {2=>0,3|4=>1,_=>2};
    let stack=hand.stack(hero);
    let starting=stack+hand.hand_commit(hero);
    let bb=hand.big_blind();
    let depth=if !pre||starting<100*bb {0}else if starting<200*bb {1}else{2};
    let pot=u64::from(hand.pot());
    let effective=u64::from(stack.min(largest));
    let spr=if effective<=pot {0}else if effective<=4*pot {1}else{2};
    let cost=u64::from(hand.to_call().min(stack));
    let price=if cost==0 {0}else if 5*cost<=pot+cost {1}else if 3*cost<=pot+cost {2}else{3};
    let pressure=if pre {hand.n_raises().min(2)}else{0};
    [state.street().idx() as u8,live,position,depth,spr,price,u8::from(any_allin),pressure]
}

/// Refine postflop paid decisions by the gross pot odds a call buys at this instant.
/// Include folded players' contributions, but exclude chips beyond the caller's
/// maximum eligibility. Future betting and rake are handled by the rollout/settlement.
pub fn price_history_key(state:&State,hist:&HistKey,sizing:&BetSizing)->u64 {
    let base = coarse_history_key(state, hist, sizing);
    with_eligible_price(state, base)
}

/// V4 retains the V3 price and stack abstraction. The additional raise depth
/// and full (including clipped) action identities distinguish the wider menu.
pub fn history_key_v4(state: &State, _hist: &HistKey, sizing: &BetSizing) -> u64 {
    formal_history_key(state, sizing, 0x475ba5e8fc23a5d9)
}

/// The opening action slots use pot-relative amounts. Separate the frozen key
/// domains even when a V4 and V5 menu happen to have equal arity or roles.
pub fn history_key_v5(state: &State, _hist: &HistKey, sizing: &BetSizing) -> u64 {
    formal_history_key(state, sizing, 0x8b7c1641c2ef395b)
}

/// Keep the V6 public-state abstraction, and distinguish ordered public paths
/// within it. The private card bucket is still a separate native store index.
pub fn history_key_v7(state: &State, history: &HistKey, sizing: &BetSizing) -> u64 {
    let public = history_key_v5(state, history, sizing);
    mix(public ^ history.key().rotate_left(17) ^ 0x3a66_2644_ea8d_77b1)
}

/// Advance once, before applying the action, using the very menu the actor saw.
/// Different stacks can make the same slot mean a check, a call or a capped raise.
/// Only the abstract public action is retained; exact chip amounts are not added.
#[inline]
pub fn advance_menu_history(
    format: &str, state: &State, history: HistKey, menu: &ActionList, index: usize,
) -> HistKey {
    if format != FORMAT_V7 {
        return history.pushed(index);
    }
    let hand = state.hand();
    let position = (hand.to_act() + MAX_PLAYERS - hand.button()) % MAX_PLAYERS;
    let role = menu.role(index);
    assert!(role != 0, "V7 history requires the formal action menu");
    let token = (state.street().idx() << 27) | (position << 24) | (index << 16) | usize::from(role);
    history.pushed(token)
}

/// Replay a public action when the caller has its menu slot but no cached menu.
pub fn advance_history(
    format: &str, state: &State, history: HistKey, sizing: &BetSizing, index: usize,
) -> HistKey {
    if format != FORMAT_V7 {
        return history.pushed(index);
    }
    let mut menu = ActionList::new();
    abstract_actions(state, sizing, &mut menu);
    advance_menu_history(format, state, history, &menu, index)
}

fn formal_history_key(state: &State, sizing: &BetSizing, mut key: u64) -> u64 {
    let menu = sizing.formal_menu.as_ref().expect("formal key requires its betting menu");
    let mut add = |byte: u8| key = (key ^ u64::from(byte)).wrapping_mul(0x100000001b3);
    for byte in coarse_features(state) { add(byte); }
    add(state.hand().n_raises().min(sizing.max_raises[state.street().idx()]));
    crate::game::formal_actions(state, sizing, menu, |_action, role| {
        for byte in role.to_le_bytes() { add(byte); }
    });
    with_eligible_price(state, key)
}

fn with_eligible_price(state: &State, base: u64) -> u64 {
    let hand = state.hand();
    let actor = hand.to_act();
    let cost = hand.to_call().min(hand.stack(actor));
    if state.street() == Street::Preflop || cost == 0 { return base; }
    let ceiling = hand.hand_commit(actor) + cost;
    let prior_eligible: u64 = (0..8)
        .map(|seat| u64::from(hand.hand_commit(seat).min(ceiling)))
        .sum();
    let cost = u64::from(cost);
    let price_band = 20 * cost / (prior_eligible + cost);
    (base ^ price_band).wrapping_mul(0x100000001b3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{Action, BetSizing, GameConfig, HistKey, State};
    use std::collections::HashSet;

    fn state(depths:[u32;8])->State {
        State::new(&GameConfig {stacks:depths,cap_bb:10,..GameConfig::default()})
    }

    #[test]
    fn formal_v4_key_separates_equal_arity_menus_with_different_merged_proposals() {
        let cfg = BetSizing::formal_v4();
        let mut s = state([10_000;8]);
        s.apply(Action::RaiseTo(1200));
        // Both menus produce identical legal amounts with different merged origins.
        s.apply(Action::CheckCall);
        let mut m1 = cfg.clone();
        m1.formal_menu.as_mut().unwrap().preflop_three_bet_pct = [1, 2, 50];
        let mut m2 = cfg.clone();
        m2.formal_menu.as_mut().unwrap().preflop_three_bet_pct = [1, 50, 50];
        let mut a = ActionList::new();
        let mut b = ActionList::new();
        abstract_actions(&s, &m1, &mut a);
        abstract_actions(&s, &m2, &mut b);
        assert_eq!(a.as_slice(), b.as_slice());
        let hist = HistKey::new();
        assert_ne!(history_key_v4(&s, &hist, &m1), history_key_v4(&s, &hist, &m2));
        assert!(supported(FORMAT_V4));
        assert_ne!(history_key_v4(&s, &hist, &cfg), price_history_key(&s, &hist, &BetSizing::default()));
    }

    #[test]
    fn sample_is_reproducible_independent_per_seat_and_uses_the_tick_lattice() {
        let mut seen=[0u8;8];
        let mut near_edges=[false;2];
        for t in 0..10000 {
            let stacks=sample_stacks(11,t);
            assert_eq!(stacks,sample_stacks(11,t));
            assert_ne!(stacks,sample_stacks(22,t));
            assert!(stacks.iter().all(|x|(10000..=60000).contains(x)));
            for (seat,&v) in stacks.iter().enumerate() {
                seen[seat]|=if v<20000 {1}else if v<40000 {2}else{4};
                near_edges[0]|=v<10005; near_edges[1]|=v>59995;
            }
        }
        assert_eq!(seen,[7;8]);
        assert_eq!(near_edges,[true,true]);
        let a=sample_stacks(11,0);
        assert!(a.windows(2).all(|p|p[0]!=p[1]) && a.iter().any(|v|v%200!=0));
    }

    #[test]
    fn different_raw_layouts_share_but_an_individual_relevant_seat_can_change_policy_key() {
        let h=HistKey::new();
        let b=BetSizing::default();
        let mut depths=[42000;8];
        depths[3]=34000;
        let original=history_key(&state(depths),&h,&b);
        assert_eq!(original,history_key(&state(depths.map(|v|v+10)),&h,&b));
        let variants:HashSet<_>=(0..8).map(|seat|{
            let mut d=depths; d[seat]=10000;
            history_key(&state(d),&h,&b)
        }).collect();
        assert_eq!(variants.len(),8);
        assert!(!variants.contains(&original));
    }

    #[test]
    fn same_action_count_with_different_roles_or_clamps_is_separated() {
        let a=state([10000;8]);
        let mut b=a.clone();
        b.apply(Action::CheckCall);
        let regular=BetSizing::default();
        let mut alternate=regular.clone();
        alternate.preflop_open_bb=[5,6];
        assert_ne!(menu_schema(&a,&regular),menu_schema(&a,&alternate));
        assert_ne!(history_key(&a,&HistKey::new(),&regular),history_key(&a,&HistKey::new(),&alternate));
        assert_ne!(history_key(&a,&HistKey::new(),&regular),history_key(&b,&HistKey::new().pushed(1),&regular));
    }

    #[test]
    fn same_sampled_root_used_by_average_updates_and_all_eight_player_traversals() {
        use crate::trainer::{Bucketer, Schedule, Trainer};
        use crate::store::Store;
        use std::sync::atomic::Ordering::Relaxed;
        struct Probe([u32;8]);
        impl Bucketer for Probe {
            fn iteration_root(&self,g:&GameConfig,seed:u64,t:u64)->State {root(g,seed,t)}
            fn bucket(&self,_:Street,_:[u8;2],_:&[u8])->u32 {0}
            fn n_buckets(&self,_:Street)->u32 {1}
            fn history_key(&self,s:&State,h:&HistKey,z:&BetSizing)->u64 {
                let totals:[u32;8]=std::array::from_fn(|i|s.hand().stack(i)+s.hand().hand_commit(i));
                assert_eq!(totals,self.0);
                history_key(s,h,z)
            }
        }
        let game=GameConfig{cap_bb:10,..GameConfig::default()};
        let sizing=BetSizing{max_raises:[0;4],..BetSizing::default()};
        let mut sched=Schedule::paper(1);
        sched.strategy_interval=1; sched.avg_after=0;
        let probe=Probe(sample_stacks(31,9));
        let s=root(&game,31,9);
        let rh=history_key(&s,&HistKey::new(),&sizing);
        let table=Store::new(60000);
        let sl=table.infoset(rh,0,2,1,true);
        let trainer=Trainer::with_store(game,sizing,sched,&probe,table,31);
        trainer.iteration(9,&mut crate::sha_cards::Rng::new(8));
        assert_eq!(trainer.average_triggers.load(Relaxed),8);
        assert_eq!(trainer.iterations.load(Relaxed),1);
        assert!(trainer.store.avg(sl).iter().any(|c|c.load(Relaxed)>0));
        assert!(trainer.regret_updates[0].load(Relaxed)>0);
    }

    #[test]
    fn private_cards_and_future_board_are_absent_from_public_key() {
        use crate::game::Deal;
        use crate::sha_cards::Rng;
        let cfg=GameConfig{stacks:sample_stacks(7,5),cap_bb:10,..GameConfig::default()};
        let a=State::from_deal(&cfg,&Deal::random(&mut Rng::new(11)));
        let b=State::from_deal(&cfg,&Deal::random(&mut Rng::new(53)));
        assert_ne!(a.hand().hole(3),b.hand().hole(3));
        let keys=|s:&State|history_key(s,&HistKey::new(),&BetSizing::default());
        assert_eq!(keys(&a),keys(&b));
    }

    #[test]
    fn v2_pools_seat_permutations_v1_separates_and_keeps_meaningful_depth_boundaries() {
        let sizing=BetSizing::default();
        let h=HistKey::new();
        let mut depths=[57_345;8];
        depths[3]=31_217; depths[0]=11_123;
        let a=state(depths);
        depths.swap(0,4);
        let b=state(depths);
        assert_ne!(history_key(&a,&h,&sizing),history_key(&b,&h,&sizing));
        let reference=coarse_history_key(&a,&h,&sizing);
        assert_eq!(reference,coarse_history_key(&b,&h,&sizing));
        assert_ne!(reference,history_key(&a,&h,&sizing));
        depths[3]=18_999;
        assert_ne!(reference,coarse_history_key(&state(depths),&h,&sizing));
        depths[3]=41_105;
        assert_ne!(reference,coarse_history_key(&state(depths),&h,&sizing));
    }

    #[test]
    fn v2_distinguishes_legal_menu_roles_after_compaction() {
        let s=state([30_000;8]);
        let h=HistKey::new();
        let mut alt=BetSizing::default();
        alt.preflop_open_bb=[5,6];
        assert_ne!(coarse_history_key(&s,&h,&alt),coarse_history_key(&s,&h,&BetSizing::default()));
        let mut capped=BetSizing::default(); capped.max_raises=[0;4];
        assert_ne!(coarse_history_key(&s,&h,&capped),coarse_history_key(&s,&h,&alt));
        let mut flop=s;
        for _ in 0..8 {flop.apply(Action::CheckCall);}
        assert_eq!(flop.street(),Street::Flop);
        let check=coarse_history_key(&flop,&h,&alt);
        flop.apply(Action::RaiseTo(1200));
        assert_ne!(coarse_history_key(&flop,&h,&alt),check);
    }
}

#[cfg(test)]
#[path = "mixed_history_tests.rs"]
mod history_tests;
