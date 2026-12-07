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

