//! Count a strict subset of the production action tree. Never train or load a policy.
use std::{collections::BTreeMap, env, error::Error, fs::File};
use serde_json::{json, Value};
use zoom8_mccfr::{
    game::{abstract_actions, Action, ActionList, BetSizing, GameConfig, State},
    mixed,
};

const SEATS: usize = 8;
type Frontier = BTreeMap<(usize,u32,u32), (State, u64)>;

fn menu(state: &State, sizing: &BetSizing) -> ActionList {
    let mut actions = ActionList::new();
    abstract_actions(state, sizing, &mut actions);
    actions
}

// At a street boundary all survivors have matched contributions. Voluntary
// increases in the restricted early tree must be strictly affordable for
// EVERY seat in the original layout. Among these actions only, rotating or
// deleting folded seats (keeping the cyclic order of survivors) is a tree
// isomorphism: current pot, survivor count and common commitment determine
// all prices and options below this floor. Folded players are not charged
// again. The engine resets every survivor's acted flag and the raise controls.
fn count_street(
    state: &State, sizing: &BetSizing, start_street: usize, min_stack: u32,
    max_raises: u8, min_live:usize, weight: u64, next: &mut Frontier, decisions:&mut u64,
) {
    let hand = state.hand();
    if state.street().idx() != start_street {
        let paid = hand.hand_commit(hand.to_act());
        assert_eq!(hand.n_raises(), 0);
        assert_eq!(hand.current_bet(), 0);
        for p in 0..SEATS {
            if hand.folded(p) {continue;}
            assert_eq!(hand.hand_commit(p), paid);
            assert_eq!(hand.street_commit(p), 0);
            assert!(!hand.all_in(p));
        }
        let entry = next.entry((hand.live_count(),hand.pot(),paid)).or_insert_with(|| (state.clone(), 0));
        entry.1 = entry.1.checked_add(weight).unwrap();
        return;
    }
    let actor = hand.to_act();
    let previous_paid = hand.hand_commit(actor) - hand.street_commit(actor);
    let actions=menu(state,sizing);
    assert!(actions.len()>=2);
    // An extra disjoint family: take the current actor's maximum increase,
    // then let each remaining live player independently stay or leave, up to
    // the last response. This increase is never traversed below, since even
    // the shortest starting stack is at or below the actor's all-in. A raise
    // exceeded all previous commitments; every opponent owes a positive
    // amount and remains eligible for both responses until they act.
    let maximum=hand.raise_bounds().unwrap().1;
    assert!(previous_paid+maximum>=min_stack && maximum>hand.current_bet());
    assert!(actions.as_slice().contains(&Action::RaiseTo(maximum)));
    let disjoint_decisions=1u64<<(hand.live_count()-1);
    *decisions=decisions.checked_add(weight.checked_mul(disjoint_decisions).unwrap()).unwrap();
    for &action in actions.as_slice() {
        match action {
            Action::Fold if hand.live_count() <= min_live => continue,
            Action::RaiseTo(x) if hand.n_raises() >= max_raises || previous_paid+x >= min_stack => continue,
            _ => (),
        }
        let mut child = state.clone();
        child.apply(action);
        assert!(!child.is_terminal());
        count_street(&child, sizing, start_street, min_stack, max_raises, min_live, weight, next,decisions);
    }
}

fn checked_child(state: &State, sizing: &BetSizing, action: Action) -> State {
    assert!(menu(state,sizing).as_slice().contains(&action));
    let mut child = state.clone();
    child.apply(action);
    child
}

// Independent brute-force count using only the production menu and child
// transitions; no combinatorial formula or coalescing. All three families
// include the decision leading into the next branch.
fn enumerate_river(state:&State,sizing:&BetSizing,common_remaining:u32,phase:u8)->u64 {
    if state.is_terminal() {return 0;}
    let h=state.hand();
    let legal=menu(state,sizing);
    assert!(legal.len()>=2);
    let mut nodes=1u64;
    for &action in legal.as_slice() {
        let next_phase=match action {
            Action::CheckCall|Action::Fold => phase,
            Action::RaiseTo(_) if phase==3 => continue,
            Action::RaiseTo(x) if Some(x)==h.raise_bounds().map(|(_,max)|max) => 3,
            Action::RaiseTo(x) if phase<2 && x<common_remaining => phase+1,
            Action::RaiseTo(_) => continue,
        };
        let mut child=state.clone();
        child.apply(action);
        nodes+=enumerate_river(&child,sizing,common_remaining,next_phase);
    }
    nodes
}

// Verify the counted last-street prefix family against the real engine (all
// siblings, not random samples). Count every responder decision.
fn binary_decisions(state: &State, sizing: &BetSizing, remaining: u32) -> u64 {
    assert!(!state.is_terminal());
    let legal = menu(state,sizing);
    assert!(legal.as_slice().contains(&Action::CheckCall));
    assert!(legal.as_slice().contains(&Action::Fold));
    if remaining == 1 { return 1; }
    1+[Action::CheckCall, Action::Fold].iter().map(|&a| {
        binary_decisions(&checked_child(state,sizing,a), sizing, remaining-1)
    }).sum::<u64>()
}

fn verify_reraises(state: &State, sizing: &BetSizing, unused: u32) -> u64 {
    let h=state.hand();
    let shove=h.raise_bounds().unwrap().1;
    let raised = checked_child(state, sizing, Action::RaiseTo(shove));
    let after = binary_decisions(&raised,sizing,h.live_count() as u32-1);
    if unused==1 { return after; }
    after + [Action::CheckCall,Action::Fold].iter().map(|&a| {
        verify_reraises(&checked_child(state,sizing,a),sizing,unused-1)
    }).sum::<u64>()
}

fn binom(n:u32,k:u32)->u64 {
    (0..k).fold(1,|a,i|a*u64::from(n-i)/u64::from(i+1))
}

fn shove_suffixes(n:u32)->u64 {
    (0..n-1).map(|j|(0..=j).map(|f|binom(j,f)*((1<<(n-f-1))-1)).sum::<u64>()).sum()
}

fn river(state:&State,sizing:&BetSizing, min_stack:u32, verify:bool)->u64 {
    // j people may respond to a non-all-in opening before the next person
    // shoves. If f of j folded, n-f-1 responders remain after the shove and
    // the last responder must still choose between at least two legal actions.
    let n = state.hand().live_count() as u32;
    let reraises=shove_suffixes(n);
    let min_remaining=min_stack-state.hand().hand_commit(state.hand().to_act());
    let mut s=state.clone();
    // Before any wager, each of the n possible leading checks leaves a
    // different open decision (including zero checks / the street root).
    let mut count=u64::from(n);
    for _ in 0..n {
        for &a in menu(&s,sizing).as_slice() {
            let Action::RaiseTo(amount)=a else {continue;};
            let all_in = s.hand().stack(s.hand().to_act());
            if amount>=min_remaining && amount!=all_in {continue;}
            // One opening, then all unraised responses, through the last decision.
            let direct=(1<<(n-1))-1;
            count+=direct;
            if verify {
                assert_eq!(binary_decisions(&checked_child(&s,sizing,a),sizing,n-1),direct);
            }
            if amount < min_remaining {
                count+=reraises;
                if verify {
                    assert_eq!(verify_reraises(&checked_child(&s,sizing,a),sizing,n-1),reraises);
                }
                // j responses before a full ordinary second aggression. Use
                // only the two public percentages native V7 actually emits,
                // and never a value which could clip to a player's all-in.
                for j in 0..n-1 {
                    for f in 0..=j {
                        let called_pot=s.hand().pot()+(j-f+2)*amount;
                        let upper=amount+called_pot;
                        let lower=(amount+called_pot.div_ceil(2)).max(2*amount);
                        let upper=upper.max(2*amount);
                        let sizes=u64::from(lower<min_remaining)
                            +u64::from(upper!=lower && upper<min_remaining);
                        let survivors=n-f;
                        count+=binom(j,f)*sizes*(((1<<(survivors-1))-1)+shove_suffixes(survivors));
                        if verify && sizes>0 && j==0 {
                            let open=checked_child(&s,sizing,a);
                            let reraise=checked_child(&open,sizing,Action::RaiseTo(lower));
                            assert_eq!(binary_decisions(&reraise,sizing,survivors-1),(1<<(survivors-1))-1);
                            assert_eq!(verify_reraises(&reraise,sizing,survivors-1),shove_suffixes(survivors));
                        }
                    }
                }
            }
        }
        s=checked_child(&s,sizing,Action::CheckCall);
    }
    if verify {
        assert_eq!(enumerate_river(state,sizing,min_remaining,0),count);
    }
    count
}

fn main()->Result<(),Box<dyn Error>> {
    let args=env::args().skip(1).collect::<Vec<_>>();
    if args.len()!=2 {return Err("usage: v7-route-capacity TRAINING_CONFIG OUTPUT_JSON".into());}
    let config:Value=serde_json::from_reader(File::open(&args[0])?)?;
    assert_eq!(config["format"],mixed::FORMAT_V7);
    let game:GameConfig=serde_json::from_value(config["game"].clone())?;
    let sizing:BetSizing=serde_json::from_value(config["sizing"].clone())?;
    assert_eq!(Some(sizing.clone()),mixed::formal_sizing(mixed::FORMAT_V7));
    // A single actual layout suffices to disprove capacity for all layouts.
    let seed=11u64;
    let iteration=(0..100_000).max_by_key(|&i|*mixed::sample_stacks(seed,i).iter().min().unwrap()).unwrap();
    let stacks=mixed::sample_stacks(seed,iteration);
    let min_stack=*stacks.iter().min().unwrap();
    let mut current=BTreeMap::from([((0,0,0),(mixed::root(&game,seed,iteration),1))]);
    let mut layers=Vec::new();
    let mut early=[0u64;3];
    let limits=[3,3,3];
    for (street,limit) in limits.into_iter().enumerate() {
        let mut next=Frontier::new();
        for (i,(state,weight)) in current.values().enumerate() {
            if [0,current.len()/2,current.len()-1].contains(&i) {
                let h=state.hand();
                let max=h.raise_bounds().unwrap().1;
                let raised=checked_child(state,&sizing,Action::RaiseTo(max));
                let n=h.live_count() as u32;
                assert_eq!(binary_decisions(&raised,&sizing,n-1),(1<<(n-1))-1);
            }
            let min_live=2;
            count_street(state,&sizing,street,min_stack,limit,min_live,*weight,&mut next,&mut early[street]);
        }
        let paths:u64=next.values().map(|(_,n)|n).sum();
        let geometries=next.len();
        const LIMIT:usize=200000;
        let mut ranked:Vec<_>=next.into_iter().collect();
        // Truncation removes entire prefix families; it can only LOWER the
        // bound. Stable tie break by the full boundary key.
        ranked.sort_unstable_by_key(|(key,(_,w))|(std::cmp::Reverse(*w),*key));
        ranked.truncate(LIMIT);
        current=ranked.into_iter().collect();
        let retained:u64=current.values().map(|(_,n)|n).sum();
        layers.push(json!({"street":street,"successor_geometries":geometries,"distinct_prefixes":paths,"retained_geometries":current.len(),"retained_prefixes":retained,"decision_routes":early[street]}));
        eprintln!("street {street}: {paths} prefixes, {geometries} geometries, retained {retained}");
    }
    // The highest-multiplicity cutoff may discard inexpensive all-survivor
    // paths. Check one separately; it is not added to the reported count.
    let mut all_live=mixed::root(&game,seed,iteration);
    while all_live.street().idx()!=3 {
        all_live=checked_child(&all_live,&sizing,Action::CheckCall);
    }
    let all_live_witness=river(&all_live,&sizing,min_stack,true);
    let max_live=current.keys().next_back().unwrap().0;
    let max_live_low=current.keys().position(|key|key.0==max_live).unwrap();
    let mut check_indices=vec![0,current.len()/2,current.len()-1,max_live_low];
    check_indices.sort_unstable();
    check_indices.dedup();
    let mut routes=0u64;
    for (i,(state,weight)) in current.values().enumerate() {
        let suffixes=river(state,&sizing,min_stack,check_indices.contains(&i));
        routes=routes.checked_add(weight.checked_mul(suffixes).unwrap()).unwrap();
    }
    let river_routes=routes;
    routes+=early.iter().sum::<u64>();
    let out=json!({"kind":"reachable ordered pre-decision route subset; excludes all other nodes",
        "seed":seed,"root_iteration_zero_based":iteration,"source_root_stacks_ticks":stacks,
        "max_raises_early_streets":limits,"frontiers":layers,"river_geometries_with_full_engine_suffix_checks":check_indices.len()+1,
        "independent_all_live_river_subtree_nodes_excluded_from_total":all_live_witness,
        "routes_lower_bound":routes,"river_routes_lower_bound":river_routes,"minimum_actions_at_each_counted_route":2});
    serde_json::to_writer_pretty(File::create(&args[1])?,&out)?;
    println!("route lower bound {routes}");
    Ok(())
}
