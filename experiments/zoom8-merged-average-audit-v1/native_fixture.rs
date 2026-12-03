// Appended by audit.py after the exact frozen trainer source in an isolated build directory.
pub fn audit_main() -> serde_json::Value {
    use crate::game::Action;
    use serde_json::json;
    struct Fixture { merge: bool }
    impl Bucketer for Fixture {
        fn history_key(&self, state:&State, h:&HistKey, sizing:&BetSizing) -> u64 {
            if self.merge { zoom8_mccfr::mixed::coarse_history_key(state,h,sizing) } else { h.key() }
        }
        fn bucket(&self, _street:Street, hole:[Card;2], _board:&[Card]) -> u32 {
            sha_cards::preflop_class(hole[0],hole[1]) as u32
        }
        fn n_buckets(&self, _street:Street) -> u32 { 169 }
    }
    fn menu(state:&State, sizing:&BetSizing) -> Vec<Action> {
        let mut list=ActionList::new();
        abstract_actions(state,sizing,&mut list);
        list.as_slice().to_vec()
    }
    fn advance(state:&State, h:HistKey, a:Action, sizing:&BetSizing) -> (State,HistKey) {
        let index=menu(state,sizing).iter().position(|x| *x==a).unwrap();
        let mut next=state.clone();
        next.apply(a);
        (next,h.pushed(index))
    }
    fn set_weights(store:&Store,slot:Slot,weights:&[i32]) {
        for (j,r) in store.regrets(slot).iter().enumerate() { r.store(*weights.get(j).unwrap_or(&0),Relaxed); }
    }
    fn deal_with(hero:[Card;2],villain:[Card;2]) -> Deal {
        let mut deck=[255u8;52];
        deck[0..2].copy_from_slice(&hero);
        deck[14..16].copy_from_slice(&villain);
        let available:Vec<u8>=(0..52).filter(|c|!hero.contains(c)&&!villain.contains(c)).collect();
        assert_eq!(available.len(),48);
        let mut it=available.into_iter();
        for card in &mut deck { if *card==255 {*card=it.next().unwrap();} }
        assert!(it.next().is_none());
        Deal{holes:std::array::from_fn(|p|[deck[2*p],deck[2*p+1]]),board:deck[16..21].try_into().unwrap(),deck}
    }
    let mut output=Vec::new();
    for (name,hero) in [("unmerged_control",[50,51]),("merged_support",[50,51]),
        ("blockers_aa",[50,51]),("blockers_77",[22,23]),("opponent_zero_unmerged",[50,51])] {
        let blockers=name.starts_with("blockers");
        let b=Fixture{merge:name!="unmerged_control"&&name!="opponent_zero_unmerged"};
        let game=GameConfig{cap_bb:10,..GameConfig::default()};
        let sizing=BetSizing::default();
        let t=Trainer::new(game.clone(),sizing.clone(),Schedule::paper(1),&b,16384,997);
        let (mut st,mut hist)=(State::new(&game),HistKey::new());
        for a in [Action::CheckCall,Action::Fold,Action::Fold,Action::CheckCall] {
            (st,hist)=advance(&st,hist,a,&sizing);
        }
        assert_eq!(st.to_act(),Some(7));
        let root_key=b.history_key(&st,&hist,&sizing);
        let root_menu=menu(&st,&sizing);
        let (folded,fh)=advance(&st,hist,Action::Fold,&sizing);
        let (limped,lh)=advance(&st,hist,Action::CheckCall,&sizing);
        let (raised,rh)=advance(&st,hist,root_menu[2],&sizing);
        assert_eq!(folded.to_act(),Some(0));
        assert_eq!(limped.to_act(),Some(0));
        assert_eq!(menu(&folded,&sizing),menu(&limped,&sizing));
        let target_key=b.history_key(&folded,&fh,&sizing);
        assert_ne!(root_key,target_key);
        assert_ne!(target_key,b.history_key(&raised,&rh,&sizing));
        assert_eq!(b.merge,target_key==b.history_key(&limped,&lh,&sizing));
        let target_menu=menu(&folded,&sizing);
        assert_eq!(&target_menu[..2], &[Action::Fold,Action::CheckCall]);
        let hero_b=b.bucket(Street::Preflop,hero,&[]);
        let target=t.store.try_infoset(target_key,hero_b,target_menu.len(),169,true).unwrap();
        let mut rng=Rng::new(997);
        let mut contexts=0u64;
        for k in 0..2 {
            set_weights(&t.store,target,if k==0 {&[1,0]} else {&[0,1]});
            for a in 0..52u8 {
                if hero.contains(&a) {continue;}
                for c in (a+1)..52u8 {
                    if hero.contains(&c) || (!blockers && [a,c]!=[0,1]) {continue;}
                    let d=deal_with(hero,[a,c]);
                    let mut buckets=[[0u32;4];8];
                    for p in 0..8 {buckets[p][0]=b.bucket(Street::Preflop,d.holes[p],&[]);}
                    let villain=t.store.try_infoset(root_key,buckets[7][0],root_menu.len(),169,true).unwrap();
                    let keep=a/4==12 || c/4==12;
                    let weights=match name {
                        "merged_support" if k==0 => [1,0,3],
                        "merged_support" => [1,1,0],
                        "opponent_zero_unmerged" if k==0 => [0,0,1],
                        _ if blockers && k==0 && !keep => [0,0,1],
                        _ => [1,0,0],
                    };
                    set_weights(&t.store,villain,&weights);
                    let ctx=Ctx{deal:d,buckets};
                    t.update_strategy(st.clone(),hist,&ctx,0,&mut rng);
                    contexts+=1;
                }
            }
        }
        let counts:Vec<_>=t.store.avg(target).iter().map(|r|r.load(Relaxed)).collect();
        assert!(counts.iter().skip(2).all(|&v|v==0));
        assert!(t.iterations.load(Relaxed)==0 && t.regret_updates.iter().all(|r|r.load(Relaxed)==0));
        output.push(json!({"name":name,"merge":b.merge,"hero_class":hero_b,"hero_cards":hero,
            "opponent_contexts":contexts,"native_fold_call_counts":counts[..2],
            "keys":{"opponent":root_key.to_string(),"fold_child":target_key.to_string(),
                    "limp_child":b.history_key(&limped,&lh,&sizing).to_string(),
                    "raise_child":b.history_key(&raised,&rh,&sizing).to_string()},
            "hero_menu":format!("{target_menu:?}"),"iterations":0,"regret_updates":0}));
    }
    json!(output)
}
