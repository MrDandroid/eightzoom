//! Real-table wiring audit, not a bucket-quality or strategy-strength claim.
//! Independent: class partition, hash arithmetic, ordered menu, byte apportionment.
//! Shared: production Hand legality and Waugh canonical-index primitive below.
extern crate sha_cards as cards;
#[allow(dead_code)]
#[path = "../../../experiments/generated/sharingan-runtime-v1/upstream/engine/iso/src/lib.rs"]
mod canonical;

use std::{
    collections::BTreeSet,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::atomic::Ordering::Relaxed,
};
use zoom8_mccfr::sha_blueprint::compact::{compact_checkpoint, Compact, CompactOptions};
use zoom8_mccfr::{
    game::*,
    io,
    sha_abstraction::tables::BucketTables,
    snapshot,
    store::{self, Store},
};

fn reference_classes() -> Vec<([u8; 2], u32)> {
    let mut result = Vec::new();
    // Enumerate rank pairs rather than reusing the triangular class formula.
    let mut classes = Vec::new();
    for r in 0..13 {
        classes.push((r, r, false));
    }
    for suited in [true, false] {
        for hi in 1..13 {
            for lo in 0..hi {
                classes.push((hi, lo, suited));
            }
        }
    }
    for a in 0..52u8 {
        for b in a + 1..52 {
            let ra = a / 4;
            let rb = b / 4;
            let descriptor = (ra.max(rb), ra.min(rb), ra != rb && a % 4 == b % 4);
            result.push((
                [a, b],
                classes.iter().position(|&x| x == descriptor).unwrap() as u32,
            ));
        }
    }
    result
}

fn history_reference(actions: &[usize]) -> u64 {
    actions.iter().fold(0x243F6A8885A308D3u64, |h, &a| {
        let v = ((h << 23) | (h >> 41)) ^ (a as u64 + 1);
        let v = (u128::from(v) * 0x9E3779B97F4A7C15u128) as u64;
        v ^ (v >> 29)
    })
}
fn key_reference(h: u64, b: u32) -> u64 {
    let mul = |x: u64, y: u64| (u128::from(x) * u128::from(y)) as u64;
    let x = h ^ mul(u64::from(b) + 1, 0x9E3779B97F4A7C15);
    let x = mul(x ^ (x >> 30), 0xBF58476D1CE4E5B9);
    let x = mul(x ^ (x >> 27), 0x94D049BB133111EB);
    (x ^ (x >> 31)) | 1
}
fn menu_reference(state: &State, sizing: &BetSizing) -> Vec<Action> {
    let h = state.hand();
    let mut result = vec![];
    if h.to_call() != 0 {
        result.push(Action::Fold);
    }
    result.push(Action::CheckCall);
    if h.n_raises() < sizing.max_raises[state.street().idx()] {
        if let Some((lo, hi)) = h.raise_bounds() {
            let mut amounts = BTreeSet::new();
            amounts.insert(hi);
            let candidates: Vec<u64> = if state.street() == Street::Preflop && h.n_raises() == 0 {
                sizing
                    .preflop_open_bb
                    .iter()
                    .map(|&x| u64::from(x) * u64::from(h.big_blind()))
                    .collect()
            } else {
                let pot = u64::from(h.pot()) + u64::from(h.to_call().min(h.stack(h.to_act())));
                sizing
                    .fractions
                    .iter()
                    .map(|&[n, d]| u64::from(h.current_bet()) + pot * u64::from(n) / u64::from(d))
                    .collect()
            };
            for x in candidates {
                amounts.insert(x.max(u64::from(lo)).min(u64::from(hi)) as u32);
            }
            result.extend(amounts.into_iter().map(Action::RaiseTo));
        }
    }
    result
}
fn permute_hidden(deal: &Deal, actor: usize, visible: usize) -> Deal {
    let mut d = *deal;
    let slots: Vec<_> = (0..52)
        .filter(|&i| i != 2 * actor && i != 2 * actor + 1 && !(16..16 + visible).contains(&i))
        .collect();
    for (j, &i) in slots.iter().enumerate() {
        d.deck[i] = deal.deck[slots[(j + 1) % slots.len()]];
    }
    d.holes = std::array::from_fn(|p| [d.deck[2 * p], d.deck[2 * p + 1]]);
    d.board = d.deck[16..21].try_into().unwrap();
    d
}
fn quantized(weights: &[i32]) -> Vec<u8> {
    let total = weights.iter().map(|&x| x as u64).sum::<u64>();
    let mut q: Vec<_> = weights
        .iter()
        .map(|&w| (255 * w as u64 / total) as u8)
        .collect();
    let mut remaining = 255 - q.iter().map(|&x| x as usize).sum::<usize>();
    let mut remainders: Vec<_> = weights
        .iter()
        .enumerate()
        .map(|(i, &w)| (255 * w as u64 % total, i))
        .collect();
    remainders.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    for (_, i) in remainders {
        if remaining == 0 {
            break;
        }
        q[i] += 1;
        remaining -= 1;
    }
    q
}

#[test]
fn real_tables_visible_state_keys_ordered_menus_and_export_inference() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        let bucket_dir=std::env::var("ZOOM8_REAL_BUCKETS").unwrap_or_else(|_|"E:/eightzoom/data/eightzoom-real-v1-20261124/buckets-200".into());
        let out=std::env::var("ZOOM8_STATE_OUTPUT").unwrap_or_else(|_|"E:/eightzoom/outputs/zoom8-training-readiness-v1".into());
        let out=Path::new(&out);std::fs::create_dir_all(out).unwrap();
        let tables=BucketTables::load(Path::new(&bucket_dir)).unwrap();assert_eq!(tables.buckets,[200;3]);
        let indexers=[canonical::HandIndexer::new(&[2,3]),canonical::HandIndexer::new(&[2,4]),canonical::HandIndexer::new(&[2,5])];
        let mut files=["flop","turn","river"].map(|s|std::fs::File::open(Path::new(&bucket_dir).join(format!("{s}.u16"))).unwrap());
        let classes=reference_classes();assert_eq!(classes.len(),1326);
        let mut partition=[0;169];
        for &(hole,b) in &classes {assert_eq!(tables.bucket(hole,&[]),b);partition[b as usize]+=1;}
        assert!(partition[..13].iter().all(|&x|x==6));assert!(partition[13..91].iter().all(|&x|x==4));assert!(partition[91..].iter().all(|&x|x==12));
        let game:GameConfig=serde_json::from_str(include_str!("../../../configs/zoom8-selfplay-current.json")).unwrap();
        assert_eq!(game.players,8);assert_eq!(game.stacks,[40000;8]);assert_eq!((game.sb,game.bb,game.rake_bps,game.cap_bb),(100,200,500,10));
        assert!(!game.rake_preflop);
        let initial=State::new(&game);assert_eq!([initial.contributed(0),initial.contributed(1),initial.contributed(2)],[100,200,400]);assert_eq!(initial.to_act(),Some(3));
        let sizing=BetSizing::default();let store=Store::new(1<<17);
        let mut queries=Vec::new();let mut traces=Vec::new();let mut counts=[0;4];let mut nonzero=[0;4];let mut actions_count=[0;3];
        let mut negative=[0usize;3];
        for seed in [621715,719211,812731] {for variant in 0..3 {
            let deal=Deal::random(&mut cards::Rng::new(seed));let mut state=State::from_deal(&game,&deal);
            let mut path=Vec::new();let mut played=Vec::new();let mut hist=HistKey::new();let mut raised=[false;4];let mut seen=[false;4];
            while let Some(actor)=state.to_act() {
                assert!(path.len()<120);let s=state.street().idx();seen[s]=true;counts[s]+=1;
                let board=state.hand().board();assert_eq!(board,&deal.board[..state.street().board_len()]);
                assert_eq!(state.hand().hole(actor),deal.holes[actor]);
                let b=tables.bucket(deal.holes[actor],board);assert!(b<if s==0{169}else{200});
                nonzero[s]+=usize::from(b!=0);
                let canonical_index=if s==0 {assert_eq!(b,classes.iter().find(|(h,_)|*h=={let mut h=deal.holes[actor];h.sort();h}).unwrap().1);None}else{
                    let mut cards=deal.holes[actor].to_vec();cards.extend(board);
                    let index=indexers[s-1].index_last(&cards);
                    files[s-1].seek(SeekFrom::Start(2*index)).unwrap();let mut bytes=[0;2];files[s-1].read_exact(&mut bytes).unwrap();
                    assert_eq!(b,u16::from_le_bytes(bytes)as u32);Some(index)
                };
                let mutation=std::env::var("ZOOM8_STATE_NEGATIVE_CONTROL").unwrap_or_default();
                let expected_h=history_reference(&path);
                assert_eq!(if mutation=="history"{hist.key()^1}else{hist.key()},expected_h);
                assert_eq!(store::infoset_key(hist.key(),b),key_reference(expected_h,b));
                let mut menu=ActionList::new();abstract_actions(&state,&sizing,&mut menu);
                let mut reference=menu_reference(&state,&sizing);
                if mutation=="menu"{reference.swap(0,1);}
                assert_eq!(menu.as_slice(),reference);
                for &a in menu.as_slice() {if let Action::RaiseTo(x)=a {let(lo,hi)=state.hand().raise_bounds().unwrap();assert!((lo..=hi).contains(&x));}}
                let row=store.infoset(hist.key(),b,menu.len(),if s==0{169}else{200},s==0);
                let values=if s==0 {store.avg(row)}else{store.regrets(row)};
                for (i,v) in values.iter().enumerate(){v.store((i+1)as i32,Relaxed);}
                let total=(menu.len()*(menu.len()+1)/2)as f32;
                // Snapshot format first rounds each probability to 255 units,
                // then export renormalizes their (not necessarily 255) sum.
                let units:Vec<f32>=(0..menu.len()).map(|i|if s==0{(i+1)as f32}else{(255.*(i+1)as f32/total).round()}).collect();
                let denominator=units.iter().sum::<f32>();
                let weights:Vec<i32>=units.iter().map(|&v|(v/denominator*1_000_000.).round()as i32).collect();
                let changed=permute_hidden(&deal,actor,board.len());
                assert_ne!(changed.deck,deal.deck);assert_eq!(changed.holes[actor],deal.holes[actor]);assert_eq!(&changed.board[..board.len()],board);
                let mut replay=State::from_deal(&game,&changed);let mut replay_hist=HistKey::new();
                for (&a,&index) in played.iter().zip(&path){replay.apply(a);replay_hist=replay_hist.pushed(index);}
                assert_eq!(replay.to_act(),Some(actor));assert_eq!(replay.street(),state.street());
                let mut alt_menu=ActionList::new();abstract_actions(&replay,&sizing,&mut alt_menu);
                let alt_b=tables.bucket(replay.hand().hole(actor),replay.hand().board());
                assert_eq!((replay_hist.key(),alt_b,alt_menu.as_slice()),(hist.key(),b,menu.as_slice()));
                if mutation=="leak" {
                    let hidden=(0..16).find(|&i|i!=actor*2&&i!=actor*2+1).unwrap();
                    assert_eq!(replay_hist.key()^u64::from(changed.deck[hidden]),hist.key()^u64::from(deal.deck[hidden]),"deliberate hidden-card key leakage must fail");
                }
                let mut p=vec![0.;menu.len()];let mut alt_p=p.clone();
                store.strategy(row,&mut p);store.strategy(store.lookup(replay_hist.key(),alt_b).unwrap(),&mut alt_p);assert_eq!(p,alt_p);
                // Deliberately wrong history, hidden-card-derived key and menu order
                // must differ under the same comparisons used above.
                let mut wrong_path=path.clone();wrong_path.push(0);
                assert_ne!(history_reference(&wrong_path),hist.key());negative[0]+=1;
                let hidden_slot=(0..16).find(|&i|i!=actor*2&&i!=actor*2+1).unwrap();
                assert_ne!(hist.key()^u64::from(deal.deck[hidden_slot]),hist.key()^u64::from(changed.deck[hidden_slot]));negative[1]+=1;
                let mut wrong_menu=reference.clone();wrong_menu.swap(0,1);assert_ne!(wrong_menu,menu.as_slice());negative[2]+=1;
                queries.push((hist.key(),b,weights.clone(),replay_hist.key(),alt_b));
                traces.push(serde_json::json!({"seed":seed,"history_variant":variant,"step":path.len(),"street":s,"actor":actor,"hole":deal.holes[actor],"board":board,"action_indices":path,"history_key":hist.key(),"bucket":b,"canonical_index_shared_waugh":canonical_index,"infoset_key":key_reference(hist.key(),b),"ordered_menu":format!("{:?}",menu.as_slice()),"exported_weights_reference":weights}));
                let should_raise=(variant==1&&s<2||variant==2&&s==2)&&!raised[s];
                let index=if should_raise {raised[s]=true;menu.as_slice().iter().position(|a|matches!(a,Action::RaiseTo(_))).unwrap()}else if variant==2&&s==0&&path.is_empty(){0}else{menu.as_slice().iter().position(|&a|a==Action::CheckCall).unwrap()};
                let a=menu.get(index);actions_count[match a{Action::Fold=>0,Action::CheckCall=>1,Action::RaiseTo(_)=>2}]+=1;
                state.apply(a);hist=hist.pushed(index);path.push(index);played.push(a);
            }
            assert_eq!(seen,[true;4]);
        }}
        assert!(nonzero.iter().all(|&n|n>0));assert!(actions_count.iter().all(|&n|n>0));
        let raw=out.join("state-rake10-raw.bin");let sum=out.join("state-rake10-snapshots.sum");let export=out.join("state-rake10-export.bin");let compact=out.join("state-rake10-compact.bin");
        // Clear only this test's prior snapshot: accumulation otherwise is additive.
        if sum.exists(){std::fs::remove_file(&sum).unwrap();}
        snapshot::accumulate(&store,&sum).unwrap();io::save(&store,&raw).unwrap();
        let loaded=io::load(&raw,1<<17,1<<14).unwrap();
        for &(h,b,ref weights,_,_) in &queries {let row=loaded.lookup(h,b).unwrap();let source=store.lookup(h,b).unwrap();assert_eq!(loaded.raw(row.offset,row.len()as usize).iter().map(|x|x.load(Relaxed)).collect::<Vec<_>>(),store.raw(source.offset,source.len()as usize).iter().map(|x|x.load(Relaxed)).collect::<Vec<_>>());assert_eq!(row.n_actions as usize,weights.len());}
        snapshot::export_average_in_place(&loaded,Some(&sum)).unwrap();io::save(&loaded,&export).unwrap();
        let options=CompactOptions{threads:1,min_visits:0,chunk:64,group_slots:1024,part_bytes:4096,tmp_dir:None};
        compact_checkpoint(&export,None,&compact,&options,&|_|{}).unwrap();let policy=Compact::open(&compact).unwrap();
        for (h,b,weights,alt_h,alt_b) in &queries {
            let row=loaded.lookup(*h,*b).unwrap();assert_eq!(loaded.regrets(row).iter().map(|x|x.load(Relaxed)).collect::<Vec<_>>(),*weights);
            let expected=quantized(weights);assert_eq!(policy.lookup(*h,*b).unwrap(),expected);
            let mut p=vec![0.;weights.len()];let mut alt_p=p.clone();assert!(policy.probs(*h,*b,&mut p));assert!(policy.probs(*alt_h,*alt_b,&mut alt_p));assert_eq!(p,alt_p);
            for (&p,&q) in p.iter().zip(&expected){assert!((p-q as f32/255.).abs()<1e-7);}
            assert!(!policy.probs(*h,*b,&mut vec![0.;weights.len()+1]));
        }
        std::fs::write(out.join("state-rake10-trace.json"),serde_json::to_vec_pretty(&traces).unwrap()).unwrap();
        let report=serde_json::json!({"profile_source":"configs/zoom8-selfplay-current.json (compile-time embedded)","serialized_game_profile":game,"forced_posts_ticks":[100,200,400],"seeds":[621715,719211,812731],"histories":9,"states_by_street":counts,"nonzero_buckets_by_street":nonzero,"action_counts_fold_call_raise":actions_count,"negative_controls_history_hidden_key_menu":negative,"preflop_raw_combinations":1326,"preflop_classes":169,"invariance_scope":"current actor/current visible board and action history only; future queries may differ","shared_primitives":["Hand legal interface","Waugh canonical indexer source","BucketTables"],"independent_checks":["preflop rank/suit partition enumeration","history and infoset key arithmetic","menu construction/order against Hand bounds","u16 file seek at canonical index","export normalization and largest-remainder bytes"],"limitations":"Synthetic distinct action weights exercise persistence/inference wiring; no trained strategy quality or bucket quality claim. Legality checks share Hand, not independent game rules."});
        std::fs::write(out.join("state-rake10-summary.json"),serde_json::to_vec_pretty(&report).unwrap()).unwrap();println!("{report}");
    });
}

struct CardBlind;
impl zoom8_mccfr::trainer::Bucketer for CardBlind {
    fn bucket(&self, street: Street, _hole: [u8; 2], board: &[u8]) -> u32 {
        assert_eq!(board.len(), street.board_len());
        0
    }
    fn n_buckets(&self, _street: Street) -> u32 {
        1
    }
}

#[test]
fn parallel_actual_trainer_exact_dominant_fold_2_4_8_threads() {
    use zoom8_mccfr::trainer::{Schedule, Trainer};
    let mut reports = Vec::new();
    let mut serial_bound_failures = Vec::new();
    for atomic_updates in [false,true] {
    let update_mode=if atomic_updates{"candidate_cas"}else{"legacy_hogwild"};
    for threads in [2, 4, 8] {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
            for seed in [11,22,33] {
                // Same deliberately tiny exact game as known_multiway: 100% rake
                // makes every optional 60-tick call a strict loss versus fold.
                let mut game=GameConfig::default();game.stacks=[100,200,400,60,60,60,60,60];
                game.rake_bps=10000;game.cap_bb=5;game.rake_preflop=true;
                let mut sizing=BetSizing::default();sizing.max_raises=[0;4];
                let deal=Deal::random(&mut cards::Rng::new(seed));
                for mask in 0..32 {
                    let mut state=State::from_deal(&game,&deal);
                    while let Some(actor)=state.to_act(){
                        assert!((3..8).contains(&actor));let mut menu=ActionList::new();abstract_actions(&state,&sizing,&mut menu);
                        assert_eq!(menu.as_slice(),&[Action::Fold,Action::CheckCall]);
                        assert!(state.hand().to_call()>0);assert_eq!(state.hand().raise_bounds(),None);
                        state.apply(if mask&(1<<(actor-3))==0{Action::Fold}else{Action::CheckCall});
                    }
                    let mut expected=[-100,-200,-200,0,0,0,0,0];
                    for p in 3..8 {if mask&(1<<(p-3))!=0{expected[p]=-60;}}
                    assert_eq!(state.payoffs(&deal),expected);
                }
                let schedule=Schedule{discount_interval:4,lcfr_until:0,prune_after:u64::MAX,prune_prob:0.95,prune_threshold:-300_000_000,strategy_interval:1,avg_after:0};
                let mut trainer=Trainer::new(game.clone(),sizing.clone(),schedule,&CardBlind,1<<16,seed);
                trainer.atomic_regret_updates=atomic_updates;
                trainer.batch_size=8;trainer.run(0,64,|_,_,_|{});
                assert_eq!(trainer.iterations.load(Relaxed),64);assert!(!trainer.resource_halt.load(Relaxed));
                let mut state=State::new(&game);let mut hist=HistKey::new();let mut folds=Vec::new();
                while let Some(actor)=state.to_act(){
                    let mut menu=ActionList::new();abstract_actions(&state,&sizing,&mut menu);assert_eq!(menu.as_slice(),&[Action::Fold,Action::CheckCall]);
                    let row=trainer.store.lookup(hist.key(),0).unwrap();let mut p=[0.;2];let mut avg=[0.;2];
                    trainer.store.strategy(row,&mut p);trainer.store.average(row,&mut avg);
                    assert_eq!(p,[1.,0.],"exact current dominance threads={threads} seed={seed} actor={actor}");
                    let phi:Vec<i32>=trainer.store.avg(row).iter().map(|x|x.load(Relaxed)).collect();
                    let denominator=phi.iter().sum::<i32>();assert!(denominator>0&&denominator<=64);
                    assert!(phi.iter().all(|&x|x>=0));
                    for (i,&count) in phi.iter().enumerate(){assert_eq!(avg[i],count as f32/denominator as f32);}
                    if avg[0]<1.-1./64. {
                        serial_bound_failures.push(format!("update_mode={update_mode} threads={threads} seed={seed} actor={actor} current={p:?} average={avg:?}; serial reference average_fold>=63/64"));
                    }
                    let regrets:Vec<i32>=trainer.store.regrets(row).iter().map(|x|x.load(Relaxed)).collect();
                    folds.push(serde_json::json!({"actor":actor,"current_fold":p[0],"average_fold":avg[0],"phi":phi,"phi_denominator":denominator,"regrets":regrets,"exact_action_values_fold_call":[0,-60]}));state.apply(Action::Fold);hist=hist.pushed(0);
                }
                assert_eq!(folds.len(),5);
                let report=serde_json::json!({"update_mode":update_mode,"threads":threads,"seed":seed,"iterations":64,"actor_current_average_fold":folds,"exact_profiles_checked":32});
                println!("{report}");reports.push(report);
            }
        });
    }}
    let out = std::env::var("ZOOM8_STATE_OUTPUT").unwrap_or_else(|_|"E:/eightzoom/outputs/zoom8-training-readiness-v1".into());
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(Path::new(&out).join("state-parallel-known-answer.json"),serde_json::to_vec_pretty(&serde_json::json!({"runs":reports,"serial_bound_failures":serial_bound_failures,"parallel_current_dominance":"PASS","parallel_average_status":"INCONCLUSIVE","parallel_average_reason":"No proved concurrency bound. UPDATE-STRATEGY occurs before each own traversal, reads only allocated rows, and skips zero-probability opponent branches: phi denominators may be below64. Overlapping workers can sample uniform before regret publication. CAS protects regret additions but does not synchronize sigma reads or make trajectories identical.","limitations":"Tiny 100% rake game only; serial average threshold retained as diagnostic, not a valid universal parallel theorem. Exhaustive legal menus checked on fixture profiles, no per-traversal trainer instrumentation. No assertion of parallel average convergence."})).unwrap()).unwrap();
}

#[test]
fn actual_return_regret_updates_match_exact_two_step_values_in_both_modes() {
    use zoom8_mccfr::trainer::{Schedule,Trainer};
    let mut records=Vec::new();
    for atomic_updates in [false,true] {
        let mut game=GameConfig::default();game.stacks=[100,200,400,60,60,60,60,60];
        game.rake_bps=10000;game.cap_bb=5;game.rake_preflop=true;
        let mut sizing=BetSizing::default();sizing.max_raises=[0;4];
        let schedule=Schedule{discount_interval:4,lcfr_until:0,prune_after:u64::MAX,prune_prob:0.95,prune_threshold:-300_000_000,strategy_interval:1,avg_after:0};
        let mut trainer=Trainer::new(game.clone(),sizing,schedule,&CardBlind,1<<16,11);
        trainer.atomic_regret_updates=atomic_updates;
        let mut rng=cards::Rng::new(11);
        for iteration in 0..2 {
            trainer.iteration(iteration,&mut rng);
            let mut state=State::new(&game);let mut hist=HistKey::new();let mut rows=0;
            while let Some(actor)=state.to_act(){
                let row=trainer.store.lookup(hist.key(),0).unwrap();
                let actual:Vec<i32>=trainer.store.regrets(row).iter().map(|x|x.load(Relaxed)).collect();
                // Independent values: Fold=0, Call=-60 under100% rake.
                // Uniform sigma gives v=-30 and deltas(+30,-30).
                // Next sigma=(1,0) gives v=0 and deltas(0,-60).
                let expected=if iteration==0{vec![30,-30]}else{vec![30,-90]};
                assert_eq!(actual,expected,"atomic_updates={atomic_updates} iteration={iteration} actor={actor}");
                records.push(serde_json::json!({"atomic_updates":atomic_updates,"iteration":iteration,"actor":actor,"actual_regrets":actual,"expected_regrets":expected,"exact_action_values":[0,-60],"expected_increment":if iteration==0{[30,-30]}else{[0,-60]}}));
                state.apply(Action::Fold);hist=hist.pushed(0);rows+=1;
            }
            assert_eq!(rows,5);
        }
    }
    let out=std::env::var("ZOOM8_STATE_OUTPUT").unwrap_or_else(|_|"E:/eightzoom/outputs/zoom8-training-readiness-v1".into());
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(Path::new(&out).join("state-exact-return-updates.json"),serde_json::to_vec_pretty(&records).unwrap()).unwrap();
}
