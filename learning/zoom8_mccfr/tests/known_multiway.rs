//! Independent known-answer sanity game for the actual multiway trainer.
//! Test-only50–100% rake and sub-blind stacks: not a strength claim for5%cash.
use std::sync::atomic::Ordering::Relaxed;
use sha_cards::Rng;
use zoom8_mccfr::game::{abstract_actions,Action,ActionList,BetSizing,Deal,GameConfig,HistKey,State,Street};
use zoom8_mccfr::trainer::{Bucketer,Schedule,Trainer};

struct NoCardInformation;
impl Bucketer for NoCardInformation {
    fn bucket(&self,street:Street,_hole:[u8;2],board:&[u8])->u32 {
        assert_eq!(board.len(),street.board_len());0
    }
    fn n_buckets(&self,_street:Street)->u32 {1}
}

fn toy()->(GameConfig,BetSizing) {
    let mut game=GameConfig::default();
    // Three compulsory posts exhaust their stacks. Five optional callers can
    // invest60ticks each, all matched by every forced post. Total1000ticks;
    // after the uncalled200tick refund, at most800ticks remain contestable.
    game.stacks=[100,200,400,60,60,60,60,60];
    game.rake_bps=10000;game.cap_bb=5;game.rake_preflop=true;
    let mut sizing=BetSizing::default();sizing.max_raises=[0;4];
    (game,sizing)
}

#[test]
fn every_deal_and_optional_action_profile_matches_independent_loss_formula() {
    let(game,sizing)=toy();
    let mut rng=Rng::new(812731);
    for _ in 0..8 {
        let deal=Deal::random(&mut rng);
        for mask in 0u32..32 {
            let mut state=State::from_deal(&game,&deal);
            let mut menu=ActionList::new();
            while let Some(player)=state.to_act() {
                assert!((3..8).contains(&player));
                abstract_actions(&state,&sizing,&mut menu);
                assert_eq!(menu.as_slice(),&[Action::Fold,Action::CheckCall]);
                state.apply(if mask&(1<<(player-3))==0 {Action::Fold}else{Action::CheckCall});
            }
            let mut expected=[-100,-200,-200,0,0,0,0,0];
            for player in 3..8 {if mask&(1<<(player-3))!=0 {expected[player]=-60;}}
            // Independent arithmetic: all contested chips are raked; the unique
            // unmatched200ticks return to seat2, never enter the rake base.
            let expected_rake=500+60*mask.count_ones()as i64;
            assert_eq!(state.payoffs(&deal),expected);
            assert_eq!(state.hand().rake_chips()as i64,expected_rake);
            assert_eq!(expected.iter().sum::<i64>(),-expected_rake);
        }
    }
}

#[test]
fn actual_external_sampling_and_average_learn_the_exact_dominant_fold() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        const N:u64=64;
        for seed in [11,22,33] {
            let(game,sizing)=toy();
            let schedule=Schedule {discount_interval:4,lcfr_until:0,prune_after:u64::MAX,
                prune_prob:0.95,prune_threshold:-300_000_000,strategy_interval:1,avg_after:0};
            let mut trainer=Trainer::new(game.clone(),sizing.clone(),schedule,&NoCardInformation,1<<16,seed);
            trainer.batch_size=8;
            trainer.run(0,N,|_,_,_|{});
            assert_eq!(trainer.iterations.load(Relaxed),N);
            assert!(!trainer.resource_halt.load(Relaxed));
            let mut state=State::new(&game);let mut history=HistKey::new();let mut menu=ActionList::new();
            let mut average_folds=Vec::new();
            while let Some(player)=state.to_act() {
                assert!((3..8).contains(&player));
                abstract_actions(&state,&sizing,&mut menu);
                assert_eq!(menu.as_slice(),&[Action::Fold,Action::CheckCall]);
                let row=trainer.store.lookup(history.key(),0).expect("on-policy information set missing");
                let mut current=[0.;2];let mut average=[0.;2];
                trainer.store.strategy(row,&mut current);trainer.store.average(row,&mut average);
                assert_eq!(current,[1.,0.],"strictly dominated call retained at seat{player}");
                assert!(average[0]>=1.-1./N as f32,"average lost the dominant action at seat{player}: {average:?}");
                assert!(trainer.store.avg(row).iter().any(|count|count.load(Relaxed)>0));
                average_folds.push((player,average[0]));
                state.apply(Action::Fold);history=history.pushed(0);
            }
            assert_eq!(average_folds.len(),5);
            println!("seed={seed} iterations={N} current_fold=1 average_folds={average_folds:?}");
        }
    });
}

#[test]
fn chance_sensitive_call_value_matches_exact_exchangeability_reference() {
    let(mut game,sizing)=toy();game.rake_bps=5000;
    let mut rng=Rng::new(719211);let mut values=Vec::new();
    for _ in 0..8192 {
        let deal=Deal::random(&mut rng);let mut state=State::from_deal(&game,&deal);
        while let Some(player)=state.to_act() {
            let mut menu=ActionList::new();abstract_actions(&state,&sizing,&mut menu);
            assert_eq!(menu.as_slice(),&[Action::Fold,Action::CheckCall]);
            state.apply(if player==3 {Action::CheckCall}else{Action::Fold});
        }
        values.push(state.payoffs(&deal)[3]as f64);
    }
    // Four exchangeable random hands contest240ticks. Proportional50% rake
    // leaves120ticks; every tie count1..4 divides120 exactly. Seat3's gross
    // expectation is120/4=30, so incremental/net Call=-30 versus Fold=0.
    // This arithmetic reference does not use the trainer or a policy EV.
    let n=values.len()as f64;let mean=values.iter().sum::<f64>()/n;
    let variance=values.iter().map(|v|(v-mean).powi(2)).sum::<f64>()/(n-1.);
    let se=(variance/n).sqrt();
    assert!(values.contains(&-60.)&&values.contains(&60.),"chance outcomes did not vary");
    assert!((mean+30.).abs()<=6.*se,"sample mean{mean} disagrees with exact-30 reference, SE{se}");
    println!("chance_samples={} call_mean_ticks={mean} call_SE_ticks={se} exact_reference_ticks=-30",values.len());
}

#[test]
fn multiway_sampling_learns_with_nonconstant_chance_rewards() {
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        for seed in [11,22,33] {
            let(mut game,sizing)=toy();game.rake_bps=5000;
            let schedule=Schedule {discount_interval:4,lcfr_until:0,prune_after:u64::MAX,
                prune_prob:0.95,prune_threshold:-300_000_000,strategy_interval:1,avg_after:0};
            let mut trainer=Trainer::new(game.clone(),sizing.clone(),schedule,&NoCardInformation,1<<16,seed);
            trainer.batch_size=16;trainer.run(0,1024,|_,_,_|{});
            assert!(!trainer.resource_halt.load(Relaxed));
            let mut state=State::new(&game);let mut history=HistKey::new();let mut menu=ActionList::new();
            let mut report=Vec::new();
            while let Some(player)=state.to_act() {
                abstract_actions(&state,&sizing,&mut menu);
                assert_eq!(menu.as_slice(),&[Action::Fold,Action::CheckCall]);
                let row=trainer.store.lookup(history.key(),0).unwrap();
                let mut current=[0.;2];let mut average=[0.;2];
                trainer.store.strategy(row,&mut current);trainer.store.average(row,&mut average);
                // With any card-blind opponent mixture, a caller contests only
                // the lowest layer. Its continuous expected Call=-30ticks;
                // integer tie remainders can change that by less than1tick.
                assert!(current[0]>=0.99,"chance-value ordering failed: seed{seed} seat{player} {current:?}");
                assert!(average[0]>=0.90,"average lost useful best response: seed{seed} seat{player} {average:?}");
                report.push((player,current[0],average[0]));
                state.apply(Action::Fold);history=history.pushed(0);
            }
            println!("chance_learning_seed={seed} iterations=1024 (seat,current_fold,average_fold)={report:?}");
        }
    });
}
