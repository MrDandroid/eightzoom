//! Bounded concurrency checks, not a playing-strength or convergence claim.
use std::sync::{Barrier, atomic::Ordering::Relaxed};
use zoom8_mccfr::{game::{BetSizing,GameConfig,Street},store::Store,
    trainer::{add_regret_atomic,Bucketer,Schedule,Trainer}};

#[test]
fn twenty_threads_do_not_lose_atomic_regret_additions(){
    let store=Store::new(1024);let slot=store.infoset(1,0,1,1,false);
    let barrier=Barrier::new(20);
    std::thread::scope(|scope|{
        for _ in 0..20{let s=&store;let b=&barrier;scope.spawn(move||{
            b.wait();for _ in 0..5000{add_regret_atomic(s,slot,0,1.);}
        });}
    });
    assert_eq!(store.regrets(slot).at(0).load(Relaxed),100_000);
}

struct Buckets;
impl Bucketer for Buckets{
    fn bucket(&self,_:Street,hole:[u8;2],_:&[u8])->u32{u32::from(hole[0]%2)}
    fn n_buckets(&self,_:Street)->u32{2}
}

#[test]
fn twenty_worker_traversals_complete_all_iterations_with_valid_shared_rows(){
    rayon::ThreadPoolBuilder::new().num_threads(20).build().unwrap().install(||{
        assert_eq!(rayon::current_num_threads(),20);
        for seed in [11,22,33]{
            let game=GameConfig{stacks:[501;8],cap_bb:10,..GameConfig::default()};
            let menu=BetSizing{max_raises:[1,0,0,1],..BetSizing::default()};
            let schedule=Schedule{discount_interval:10,lcfr_until:40,prune_after:20,
                prune_prob:0.95,prune_threshold:-20,strategy_interval:5,avg_after:4};
            let mut trainer=Trainer::new(game,menu,schedule,&Buckets,1<<20,seed);
            trainer.atomic_regret_updates=true;trainer.batch_size=10;
            trainer.run(0,40,|_,_,_|{});
            assert_eq!(trainer.iterations.load(Relaxed),40);
            assert!(!trainer.resource_halt.load(Relaxed));
            assert!(trainer.regret_updates.iter().map(|n|n.load(Relaxed)).sum::<u64>()>0);
            // This short-stack sample can finish every hand by folds/all-ins.
            // River decision coverage is not guaranteed by forty random iterations.
            assert!(trainer.visits_by_street[0].load(Relaxed)>0);
            for i in 0..trainer.store.table_len(){if let Some((_,slot))=trainer.store.entry_at(i){
                let mut probabilities=vec![0.;slot.n_actions as usize];
                trainer.store.strategy(slot,&mut probabilities);
                assert!(probabilities.iter().all(|p|p.is_finite()&&*p>=0.));
                assert!((probabilities.iter().sum::<f32>()-1.).abs()<1e-5);
            }}
        }
    });
}
