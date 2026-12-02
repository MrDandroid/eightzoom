use super::*;
use crate::walk::{Counts, Walk};
use std::{
    collections::BTreeMap,
    fs,
    sync::atomic::Ordering::Relaxed,
    time::{Duration, Instant},
};
use zoom8_mccfr::{
    game::{
        abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State, Street,
    },
    sha_cards::{preflop_class, Rng},
    store::{infoset_key, REGRET_FLOOR},
    trainer::{Bucketer, Schedule, Trainer},
};

fn test_profile(seed: u64, raises: u8) -> Profile {
    let game = GameConfig {
        stacks: [800; 8],
        ..Default::default()
    };
    let sizing = BetSizing {
        max_raises: [raises, 0, 0, 0],
        ..Default::default()
    };
    Profile::initial(game, sizing, seed).unwrap()
}
fn limits() -> Limits {
    Limits::new(50000, 5).unwrap()
}

// Build oracle paths by named engine actions, independently of traversal recursion.
fn path(p: &Profile, deal: &Deal, actions: &[Action]) -> (usize, u64, Vec<Action>, Vec<usize>) {
    let mut state = State::new(&p.game);
    let mut h = HistKey::new();
    let mut list = ActionList::new();
    let mut indices = vec![];
    for action in actions {
        abstract_actions(&state, &p.sizing, &mut list);
        let i = list.as_slice().iter().position(|a| a == action).unwrap();
        state.apply(*action);
        h = h.pushed(i);
        indices.push(i);
    }
    let seat = state.to_act().unwrap();
    let [a, b] = deal.holes[seat];
    abstract_actions(&state, &p.sizing, &mut list);
    (
        seat,
        infoset_key(h.key(), preflop_class(a, b) as u32),
        list.as_slice().to_vec(),
        indices,
    )
}
fn run_walk(
    f: &FrozenPolicy,
    hero: usize,
    deal: Deal,
    seed: u64,
    legacy: bool,
    counts: &mut Counts,
) -> Result<PassReport, String> {
    let report = PassReport {
        seat: hero,
        stream_seed: seed,
        hole: deal.holes[hero],
        preflop_class: 0,
        nodes: 0,
        hero_updates: 0,
        missing_rows: 0,
        zero_opponent_branches: 0,
        status: "complete",
        seconds: 0.0,
    };
    let mut w = Walk {
        source: f,
        hero,
        legacy,
        rng: Rng::new(seed),
        deal,
        report,
        limits: limits(),
        deadline: Instant::now() + Duration::from_secs(5),
        counts,
    };
    w.visit(State::new(&f.profile.game), HistKey::new())?;
    assert_eq!(w.report.status, "complete");
    Ok(w.report)
}

#[test]
fn existing_and_absent_hero_rows_after_zero_opponent_action() {
    let p = test_profile(11, 0);
    let deal = Deal::random(&mut Rng::new(127));
    let (_, root, menu, _) = path(&p, &deal, &[]);
    assert_eq!(menu, [Action::Fold, Action::CheckCall]);
    let (seat, later, _, _) = path(&p, &deal, &[Action::CheckCall, Action::CheckCall]);
    assert_eq!(seat, 5);
    for present in [true, false] {
        let mut rows = BTreeMap::from([(root, vec![1, 0])]);
        // Seat four is also missing. The complete pass must traverse it.
        if present {
            rows.insert(later, vec![0, 7]);
        }
        let f = FrozenPolicy::from_rows(&p, 0, rows).unwrap();
        for seed in [11, 22, 33] {
            let mut full = Counts::new();
            let stats = run_walk(&f, 5, deal, seed, false, &mut full).unwrap();
            assert!(stats.zero_opponent_branches > 0);
            assert_eq!(full[&later].counts().sum::<u64>(), 1);
            if present {
                assert_eq!(full[&later].counts().collect::<Vec<_>>(), [0, 1]);
            }
            let mut control = Counts::new();
            run_walk(&f, 5, deal, seed, true, &mut control).unwrap();
            assert!(!control.contains_key(&later));
        }
    }
}

#[test]
fn own_reach_and_second_hero_action_match_independent_probabilities() {
    use zoom8_mccfr::engine::PlayerAction::{CheckCall, Fold, RaiseTo};
    for seed in [11, 22, 33] {
        let p = test_profile(seed, 1);
        let deal = Deal::random(&mut Rng::new(seed));
        let (_, root, menu, _) = path(&p, &deal, &[]);
        assert_eq!(menu, [Fold, CheckCall, RaiseTo(800)]);
        // Hero calls. Seat four shoves. Five through two fold. Hero acts again.
        let (actor, later, menu, _) = path(
            &p,
            &deal,
            &[CheckCall, RaiseTo(800), Fold, Fold, Fold, Fold, Fold, Fold],
        );
        assert_eq!(actor, 3);
        assert_eq!(menu, [Fold, CheckCall]);
        let rows = BTreeMap::from([(root, vec![1, 3, 0]), (later, vec![2, 1])]);
        let f = FrozenPolicy::from_rows(&p, 0, rows).unwrap();
        let mut counts = Counts::new();
        let mut seeds = Rng::new(seed);
        let n = 2048;
        for _ in 0..n {
            run_walk(&f, 3, deal, seeds.next_u64(), false, &mut counts).unwrap();
        }
        let reached: u64 = counts[&later].counts().sum();
        assert_eq!(counts[&root].count(1), reached); // exactly one arrival per own call
        assert_eq!(counts[&root].count(2), 0);
        let reach = reached as f64 / n as f64;
        let joint = counts[&later].count(1) as f64 / n as f64;
        assert!(
            (reach - 3.0 / 4.0).abs() < 0.04 && (joint - (3.0 / 4.0) * (1.0 / 3.0)).abs() < 0.04,
            "{seed}: {reach}, {joint}"
        );
        eprintln!("own-reach seed={seed} draws={n} reach={reach:.4} call-and-call={joint:.4}");
    }
}

#[test]
fn interrupted_cycle_preserves_checkpoint() {
    let profile = test_profile(11, 1);
    let frozen = FrozenPolicy::initial(&profile).unwrap();
    let mut overlay = Overlay::new(profile).unwrap();
    let before = overlay.bytes().unwrap();
    let report = overlay.cycle(&frozen, Limits::new(1, 2).unwrap()).unwrap();
    assert!(!report.committed);
    assert_eq!(report.committed_updates, 0);
    assert_eq!(report.passes.len(), 8);
    assert_eq!(before, overlay.bytes().unwrap());
}
#[test]
fn invalid_regrets_and_action_shapes_fail_closed() {
    let p = test_profile(11, 0);
    let f = FrozenPolicy::initial(&p).unwrap();
    assert!(FrozenPolicy::from_rows(&p, 0, BTreeMap::from([(1, vec![REGRET_FLOOR - 1])])).is_err());
    let report = legacy_comparison(&f, limits()).unwrap();
    let key = infoset_key(HistKey::new().key(), report.passes[3].preflop_class as u32);
    let malformed = FrozenPolicy::from_rows(&p, 0, BTreeMap::from([(key, vec![1])])).unwrap();
    let mut overlay = Overlay::new(p).unwrap();
    let before = overlay.bytes().unwrap();
    assert!(overlay.cycle(&malformed, limits()).is_err());
    assert_eq!(before, overlay.bytes().unwrap());
}

struct Cards;
impl Bucketer for Cards {
    fn bucket(&self, s: Street, h: [u8; 2], board: &[u8]) -> u32 {
        assert_eq!(board.len(), s.board_len());
        if s == Street::Preflop {
            preflop_class(h[0], h[1]) as u32
        } else {
            0
        }
    }
    fn n_buckets(&self, s: Street) -> u32 {
        if s == Street::Preflop {
            169
        } else {
            1
        }
    }
}
fn raw(t: &Trainer<Cards>) -> Vec<(u64, u64, u8, bool, Vec<i32>)> {
    let mut rows: Vec<_> = t
        .store
        .entries()
        .into_iter()
        .map(|(k, s)| {
            (
                k,
                s.offset,
                s.n_actions,
                s.with_avg,
                t.store
                    .raw(s.offset, s.len() as usize)
                    .iter()
                    .map(|v| v.load(Relaxed))
                    .collect(),
            )
        })
        .collect();
    rows.sort();
    rows
}

#[test]
fn parallel_capture_is_exact_against_independent_serial_loop() {
    let base = test_profile(22, 0);
    let trainer = Trainer::new(base.game.clone(), base.sizing.clone(), Schedule::paper(5),
                               &Cards, 1 << 20, base.seed);
    // Empty and postflop-only stores, then mixed preflop/postflop records.
    let profile = Profile::training(&trainer, "capture-equivalence-fixture", 1000, 1000).unwrap();
    let dir = std::path::PathBuf::from("E:/eightzoom/outputs/zoom8-validation-tmp")
        .join(format!("capture-{}-{}",std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    fs::create_dir_all(&dir).unwrap();
    for phase in 0..3 {
        if phase>0 {
            for i in 0..8192usize {
                let count = 1 + i%zoom8_mccfr::game::MAX_ACTIONS;
                let with_avg = phase==2 && i%3!=0;
                let slot=trainer.store.infoset((phase*10000+i+1) as u64,(i%169) as u32,
                                               count,169,with_avg);
                for (a,r) in trainer.store.regrets(slot).iter().enumerate() {
                    r.store([REGRET_FLOOR,0,1,i32::MAX][(i+a)%4],Relaxed);
                }
                if with_avg {
                    for a in trainer.store.avg(slot) {a.store(123,Relaxed);}
                }
            }
        }
        let before=raw(&trainer);
        let expected=FrozenPolicy::capture_resumed_serial_reference(&trainer,1400000,
            "capture-equivalence-fixture",&profile,1400000).unwrap();
        let reference_file=dir.join(format!("reference-{phase}.bin"));
        let metadata=crate::lazy_average::save_snapshot_new(&reference_file,&expected).unwrap();
        for workers in [1,4,20] {
            let actual=rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(||
                FrozenPolicy::capture_resumed(&trainer,1400000,"capture-equivalence-fixture",
                                              &profile,1400000).unwrap());
            assert_eq!(actual.rows,expected.rows);
            assert_eq!(actual.fingerprint(),expected.fingerprint());
            let file=dir.join(format!("parallel-{phase}-{workers}.bin"));
            let got=crate::lazy_average::save_snapshot_new(&file,&actual).unwrap();
            assert_eq!(got.sha256,metadata.sha256);
            assert_eq!(fs::read(&file).unwrap(),fs::read(&reference_file).unwrap());
            fs::remove_file(file).unwrap();
        }
        assert_eq!(raw(&trainer),before,"capture must never modify regrets or average counters");
        fs::remove_file(reference_file).unwrap();
    }
    fs::remove_dir(dir).unwrap();
}

#[test]
fn cached_capture_refreshes_all_values_and_tracks_new_preflop_keys() {
  //40/80 exercise concurrency correctness on this machine, not server speed.
  for workers in [1,5,10,20,40,80] {
   rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap().install(||{
    let base=test_profile(22,0);
    let mut schedule=Schedule::paper(5);schedule.strategy_interval=1;schedule.avg_after=0;
    let mut t=Trainer::new(base.game.clone(),base.sizing.clone(),schedule,&Cards,1<<20,22);
    t.batch_size=1;t.atomic_regret_updates=true;
    let parent="cache-equivalence";let profile=Profile::training(&t,parent,1,1).unwrap();
    let mut cache=crate::CaptureCache::new(&t).unwrap();
    t.run(0,4,|trainer,boundary,_|{
        let before=raw(trainer);
        let expected=FrozenPolicy::capture_resumed_serial_reference(trainer,boundary,parent,&profile,0).unwrap();
        let actual=cache.capture(trainer,boundary,parent,&profile,0).unwrap();
        assert_eq!(actual.rows,expected.rows);
        assert_eq!(actual.fingerprint(),expected.fingerprint());
        assert!(cache.capture(trainer,boundary,parent,&profile,0).is_err(),"must recycle before recapture");
        assert_eq!(raw(trainer),before);
        cache.recycle(actual).unwrap();
    });
    let other=Trainer::new(base.game,base.sizing,Schedule::paper(5),&Cards,1<<20,22);
    assert!(cache.capture(&other,4,parent,&profile,0).is_err(),"must reject another Store");
    let file=std::path::PathBuf::from("E:/eightzoom/outputs/zoom8-validation-tmp")
        .join(format!("cache-resume-{}-{workers}.bin",std::process::id()));
    zoom8_mccfr::io::save(&t.store,&file).unwrap();
    drop(cache);
    let store=zoom8_mccfr::io::load(&file,1<<20,1<<19).unwrap();
    let mut restarted=Trainer::with_store(t.game.clone(),t.sizing.clone(),t.sched.clone(),&Cards,store,t.seed);
    restarted.batch_size=2;restarted.atomic_regret_updates=true;
    drop(t);
    let mut resumed=crate::CaptureCache::new(&restarted).unwrap();
    restarted.run(4,8,|trainer,boundary,_|{
        let expected=FrozenPolicy::capture_resumed_serial_reference(trainer,boundary,parent,&profile,4).unwrap();
        let actual=resumed.capture(trainer,boundary,parent,&profile,4).unwrap();
        assert_eq!(actual.rows,expected.rows);
        assert_eq!(actual.fingerprint(),expected.fingerprint());
        resumed.recycle(actual).unwrap();
    });
    fs::remove_file(file).unwrap();
   });
  }
}

#[test]
fn fingerprint_matches_independent_canonical_byte_stream_across_buffer_boundaries() {
    let p=test_profile(11,0);
    let rows:BTreeMap<_,_>=(0..10000u64).map(|key|(key,vec![REGRET_FLOOR,0,1,key as i32])).collect();
    let mut bytes=serde_json::to_vec(&p).unwrap();bytes.extend_from_slice(&1234000u64.to_le_bytes());
    for (key,regrets) in &rows {
        bytes.extend_from_slice(&key.to_le_bytes());bytes.push(regrets.len() as u8);
        for r in regrets {bytes.extend_from_slice(&r.to_le_bytes());}
    }
    let expected:String=ring::digest::digest(&ring::digest::SHA256,&bytes).as_ref().iter()
        .map(|b|format!("{b:02x}")).collect();
    assert_eq!(FrozenPolicy::from_rows(&p,1234000,rows).unwrap().fingerprint(),expected);
}
#[test]
fn actual_trainer_checkpoint_resume_and_action_query() {
    checkpoint_resume_and_action_query(false);
}

#[test]
fn atomic_trainer_checkpoint_resume_and_action_query() {
    checkpoint_resume_and_action_query(true);
}

fn checkpoint_resume_and_action_query(atomic: bool) {
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            let base = test_profile(22, 0);
            let trainer = || {
                let mut sched = Schedule::paper(5);
                sched.strategy_interval = 1;
                sched.avg_after = 0;
                let mut t = Trainer::new(
                    base.game.clone(),
                    base.sizing.clone(),
                    sched,
                    &Cards,
                    100_000,
                    base.seed,
                );
                t.batch_size = 1;
                t.atomic_regret_updates = atomic;
                t
            };
            let control = trainer();
            let active = trainer();
            let parent = "from-scratch/one-postflop-bucket";
            let p = Profile::training(&active, parent, 1, 1).unwrap();
            let mut overlay = Overlay::new(p.clone()).unwrap();
            let mut recovered = None;
            let checkpoint = std::env::temp_dir().join(format!(
                "zoom8-v2-test-{}-{}.json",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            let native_file = checkpoint.with_extension("bin");
            let boundary_two_overlay = checkpoint.with_extension("boundary-two.json");
            let mut expected_restarted = BTreeMap::new();
            control.run(0, 4, |_, _, _| {});
            active.run(0, 4, |t, boundary, _| {
                let source = FrozenPolicy::capture(t, boundary, parent, &p).unwrap();
                let before = raw(t);
                let report = overlay.cycle(&source, limits()).unwrap();
                assert!(report.committed);
                assert_eq!(raw(t), before);
                let legacy = legacy_comparison(&source, limits()).unwrap();
                assert_eq!(legacy.snapshot, report.snapshot);
                for (s, c) in legacy.passes.iter().zip(&report.passes) {
                    assert_eq!((s.stream_seed, s.hole), (c.stream_seed, c.hole));
                }
                if let Some(ref mut restored) = recovered {
                    let restored: &mut Overlay = restored;
                    assert!(restored.cycle(&source, limits()).unwrap().committed);
                    assert_eq!(restored.bytes().unwrap(), overlay.bytes().unwrap());
                }
                if boundary == 2 {
                    zoom8_mccfr::io::save(&t.store, &native_file).unwrap();
                    overlay.save_new(&boundary_two_overlay).unwrap();
                }
                if boundary >= 2 {
                    expected_restarted.insert(
                        boundary,
                        (
                            raw(t),
                            overlay.bytes().unwrap(),
                            source.fingerprint().to_owned(),
                        ),
                    );
                }
                if boundary == 1 {
                    let query = overlay.query(&[], report.passes[3].hole).unwrap();
                    assert_eq!(
                        query.iter().map(|r| r.0).collect::<Vec<_>>(),
                        [Action::Fold, Action::CheckCall]
                    );
                    assert_eq!(query.iter().map(|r| r.1).sum::<f64>(), 1.0);
                    assert!(query.iter().any(|r| r.1 == 1.0));
                    let hole = (1..52)
                        .map(|b| [0, b])
                        .find(|h| preflop_class(h[0], h[1]) != report.passes[3].preflop_class)
                        .unwrap();
                    assert_eq!(
                        overlay
                            .query(&[], hole)
                            .unwrap()
                            .iter()
                            .map(|r| r.1)
                            .collect::<Vec<_>>(),
                        [0.5, 0.5]
                    );
                    overlay.save_new(&checkpoint).unwrap();
                    assert!(overlay.save_new(&checkpoint).is_err());
                    let mut mismatched = p.clone();
                    mismatched.source_parent.push_str("-other");
                    assert!(Overlay::load(&checkpoint, &mismatched, Some(&source)).is_err());
                    assert!(Overlay::load(&checkpoint, &p, None).is_err());
                    let wrong = FrozenPolicy::from_rows(&p, 1, BTreeMap::new()).unwrap();
                    assert!(Overlay::load(&checkpoint, &p, Some(&wrong)).is_err());
                    recovered = Some(Overlay::load(&checkpoint, &p, Some(&source)).unwrap());
                }
            });
            assert_eq!(raw(&active), raw(&control));
            assert!(!raw(&active).is_empty());
            assert!(active.store.entries().into_iter().any(
                |(_, s)| s.with_avg && active.store.avg(s).iter().any(|v| v.load(Relaxed) > 0)
            ));
            assert_eq!(active.iterations.load(Relaxed), 4);
            assert!(recovered.is_some());
            // Instantiate a fresh native Trainer from the persisted raw PLBP4 file.
            // Its local iteration counter starts at zero although training resumes at 2.
            let loaded = zoom8_mccfr::io::load(&native_file, 100_000, 50_000).unwrap();
            let mut restarted = Trainer::with_store(
                active.game.clone(),
                active.sizing.clone(),
                active.sched.clone(),
                &Cards,
                loaded,
                active.seed,
            );
            restarted.batch_size = 1;
            restarted.atomic_regret_updates = atomic;
            assert_eq!(restarted.atomic_regret_updates, control.atomic_regret_updates);
            drop(active);
            assert_eq!(restarted.iterations.load(Relaxed), 0);
            assert!(FrozenPolicy::capture(&restarted, 2, parent, &p).is_err());
            let previous = FrozenPolicy::capture_resumed(&restarted, 2, parent, &p, 2).unwrap();
            assert_eq!(previous.fingerprint(), expected_restarted[&2].2);
            let mut restarted_overlay =
                Overlay::load(&boundary_two_overlay, &p, Some(&previous)).unwrap();
            assert_eq!(raw(&restarted), expected_restarted[&2].0);
            assert_eq!(restarted_overlay.bytes().unwrap(), expected_restarted[&2].1);
            restarted.run(2, 4, |t, boundary, _| {
                let source = FrozenPolicy::capture_resumed(t, boundary, parent, &p, 2).unwrap();
                assert!(FrozenPolicy::capture_resumed(t, boundary, parent, &p, 1).is_err());
                assert!(FrozenPolicy::capture_resumed(t, boundary, parent, &p, u64::MAX).is_err());
                assert_eq!(source.fingerprint(), expected_restarted[&boundary].2);
                assert!(
                    restarted_overlay
                        .cycle(&source, limits())
                        .unwrap()
                        .committed
                );
                assert_eq!(raw(t), expected_restarted[&boundary].0);
                assert_eq!(
                    restarted_overlay.bytes().unwrap(),
                    expected_restarted[&boundary].1
                );
            });
            assert_eq!(restarted.iterations.load(Relaxed), 2);
            assert_eq!(raw(&restarted), raw(&control));
            fs::remove_file(&native_file).unwrap();
            fs::remove_file(&boundary_two_overlay).unwrap();
            fs::remove_file(&checkpoint).unwrap();
            fs::write(&checkpoint, b"old phi format").unwrap();
            assert!(Overlay::load(&checkpoint, &p, None).is_err());
            fs::remove_file(checkpoint).unwrap();
        });
}
#[test]
fn separate_effects_of_zero_opponent_action_and_missing_hero_row() {
    let p = test_profile(11, 0);
    let deal = Deal::random(&mut Rng::new(11));
    let (_, root, _, _) = path(&p, &deal, &[]);
    let (hero, key, _, _) = path(&p, &deal, &[Action::CheckCall]);
    for (positive, exists) in [(true, true), (false, true), (true, false)] {
        let mut rows = BTreeMap::from([(root, vec![1, i32::from(positive)])]);
        if exists {
            rows.insert(key, vec![0, 9]);
        }
        let f = FrozenPolicy::from_rows(&p, 0, rows).unwrap();
        for legacy in [true, false] {
            let mut counts = Counts::new();
            run_walk(&f, hero, deal, 11, legacy, &mut counts).unwrap();
            assert_eq!(counts.contains_key(&key), !legacy || (exists && positive));
        }
    }
}

#[test]
fn expired_deadline_and_all_legal_actions() {
    let p = Profile::initial(GameConfig::default(), BetSizing::default(), 11).unwrap();
    let f = FrozenPolicy::initial(&p).unwrap();
    let deal = Deal::random(&mut Rng::new(11));
    let mut counts = Counts::new();
    let report = PassReport {
        seat: 3,
        stream_seed: 11,
        hole: deal.holes[3],
        preflop_class: 0,
        nodes: 0,
        hero_updates: 0,
        missing_rows: 0,
        zero_opponent_branches: 0,
        status: "complete",
        seconds: 0.0,
    };
    let mut walk = Walk {
        source: &f,
        hero: 3,
        legacy: false,
        rng: Rng::new(11),
        deal,
        report,
        limits: limits(),
        deadline: Instant::now(),
        counts: &mut counts,
    };
    walk.visit(State::new(&p.game), HistKey::new()).unwrap();
    assert_eq!(walk.report.status, "deadline");
    assert_eq!(walk.report.hero_updates, 0);
    let overlay = Overlay::new(p.clone()).unwrap();
    let result = overlay.query(&[], deal.holes[3]).unwrap();
    let (_, _, actions, _) = path(&p, &deal, &[]);
    assert_eq!(actions.len(), 5);
    assert_eq!(result.iter().map(|r| r.0).collect::<Vec<_>>(), actions);
    assert!(result.iter().all(|r| r.1 == 0.2));
    assert!(overlay.query(&[5], deal.holes[3]).is_err());
}
