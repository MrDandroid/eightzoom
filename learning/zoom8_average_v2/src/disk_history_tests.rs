use super::*;
use crate::{FrozenPolicy, Profile};
use std::collections::BTreeMap;
use zoom8_mccfr::{
    game::{abstract_actions, ActionList, BetSizing, GameConfig, HistKey, State},
    store::infoset_key,
};
fn fixture() -> (PathBuf, Profile, Vec<FrozenPolicy>) {
    let d = PathBuf::from(format!(
        "E:/eightzoom/outputs/zoom8-test-temp/disk-history-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&d).unwrap();
    let p = Profile::initial(GameConfig::default(), BetSizing::default(), 11).unwrap();
    let mut menu = ActionList::new();
    abstract_actions(&State::new(&p.game), &p.sizing, &mut menu);
    let sources = (0..6)
        .map(|i| {
            let mut rows = BTreeMap::new();
            for b in 0..169 {
                if i == 2 && b % 2 == 0 {
                    continue;
                }
                let mut r = vec![0; menu.len()];
                r[0] = i + 1;
                r[1] = 7 - i;
                rows.insert(infoset_key(HistKey::new().key(), b), r);
            }
            FrozenPolicy::from_rows(&p, i as u64, rows).unwrap()
        })
        .collect();
    (d, p, sources)
}
#[test]
fn segmented_import_append_resume_and_own_reach_match_reference() {
    let (d, p, sources) = fixture();
    let mut old = temporal::Builder::new(p.clone()).unwrap();
    for s in &sources[..3] {
        old.push_policy(s).unwrap();
    }
    let legacy = d.join("old.pack");
    old.save_new(&legacy).unwrap();
    let original = sha_file(&legacy).unwrap();
    let mut w = Writer::import_legacy(&legacy, &original, &p, &d.join("parts"), 2, 8192).unwrap();
    for s in &sources[3..5] {
        w.push_policy(s).unwrap();
    }
    let index = d.join("index.json");
    w.save_new(&index).unwrap();
    let mut resumed = Writer::resume(
        &index,
        &sha_file(&index).unwrap(),
        &p,
        &d.join("more"),
        2,
        8192,
    )
    .unwrap();
    resumed.push_policy(&sources[5]).unwrap();
    let index2 = d.join("index2.json");
    resumed.save_new(&index2).unwrap();
    let mut full = temporal::Builder::new(p.clone()).unwrap();
    for s in &sources {
        full.push_policy(s).unwrap();
    }
    let reference = d.join("all.pack");
    full.save_new(&reference).unwrap();
    let old = LazyAverage::load_archive(&reference, &p, 1024 * 1024, 6).unwrap();
    let new =
        LazyAverage::load_segmented(&index2, &sha_file(&index2).unwrap(), &p, 8192, 6).unwrap();
    let hero = State::new(&p.game).to_act().unwrap();
    let hashes = (0..6)
        .map(|i| {
            Reader::open(&index2, &sha_file(&index2).unwrap(), &p, 8192)
                .unwrap()
                .frame_sha(i)
                .unwrap()
                .to_owned()
        })
        .collect::<Vec<_>>();
    let bound = LazyAverage::load_bound_history(
        &index2,
        &sha_file(&index2).unwrap(),
        FORMAT,
        &p,
        &hashes,
        1024 * 1024,
        8192,
    )
    .unwrap();
    assert_eq!(
        bound.query(&[], hero, 0).unwrap(),
        new.query(&[], hero, 0).unwrap()
    );
    assert!(bound.history_dependencies().len() >= 3);
    let mut wrong = hashes.clone();
    wrong[0] = "a".repeat(64);
    assert!(LazyAverage::load_bound_history(
        &index2,
        &sha_file(&index2).unwrap(),
        FORMAT,
        &p,
        &wrong,
        1024 * 1024,
        8192
    )
    .is_err());
    for b in 0..169 {
        assert_eq!(
            old.query(&[], hero, b).unwrap(),
            new.query(&[], hero, b).unwrap()
        );
    }
    let r = Reader::open(&index2, &sha_file(&index2).unwrap(), &p, 8192).unwrap();
    r.verify_all().unwrap();
    assert_eq!(r.frame_count(), 6);
    assert!(r.cache_stats().peak_bytes <= 8192);
    assert_eq!(sha_file(&legacy).unwrap(), original);
    for (i, source) in sources.iter().enumerate() {
        let m = save_snapshot_new(&d.join(format!("source-{i}.bin")), source).unwrap();
        assert_eq!(r.frame_sha(i), Some(m.sha256.as_str()));
    }
}
#[test]
fn shared_cache_eviction_is_bounded_and_source_changes_fail_closed() {
    let (d, p, sources) = fixture();
    let mut w = Writer::new(&p, &d.join("parts"), 1, 4096).unwrap();
    for s in &sources {
        w.push_policy(s).unwrap();
    }
    let index = d.join("index.json");
    w.save_new(&index).unwrap();
    let digest = sha_file(&index).unwrap();
    let r = Reader::open(&index, &digest, &p, 4096).unwrap();
    for i in 0..6 {
        for b in 0..169 {
            r.policy(
                i,
                infoset_key(HistKey::new().key(), b),
                sources[0].rows.values().next().unwrap().len(),
            )
            .unwrap();
        }
    }
    let stats = r.cache_stats();
    assert!(stats.peak_bytes <= 4096);
    assert!(stats.misses > 6);
    assert!(Reader::open(&index, "bad", &p, 4096).is_err());
    assert!(Reader::open(&index, &digest, &p, 1).is_err());
    let segment = PathBuf::from(&r.index.chunks[0].path);
    let mut bytes = fs::read(&segment).unwrap();
    bytes[0] ^= 1;
    fs::write(&segment, bytes).unwrap();
    assert!(Reader::open(&index, &digest, &p, 4096).is_err());
}
#[test]
fn index_gap_wrong_profile_and_duplicate_publication_are_rejected() {
    let (d, p, sources) = fixture();
    let mut w = Writer::new(&p, &d.join("parts"), 2, 4096).unwrap();
    w.push_policy(&sources[0]).unwrap();
    assert!(w.push_policy(&sources[0]).is_err());
    let index = d.join("index.json");
    w.save_new(&index).unwrap();
    assert!(w.save_new(&index).is_err());
    let mut v: serde_json::Value = serde_json::from_slice(&fs::read(&index).unwrap()).unwrap();
    v["chunks"][0]["first_frame"] = serde_json::json!(1);
    let bad = d.join("gap.json");
    fs::write(&bad, serde_json::to_vec(&v).unwrap()).unwrap();
    assert!(Reader::open(&bad, &sha_file(&bad).unwrap(), &p, 4096).is_err());
    let mut other = p.clone();
    other.seed = 22;
    assert!(Reader::open(&index, &sha_file(&index).unwrap(), &other, 4096).is_err());
}

#[test]
fn segmented_nonempty_own_reach_has_independent_point_two_six_value() {
    let (d,p,_)=fixture();let mut state=State::new(&p.game);let hero=state.to_act().unwrap();let mut path=vec![];let mut hist=HistKey::new();let mut menu=ActionList::new();
    for action in [1,2]{abstract_actions(&state,&p.sizing,&mut menu);state.apply(menu.get(action));path.push(action);hist=hist.pushed(action);}
    while state.to_act()!=Some(hero){assert!(!state.is_terminal());abstract_actions(&state,&p.sizing,&mut menu);state.apply(menu.get(1));path.push(1);hist=hist.pushed(1);}
    abstract_actions(&state,&p.sizing,&mut menu);let n=menu.len();let mut root=ActionList::new();abstract_actions(&State::new(&p.game),&p.sizing,&mut root);
    let mut writer=Writer::new(&p,&d.join("weighted-parts"),1,4096).unwrap();
    for i in 0..2{let mut first=vec![0;root.len()];first[1]=if i==0{9}else{1};first[0]=10-first[1];let mut later=vec![0;n];later[0]=if i==0{2}else{8};later[1]=10-later[0];
        let source=FrozenPolicy::from_rows(&p,i,BTreeMap::from([(infoset_key(HistKey::new().key(),0),first),(infoset_key(hist.key(),0),later)])).unwrap();writer.push_policy(&source).unwrap();}
    let index=d.join("weighted.json");writer.save_new(&index).unwrap();let lazy=LazyAverage::load_segmented(&index,&sha_file(&index).unwrap(),&p,4096,2).unwrap();let q=lazy.query(&path,hero,0).unwrap();
    assert!((q.probabilities[0]-0.26).abs()<1e-7);assert!((q.probabilities[0]-0.5).abs()>0.1);assert!(lazy.history_cache_stats().unwrap().peak_bytes<=4096);
    let mut staged = lazy;
    let before = staged.query_frames(&path, hero, 0, 1, None).unwrap();
    assert!(staged.stage_midpoint_frames(1, 1).is_err());
    assert!(staged.stage_midpoint_frames(1, 1 << 20).unwrap() > 0);
    let after = staged.query_frames(&path, hero, 0, 1, None).unwrap();
    assert_eq!(before.probabilities, after.probabilities);
    assert_eq!(after.snapshots, 1);
    assert_eq!(q.probabilities, staged.query(&path, hero, 0).unwrap().probabilities);
}

#[test]
fn resume_ignores_published_but_uncommitted_segment_after_interruption(){
    let(d,p,sources)=fixture();let work=d.join("crash-parts");let mut w=Writer::new(&p,&work,1,4096).unwrap();w.push_policy(&sources[0]).unwrap();let index=d.join("durable.json");w.save_new(&index).unwrap();let hash=sha_file(&index).unwrap();
    {let mut interrupted=Writer::resume(&index,&hash,&p,&work,1,4096).unwrap();interrupted.push_policy(&sources[1]).unwrap();interrupted.push_policy(&sources[2]).unwrap();}
    let mut resumed=Writer::resume(&index,&hash,&p,&work,1,4096).unwrap();assert_eq!(resumed.frame_count(),1);resumed.push_policy(&sources[1]).unwrap();let next=d.join("next.json");resumed.save_new(&next).unwrap();
    let r=Reader::open(&next,&sha_file(&next).unwrap(),&p,4096).unwrap();assert_eq!(r.frame_count(),2);r.verify_all().unwrap();assert_eq!(sha_file(&index).unwrap(),hash);
}

#[test]
fn incremental_frames_keep_old_rows_and_restore_after_reset() {
    let (d,p,sources)=fixture();
    let mut w=Writer::new(&p,&d,4,8192).unwrap();
    let mut frame = crate::DeltaFrame { boundary:0,full:true,total_source_rows:2,
        rows:vec![(7,2|(1<<8)|(1<<10)), (9,2|(1<<8)|(1<<10)|(1<<11))],payload:vec![] };
    w.push_delta(&frame).unwrap();
    frame.boundary=1; frame.full=false; frame.rows=vec![(7,0)];
    w.push_delta(&frame).unwrap();
    let index=d.join("incremental-index.json");
    w.save_new(&index).unwrap();
    let sha=sha_file(&index).unwrap();
    let r=Reader::open(&index,&sha,&p,8192).unwrap();
    r.verify_all().unwrap();
    assert_eq!(r.policy(1,7,2).unwrap().sigma[..2], [0.5,0.5]);
    assert_eq!(r.policy(1,9,2).unwrap().sigma[..2], [0.,1.]);
    assert_eq!(r.policy(0,7,2).unwrap().sigma[..2], [1.,0.]);
    let mut resume=Writer::resume(&index,&sha,&p,&d,4,8192).unwrap();
    assert!(resume.needs_anchor());
    frame.boundary=2;
    assert!(resume.push_delta(&frame).is_err());
    resume.push_policy(&sources[2]).unwrap();
    let next=d.join("continued.json");
    resume.save_new(&next).unwrap();
    Reader::open(&next,&sha_file(&next).unwrap(),&p,8192).unwrap().verify_all().unwrap();
}
