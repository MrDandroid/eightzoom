use super::*;
use crate::lazy_average::{save_snapshot_new, LazyAverage};
use crate::{FrozenPolicy, Profile};
use std::{collections::BTreeMap, path::PathBuf};
use zoom8_mccfr::{
    game::{abstract_actions, ActionList, BetSizing, GameConfig, HistKey, State},
    store::infoset_key,
};
fn dir() -> PathBuf {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let p = PathBuf::from(format!(
        "E:/eightzoom/outputs/zoom8-test-temp/temporal-{}-{}",
        std::process::id(),
        N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&p).unwrap();
    p
}
fn fixture() -> (PathBuf, Profile, Vec<PathBuf>) {
    let d = dir();
    let p = Profile::initial(GameConfig::default(), BetSizing::default(), 11).unwrap();
    let mut menu = ActionList::new();
    abstract_actions(&State::new(&p.game), &p.sizing, &mut menu);
    let n = menu.len();
    let k = infoset_key(HistKey::new().key(), 0);
    let mut files = vec![];
    for (i, kind) in [1, 0, 2, 2].iter().enumerate() {
        let mut r = vec![0; n];
        if *kind == 1 {
            r[0] = 1;
        } else if *kind == 2 {
            r[0] = 2;
            r[1] = 3;
        }
        let rows = if *kind == 0 {
            BTreeMap::new()
        } else {
            BTreeMap::from([(k, r)])
        };
        let s = FrozenPolicy::from_rows(&p, i as u64, rows).unwrap();
        let f = d.join(format!("{i}.bin"));
        save_snapshot_new(&f, &s).unwrap();
        files.push(f);
    }
    (d, p, files)
}
#[test]
fn exact_restore_reset_reappear_and_prefix_queries() {
    let (d, p, files) = fixture();
    let mut b = Builder::new(p.clone()).unwrap();
    for f in &files {
        b.push_file(f, 1024 * 1024).unwrap();
    }
    let packed = d.join("all.pack");
    b.save_new(&packed).unwrap();
    let a = Archive::load(&packed, &p, 1024 * 1024).unwrap();
    for (i, f) in files.iter().enumerate() {
        let mut restored = Vec::new();
        a.restore_into(i, &mut restored).unwrap();
        assert_eq!(restored, std::fs::read(f).unwrap());
        let old = LazyAverage::load(&files[..=i], &p, 1024 * 1024).unwrap();
        let new = LazyAverage::load_archive(&packed, &p, 1024 * 1024, i + 1).unwrap();
        let hero = State::new(&p.game).to_act().unwrap();
        for bucket in 0..169 {
            assert_eq!(
                old.query(&[], hero, bucket).unwrap(),
                new.query(&[], hero, bucket).unwrap()
            );
        }
    }
    assert_eq!(a.event_count(), 3);
    assert!(b.save_new(&packed).is_err());
}
#[test]
fn resumed_builder_and_live_policy_are_byte_identical() {
    let (d, p, files) = fixture();
    let mut full = Builder::new(p.clone()).unwrap();
    for f in &files {
        full.push_file(f, 1024 * 1024).unwrap();
    }
    let all = d.join("full.pack");
    full.save_new(&all).unwrap();
    let mut prefix = Builder::new(p.clone()).unwrap();
    prefix.push_file(&files[0], 1024 * 1024).unwrap();
    prefix.push_file(&files[1], 1024 * 1024).unwrap();
    let base = d.join("base.pack");
    prefix.save_new(&base).unwrap();
    let archive = Archive::load(&base, &p, 1024 * 1024).unwrap();
    let mut resumed = Builder::resume(&archive).unwrap();
    for f in &files[2..] {
        resumed.push_file(f, 1024 * 1024).unwrap();
    }
    let dst = d.join("resumed.pack");
    resumed.save_new(&dst).unwrap();
    assert_eq!(std::fs::read(all).unwrap(), std::fs::read(dst).unwrap());
}
#[test]
fn offset_segment_restores_original_global_snapshot_bytes(){
    let(d,p,files)=fixture();let mut b=Builder::new_segment(p.clone(),2).unwrap();
    for f in &files[2..]{b.push_file(f,1024*1024).unwrap();}
    let path=d.join("tail.pack");b.save_new(&path).unwrap();
    let a=Archive::load(&path,&p,1024*1024).unwrap();assert_eq!(a.first_frame(),2);
    for(i,f)in files[2..].iter().enumerate(){let mut bytes=Vec::new();a.restore_into(i,&mut bytes).unwrap();assert_eq!(bytes,std::fs::read(f).unwrap());}
    let mut resumed=Builder::resume(&a).unwrap();assert!(resumed.push_file(&files[0],1024*1024).is_err());
}
#[test]
fn corruption_budget_profile_and_epoch_order_fail_closed() {
    let (d, p, files) = fixture();
    let mut b = Builder::new(p.clone()).unwrap();
    b.push_file(&files[0], 1024 * 1024).unwrap();
    assert!(b.push_file(&files[0], 1024 * 1024).is_err());
    let out = d.join("a.pack");
    b.save_new(&out).unwrap();
    assert!(Archive::load(&out, &p, 1).is_err());
    let mut other = p.clone();
    other.seed = 22;
    assert!(Archive::load(&out, &other, 1024 * 1024).is_err());
    let mut bytes = std::fs::read(&out).unwrap();
    bytes[0] ^= 1;
    let bad = d.join("bad.pack");
    std::fs::write(&bad, bytes).unwrap();
    assert!(Archive::load(&bad, &p, 1024 * 1024).is_err());
}

#[test]
fn recomputed_checksum_cannot_forge_original_snapshot_identity(){
    let(d,p,files)=fixture();let mut b=Builder::new(p.clone()).unwrap();for f in &files{b.push_file(f,1024*1024).unwrap();}
    let out=d.join("original.pack");b.save_new(&out).unwrap();let a=Archive::load(&out,&p,1024*1024).unwrap();
    let mut bytes=std::fs::read(out).unwrap();let code_at=a.events_start+4;let code=u32_at(&bytes,code_at);assert_eq!(code&MIXED,0);
    bytes[code_at..code_at+4].copy_from_slice(&(code^(1<<11)).to_le_bytes());let body=bytes.len()-32;
    let hash=ring::digest::digest(&ring::digest::SHA256,&bytes[..body]);bytes[body..].copy_from_slice(hash.as_ref());
    let bad=d.join("forged.pack");std::fs::write(&bad,bytes).unwrap();
    assert!(Archive::load(&bad,&p,1024*1024).is_ok());
    assert!(LazyAverage::load_archive(&bad,&p,1024*1024,4).is_err());
}

#[test]
fn live_policy_ingestion_matches_file_ingestion_exactly(){
    let(d,p,_)=fixture();let mut menu=ActionList::new();abstract_actions(&State::new(&p.game),&p.sizing,&mut menu);
    let key=infoset_key(HistKey::new().key(),5);let mut live=Builder::new(p.clone()).unwrap();let mut file=Builder::new(p.clone()).unwrap();
    for i in 0..4{let mut row=vec![0;menu.len()];row[0]=i+1;row[1]=4-i;let source=FrozenPolicy::from_rows(&p,i as u64,BTreeMap::from([(key,row)])).unwrap();
        let path=d.join(format!("live-{i}.bin"));let expected=save_snapshot_new(&path,&source).unwrap();file.push_file(&path,1024*1024).unwrap();live.push_policy(&source).unwrap();
        assert_eq!(serde_json::to_value(expected).unwrap(),serde_json::to_value(live.last_metadata().unwrap()).unwrap());}
    let a=d.join("live.pack");let b=d.join("files.pack");live.save_new(&a).unwrap();file.save_new(&b).unwrap();assert_eq!(std::fs::read(a).unwrap(),std::fs::read(b).unwrap());
}

#[test]
fn packed_own_reach_matches_independent_point_two_six_reference(){
    let d=dir();let p=Profile::initial(GameConfig::default(),BetSizing::default(),11).unwrap();let mut state=State::new(&p.game);
    let hero=state.to_act().unwrap();let mut path=vec![];let mut hist=HistKey::new();let mut menu=ActionList::new();
    for action in [1,2]{abstract_actions(&state,&p.sizing,&mut menu);state.apply(menu.get(action));path.push(action);hist=hist.pushed(action);}
    while state.to_act()!=Some(hero){assert!(!state.is_terminal());abstract_actions(&state,&p.sizing,&mut menu);state.apply(menu.get(1));path.push(1);hist=hist.pushed(1);}
    abstract_actions(&state,&p.sizing,&mut menu);let n=menu.len();let mut rootmenu=ActionList::new();abstract_actions(&State::new(&p.game),&p.sizing,&mut rootmenu);
    let mut builder=Builder::new(p.clone()).unwrap();let mut files=vec![];
    for i in 0..2{let mut root=vec![0;rootmenu.len()];root[1]=if i==0{9}else{1};root[0]=10-root[1];let mut later=vec![0;n];later[0]=if i==0{2}else{8};later[1]=10-later[0];
        let source=FrozenPolicy::from_rows(&p,i,BTreeMap::from([(infoset_key(HistKey::new().key(),0),root),(infoset_key(hist.key(),0),later)])).unwrap();
        let file=d.join(format!("weighted-{i}.bin"));save_snapshot_new(&file,&source).unwrap();files.push(file);builder.push_policy(&source).unwrap();}
    let file=d.join("weighted.pack");builder.save_new(&file).unwrap();let old=LazyAverage::load(&files,&p,1024*1024).unwrap();let packed=LazyAverage::load_archive(&file,&p,1024*1024,2).unwrap();
    let a=old.query(&path,hero,0).unwrap();let b=packed.query(&path,hero,0).unwrap();assert_eq!(a,b);assert!((b.probabilities[0]-0.26).abs()<1e-7);assert!((b.probabilities[0]-0.5).abs()>0.1);
}

#[test]
fn incremental_identity_authenticates_policy_bytes_and_supports_snapshot_export() {
    let (d, profile, _) = fixture();
    let mut b = Builder::new(profile.clone()).unwrap();
    let mixture = [0.25f32.to_le_bytes(), 0.75f32.to_le_bytes()].concat();
    let pure = 2 | (1 << 8) | (1 << 10);
    let mixed = 2 | (2 << 8) | (1 << 10);
    let mut frame = crate::DeltaFrame {boundary:0, total_source_rows:4, full:true,
        rows:vec![(1,pure),(2,mixed)], payload:mixture};
    b.push_delta(&frame).unwrap();
    let first_id=b.last_metadata().unwrap().sha256;
    frame.full=false;
    frame.boundary=1;
    frame.rows=vec![(1,pure),(2,0),(3,pure)];
    frame.payload.clear();
    b.push_delta(&frame).unwrap();
    let path=d.join("delta.pack");
    b.save_new(&path).unwrap();
    let archive=Archive::load(&path,&profile,1_000_000).unwrap();
    let mut bytes=Vec::new();
    let exported=archive.restore_into(0,&mut bytes).unwrap();
    assert_ne!(first_id,exported);
    let snapshot=Snapshot::from_bytes(bytes,1_000_000).unwrap();
    assert_eq!(snapshot.header.rows,2);
    let mut rows=vec![];
    archive.for_each_policy(0,|key,p|rows.push((key,p.to_vec()))).unwrap();
    assert_eq!(rows,vec![(1,vec![1.,0.]),(2,vec![0.25,0.75])]);
    rows.clear();
    archive.for_each_policy(1,|key,p|rows.push((key,p.to_vec()))).unwrap();
    assert_eq!(rows,vec![(1,vec![1.,0.]),(3,vec![1.,0.])]);
    let mut bytes=fs::read(&path).unwrap();
    let at=archive.events_start+4;
    let code=u32_at(&bytes,at);
    bytes[at..at+4].copy_from_slice(&(code^(1<<11)).to_le_bytes());
    let body=bytes.len()-32;
    let hash=ring::digest::digest(&ring::digest::SHA256,&bytes[..body]);
    bytes[body..].copy_from_slice(hash.as_ref());
    let bad=d.join("changed-event.pack");
    fs::write(&bad,bytes).unwrap();
    assert!(Archive::load(&bad,&profile,1_000_000).err().unwrap().contains("identity"));
}
