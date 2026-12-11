//! Replay two frozen, tagged training frames through both index layouts.
//! This test changes the storage schedule only. The original key, action shape, offset,
//! and every ordered value come from the actual single-worker training run.
use rayon::prelude::*;
use serde_json::json;
use std::{fs, path::{Path, PathBuf}, sync::atomic::Ordering::Relaxed};
use zoom8_mccfr::{checkpoint_io as io, io::save_in_reference_order, store::{infoset_key, Store},
                  wide_snapshot::ResidentSnapshots};

const ADDRESS_MASK: u64 = (1 << 46) - 1;

#[derive(Clone, Copy)]
struct Row {
    history: u64,
    bucket: u32,
    offset: u64,
    shape: usize,
    avg: bool,
}

struct Frame {
    rows: Vec<Row>,
    cells: Vec<i32>,
}

fn u64le(s: &[u8]) -> u64 { u64::from_le_bytes(s[..8].try_into().unwrap()) }

fn read_frame(file: &Path) -> Frame {
    let raw = fs::read(file).unwrap();
    assert_eq!(&raw[..8], b"PLBP5\0\0\0");
    let (count, slots) = (u64le(&raw[8..]) as usize, u64le(&raw[16..]) as usize);
    let end = 24 + 18 * count;
    assert_eq!(raw.len(), end + slots * 4);
    let mut rows: Vec<_> = raw[24..end].chunks_exact(18).map(|s| {
        let key = u64le(s);
        let address = u64le(&s[8..]);
        let tag = address >> 46;
        assert!((1..=510).contains(&tag));
        let bucket = ((tag - 1) / 2) as u32;
        // Undo the tagged reversible storage key and verify the recovered input
        // against the production forward hash before using the public Store API.
        let mut h = (key & !1) | ((tag - 1) & 1);
        h ^= (h >> 31) ^ (h >> 62);
        h = h.wrapping_mul(0x319642b2d24d8ec3);
        h ^= (h >> 27) ^ (h >> 54);
        h = h.wrapping_mul(0x96de1b173f119089);
        h ^= (h >> 30) ^ (h >> 60);
        let history = h ^ (u64::from(bucket) + 1).wrapping_mul(0x9e3779b97f4a7c15);
        assert_eq!(infoset_key(history, bucket), key);
        Row { history, bucket, offset: address & ADDRESS_MASK, shape: s[16] as usize, avg: s[17] != 0 }
    }).collect();
    rows.sort_unstable_by_key(|r| r.offset);
    let cells = raw[end..].chunks_exact(4)
        .map(|v| i32::from_le_bytes(v.try_into().unwrap())).collect();
    Frame { rows, cells }
}

fn sha(path: &Path) -> String {
    zoom8_mccfr::checkpoint_encoding::sha_file(path).unwrap()
}

fn apply_frame(store: &mut Store, old: Option<&Frame>, next: &Frame) -> usize {
    let existing = store.infosets();
    assert_eq!(existing, old.map_or(0, |f| f.rows.len()));
    let mut splits = 0;
    for chunk in next.rows.chunks(4096) {
        let needed = ((store.infosets() + 2 * chunk.len() + 1) * 100).div_ceil(65);
        loop {
            let plan = store.online_index_plan_covering(chunk.len(), needed).unwrap().within_peak(256 << 20);
            if plan.splits == 0 { break; }
            splits += plan.splits;
            store.grow_online_index(&plan).unwrap();
            if store.index_capacity() >= needed { break; }
        }
        // Pin allocation order only; subsequent value updates and lookups run on 20 workers.
        for r in chunk {
            let slot = store.infoset(r.history, r.bucket, r.shape, 255, r.avg);
            assert_eq!(slot.offset, r.offset);
        }
        chunk.par_iter().for_each(|r| {
            let slot = store.lookup_shaped(r.history, r.bucket, r.shape, r.avg).unwrap();
            assert_eq!(slot.offset, r.offset);
            let start = slot.offset as usize;
            let len = r.shape * (1 + usize::from(r.avg));
            for (a, cell) in store.raw(slot.offset, len).iter().enumerate() {
                let previous = old.and_then(|f| f.cells.get(start+a)).copied().unwrap_or(0);
                let target = next.cells[start+a];
                assert_eq!(cell.load(Relaxed), previous);
                if previous != target {
                    assert_eq!(cell.fetch_add(target.wrapping_sub(previous), Relaxed), previous);
                }
                assert_eq!(cell.load(Relaxed), target);
            }
        });
    }
    assert_eq!(store.infosets(), next.rows.len());
    assert_eq!(store.used_slots(), next.cells.len() as u64);
    assert!(!store.is_full());
    assert_eq!(store.collisions(), 0);

    // Simultaneous updates to the same slot must also survive across a joined boundary.
    let r = next.rows[0];
    let x = next.cells[r.offset as usize];
    assert!(x < i32::MAX - 20);
    (0..20).into_par_iter().for_each(|_| {
        let slot = store.infoset(r.history, r.bucket, r.shape, 255, r.avg);
        store.regrets(slot).at(0).fetch_add(1, Relaxed);
    });
    let slot = store.lookup_identified(r.history, r.bucket).unwrap();
    assert_eq!(store.regrets(slot).at(0).fetch_add(-20, Relaxed), x+20);
    splits
}

#[test]
#[ignore = "requires two frozen, real V7 tagged checkpoints and a private output directory"]
fn replay_frozen_training_frames() {
    let env_path = |key| PathBuf::from(std::env::var_os(key).unwrap());
    let early_path = env_path("ZOOM8_REPLAY_EARLY");
    let late_path = env_path("ZOOM8_REPLAY_LATE");
    let root = env_path("ZOOM8_REPLAY_OUTPUT");
    fs::create_dir(&root).unwrap();
    let early = read_frame(&early_path);
    let late = read_frame(&late_path);
    assert!(late.rows.len() > early.rows.len());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(20).build().unwrap();
    let mut result = vec![];
    pool.install(|| {
        for (arm, initial) in [("old", 58_720), ("paced", 117_440)] {
            let dir = root.join(arm);
            fs::create_dir(&dir).unwrap();
            let mut st = Store::with_online_packed_index(late.cells.len()+256, initial);
            if arm == "paced" { st.enable_paced_growth(); }
            let mut sums = ResidentSnapshots::load(&st, None).unwrap();
            let mut splits = 0;
            for (index, (previous, frame, reference)) in
                [(None, &early, &early_path), (Some(&early), &late, &late_path)].into_iter().enumerate() {
                splits += apply_frame(&mut st, previous, frame);
                sums.fold(&st).unwrap();
                let raw = dir.join(format!("frame-{index}.bin"));
                let avg = dir.join(format!("frame-{index}.sum"));
                sums.save(&avg).unwrap();
                io::save(&st, &raw).unwrap();
                let rows = st.infosets();
                drop(st);
                st = io::load_online_packed(&raw, None, late.cells.len()+256, rows*2, true, || Ok(())).unwrap();
                if arm == "paced" { st.enable_paced_growth(); }
                sums = ResidentSnapshots::load(&st, Some(&avg)).unwrap();
                assert_eq!(sums.count(), index+1);
                let ordered = dir.join(format!("ordered-{index}.bin"));
                save_in_reference_order(&st, reference, &ordered).unwrap();
                assert_eq!(sha(&ordered), sha(reference), "all restored rows and cell values must match");
            }
            assert!(splits>0);
            let avg = dir.join("frame-1.sum");
            zoom8_mccfr::wide_snapshot::export_in_place(&st, Some(&avg)).unwrap();
            let export = dir.join("export.bin");
            save_in_reference_order(&st, &late_path, &export).unwrap();
            result.push(json!({"arm":arm,"splits":splits,"rows":st.infosets(),"slots":st.used_slots(),
                    "early_snapshot":sha(&dir.join("frame-0.sum")),"late_snapshot":sha(&avg),"export":sha(&export)}));
        }
    });
    for key in ["rows","slots","early_snapshot","late_snapshot","export"] { assert_eq!(result[0][key], result[1][key]); }
    fs::write(root.join("comparison.json"), serde_json::to_vec_pretty(&result).unwrap()).unwrap();
}
