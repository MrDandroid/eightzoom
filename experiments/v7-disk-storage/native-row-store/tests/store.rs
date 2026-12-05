use native_row_store::{Options, Row, Store};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Barrier};

fn folder(label: &str) -> PathBuf {
    let base = std::env::var_os("EZ_BINARY_TEST_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let p = base.join(format!("binary-row-{label}-{}", std::process::id()));
    fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn same_key_immediately_visible_to_twenty_threads_before_save() {
    let path = folder("visible");
    let store = Arc::new(Store::open(&path, Options::default()).unwrap());
    let gate = Arc::new(Barrier::new(20));
    std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..20)
            .map(|_| {
                let s = store.clone();
                let b = gate.clone();
                scope.spawn(move || {
                    let (first, _) = s.visit(u64::MAX, 8, true, Some(15), 1).unwrap();
                    b.wait();
                    assert_eq!(s.read(u64::MAX).unwrap().unwrap().values()[15], 20);
                    first as usize
                })
            })
            .collect();
        assert_eq!(
            jobs.into_iter().map(|j| j.join().unwrap()).sum::<usize>(),
            1
        );
    });
    assert!(store.visit(u64::MAX, 7, true, None, 0).is_err());
    assert!(store.visit(3, 2, false, Some(2), 1).is_err());
    assert!(store.read(3).unwrap().is_none());
    store.checkpoint().unwrap();
    drop(store);
    let s = Store::open(&path, Options::default()).unwrap();
    assert_eq!(s.read(u64::MAX).unwrap().unwrap().values()[15], 20);
    drop(s);
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn bounded_spills_preserve_counters_and_abort_an_unpublished_epoch() {
    let path = folder("spills");
    let opts = Options {
        shards: 2,
        batch_rows: 2,
        hot_rows: 0,
        ..Default::default()
    };
    let s = Store::open(&path, opts).unwrap();
    for k in 1..=1024 {
        assert!(s.visit(k, 2, true, Some(0), i32::MIN).unwrap().0);
    }
    for k in 1..=1024 {
        assert!(!s.visit(k, 2, true, Some(0), -50).unwrap().0);
        s.visit(k, 2, true, Some(2), i32::MAX).unwrap();
        assert_eq!(
            s.visit(k, 2, true, Some(2), 23).unwrap().1.values(),
            &[i32::MIN, 0, i32::MAX, 0]
        );
    }
    let mut unsigned_keys = Vec::new();
    s.scan(|key, _| {
        unsigned_keys.push(key);
        Ok(())
    })
    .unwrap();
    unsigned_keys.sort_unstable();
    assert!(unsigned_keys.iter().copied().eq(1..=1024));
    s.checkpoint().unwrap();
    for k in 1..=2048 {
        s.visit(k, 2, true, Some(1), 4).unwrap();
    }
    drop(s);
    let s = Store::open(&path, opts).unwrap();
    assert!(s.read(1025).unwrap().is_none());
    for k in 1..=1024 {
        assert_eq!(
            s.read(k).unwrap().unwrap().values(),
            &[i32::MIN, 0, i32::MAX, 0]
        );
    }
    drop(s);
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn failed_duplicate_bulk_import_has_no_published_partial_rows() {
    let path = folder("bulk");
    let s = Store::open(&path, Options::default()).unwrap();
    let row = Row::new(2, false, &[-32100, 200000]).unwrap();
    assert!(s.bulk_load([(0, row), (0, row)]).is_err());
    assert!(s.read(0).unwrap().is_none());
    s.bulk_load([(0, row), (u64::MAX, row)]).unwrap();
    assert_eq!(s.read(0).unwrap().unwrap(), row);
    assert!(s.bulk_load([(2, row)]).is_err());
    drop(s);
    fs::remove_dir_all(path).unwrap();
}

#[test]
fn checkpoints_concurrent_with_visits_publish_every_shared_update_once() {
    let path = folder("concurrent-checkpoint");
    let opts = Options {
        shards: 20,
        batch_rows: 4,
        hot_rows: 20,
        ..Default::default()
    };
    let store = Store::open(&path, opts).unwrap();
    let starting = Barrier::new(21);
    std::thread::scope(|scope| {
        for _ in 0..20 {
            scope.spawn(|| {
                starting.wait();
                for k in 0..160 {
                    store.visit(k, 4, true, Some(7), 1).unwrap();
                }
            });
        }
        starting.wait();
        for _ in 0..5 {
            store.checkpoint().unwrap();
        }
    });
    store.checkpoint().unwrap();
    drop(store);
    assert!(Store::open(&path, Options { shards: 1, ..opts }).is_err());
    let reopened = Store::open(&path, opts).unwrap();
    let mut seen = 0;
    reopened
        .scan(|_, row| {
            assert_eq!(row.values(), &[0, 0, 0, 0, 0, 0, 0, 20]);
            seen += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(seen, 160);
    drop(reopened);
    fs::remove_dir_all(path).unwrap();
}
