//! Bounded, cancellable preparation of private, still-empty generation pages.
//! The controller lives on the joined training thread. Only a dedicated writer pool
//! can access the spare Leaf before it is handed to the live index.
use super::disk_live;
use std::{
    io,
    path::{Path, PathBuf},
    sync::{
        atomic::{
            AtomicBool, AtomicU64,
            Ordering::{Acquire, Release},
        },
        Arc,
    },
    thread::JoinHandle,
    time::Instant,
};
use zoom8_mccfr::store::PreparedStage;

pub(super) struct Outcome {
    pub stage: Option<PreparedStage>,
    pub seconds: f64,
}
struct Job {
    slots: usize,
    remaining: Arc<AtomicU64>,
    floors: Arc<[AtomicU64; 2]>,
    cancel: Arc<AtomicBool>,
    handle: Option<JoinHandle<io::Result<Outcome>>>,
}
impl Drop for Job {
    fn drop(&mut self) {
        self.cancel.store(true, Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}
pub(super) struct Preparer {
    pub workers: usize,
    pub overlap: bool,
    job: Option<Job>,
}
impl Preparer {
    pub(super) fn new() -> Self {
        let workers = std::env::var("ZOOM8_STAGE_PREP_WORKERS")
            .map_or(0, |s| s.parse().expect("invalid preparation worker count"));
        assert!(
            matches!(workers, 0 | 1 | 4 | 8),
            "preparation width must be 0, 1, 4 or 8"
        );
        let overlap = match std::env::var("ZOOM8_STAGE_PREP_MODE").as_deref() {
            Err(_) | Ok("overlap") => true,
            Ok("sync") => false,
            _ => panic!("unknown stage preparation mode"),
        };
        Self {
            workers,
            overlap,
            job: None,
        }
    }
    pub(super) fn active(&self) -> bool {
        self.job.is_some()
    }
    pub(super) fn slots(&self) -> Option<usize> {
        self.job.as_ref().map(|j| j.slots)
    }
    pub(super) fn cancel(&mut self) {
        drop(self.job.take())
    }
    pub(super) fn remaining(&self) -> u64 {
        self.job.as_ref().map_or(0, |j| j.remaining.load(Acquire))
    }
    pub(super) fn raise_floors(&self, ram: u64, disk: u64) {
        if let Some(job) = &self.job {
            job.floors[0].fetch_max(ram, Release);
            job.floors[1].fetch_max(disk, Release);
        }
    }
    pub(super) fn launch(
        &mut self,
        run: &Path,
        slots: usize,
        other_ram: u64,
        free_disk_floor: u64,
    ) -> io::Result<()> {
        assert!(self.job.is_none() && self.workers > 0);
        let stop = std::env::var_os("ZOOM8_STOP_FILE").map(PathBuf::from);
        let remaining = Arc::new(AtomicU64::new(PreparedStage::bytes(slots)));
        let cancel = Arc::new(AtomicBool::new(false));
        let floors = Arc::new([AtomicU64::new(other_ram), AtomicU64::new(free_disk_floor)]);
        let guard = floors.clone();
        let (r, c, run, workers) = (
            remaining.clone(),
            cancel.clone(),
            run.to_owned(),
            self.workers,
        );
        let handle = std::thread::Builder::new()
            .name("v7-empty-stage".into())
            .spawn(move || {
                let begin = Instant::now();
                let result = PreparedStage::prepare(slots, workers, |uncommitted| {
                    r.store(uncommitted, Release);
                    if c.load(Acquire) || stop.as_ref().is_some_and(|s| s.exists()) {
                        return Ok(false);
                    }
                    let (ram, disk) = disk_live::resources(&run)?;
                    Ok(ram
                        > guard[0]
                            .load(Acquire)
                            .saturating_add(uncommitted)
                            .saturating_add((workers as u64) << 20)
                        && disk > guard[1].load(Acquire))
                });
                r.store(0, Release);
                Ok(Outcome {
                    stage: result?,
                    seconds: begin.elapsed().as_secs_f64(),
                })
            })?;
        self.job = Some(Job {
            slots,
            remaining,
            floors,
            cancel,
            handle: Some(handle),
        });
        Ok(())
    }
    pub(super) fn finish(&mut self) -> io::Result<Outcome> {
        let mut j = self.job.take().expect("no scheduled stage");
        j.handle
            .take()
            .unwrap()
            .join()
            .map_err(|_| io::Error::other("empty stage preparation panicked"))?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_prewriter_joins_cancels_and_declines_unaffordable_allocations() {
        let r = std::env::temp_dir();
        let mut p = Preparer {
            workers: 4,
            overlap: true,
            job: None,
        };
        p.launch(&r, 1 << 17, 0, 0).unwrap();
        assert_eq!(p.slots(), Some(1 << 17));
        let completed = p.finish().unwrap();
        assert_eq!(completed.stage.unwrap().capacity(), 1 << 17);
        assert!(!p.active() && p.remaining() == 0);
        p.launch(&r, 1 << 17, u64::MAX, 0).unwrap();
        assert!(p.finish().unwrap().stage.is_none());
        p.launch(&r, 1 << 18, 0, 0).unwrap();
        p.cancel();
        assert!(!p.active() && p.remaining() == 0);
    }
}
