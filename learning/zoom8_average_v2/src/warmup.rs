//! Bounded resource calibration. The trainer and postflop tables drop before averaging.
use serde_json::{json, Value};
use std::{path::Path, sync::atomic::Ordering::Relaxed, time::Instant};
use zoom8_average_v2::{FrozenPolicy, Profile};
use zoom8_mccfr::{
    game::{BetSizing, GameConfig, Street},
    sha_abstraction::tables::BucketTables,
    trainer::{Bucketer, Schedule, Trainer},
};
pub(crate) struct Tables(pub(crate) BucketTables);
impl Bucketer for Tables {
    #[cfg(feature = "public-state")]
    fn history_key(
        &self,
        state: &zoom8_mccfr::game::State,
        hist: &zoom8_mccfr::game::HistKey,
        sizing: &BetSizing,
    ) -> u64 {
        zoom8_mccfr::public_state::history_key(
            zoom8_mccfr::public_state::InformationMode::PublicStateV1,
            state,
            hist,
            sizing,
        )
    }
    fn bucket(&self, _: Street, hole: [u8; 2], board: &[u8]) -> u32 {
        self.0.bucket(hole, board)
    }
    fn n_buckets(&self, s: Street) -> u32 {
        if s == Street::Preflop {
            169
        } else {
            self.0.buckets[s.idx() - 1] as u32
        }
    }
}

pub(crate) fn table_digest(t: &BucketTables) -> Result<String, String> {
    if t.buckets != [200; 3] {
        return Err("warmup requires 200 postflop buckets on each street".into());
    }
    let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
    let mut bytes = [0u8; 8192];
    for table in [&t.flop, &t.turn, &t.river] {
        hash.update(&(table.len() as u64).to_le_bytes());
        for chunk in table.chunks(bytes.len() / 2) {
            for (dst, &id) in bytes.chunks_exact_mut(2).zip(chunk) {
                if id >= 200 {
                    return Err("out of range postflop bucket".into());
                }
                dst.copy_from_slice(&id.to_le_bytes());
            }
            hash.update(&bytes[..chunk.len() * 2]);
        }
    }
    let hash: String = hash
        .finish()
        .as_ref()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok(hash)
}

pub fn capture(path: &Path, n: u64, seed: u64) -> Result<(Profile, FrozenPolicy, Value), String> {
    if !(1..=1000).contains(&n) {
        return Err("warmup requires 1..=1000 iterations".into());
    }
    let start = Instant::now();
    let tables = Tables(BucketTables::load(path).map_err(|e| e.to_string())?);
    let parent = format!(
        "calibration-empty-store/postflop-200/sha256-{}",
        table_digest(&tables.0)?
    );
    let load_seconds = start.elapsed().as_secs_f64();
    let sched = Schedule {
        discount_interval: 1000,
        lcfr_until: 10000,
        prune_after: 5000,
        prune_prob: 0.95,
        prune_threshold: -300_000_000,
        strategy_interval: 1000,
        avg_after: 10000,
    };
    rayon::ThreadPoolBuilder::new().num_threads(1).build().map_err(|e|e.to_string())?.install(||{
        let mut t=Trainer::new(GameConfig::default(),BetSizing::default(),sched,&tables,1<<22,seed);
        t.batch_size=1;
        let profile=Profile::training(&t,&parent,n,1)?;
        let mut frozen=None;let mut capture_seconds=0.0;
        let run_start=Instant::now();
        t.run(0,n,|trainer,boundary,_|{
            if boundary==n{
                let started=Instant::now();
                frozen=Some(FrozenPolicy::capture(trainer,boundary,&parent,&profile));
                capture_seconds=started.elapsed().as_secs_f64();
            }
        });
        let info=json!({"requested_iterations":n,"completed_iterations":t.iterations.load(Relaxed),
            "halted":t.resource_halt.load(Relaxed)||t.store.is_full(),"legacy_average_triggers":t.average_triggers.load(Relaxed),
            "bucket_load_validate_seconds":load_seconds,"warmup_and_capture_seconds":run_start.elapsed().as_secs_f64(),
            "snapshot_capture_seconds":capture_seconds,"infosets_all_streets":t.store.infosets(),"store_capacity_slots":t.store.capacity(),"threads":1});
        eprintln!("{}",json!({"event":"warmup","seed":seed,"warmup":info}));
        let source=frozen.ok_or_else(||format!("warmup did not reach its requested quiescent boundary: {info}"))??;
        Ok((profile,source,info))
    })
}
