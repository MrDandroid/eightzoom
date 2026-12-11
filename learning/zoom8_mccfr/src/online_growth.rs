//! Capacity and admission decisions at joined batch boundaries, with stable logical offsets.
use super::{BatchCapacity, RuntimeStore};
use serde_json::Value;
use std::io;

// Keep the 64 GiB floor for all existing Linux online runs, including older
// builds without server-ram64. Windows uses the desktop trainer's 4 GiB floor.
#[cfg(windows)]
pub(super) const RAM_FLOOR: u64 = zoom8_mccfr::AVAILABLE_RAM_FLOOR_BYTES;
#[cfg(not(windows))]
pub(super) const RAM_FLOOR: u64 = 64 << 30;
const MAX_CELLS: u64 = 1 << 46;

/// Reserve transient writer buffers as well as growth while the next batch runs.
/// An unexpected change in another process's usage is checked again by the supervisor.
pub(super) fn working_reserve(new_rows: u64, new_slots: u64) -> u64 {
    // The native checkpoint writer streams bounded blocks; it uses at most four zstd workers.
    // Allow for slot materialization, flags, and new outside-index entries during the batch.
    (256u64 << 20)
        .saturating_add(new_rows.saturating_mul(32))
        .saturating_add(new_slots.saturating_mul(8))
}

pub(super) fn next_arena_capacity(
    capacity: usize,
    used: u64,
    batch_slots: u64,
) -> io::Result<usize> {
    let batch_slots = batch_slots.max(1);
    let before_next = used.saturating_add(batch_slots.saturating_mul(2));
    if before_next < (capacity as u64) * 4 / 5 {
        return Ok(capacity);
    }
    // Only the pointer directories grow. Payload pages remain in place and are
    // allocated as touched. Grow enough to avoid reallocating them every batch.
    let step = batch_slots
        .saturating_mul(8)
        .max((capacity as u64 / 16).max(8192));
    let wanted = before_next
        .saturating_add(step)
        .saturating_mul(5)
        .div_ceil(4);
    if wanted > MAX_CELLS {
        return Err(io::Error::other("packed offset space exhausted"));
    }
    usize::try_from(wanted).map_err(io::Error::other)
}

impl RuntimeStore {
    /// These are initial address-space dimensions only. The frozen plan, seed
    /// and checkpoint logical records do not depend on them. A resume starts
    /// with enough room for the actual live records (including skew headroom).
    pub(super) fn online_geometry(&self, marker: Option<&Value>) -> io::Result<Self> {
        let (rows, slots, batch_rows, batch_slots) = match marker {
            Some(m) => {
                let guard: BatchCapacity = serde_json::from_value(m["capacity_guard"].clone())?;
                if m["infosets"].as_u64() != Some(guard.rows)
                    || m["slots"].as_u64() != Some(guard.slots)
                {
                    return Err(io::Error::other(
                        "checkpoint counts differ from its capacity history",
                    ));
                }
                (
                    guard.rows,
                    guard.slots,
                    guard.max_batch_new_rows,
                    guard.max_batch_new_slots,
                )
            }
            None => (0, 0, 0, 0),
        };
        let physical_rows = rows
            .saturating_add(batch_rows.saturating_mul(2))
            .saturating_mul(100)
            .div_ceil(59)
            .max(1 << 22);
        let cells = slots
            .saturating_add(batch_slots.saturating_mul(4))
            .saturating_mul(100)
            .div_ceil(75)
            .max(1 << 24);
        if cells > MAX_CELLS || physical_rows > MAX_CELLS {
            return Err(io::Error::other("checkpoint outside addressable capacity"));
        }
        let mut r = *self;
        r.max_infosets = usize::try_from(physical_rows * 7 / 10).map_err(io::Error::other)?;
        r.arena_slots = usize::try_from(cells).map_err(io::Error::other)?;
        r.index_gb = (physical_rows * 16) as f64 / 1e9;
        r.arena_gb = (cells * 4) as f64 / 1e9;
        r.budget_gb = r.index_gb + r.arena_gb;
        r.custom_geometry = true;
        Ok(r)
    }
}

impl RuntimeStore {
    pub(super) fn reserve_online_index(
        &self,
        run: &std::path::Path,
        checkpoint: Option<&std::path::Path>,
        marker: Option<&Value>,
        configured_batch: u64,
    ) -> io::Result<Self> {
        let (used, batch_rows, batch_slots) = if let Some(marker) = marker {
            let guard: BatchCapacity = serde_json::from_value(marker["capacity_guard"].clone())?;
            (guard.slots, guard.max_batch_new_rows, guard.max_batch_new_slots)
        } else {
            (0, 0, 0)
        };
        let mut sidecar_bytes: u64 = 0;
        if let Some(dir) = checkpoint {
            for name in [super::FILL_FILE, super::STREET_FILE] {
                match std::fs::metadata(dir.join(name)) {
                    Ok(m) => sidecar_bytes = sidecar_bytes.saturating_add(m.len()),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
        }
        let (available, _) = super::disk_live::resources(run)?;
        let base = super::Store::initial_online_index_capacity(self.max_infosets) as u64;
        let wanted = zoom8_mccfr::index_reserve::initial_index_slots(
            base, used, sidecar_bytes, available, RAM_FLOOR,
            working_reserve(batch_rows.max(configured_batch), batch_slots.max(configured_batch)),
        );
        let mut reserved = *self;
        if wanted > base {
            reserved.max_infosets = usize::try_from(wanted * 7 / 10).map_err(io::Error::other)?;
            reserved.index_gb = (wanted * 16) as f64 / 1e9;
            reserved.budget_gb = reserved.index_gb + reserved.arena_gb;
        }
        println!("{}", serde_json::json!({"phase":"index_reservation",
            "available_bytes":available, "ram_floor_bytes":RAM_FLOOR,
            "baseline_slots":base,
            "physical_slots":super::Store::initial_online_index_capacity(reserved.max_infosets)}));
        Ok(reserved)
    }

    pub(super) fn load_online(
        &self,
        run: &std::path::Path,
        path: Option<&std::path::Path>,
        marker: Option<&Value>,
    ) -> io::Result<super::Store> {
        let stop = std::env::var_os("ZOOM8_STOP_FILE").map(std::path::PathBuf::from);
        let mut checked = None;
        let mut guard = || -> io::Result<()> {
            if checked.is_some_and(|t: std::time::Instant| t.elapsed().as_millis() < 200) {
                return Ok(());
            }
            checked = Some(std::time::Instant::now());
            if stop.as_ref().is_some_and(|p| p.exists()) {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "stop_file"));
            }
            let (ram, disk) = super::disk_live::resources(run)?;
            if ram < RAM_FLOOR + (256 << 20) {
                return Err(io::Error::new(io::ErrorKind::OutOfMemory, "ram_floor"));
            }
            if disk <= super::disk_live::DISK_FLOOR {
                return Err(io::Error::new(
                    io::ErrorKind::StorageFull,
                    "disk_save_reserve",
                ));
            }
            Ok(())
        };
        guard()?;
        let Some(path) = path else {
            return Ok(super::Store::with_online_packed_index(
                self.arena_slots,
                self.max_infosets,
            ));
        };
        let load = || {
            super::io::load_online_packed(
                path,
                marker,
                self.arena_slots,
                self.max_infosets,
                true,
                guard,
            )
        };
        let interleaved = cfg!(target_os = "linux")
            && std::env::var("ZOOM8_NUMA_INTERLEAVE").as_deref() == Ok("1");
        if let Some(n) = super::restore_workers(self.threads, interleaved) {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .map_err(io::Error::other)?
                .install(load)
        } else {
            load()
        }
    }
}

impl super::TrainingCheckpoints<'_> {
    /// Called after all preceding training workers (including nested work) join.
    /// Only this path has exclusive access to the descriptors' physical geometry.
    pub(super) fn prepare_online(
        &mut self,
        trainer: &mut super::Trainer<'_, impl super::Bucketer>,
        iteration: u64,
        forced_key: Option<u64>,
    ) -> bool {
        let history = self
            .capacity
            .as_ref()
            .expect("online store requires capacity history");
        let rows = trainer.store.infosets() as u64;
        let used = trainer.store.used_slots();
        let new_rows = history.max_batch_new_rows.max(trainer.batch_size);
        let new_slots = history.max_batch_new_slots.max(new_rows);
        let next_slots = next_arena_capacity(trainer.store.capacity(), used, new_slots)
            .expect("cannot address next arena segment");
        let fill = trainer.pl_recording.as_ref().map_or(0, |r| r.fill_len());
        let has_sum = self.snapshot_count > 0
            || iteration.saturating_add(trainer.batch_size) >= self.config.schedule.avg_after;
        let (save, temp) = self.save_space_counts(
            rows.saturating_add(new_rows),
            used.saturating_add(new_slots),
            fill.saturating_add(new_rows),
            has_sum,
        );
        let min_capacity = rows
            .saturating_add(new_rows.saturating_mul(2))
            .saturating_add(1)
            .saturating_mul(100)
            .div_ceil(trainer.index_guard_pct as u64) as usize;
        let mut forced = forced_key;
        loop {
            let (free_ram, free_disk) = match super::disk_live::resources(self.run) {
                Ok(pair) => pair,
                Err(_) => {
                    self.disk_stop = Some("resource_meter_error");
                    return false;
                }
            };
            let disk_needed = super::disk_live::DISK_FLOOR
                .saturating_add(save.saturating_sub(self.reclaimable_bytes))
                .saturating_add(temp);
            if free_disk <= disk_needed {
                self.disk_stop = Some("disk_save_reserve");
                return false;
            }
            let arena_peak = trainer
                .store
                .arena_growth_peak_bytes(next_slots)
                .unwrap()
                .saturating_add(
                    trainer
                        .street_stats
                        .as_ref()
                        .map_or(0, |s| s.arena_growth_peak_bytes(next_slots).unwrap()),
                )
                .saturating_add(
                    trainer
                        .pl_recording
                        .as_ref()
                        .map_or(0, |p| p.partition_growth_peak_bytes(next_slots)),
                );
            let required = RAM_FLOOR
                .saturating_add(working_reserve(new_rows, new_slots))
                .saturating_add(arena_peak);
            if free_ram <= required {
                self.disk_stop = Some("ram_floor");
                return false;
            }
            let force = forced.take();
            #[cfg(all(test, feature = "online-qa"))]
            let request = match force {
                Some(key) => trainer.store.online_index_plan_for_key(key),
                None => trainer
                    .store
                    .online_index_plan_covering(new_rows as usize, min_capacity),
            };
            #[cfg(not(all(test, feature = "online-qa")))]
            let request = {
                assert!(force.is_none());
                trainer
                    .store
                    .online_index_plan_covering(new_rows as usize, min_capacity)
            };
            let request = request.expect("invalid online growth plan");
            let plan = request.within_peak(free_ram - required);
            if plan.splits == 0 && trainer.store.index_capacity() < min_capacity {
                assert!(request.splits > 0, "no addressable leaf to expand");
                self.disk_stop = Some("ram_floor");
                return false;
            }
            if plan.splits == 0 && next_slots == trainer.store.capacity() {
                return true;
            }
            let now = std::time::Instant::now();
            let store = std::sync::Arc::get_mut(&mut trainer.store)
                .expect("training work still owns the store at the joined boundary");
            if plan.splits > 0 {
                store
                    .grow_online_index(&plan)
                    .expect("online index migration failed");
            }
            if next_slots > store.capacity() {
                store
                    .grow_arena(next_slots)
                    .expect("online arena migration failed");
                if let Some(s) = &mut trainer.street_stats {
                    s.grow_arena(next_slots)
                        .expect("street directory migration failed");
                }
                if let Some(p) = &mut trainer.pl_recording {
                    p.grow_partitions(next_slots)
                        .expect("ledger directory migration failed");
                }
            }
            println!(
                "{}",
                serde_json::json!({"phase":"online_growth","progress":iteration,"splits":plan.splits,
                "rows":rows,"slots":used,"index_capacity":store.index_capacity(),"arena_capacity":store.capacity(),
                "peak_reservation_bytes":plan.peak_bytes.saturating_add(arena_peak),"available_before_bytes":free_ram,
                "seconds":now.elapsed().as_secs_f64()})
            );
            // A busy table might need more than the bounded number of leaves in
            // a single plan. Re-meter and keep the same frontier until ready.
            if store.index_capacity() >= min_capacity {
                return true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arena_grows_before_the_next_batch_without_repeated_tiny_resizes() {
        assert_eq!(next_arena_capacity(500_000, 200_000, 123).unwrap(), 500_000);
        let grown = next_arena_capacity(500_000, 399_980, 1024).unwrap();
        assert!(grown > 500_000);
        assert_eq!(next_arena_capacity(grown, 400_000, 1024).unwrap(), grown);
        assert!(next_arena_capacity(1 << 46, 1 << 46, 1).is_err());
    }
}
