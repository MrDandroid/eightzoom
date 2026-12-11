//! Capacity and admission decisions at joined batch boundaries, with stable logical offsets.
use super::{BatchCapacity, RuntimeStore};
use serde_json::Value;
use std::io;

pub(super) const RAM_FLOOR: u64 = 64 << 30;
const MAX_CELLS: u64 = 1 << 46;

/// Try the same wide/normal widths as the fixed trainer, also allowing the
/// online admission check to decline a wide batch without ending the run.
pub(super) fn select_batch(
    configured: u64,
    threads: usize,
    spare_rows: u64,
    spare_slots: u64,
    mut admitted: impl FnMut(u64) -> bool,
) -> Option<u64> {
    if configured == 256 {
        let [wide, normal] = super::resident_promoted_widths(threads);
        let fits = |n| spare_rows >= n * 4096 && spare_slots >= n * 65536;
        if wide > configured && fits(wide) && admitted(wide) {
            return Some(wide);
        }
        if normal > configured && normal != wide && fits(normal) && admitted(normal) {
            return Some(normal);
        }
    }
    admitted(configured).then_some(configured)
}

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

// Formal host profile measured 6.40 non-index bytes per recorded row. Budget
// eight, and budget two physical 12-byte index positions for each actual row.
// The arena directory reserves addresses; its compressed payload grows on use.
fn host_dimensions(free: u64, batch: u64) -> io::Result<(u64, u64)> {
    let reserve = working_reserve(batch * 4096, batch * 65536);
    let spend = free.saturating_sub(RAM_FLOOR.saturating_add(reserve));
    let mut index_bytes = spend / 32 * 24;
    if index_bytes >= 128 << 30 {
        let quantum = 32 << 30;
        index_bytes = index_bytes / quantum * quantum;
    }
    let positions = index_bytes / 12;
    if positions < 1 << 22 {
        return Err(io::Error::other("insufficient RAM for host-sized fresh index"));
    }
    let planned_rows = positions / 2;
    // Four action cells per row at 80% initial logical arena occupancy.
    Ok((positions, planned_rows * 5))
}

impl RuntimeStore {
    pub(super) fn fresh_host_geometry(&self, free_ram: u64) -> io::Result<Self> {
        let batch = super::resident_promoted_widths(self.threads)[0];
        let (positions, cells) = host_dimensions(free_ram, batch)?;
        let result = self.with_online_dimensions(positions, cells)?;
        eprintln!("Initial host sizing: available_bytes={free_ram} ram_floor_bytes={RAM_FLOOR} index_base_bytes={} planned_rows={} action_addresses={} working_reserve_bytes={}",
            positions * 12, positions / 2, cells, working_reserve(batch * 4096, batch * 65536));
        Ok(result)
    }
    /// These are initial address-space dimensions only. The frozen plan, seed
    /// and checkpoint logical records do not depend on them. A resume starts
    /// with enough room for the actual live records (including skew headroom).
    pub(super) fn online_geometry(
        &self,
        marker: Option<&Value>,
        free_ram: u64,
    ) -> io::Result<Self> {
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
        // On a fresh process reserve up to half the measured surplus. The
        // other half is available for live payloads, concurrent growth and
        // changing OS usage. These are initial dimensions, never a hard cap.
        let initial_bytes = (free_ram.saturating_sub(RAM_FLOOR + (256 << 20)) / 2) as f64;
        let scale = (initial_bytes / (self.budget_gb * 1e9)).min(1.);
        let initial_rows = (self.index_gb * scale * 1e9 / 16.) as u64;
        let initial_cells = (self.arena_gb * scale * 1e9 / 4.) as u64;
        let physical_rows = rows
            .saturating_add(batch_rows.saturating_mul(2))
            .saturating_mul(100)
            .div_ceil(59)
            .max(initial_rows)
            .max(1 << 22);
        let cells = slots
            .saturating_add(batch_slots.saturating_mul(4))
            .saturating_mul(100)
            .div_ceil(75)
            .max(initial_cells)
            .max(1 << 24);
        self.with_online_dimensions(physical_rows, cells)
    }

    fn with_online_dimensions(&self, physical_rows: u64, cells: u64) -> io::Result<Self> {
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
        let ok = self.prepare_online_metered(trainer, iteration, forced_key);
        if !ok
            && self.disk_stop == Some("ram_floor")
            && (self.stage_preparer.active() || trainer.store.filter_capture_info().2 > 0)
        {
            // A speculative stage may always be discarded before stopping.
            self.stage_preparer.cancel();
            std::sync::Arc::get_mut(&mut trainer.store)
                .expect("not joined")
                .drop_filter_capture();
            self.disk_stop = None;
            return self.prepare_online_metered(trainer, iteration, forced_key);
        }
        ok
    }
    fn prepare_online_metered(
        &mut self,
        trainer: &mut super::Trainer<'_, impl super::Bucketer>,
        iteration: u64,
        forced_key: Option<u64>,
    ) -> bool {
        use zoom8_mccfr::store::PreparedStage;
        let history = self
            .capacity
            .as_ref()
            .expect("online store requires capacity history");
        let rows = trainer.store.infosets() as u64;
        let used = trainer.store.used_slots();
        let (peak_rows, peak_slots) = (history.max_batch_new_rows, history.max_batch_new_slots);
        let fill = trainer.pl_recording.as_ref().map_or(0, |r| r.fill_len());
        // Read the uncommitted reservation *before* MemAvailable. Racing page
        // faults can make this conservative; they cannot create capacity twice.
        let pending = self.stage_preparer.remaining();
        let mut meters = match super::disk_live::resources(self.run) {
            Ok((ram, disk)) => (ram.saturating_sub(pending), disk),
            Err(_) => {
                self.disk_stop = Some("resource_meter_error");
                return false;
            }
        };
        let rows_left = (trainer.store.index_capacity() as u64 * trainer.index_guard_pct as u64
            / 100)
            .saturating_sub(rows);
        let cells_left = (trainer.store.capacity() as u64 * 4 / 5).saturating_sub(used);
        // Use the existing wide-dispatch envelope to protect both available
        // RAM and the next checkpoint. A small fallback keeps its historical
        // one-batch reserve. No observations or schedule boundaries are moved.
        let demand = |batch: u64| {
            if batch > self.config.batch_size {
                (peak_rows.max(batch * 4096), peak_slots.max(batch * 65536))
            } else {
                let nr = peak_rows.max(batch);
                (nr, peak_slots.max(nr))
            }
        };
        let mut prefetch_may_reduce_width = false;
        let mut rejected = "ram_floor";
        let (mut disk_needed, mut batch_ram) = (0, 0);
        let width = select_batch(
            self.config.batch_size,
            self.runtime.threads,
            rows_left,
            cells_left,
            |batch| {
                let (nr, ns) = demand(batch);
                batch_ram = working_reserve(nr, ns);
                if meters.0 <= RAM_FLOOR.saturating_add(batch_ram) {
                    prefetch_may_reduce_width |= self.stage_preparer.active();
                    rejected = "ram_floor";
                    return false;
                }
                let sum = self.snapshot_count > 0
                    || iteration.saturating_add(batch) >= self.config.schedule.avg_after;
                let (save, temp) = self.save_space_counts(
                    rows.saturating_add(nr),
                    used.saturating_add(ns),
                    fill.saturating_add(nr),
                    sum,
                );
                rejected = "disk_save_reserve";
                disk_needed = super::disk_live::DISK_FLOOR
                    .saturating_add(save.saturating_sub(self.reclaimable_bytes))
                    .saturating_add(temp);
                meters.1 > disk_needed
            },
        );
        if prefetch_may_reduce_width {
            // Give the ordinary scheduler first claim: release optional cached
            // pages and retry before falling back to a shorter dispatch.
            self.disk_stop = Some("ram_floor");
            return false;
        }
        let Some(width) = width else {
            self.disk_stop = Some(rejected);
            return false;
        };
        trainer.set_dispatch_width(width);
        // Admission above already allows for the wide batch even when no
        // observations exist. Only migrate when the observed watermarks
        // warrant it; a large dispatch that fit the spare slots needs no
        // speculative migration.
        let new_rows = peak_rows.max(width);
        let new_slots = peak_slots.max(new_rows);
        let next_slots = next_arena_capacity(trainer.store.capacity(), used, new_slots)
            .expect("cannot address next arena segment");
        let min_capacity = rows
            .saturating_add(new_rows.saturating_mul(2))
            .saturating_add(1)
            .saturating_mul(100)
            .div_ceil(trainer.index_guard_pct as u64) as usize;
        let mut forced = forced_key;
        let mut tried_sync = false;
        loop {
            let (free_ram, free_disk) = meters;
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
                .saturating_add(batch_ram)
                .saturating_add(arena_peak);
            self.stage_preparer.raise_floors(required, disk_needed);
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
            let mut prepared = None;
            let mut prefilled = 0;
            let mut preparation_seconds = 0.;
            let time_at_boundary = std::time::Instant::now();
            if request.added_capacity > 0 && self.stage_preparer.active() {
                if self.stage_preparer.slots() == request.stage_capacity() {
                    if let Ok(done) = self.stage_preparer.finish() {
                        preparation_seconds = done.seconds;
                        prepared = done.stage;
                    }
                } else {
                    self.stage_preparer.cancel()
                }
                meters = match super::disk_live::resources(self.run) {
                    Ok(pair) => pair,
                    Err(_) => {
                        self.disk_stop = Some("resource_meter_error");
                        return false;
                    }
                };
            }
            if prepared.is_none() && (meters.0 <= required || meters.1 <= disk_needed) {
                self.disk_stop = Some(if meters.0 <= required {
                    "ram_floor"
                } else {
                    "disk_save_reserve"
                });
                return false;
            }
            if let Some(stage) = &prepared {
                prefilled = PreparedStage::bytes(stage.capacity());
            }
            let spend = meters.0.saturating_sub(required);
            // The private allocation is already physically populated and the OS
            // has subtracted it from MemAvailable. Credit it only on an exact
            // width match, only toward the same stage, never toward the batch.
            let plan = request.within_peak(spend.saturating_add(prefilled));
            if prepared.is_some()
                && (plan.stage_capacity() != request.stage_capacity()
                    || meters.0 <= required
                    || meters.1 <= disk_needed)
            {
                drop(prepared);
                meters = match super::disk_live::resources(self.run) {
                    Ok(pair) => pair,
                    Err(_) => {
                        self.disk_stop = Some("resource_meter_error");
                        return false;
                    }
                };
                forced = force;
                tried_sync = true;
                continue;
            }
            if plan.added_capacity == 0
                && (trainer.store.index_capacity() < min_capacity || request.generations > 0)
            {
                assert!(
                    request.splits > 0 || request.generations > 0,
                    "no addressable index growth"
                );
                self.disk_stop = Some("ram_floor");
                return false;
            }
            if plan.added_capacity == 0 && next_slots == trainer.store.capacity() {
                // At a joined boundary start capturing new rows, then scan the
                // pre-existing prefix over the remaining batches. This is optional:
                // a canceled filter can be rebuilt exactly at the actual seal.
                let has_capture = trainer.store.filter_capture_info().2 > 0;
                let eligible = trainer
                    .store
                    .preparation_candidate(rows as usize, new_rows as usize)
                    .is_some();
                let mut available = free_ram;
                if has_capture || eligible {
                    let before = trainer.store.filter_capture_info();
                    let staging = &self.stage_preparer;
                    let stop = std::env::var_os("ZOOM8_STOP_FILE").map(std::path::PathBuf::from);
                    let store = std::sync::Arc::get_mut(&mut trainer.store).expect("not joined");
                    let changed = store
                        .scan_filter_ahead(rows as usize, new_rows as usize, |left| {
                            if stop.as_ref().is_some_and(|p| p.exists()) {
                                return Ok(false);
                            }
                            let pending = staging.remaining();
                            let (ram, disk) = super::disk_live::resources(self.run)?;
                            Ok(ram.saturating_sub(pending)
                                > required.saturating_add(left).saturating_add(64 << 20)
                                && disk > disk_needed)
                        })
                        .unwrap_or(false);
                    if changed {
                        let after = store.filter_capture_info();
                        println!(
                            "{}",
                            serde_json::json!({"phase":"index_filter_progress","progress":iteration,
                            "scanned":after.0,"total":after.1,"filter_bytes":after.2,
                            "new_filter_bytes":after.2-before.2,"seconds":time_at_boundary.elapsed().as_secs_f64()})
                        );
                        if before.2 == 0 {
                            available = available.saturating_sub(after.2);
                        }
                    }
                }
                if self.stage_preparer.workers > 0
                    && self.stage_preparer.overlap
                    && !self.stage_preparer.active()
                {
                    if let Some(cap) = trainer
                        .store
                        .preparation_candidate(rows as usize, new_rows as usize)
                    {
                        let bytes = PreparedStage::bytes(cap);
                        if available > required.saturating_add(bytes.saturating_mul(2)) {
                            if self
                                .stage_preparer
                                .launch(self.run, cap, required, disk_needed)
                                .is_ok()
                            {
                                println!(
                                    "{}",
                                    serde_json::json!({"phase":"stage_prepare","progress":iteration,"capacity":cap,"bytes":bytes,"workers":self.stage_preparer.workers})
                                );
                            }
                        }
                    }
                }
                return true;
            }
            if prepared.is_none() && !tried_sync && self.stage_preparer.workers > 0 {
                if let Some(cap) = plan.stage_capacity() {
                    tried_sync = true;
                    let backing = PreparedStage::bytes(cap);
                    let other = required.saturating_add(plan.peak_bytes.saturating_sub(backing));
                    if self
                        .stage_preparer
                        .launch(self.run, cap, other, disk_needed)
                        .is_ok()
                    {
                        if let Ok(done) = self.stage_preparer.finish() {
                            preparation_seconds = done.seconds;
                            prepared = done.stage;
                        }
                    }
                    meters = match super::disk_live::resources(self.run) {
                        Ok(pair) => pair,
                        Err(_) => {
                            self.disk_stop = Some("resource_meter_error");
                            return false;
                        }
                    };
                    if prepared.is_none() || meters.0 <= other || meters.1 <= disk_needed {
                        drop(prepared);
                        meters = match super::disk_live::resources(self.run) {
                            Ok(pair) => pair,
                            Err(_) => {
                                self.disk_stop = Some("resource_meter_error");
                                return false;
                            }
                        };
                        forced = force;
                        continue;
                    }
                    prefilled = backing;
                }
            }
            if std::env::var_os("ZOOM8_STOP_FILE")
                .is_some_and(|p| std::path::Path::new(&p).exists())
            {
                self.disk_stop = Some("stop_file");
                return false;
            }
            let now = std::time::Instant::now();
            let store = std::sync::Arc::get_mut(&mut trainer.store)
                .expect("training work still owns the store at the joined boundary");
            if plan.added_capacity > 0 {
                store
                    .grow_online_with_stage(&plan, prepared)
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
                serde_json::json!({"phase":"online_growth","progress":iteration,"splits":plan.splits,"generations":plan.generations,
                "rows":rows,"slots":used,"index_capacity":store.index_capacity(),"arena_capacity":store.capacity(),
                "peak_reservation_bytes":plan.peak_bytes.saturating_add(arena_peak),"available_before_bytes":free_ram,
                "runtime_batch":width,"seconds":now.elapsed().as_secs_f64(),"prep_bytes":prefilled,"prep_seconds":preparation_seconds,
                "joined_growth_seconds":time_at_boundary.elapsed().as_secs_f64()})
            );
            // A busy table might need more than the bounded number of leaves in
            // a single plan. Re-meter and keep the same frontier until ready.
            if store.index_capacity() >= min_capacity {
                return true;
            }
            meters = match super::disk_live::resources(self.run) {
                Ok(pair) => pair,
                Err(_) => {
                    self.disk_stop = Some("resource_meter_error");
                    return false;
                }
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn host_index_uses_measured_working_memory_and_keeps_live_payload_headroom() {
        let gib = 1u64 << 30;
        let (rows, cells) = host_dimensions(1_493 * gib, 65_536).unwrap();
        assert_eq!(rows, (1_024 * gib) / 12);
        assert_eq!(cells, (rows / 2) * 5);
        let reserve = working_reserve(65_536 * 4096, 65_536 * 65536);
        for free_gib in [120, 300, 768, 1_493, 2_000] {
            let (slots, _) = host_dimensions(free_gib * gib, 65_536).unwrap();
            assert!(slots * 12 + slots / 2 * 8 + RAM_FLOOR + reserve <= free_gib * gib);
        }
        assert!(host_dimensions(RAM_FLOOR + reserve, 65_536).is_err());
    }
    #[test]
    fn online_fresh_dimensions_follow_real_memory_and_keep_startup_headroom() {
        let profile = super::super::RuntimeStore {
            packed: true,
            threads: 224,
            budget_gb: 1200.,
            index_gb: 740.,
            arena_gb: 460.,
            max_infosets: 0,
            arena_slots: 0,
            index_guard_pct: 65,
            custom_geometry: false,
        };
        let small = profile
            .online_geometry(None, RAM_FLOOR + (320 << 20))
            .unwrap();
        let large = profile
            .online_geometry(None, RAM_FLOOR + (1200 << 30))
            .unwrap();
        assert!(small.max_infosets < 4_194_304);
        let index_capacity = large.max_infosets as u64 * 10 / 7;
        assert_eq!(
            super::super::resident_batch(
                256,
                224,
                true,
                index_capacity * 65 / 100,
                large.arena_slots as u64 * 4 / 5
            ),
            65_536
        );
        assert!(large.budget_gb * 1e9 <= (600u64 << 30) as f64 + 1024.);
        assert!(large.index_gb > 100. && large.arena_gb > 100.);
    }

    #[test]
    fn online_dispatch_uses_largest_safe_batch_after_growth_or_pressure_changes() {
        let choose =
            |rows, cells, max_admitted| select_batch(256, 224, rows, cells, |n| n <= max_admitted);
        assert_eq!(choose(2_000_000, 16_000_000, u64::MAX), Some(256));
        assert_eq!(choose(2_000_000_000, 16_000_000_000, u64::MAX), Some(65536));
        assert_eq!(choose(2_000_000_000, 16_000_000_000, 4096), Some(4096));
        assert_eq!(choose(2_000_000_000, 16_000_000_000, 255), None);
        assert_eq!(
            select_batch(71, 224, u64::MAX, u64::MAX, |_| true),
            Some(71)
        );
    }

    #[test]
    fn arena_grows_before_the_next_batch_without_repeated_tiny_resizes() {
        assert_eq!(next_arena_capacity(500_000, 200_000, 123).unwrap(), 500_000);
        let grown = next_arena_capacity(500_000, 399_980, 1024).unwrap();
        assert!(grown > 500_000);
        assert_eq!(next_arena_capacity(grown, 400_000, 1024).unwrap(), grown);
        assert!(next_arena_capacity(1 << 46, 1 << 46, 1).is_err());
    }
}
