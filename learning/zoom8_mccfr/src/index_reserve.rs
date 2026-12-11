//! Startup reservation for the online V7 key index.

/// Return the desired number of physical hash slots before allocating a new
/// index. The baseline is the same geometry used by the original online V7.
/// One eighth of the remaining headroom is available for optional index slots.
/// Most headroom stays available for subsequent actions, page faults, and growth.
pub fn initial_index_slots(
    base_slots: u64,
    used_action_cells: u64,
    sidecar_bytes: u64,
    available_bytes: u64,
    floor_bytes: u64,
    transient_bytes: u64,
) -> u64 {
    // The index's inline record takes 12 bytes. Charge 16 for descriptors,
    // allocation overhead and exceptional entries. Charge each existing action
    // as an i32 plus flags, page metadata, and the restore overlap bitmap.
    // Sidecar payloads may expand into in-memory maps during restoration.
    let required = floor_bytes
        .saturating_add(base_slots.saturating_mul(16))
        .saturating_add(used_action_cells.saturating_mul(8))
        .saturating_add(sidecar_bytes.saturating_mul(4))
        .saturating_add(transient_bytes);
    let extra = available_bytes.saturating_sub(required) / 8 / 16;
    let leaf_slots = 1 << 21;
    let ceiling = base_slots
        .saturating_add(extra / leaf_slots * leaf_slots)
        .min(1 << 46);
    if used_action_cells == 0 {
        // New runs start with whole uniformly sized routes, which avoids
        // spending extra directory scans on partly sized initial leaves.
        (1u64 << ceiling.max(1).ilog2()).max(base_slots)
    } else {
        ceiling.max(base_slots)
    }
}

#[cfg(test)]
mod tests {
    use super::initial_index_slots;

    const GIB: u64 = 1 << 30;
    const BASE: u64 = 1 << 22;

    #[test]
    fn new_server_can_absorb_the_observed_4096_leaf_wave_without_growing_the_index() {
        let planned = initial_index_slots(BASE, 0, 0, 1400 * GIB, 64 * GIB, GIB / 4);
        assert!(planned >= (1 << 33));
        assert!(planned.is_power_of_two());
        assert!((planned - BASE) * 16 <= (1336 * GIB - BASE * 16 - GIB / 4) / 8);
    }

    #[test]
    fn a_restore_deducts_existing_index_actions_sidecars_and_transient_work_first() {
        let base_slots = 1 << 30;
        let action_slots = 1 << 30;
        let floor = 64 * GIB;
        let required = floor + base_slots * 16 + action_slots * 8 + GIB * 4 + GIB;
        assert_eq!(initial_index_slots(base_slots, action_slots, GIB, required, floor, GIB), base_slots);
        let planned = initial_index_slots(base_slots, action_slots, GIB, required + 8 * GIB, floor, GIB);
        assert!(planned > base_slots);
        assert!((planned - base_slots) * 16 <= GIB);
    }

    #[test]
    fn reserve_never_forces_a_resize_when_headroom_is_small_or_counts_saturate() {
        assert_eq!(initial_index_slots(BASE, 0, 0, 3 * GIB, 4 * GIB, 0), BASE);
        assert_eq!(initial_index_slots(BASE, u64::MAX, u64::MAX, u64::MAX, GIB, GIB), BASE);
        assert_eq!(initial_index_slots(1 << 46, 0, 0, u64::MAX, GIB, GIB), 1 << 46);
    }
}
