//! Preflop policy changes read only after the trainer joins all workers.
use crate::{FrozenPolicy, Profile};
use rayon::prelude::*;
use std::sync::{Arc, Weak};
use zoom8_mccfr::{
    capture_updates::CaptureUpdates,
    game::MAX_ACTIONS,
    store::{Slot, Store},
    trainer::{Bucketer, Trainer},
};

const OFFSET_SHIFT: u32 = 19;

#[derive(Default)]
pub struct DeltaFrame {
    pub boundary: u64,
    pub total_source_rows: u64,
    pub full: bool,
    /// Sorted unique keys. Zero is a uniform-policy tombstone. All other entries
    /// use the frozen snapshot layout, with mixed byte offsets into payload.
    pub rows: Vec<(u64, u64)>,
    pub payload: Vec<u8>,
}

pub struct DeltaCapture {
    store: Weak<Store>,
    updates: Arc<CaptureUpdates>,
    used_at_boundary: u64,
    last: Option<(u64, u64)>, // boundary and count of all allocated preflop rows
}

impl DeltaFrame {
    fn append_row(
        &mut self,
        store: &Store,
        used: u64,
        key: u64,
        slot: Slot,
        full: bool,
    ) -> Result<(), String> {
        let n = slot.n_actions as usize;
        if !slot.with_avg
            || !(1..=MAX_ACTIONS).contains(&n)
            || slot
                .offset
                .checked_add(slot.len())
                .is_none_or(|end| end > used)
        {
            return Err("invalid preflop delta source slot".into());
        }
        let mut sigma = [0f32; MAX_ACTIONS];
        let p = &mut sigma[..n];
        store.strategy(slot, p);
        let uniform = 1.0 / n as f32;
        if p.iter().all(|&x| x == uniform) {
            if !full {
                self.rows.push((key, 0));
            }
            return Ok(());
        }
        // Exactly match the old frozen f32 representation, including the positive
        // flag. A nonuniform regret-matching row always has positive mass.
        let meta = if let Some(action) = p
            .iter()
            .position(|&x| x == 1.0)
            .filter(|&a| p.iter().enumerate().all(|(i, &x)| i == a || x == 0.0))
        {
            n as u64 | (1 << 8) | (1 << 10) | ((action as u64) << 11)
        } else {
            let offset = self.payload.len() as u64;
            if offset >= 1 << (64 - OFFSET_SHIFT) {
                return Err("mixed policy payload too large".into());
            }
            for &x in p.iter() {
                self.payload.extend_from_slice(&x.to_le_bytes());
            }
            n as u64 | (2 << 8) | (1 << 10) | (offset << OFFSET_SHIFT)
        };
        self.rows.push((key, meta));
        Ok(())
    }

    /// Scan the native index only for anchors. Compact rows keep pure actions
    /// inline. Sort row keys, leaving mixed f32 values at their original offsets.
    fn full_scan(store: &Store, used: u64) -> Result<Self, String> {
        const CHUNK: usize = 1 << 16;
        let chunks = (0..store.table_len().div_ceil(CHUNK))
            .into_par_iter()
            .map(|part| {
                let mut chunk = Self::default();
                let start = part * CHUNK;
                for i in start..(start + CHUNK).min(store.table_len()) {
                    if let Some((key, slot)) = store.entry_at(i).filter(|(_, s)| s.with_avg) {
                        chunk.total_source_rows += 1;
                        chunk.append_row(store, used, key, slot, true)?;
                    }
                }
                Ok(chunk)
            })
            .collect::<Result<Vec<Self>, String>>()?;
        let mut out = Self {
            full: true,
            rows: Vec::with_capacity(chunks.iter().map(|c| c.rows.len()).sum()),
            payload: Vec::with_capacity(chunks.iter().map(|c| c.payload.len()).sum()),
            ..Self::default()
        };
        if (out.payload.capacity() as u64) >= 1 << (64 - OFFSET_SHIFT) {
            return Err("full policy payload too large".into());
        }
        for chunk in chunks {
            let base = (out.payload.len() as u64) << OFFSET_SHIFT;
            out.rows.extend(chunk.rows.into_iter().map(|(key, meta)| {
                (
                    key,
                    if (meta >> 8) & 3 == 2 {
                        meta + base
                    } else {
                        meta
                    },
                )
            }));
            out.payload.extend_from_slice(&chunk.payload);
            out.total_source_rows += chunk.total_source_rows;
        }
        out.rows.par_sort_unstable_by_key(|r| r.0);
        if out.rows.windows(2).any(|r| r[0].0 == r[1].0) {
            return Err("duplicate anchor key".into());
        }
        Ok(out)
    }
}

impl DeltaCapture {
    /// Start between joined batches. The first emitted frame anchors the segment.
    pub fn new<B: Bucketer>(trainer: &Trainer<B>) -> Result<Self, String> {
        let used = trainer.store.used_slots();
        trainer.capture_updates.start_changes(used)?;
        Ok(Self {
            store: Arc::downgrade(&trainer.store),
            updates: trainer.capture_updates.clone(),
            used_at_boundary: used,
            last: None,
        })
    }
    pub fn capture<B: Bucketer>(
        &mut self,
        trainer: &Trainer<B>,
        boundary: u64,
        parent: &str,
        profile: &Profile,
        run_start: u64,
        force_full: bool,
    ) -> Result<DeltaFrame, String> {
        if !self.store.ptr_eq(&Arc::downgrade(&trainer.store))
            || !Arc::ptr_eq(&self.updates, &trainer.capture_updates)
        {
            return Err("delta capture belongs to another trainer/store".into());
        }
        FrozenPolicy::validate_capture(trainer, boundary, parent, profile, run_start)?;
        if boundary < profile.first_boundary
            || (boundary - profile.first_boundary) % profile.interval != 0
            || self.last.is_some_and(|(previous, _)| {
                previous.checked_add(profile.interval) != Some(boundary)
            })
        {
            return Err("nonconsecutive policy delta boundary".into());
        }
        let used = trainer.store.used_slots();
        let mut touched = self.updates.drain()?;
        let discounted = self.updates.take_discount();
        let mut frame = match self.last {
            Some((_, rows)) if !force_full && !discounted => {
                touched.par_sort_unstable_by_key(|r| r.0);
                if touched
                    .windows(2)
                    .any(|r| r[0].0 == r[1].0 && r[0].1 != r[1].1)
                {
                    return Err("conflicting delta keys".into());
                }
                touched.dedup_by_key(|r| r.0);
                let mut frame = DeltaFrame {
                    total_source_rows: rows,
                    rows: Vec::with_capacity(touched.len()),
                    ..Default::default()
                };
                for (key, slot) in touched {
                    if slot.offset >= self.used_at_boundary {
                        frame.total_source_rows += 1;
                    }
                    frame.append_row(&trainer.store, used, key, slot, false)?;
                }
                frame
            }
            _ => DeltaFrame::full_scan(&trainer.store, used)?,
        };
        frame.boundary = boundary;
        self.updates.advance(used);
        self.used_at_boundary = used;
        self.last = Some((boundary, frame.total_source_rows));
        Ok(frame)
    }
}
impl Drop for DeltaCapture {
    fn drop(&mut self) {
        self.updates.disable();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::sync::atomic::Ordering::Relaxed;
    use zoom8_mccfr::{
        game::{BetSizing, GameConfig, Street},
        sha_cards::preflop_class,
        trainer::Schedule,
    };

    struct Cards;
    impl Bucketer for Cards {
        fn bucket(&self, street: Street, hole: [u8; 2], _: &[u8]) -> u32 {
            if street == Street::Preflop {
                preflop_class(hole[0], hole[1]) as u32
            } else {
                0
            }
        }
        fn n_buckets(&self, street: Street) -> u32 {
            if street == Street::Preflop {
                169
            } else {
                1
            }
        }
    }
    // Independent oracle: read bytes produced by the deployed full snapshot encoder.
    fn reference(source: &FrozenPolicy) -> BTreeMap<u64, (u64, Vec<u8>)> {
        let mut data = Vec::new();
        crate::lazy_average::write_snapshot(source, &mut data).unwrap();
        let index = 12 + u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let header: serde_json::Value = serde_json::from_slice(&data[12..index]).unwrap();
        let count = header["rows"].as_u64().unwrap() as usize;
        let payload = &data[index + count * 16..];
        data[index..index + count * 16]
            .chunks_exact(16)
            .map(|row| {
                let key = u64::from_le_bytes(row[..8].try_into().unwrap());
                let meta = u64::from_le_bytes(row[8..].try_into().unwrap());
                (key, record(meta, payload))
            })
            .collect()
    }
    fn record(meta: u64, payload: &[u8]) -> (u64, Vec<u8>) {
        let start = (meta >> 19) as usize;
        let len = if (meta >> 8) & 3 == 2 {
            (meta & 255) as usize * 4
        } else {
            0
        };
        (meta & ((1 << 19) - 1), payload[start..start + len].to_vec())
    }
    #[test]
    fn same_traversals_match_full_encoder_at_every_boundary_including_discount() {
        let mut sched = Schedule::paper(1);
        sched.discount_interval = 4;
        sched.lcfr_until = 5;
        let mut t = Trainer::new(
            GameConfig::default(),
            BetSizing::default(),
            sched,
            &Cards,
            1 << 20,
            11,
        );
        t.batch_size = 2;
        t.atomic_regret_updates = true;
        let profile = Profile::training(&t, "probe", 2, 2).unwrap();
        let mut reader = DeltaCapture::new(&t).unwrap();
        let mut table = BTreeMap::new();
        let mut count = 0;
        t.run(0, 12, |t, boundary, _| {
            let delta = reader
                .capture(t, boundary, "probe", &profile, 0, boundary == 10)
                .unwrap();
            assert_eq!(delta.full, [2, 4, 10].contains(&boundary));
            if delta.full {
                table.clear();
            }
            for (key, meta) in delta.rows {
                if meta == 0 {
                    table.remove(&key);
                } else {
                    table.insert(key, record(meta, &delta.payload));
                }
            }
            let old =
                FrozenPolicy::capture_resumed_serial_reference(t, boundary, "probe", &profile, 0)
                    .unwrap();
            assert_eq!(delta.total_source_rows, old.rows.len() as u64);
            assert_eq!(table, reference(&old));
            count += 1;
        });
        assert_eq!(count, 6);
    }
    #[test]
    fn preexisting_pure_row_can_revert_to_uniform_without_visiting_any_other_row() {
        let t = Trainer::new(
            GameConfig::default(),
            BetSizing::default(),
            Schedule::paper(1),
            &Cards,
            1 << 16,
            11,
        );
        let profile = Profile::training(&t, "probe", 1, 1).unwrap();
        let s = t.store.try_infoset(8, 1, 3, 169, true).unwrap();
        let r = t.store.regrets(s);
        r[0].store(12, Relaxed);
        let mut reader = DeltaCapture::new(&t).unwrap();
        t.iterations.store(1, Relaxed);
        let full = reader.capture(&t, 1, "probe", &profile, 0, true).unwrap();
        let key = zoom8_mccfr::store::infoset_key(8, 1);
        assert_eq!(full.rows, vec![(key, 3 | (1 << 8) | (1 << 10))]);
        r[1].store(12, Relaxed);
        r[2].store(12, Relaxed);
        t.capture_updates.observe(8, 1, s, true);
        t.iterations.store(2, Relaxed);
        let delta = reader.capture(&t, 2, "probe", &profile, 0, false).unwrap();
        assert_eq!(delta.rows, vec![(key, 0)]);
        assert_eq!(delta.total_source_rows, 1);
    }
}
