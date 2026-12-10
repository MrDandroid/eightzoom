//! Instrumentation of successful main-CFR row resolutions and regret mutations.
//! Offset identity survives native checkpoint restore even if index slots move.
use crate::game::Street;
use crate::store::{disk::DiskWords, Slot, Store};
use serde_json::{json, Value};
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;
use crate::store::directory::Directory;

pub const FILE_NAME: &str = "v7-street-stats.bin";
const MAGIC: &[u8; 8] = b"V7STAT01";
const WORDS_PER_PAGE: usize = 1024;
const OFFSETS_PER_WORD: usize = 32;
const REPEAT: u64 = 1;
const UPDATED: u64 = 2;
const EVEN_BITS: u64 = 0x5555_5555_5555_5555;
// Separate counters for large worker pools. Checkpoints contain totals only.
const LANES: usize = 256;
static NEXT_LANE: AtomicUsize = AtomicUsize::new(0);
thread_local! { static LANE: usize = NEXT_LANE.fetch_add(1, Relaxed) % LANES; }

#[derive(Default)]
#[repr(align(64))]
struct Lane([[AtomicU64; 4]; 4]);

pub struct StreetStats {
    start_iteration: u64,
    baseline_rows: u64,
    lanes: Box<[Lane]>,
    pages: Pages,
}

enum Pages {
    Memory(Directory<Box<[AtomicU64]>>),
    Disk { words: DiskWords, presence: DiskWords },
}

impl Pages {
    fn ensure_page(&self, page: usize) {
        match self {
            Self::Memory(pages) => { pages[page].get_or_init(blank_page); }
            Self::Disk { presence, .. } => {
                let w = presence.at(page / 64);
                let bit = 1u64 << (page % 64);
                if w.load(Relaxed) & bit == 0 { w.fetch_or(bit, Relaxed); }
            }
        }
    }

    fn present(&self, page: usize) -> bool {
        match self {
            Self::Memory(pages) => pages.existing(page).and_then(OnceLock::get).is_some(),
            Self::Disk { presence, .. } => presence.at(page / 64).load(Relaxed) & (1 << (page % 64)) != 0,
        }
    }

    fn word(&self, index: usize) -> &AtomicU64 {
        match self {
            Self::Memory(pages) => &pages[index / WORDS_PER_PAGE].get().expect("initialized page")[index % WORDS_PER_PAGE],
            Self::Disk { words, .. } => words.at(index),
        }
    }
}

fn blank_page() -> Box<[AtomicU64]> {
    (0..WORDS_PER_PAGE).map(|_| AtomicU64::new(0)).collect()
}

fn invalid(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason)
}

fn read_u64(input: &mut impl Read) -> io::Result<u64> {
    let mut b = [0; 8];
    input.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

impl StreetStats {
    pub fn new(capacity: usize, start_iteration: u64, baseline_rows: u64) -> Self {
        Self {
            start_iteration,
            baseline_rows,
            lanes: (0..LANES).map(|_| Lane::default()).collect(),
            pages: Pages::Memory(Directory::new(capacity.div_ceil(OFFSETS_PER_WORD * WORDS_PER_PAGE))),
        }
    }

    pub fn arena_growth_peak_bytes(&self, capacity: usize) -> io::Result<u64> {
        match &self.pages {
            Pages::Memory(pages) => Ok(pages.growth_bytes(capacity.div_ceil(OFFSETS_PER_WORD * WORDS_PER_PAGE))),
            _ => Err(io::Error::other("resident statistics required")),
        }
    }

    pub fn grow_arena(&mut self, capacity: usize) -> io::Result<()> {
        match &mut self.pages {
            Pages::Memory(pages) => pages.grow(capacity.div_ceil(OFFSETS_PER_WORD * WORDS_PER_PAGE)),
            _ => Err(io::Error::other("resident statistics required")),
        }
    }

    pub fn for_store(store: &Store, start_iteration: u64, baseline_rows: u64) -> io::Result<Self> {
        if let Some(path) = store.disk_dir() {
            let mut stats = Self::new(0, start_iteration, baseline_rows);
            stats.pages = Pages::Disk {
                words: DiskWords::new(path, "street-words"),
                presence: DiskWords::new(path, "street-presence"),
            };
            Ok(stats)
        } else {
            Ok(Self::new(store.capacity(), start_iteration, baseline_rows))
        }
    }

    fn newly_marked(&self, slot: Slot, bit: u64) -> bool {
        let offset = slot.offset as usize;
        let word = offset / OFFSETS_PER_WORD;
        self.pages.ensure_page(word / WORDS_PER_PAGE);
        let cell = self.pages.word(word);
        let mask = bit << (2 * (offset % OFFSETS_PER_WORD));
        cell.load(Relaxed) & mask == 0 && cell.fetch_or(mask, Relaxed) & mask == 0
    }

    // Membership flags remain globally visible. Only numeric totals can wait
    // until the batch join, where they are consumed by progress and checkpoint I/O.
    #[inline]
    pub(crate) fn observe_local(&self, counts: &mut [u64; 4], slot: Slot, inserted: bool) {
        if inserted {
            counts[0] += 1;
        } else {
            counts[1] += 1;
            counts[2] += u64::from(self.newly_marked(slot, REPEAT));
        }
    }

    #[inline]
    pub(crate) fn updated_local(&self, counts: &mut [u64; 4], slot: Slot) {
        counts[3] += u64::from(self.newly_marked(slot, UPDATED));
    }

    pub(crate) fn publish(&self, totals: [[u64; 4]; 4]) {
        let lane = &self.lanes[LANE.with(|v| *v)].0;
        for (row, values) in lane.iter().zip(totals) {
            for (cell, value) in row.iter().zip(values) {
                if value != 0 { cell.fetch_add(value, Relaxed); }
            }
        }
    }

    pub(crate) fn observe(&self, street: Street, slot: Slot, inserted: bool) {
        let counts = &self.lanes[LANE.with(|v| *v)].0[street.idx()];
        if inserted {
            counts[0].fetch_add(1, Relaxed);
        } else {
            counts[1].fetch_add(1, Relaxed);
            if self.newly_marked(slot, REPEAT) {
                counts[2].fetch_add(1, Relaxed);
            }
        }
    }

    pub(crate) fn mark_updated(&self, street: Street, slot: Slot) {
        if self.newly_marked(slot, UPDATED) {
            let counts = &self.lanes[LANE.with(|v| *v)].0[street.idx()];
            counts[3].fetch_add(1, Relaxed);
        }
    }

    fn totals(&self) -> [[u64; 4]; 4] {
        std::array::from_fn(|s| {
            std::array::from_fn(|m| {
                self.lanes
                    .iter()
                    .map(|lane| lane.0[s][m].load(Relaxed))
                    .sum()
            })
        })
    }

    pub fn report(&self) -> Value {
        let mut report = json!({
            "coverage_from_iteration": self.start_iteration,
            "baseline_unclassified_rows": self.baseline_rows,
        });
        for (name, [new_rows, repeat_visits, repeat_rows, updated_rows]) in
            ["preflop", "flop", "turn", "river"]
                .into_iter()
                .zip(self.totals())
        {
            report[name] = json!({ "new_rows": new_rows, "repeat_visits": repeat_visits,
                                   "repeat_rows": repeat_rows, "updated_rows": updated_rows });
        }
        report
    }

    fn check_counts(&self, counts: &[[u64; 4]; 4], infosets: u64) -> io::Result<()> {
        let sum = |i: usize| {
            counts
                .iter()
                .map(|street| u128::from(street[i]))
                .sum::<u128>()
        };
        if u128::from(self.baseline_rows) + sum(0) != u128::from(infosets)
            || sum(2) > u128::from(infosets)
            || sum(3) > u128::from(infosets)
            || counts.iter().any(|s| s[2] > s[1])
        {
            return Err(invalid(
                "V7 street statistics do not reconcile with strategy rows",
            ));
        }
        Ok(())
    }

    /// At a joined batch boundary, write a new sidecar beside the matching blueprint.
    /// Each 64-bit word stores two bits at each of 32 stable arena offsets.
    pub fn save(&self, path: &Path, store: &Store, iteration: u64) -> io::Result<()> {
        let counts = self.totals();
        let rows = store.infosets() as u64;
        let used = store.used_slots();
        self.check_counts(&counts, rows)?;
        if self.start_iteration > iteration {
            return Err(invalid("V7 statistics epoch is after checkpoint"));
        }
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        let mut out = BufWriter::new(file);
        out.write_all(MAGIC)?;
        for v in [
            iteration,
            self.start_iteration,
            self.baseline_rows,
            rows,
            used,
        ]
        .into_iter()
        .chain(counts.into_iter().flatten())
        {
            out.write_all(&v.to_le_bytes())?;
        }
        let words = (used as usize).div_ceil(OFFSETS_PER_WORD);
        for p in 0..words.div_ceil(WORDS_PER_PAGE) {
            let size = (words - p * WORDS_PER_PAGE).min(WORDS_PER_PAGE);
            let present = self.pages.present(p);
            out.write_all(&[u8::from(present)])?;
            if present {
                for i in 0..size {
                    out.write_all(&self.pages.word(p * WORDS_PER_PAGE + i).load(Relaxed).to_le_bytes())?;
                }
            }
        }
        out.flush()?;
        out.get_ref().sync_all()
    }

    pub fn load(path: &Path, store: &Store, iteration: u64) -> io::Result<Self> {
        let mut input = BufReader::new(File::open(path)?);
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        if &magic != MAGIC || read_u64(&mut input)? != iteration {
            return Err(invalid(
                "V7 statistics schema or checkpoint iteration mismatch",
            ));
        }
        let epoch = read_u64(&mut input)?;
        let baseline = read_u64(&mut input)?;
        let rows = read_u64(&mut input)?;
        let used = read_u64(&mut input)?;
        if epoch > iteration
            || rows != store.infosets() as u64
            || used != store.used_slots()
            || used > store.capacity() as u64
        {
            return Err(invalid("V7 statistics checkpoint layout mismatch"));
        }
        let stats = Self::for_store(store, epoch, baseline)?;
        let mut counts = [[0; 4]; 4];
        for (source, lane) in counts
            .iter_mut()
            .flatten()
            .zip(stats.lanes[0].0.iter().flatten())
        {
            *source = read_u64(&mut input)?;
            lane.store(*source, Relaxed);
        }
        stats.check_counts(&counts, rows)?;
        let words = (used as usize).div_ceil(OFFSETS_PER_WORD);
        let mut repeated = 0u64;
        let mut updated = 0u64;
        let mut tag = [0u8];
        for p in 0..words.div_ceil(WORDS_PER_PAGE) {
            input.read_exact(&mut tag)?;
            match tag[0] {
                0 => continue,
                1 => {}
                _ => return Err(invalid("invalid V7 statistics page tag")),
            }
            let size = (words - p * WORDS_PER_PAGE).min(WORDS_PER_PAGE);
            stats.pages.ensure_page(p);
            for i in 0..size {
                let v = read_u64(&mut input)?;
                let tail = (used as usize) % OFFSETS_PER_WORD;
                if tail != 0 && p * WORDS_PER_PAGE + i + 1 == words && v >> (2 * tail) != 0 {
                    return Err(invalid("V7 statistics flag beyond used cells"));
                }
                repeated += u64::from((v & EVEN_BITS).count_ones());
                updated += u64::from(((v >> 1) & EVEN_BITS).count_ones());
                stats.pages.word(p * WORDS_PER_PAGE + i).store(v, Relaxed);
            }
        }
        if input.read(&mut tag)? != 0
            || repeated != counts.iter().map(|s| s[2]).sum::<u64>()
            || updated != counts.iter().map(|s| s[3]).sum::<u64>()
        {
            return Err(invalid("V7 statistics flags do not match their counters"));
        }
        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{BetSizing, GameConfig};
    use crate::store::REGRET_FLOOR;
    use crate::trainer::{Bucketer, Schedule, Trainer};
    use sha_cards::Card;
    use std::sync::Barrier;

    struct Buckets;
    impl Bucketer for Buckets {
        fn bucket(&self, _: Street, _: [Card; 2], _: &[Card]) -> u32 {
            0
        }
        fn n_buckets(&self, _: Street) -> u32 {
            169
        }
    }

    fn fixture() -> Trainer<'static, Buckets> {
        let store = Store::with_packed_index(1_000, 80);
        let mut trainer = Trainer::with_store(
            GameConfig::default(),
            BetSizing::default(),
            Schedule::paper(1_000),
            &Buckets,
            store,
            11,
        );
        trainer.street_stats = Some(StreetStats::new(1_000, 0, 0));
        trainer
    }

    #[test]
    fn street_stats_twenty_threads_classify_first_repeats_and_nonnoop_changes_once() {
        let trainer = fixture();
        let barrier = Barrier::new(20);
        std::thread::scope(|scope| {
            for _ in 0..20 {
                scope.spawn(|| {
                    barrier.wait();
                    for street in Street::ALL {
                        let history = 11 + street.idx() as u64;
                        for b in 0..3 {
                            let slot = trainer
                                .observe_strategy_row(street, history, b, 2, 169)
                                .unwrap();
                            match b {
                                0 => assert!(trainer.update_regret(street, slot, 1, 1.0)),
                                1 => assert!(!trainer.update_regret(street, slot, 1, -0.4)),
                                _ => {
                                    trainer.update_regret(
                                        street,
                                        slot,
                                        0,
                                        REGRET_FLOOR as f32 * 2.,
                                    );
                                }
                            }
                        }
                    }
                });
            }
        });
        let stats = trainer.street_stats.as_ref().unwrap();
        assert_eq!(stats.totals(), [[3, 57, 3, 2]; 4]);
        for street in Street::ALL {
            let slot = trainer.store.lookup(11 + street.idx() as u64, 2).unwrap();
            assert!(!trainer.update_regret(street, slot, 0, -1.));
        }
        assert_eq!(stats.totals(), [[3, 57, 3, 2]; 4]);
    }

    #[test]
    fn street_stats_restore_deduplicates_and_rejects_truncated_or_mismatched_data() {
        let mut trainer = fixture();
        let legacy = trainer.store.infoset(77, 0, 2, 169, false);
        trainer.street_stats = Some(StreetStats::new(trainer.store.capacity(), 400, 1));
        let first = trainer
            .observe_strategy_row(Street::River, 77, 0, 2, 169)
            .unwrap();
        assert_eq!(first.offset, legacy.offset);
        assert!(trainer.update_regret(Street::River, first, 0, -9.));
        let initial = trainer.street_stats.as_ref().unwrap();
        assert_eq!(initial.report()["baseline_unclassified_rows"], 1);
        assert_eq!(initial.report()["coverage_from_iteration"], 400);
        assert_eq!(initial.totals()[3], [0, 1, 1, 1]);

        let path = std::env::temp_dir().join(format!(
            "eightzoom-street-stats-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        initial.save(&path, &trainer.store, 500).unwrap();
        assert!(initial.save(&path, &trainer.store, 500).is_err());
        assert!(StreetStats::load(&path, &trainer.store, 501).is_err());
        let restored = StreetStats::load(&path, &trainer.store, 500).unwrap();
        assert_eq!(initial.report(), restored.report());
        trainer.street_stats = Some(restored);
        let again = trainer
            .observe_strategy_row(Street::River, 77, 0, 2, 169)
            .unwrap();
        assert!(trainer.update_regret(Street::River, again, 1, 3.));
        assert_eq!(
            trainer.street_stats.as_ref().unwrap().totals()[3],
            [0, 2, 1, 1]
        );

        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(StreetStats::load(&path, &trainer.store, 500).is_err());
        let mut altered = bytes;
        *altered.last_mut().unwrap() |= 0x80;
        std::fs::write(&path, altered).unwrap();
        assert!(StreetStats::load(&path, &trainer.store, 500).is_err());
        std::fs::remove_file(path).unwrap();
    }
}
