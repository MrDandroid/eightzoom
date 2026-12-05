//! Lossless, independently writable pages of signed training counters.
//! The first byte is dense within a touched page. Masks index the extra bytes
//! of values that need i16 or i32. Offsets and masks never escape a page lock.
use std::mem::size_of;
use std::sync::{Mutex, OnceLock};

const GROUP_CELLS: usize = 64;
const GROUPS: usize = 8;
const PAGE_CELLS: usize = GROUP_CELLS * GROUPS;
const CHUNK_PAGES: usize = 64;

#[derive(Default)]
struct Page {
    bytes: Vec<u8>,
    middle: [u64; GROUPS],
    high: [u64; GROUPS],
    start: [u16; GROUPS],
}

impl Page {
    fn positions(&self, group: usize, bit: u64) -> (usize, usize) {
        let before = bit - 1;
        let base = PAGE_CELLS + usize::from(self.start[group]);
        let mid = base + (self.middle[group] & before).count_ones() as usize;
        let hi = base
            + self.middle[group].count_ones() as usize
            + 2 * (self.high[group] & before).count_ones() as usize;
        (mid, hi)
    }

    fn load(&self, i: usize) -> i32 {
        if self.bytes.is_empty() {
            return 0;
        }
        let lo = self.bytes[i];
        let group = i / GROUP_CELLS;
        let bit = 1u64 << (i % GROUP_CELLS);
        if self.middle[group] & bit == 0 {
            return i32::from(lo as i8);
        }
        let (mid, hi) = self.positions(group, bit);
        if self.high[group] & bit == 0 {
            return i32::from(i16::from_le_bytes([lo, self.bytes[mid]]));
        }
        i32::from_le_bytes([lo, self.bytes[mid], self.bytes[hi], self.bytes[hi + 1]])
    }

    fn store(&mut self, i: usize, value: i32) {
        if self.bytes.is_empty() {
            if value == 0 {
                return;
            }
            self.bytes.resize(PAGE_CELLS, 0);
        }
        let raw = value.to_le_bytes();
        self.bytes[i] = raw[0];
        let group = i / GROUP_CELLS;
        let bit = 1u64 << (i % GROUP_CELLS);
        let old_mid = self.middle[group] & bit != 0;
        let old_hi = self.high[group] & bit != 0;
        let new_mid = i8::try_from(value).is_err();
        let new_hi = i16::try_from(value).is_err();
        if !old_mid && !new_mid {
            return;
        }
        let (mid, hi) = self.positions(group, bit);
        let mid_change = new_mid as isize - old_mid as isize;
        let change = mid_change + 2 * (new_hi as isize - old_hi as isize);
        let len = self.bytes.len();
        if change > 0 && len + change as usize > self.bytes.capacity() {
            // A bounded amount of spare capacity avoids reallocating on every promotion.
            let next = (len + change as usize).next_multiple_of(64);
            self.bytes.reserve_exact(next - len);
        }
        if old_hi && !new_hi {
            self.bytes.drain(hi..hi + 2);
        }
        if old_mid && !new_mid {
            self.bytes.remove(mid);
        }
        if new_mid {
            if old_mid {
                self.bytes[mid] = raw[1];
            } else {
                self.bytes.insert(mid, raw[1]);
            }
        }
        if new_hi {
            let hi = hi.checked_add_signed(mid_change).unwrap();
            if !old_hi {
                let end = self.bytes.len();
                self.bytes.resize(end + 2, 0);
                self.bytes.copy_within(hi..end, hi + 2);
            }
            self.bytes[hi..hi + 2].copy_from_slice(&raw[2..]);
        }
        if change != 0 {
            self.middle[group] = (self.middle[group] & !bit) | (bit * u64::from(new_mid));
            self.high[group] = (self.high[group] & !bit) | (bit * u64::from(new_hi));
            for start in &mut self.start[group + 1..] {
                *start = (*start as isize + change) as u16;
            }
            if self.bytes.capacity() - self.bytes.len() >= 256 {
                self.bytes.shrink_to(self.bytes.len().next_multiple_of(64));
            }
        }
    }
}

type Chunk = Box<[Mutex<Page>]>;

pub struct PackedArena {
    capacity: usize,
    chunks: Box<[OnceLock<Chunk>]>,
    // Only used while first publishing a previously absent 32K-cell chunk.
    initialize: Mutex<()>,
}

impl PackedArena {
    pub fn new(capacity: usize) -> Self {
        let chunks = capacity.div_ceil(PAGE_CELLS * CHUNK_PAGES);
        Self {
            capacity,
            chunks: (0..chunks).map(|_| OnceLock::new()).collect(),
            initialize: Mutex::new(()),
        }
    }

    fn new_chunk(&self, chunk_index: usize) -> Chunk {
        let remaining = self.capacity.div_ceil(PAGE_CELLS) - chunk_index * CHUNK_PAGES;
        (0..remaining.min(CHUNK_PAGES))
            .map(|_| Mutex::new(Page::default()))
            .collect()
    }

    fn page(&self, index: usize, create: bool) -> Option<&Mutex<Page>> {
        assert!(index < self.capacity);
        let number = index / PAGE_CELLS;
        let chunk_index = number / CHUNK_PAGES;
        let slot = &self.chunks[chunk_index];
        let chunk = if let Some(chunk) = slot.get() {
            chunk
        } else if create {
            let _guard = self.initialize.lock().unwrap();
            slot.get_or_init(|| self.new_chunk(chunk_index))
        } else {
            return None;
        };
        Some(&chunk[number % CHUNK_PAGES])
    }

    pub fn load(&self, index: usize) -> i32 {
        self.page(index, false)
            .map_or(0, |p| p.lock().unwrap().load(index % PAGE_CELLS))
    }

    pub fn store(&self, index: usize, value: i32) {
        if let Some(page) = self.page(index, value != 0) {
            page.lock().unwrap().store(index % PAGE_CELLS, value);
        }
    }

    pub fn fetch_add(&self, index: usize, delta: i32) -> i32 {
        if delta == 0 {
            return self.load(index);
        }
        let mut page = self.page(index, true).unwrap().lock().unwrap();
        let i = index % PAGE_CELLS;
        let old = page.load(i);
        page.store(i, old.wrapping_add(delta));
        old
    }

    /// Read and modify one logical cell with a single invocation of the update.
    /// A rejected update on an untouched region never allocates its backing pages.
    pub fn try_update(
        &self,
        index: usize,
        mut update: impl FnMut(i32) -> Option<i32>,
    ) -> Result<i32, i32> {
        let i = index % PAGE_CELLS;
        let page = if let Some(page) = self.page(index, false) {
            page
        } else {
            let _guard = self.initialize.lock().unwrap();
            if let Some(page) = self.page(index, false) {
                page
            } else {
                let value = update(0).ok_or(0)?;
                if value != 0 {
                    let number = index / PAGE_CELLS;
                    let chunk_index = number / CHUNK_PAGES;
                    let mut chunk = self.new_chunk(chunk_index);
                    chunk[number % CHUNK_PAGES]
                        .get_mut()
                        .unwrap()
                        .store(i, value);
                    assert!(self.chunks[chunk_index].set(chunk).is_ok());
                }
                return Ok(0);
            }
        };
        let mut page = page.lock().unwrap();
        let old = page.load(i);
        let value = update(old).ok_or(old)?;
        page.store(i, value);
        Ok(old)
    }

    pub fn compare_exchange_weak(&self, index: usize, expected: i32, new: i32) -> Result<i32, i32> {
        let Some(page) = self.page(index, expected == 0 && new != 0) else {
            return if expected == 0 { Ok(0) } else { Err(0) };
        };
        let mut page = page.lock().unwrap();
        let i = index % PAGE_CELLS;
        let old = page.load(i);
        if old != expected {
            return Err(old);
        }
        page.store(i, new);
        Ok(old)
    }

    /// Includes directory, page locks/metadata and current allocated byte-buffer capacities.
    /// The platform allocator's own bookkeeping is reflected separately in process RSS.
    pub fn allocated_bytes(&self) -> usize {
        size_of::<Self>()
            + size_of_val(&*self.chunks)
            + self
                .chunks
                .iter()
                .filter_map(OnceLock::get)
                .map(|chunk| {
                    size_of_val(&**chunk)
                        + chunk
                            .iter()
                            .map(|p| p.lock().unwrap().bytes.capacity())
                            .sum::<usize>()
                })
                .sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::PackedArena;
    use std::sync::Barrier;

    #[test]
    fn try_update_keeps_absent_zero_sparse_and_runs_the_closure_once() {
        let arena = PackedArena::new(100_000);
        let empty = arena.allocated_bytes();
        assert_eq!(arena.try_update(90_000, |_| None), Err(0));
        assert_eq!(arena.try_update(90_000, |_| Some(0)), Ok(0));
        assert_eq!(empty, arena.allocated_bytes());
        let start = Barrier::new(20);
        let calls = std::sync::atomic::AtomicU32::new(0);
        std::thread::scope(|scope| {
            for _ in 0..20 {
                scope.spawn(|| {
                    start.wait();
                    for _ in 0..1000 {
                        assert!(arena
                            .try_update(90_000, |v| {
                                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                Some(v - 2)
                            })
                            .is_ok());
                    }
                });
            }
        });
        assert_eq!(calls.into_inner(), 20_000);
        assert_eq!(arena.load(90_000), -40_000);
        assert_eq!(arena.try_update(90_000, |_| None), Err(-40_000));
    }

    #[test]
    fn sparse_capacity_and_interleaved_signed_width_changes() {
        let arena = PackedArena::new(1_000_000);
        assert!(
            arena.allocated_bytes() < 16_384,
            "empty capacity should occupy only its directory"
        );
        let mut expected = vec![0; 1025];
        let boundary = [
            0,
            -1,
            127,
            128,
            -128,
            -129,
            32767,
            -32768,
            -32769,
            32768,
            i32::MIN,
            i32::MAX,
            3,
        ];
        for round in 0..boundary.len() {
            for j in 0..expected.len() {
                let i = j * 439 % 1025;
                let value = boundary[(i + round) % boundary.len()];
                arena.store(i, value);
                expected[i] = value;
            }
            for (i, &v) in expected.iter().enumerate() {
                assert_eq!(arena.load(i), v, "round {round} cell {i}");
            }
        }
        arena.store(999_999, -130);
        assert_eq!(arena.load(999_999), -130);
        assert_eq!(arena.load(999_998), 0);
    }

    #[test]
    fn twenty_writers_promote_and_update_without_lost_values() {
        let arena = PackedArena::new(1024);
        arena.store(62, 32_760);
        arena.store(65, i32::MAX);
        let start = Barrier::new(20);
        std::thread::scope(|s| {
            for writer in 0..20 {
                let arena = &arena;
                let start = &start;
                s.spawn(move || {
                    start.wait();
                    for step in 0..500 {
                        arena.fetch_add(62, 1);
                        let mut old = arena.load(64);
                        loop {
                            match arena.compare_exchange_weak(64, old, old - 4) {
                                Ok(_) => break,
                                Err(actual) => old = actual,
                            }
                        }
                        let adjacent = if step % 2 == 0 {
                            i32::MIN
                        } else {
                            writer + 32_768
                        };
                        arena.store(writer as usize + 66, adjacent);
                    }
                });
            }
        });
        assert_eq!(arena.load(62), 42_760);
        assert_eq!(arena.load(64), -40_000);
        for i in 0..20 {
            assert_eq!(arena.load(66 + i), i as i32 + 32_768);
        }
        assert_eq!(arena.fetch_add(65, 1), i32::MAX);
        assert_eq!(arena.load(65), i32::MIN);
        assert_eq!(arena.compare_exchange_weak(65, 0, 7), Err(i32::MIN));
    }
}
