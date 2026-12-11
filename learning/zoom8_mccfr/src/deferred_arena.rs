//! Sparse payloads for exact V7 markers. Slot offsets remain logical addresses:
//! statistics, snapshot coverage and the order of all historical folds depend on them.
//! A zero cell has no payload. First mutation inserts its value by bitmap rank.
//! Page boundaries match the original backend, including updates spanning two locks.
use super::{CHUNK_PAGES, PAGE_CELLS};
use std::sync::{Mutex, OnceLock};
const _: () = assert!(PAGE_CELLS == 128);

#[derive(Default)]
struct Payload {
    live: [u64; 2],
    data: Vec<u8>,
    width: usize,
}
impl Payload {
    fn decode(&self, index: usize) -> i32 {
        let pos = index * self.width;
        match self.width {
            1 => self.data[pos] as i8 as i32,
            2 => i16::from_le_bytes(self.data[pos..pos + 2].try_into().unwrap()) as i32,
            4 => i32::from_le_bytes(self.data[pos..pos + 4].try_into().unwrap()),
            _ => unreachable!(),
        }
    }

    fn reserve(&mut self, n: usize) {
        if n > self.data.capacity() {
            self.data
                .reserve_exact(n.next_multiple_of(16) - self.data.len());
        }
    }

    fn put(&mut self, index: usize, exists: bool, value: i32) {
        if value == 0 {
            if exists {
                let pos = index * self.width;
                self.data.copy_within(pos + self.width.., pos);
                self.data.truncate(self.data.len() - self.width);
                if self.data.is_empty() {
                    self.data = Vec::new();
                    self.width = 0;
                }
            }
            return;
        }
        let need = super::Page::encoded_width(value);
        if need > self.width {
            let n = self.data.len().checked_div(self.width).unwrap_or(0);
            self.reserve((n + usize::from(!exists)) * need);
            self.data.resize(n * need, 0);
            for i in (0..n).rev() {
                let bytes = self.decode(i).to_le_bytes();
                self.data[i * need..(i + 1) * need].copy_from_slice(&bytes[..need]);
            }
            self.width = need;
        }
        let pos = index * self.width;
        if !exists {
            let len = self.data.len();
            self.reserve(len + self.width);
            self.data.resize(len + self.width, 0);
            self.data.copy_within(pos..len, pos + self.width);
        }
        self.data[pos..pos + self.width].copy_from_slice(&value.to_le_bytes()[..self.width]);
    }
}

#[derive(Default)]
struct Page {
    values: Mutex<Payload>,
}
impl Payload {
    fn rank(&self, i: usize) -> (usize, bool) {
        let bit = 1u64 << (i % 64);
        let bits = self.live[i / 64];
        let first = if i >= 64 {
            self.live[0].count_ones()
        } else {
            0
        };
        (
            (first + (bits & (bit - 1)).count_ones()) as usize,
            bits & bit != 0,
        )
    }
    fn any(&self, i: usize, len: usize) -> bool {
        let last = i + len - 1;
        let a = u64::MAX << (i % 64);
        let b = u64::MAX >> (63 - last % 64);
        if i / 64 == last / 64 {
            self.live[i / 64] & a & b != 0
        } else {
            self.live[0] & a != 0 || self.live[1] & b != 0
        }
    }
    fn write(&mut self, i: usize, rank: usize, exists: bool, value: i32) {
        self.put(rank, exists, value);
        if exists != (value != 0) {
            self.live[i / 64] ^= 1 << (i % 64);
        }
    }
    // Exact live bits can clear on a write. Check them under the same lock
    // as the values so a reader cannot see a partially promoted row.
    fn read(&self, i: usize, out: &mut [i32]) {
        if !self.any(i, out.len()) {
            out.fill(0);
            return;
        }
        let mut rank = self.rank(i).0;
        let masks = [self.live[0], self.live[1]];
        for (k, dst) in out.iter_mut().enumerate() {
            if masks[(i + k) / 64] & (1 << ((i + k) % 64)) != 0 {
                *dst = self.decode(rank);
                rank += 1;
            } else {
                *dst = 0;
            }
        }
    }
}

pub(super) struct DeferredArena {
    chunks: Box<[OnceLock<Box<[Page]>>]>,
    capacity: usize,
    init: [Mutex<()>; super::INIT_SHARDS],
}

impl DeferredArena {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            init: std::array::from_fn(|_| Mutex::new(())),
            chunks: (0..capacity.div_ceil(PAGE_CELLS * CHUNK_PAGES))
                .map(|_| OnceLock::new())
                .collect(),
        }
    }
    fn page(&self, i: usize, create: bool) -> Option<&Page> {
        #[cfg(test)]
        super::tests::count_page_lookup();
        assert!(i < self.capacity);
        let number = i / PAGE_CELLS;
        let idx = number / CHUNK_PAGES;
        let chunk = &self.chunks[idx];
        let pages = if let Some(pages) = chunk.get() {
            pages
        } else if create {
            let _lock = self.init[idx % super::INIT_SHARDS].lock().unwrap();
            chunk.get_or_init(|| self.new_chunk(idx))
        } else {
            return None;
        };
        Some(&pages[number % CHUNK_PAGES])
    }
    fn new_chunk(&self, idx: usize) -> Box<[Page]> {
        let n = (self.capacity.div_ceil(PAGE_CELLS) - idx * CHUNK_PAGES).min(CHUNK_PAGES);
        (0..n).map(|_| Page::default()).collect()
    }
    pub(super) fn read(&self, mut start: usize, mut dst: &mut [i32]) {
        assert!(start <= self.capacity && dst.len() <= self.capacity - start);
        while !dst.is_empty() {
            let i = start % PAGE_CELLS;
            let n = dst.len().min(PAGE_CELLS - i);
            let (out, rest) = dst.split_at_mut(n);
            if let Some(page) = self.page(start, false) {
                page.values.lock().unwrap().read(i, out);
            } else {
                out.fill(0);
            }
            start += n;
            dst = rest;
        }
    }
    pub(super) fn update(
        &self,
        index: usize,
        f: impl FnOnce(i32) -> Option<i32>,
    ) -> Result<i32, i32> {
        let page = if let Some(page) = self.page(index, false) {
            page
        } else {
            let idx = index / (PAGE_CELLS * CHUNK_PAGES);
            let _lock = self.init[idx % super::INIT_SHARDS].lock().unwrap();
            if let Some(page) = self.page(index, false) {
                page
            } else {
                let value = f(0).ok_or(0)?;
                if value != 0 {
                    let mut chunk = self.new_chunk(idx);
                    let p = chunk[index / PAGE_CELLS % CHUNK_PAGES]
                        .values
                        .get_mut()
                        .unwrap();
                    p.write(index % PAGE_CELLS, 0, false, value);
                    assert!(self.chunks[idx].set(chunk).is_ok());
                }
                return Ok(0);
            }
        };
        let mut p = page.values.lock().unwrap();
        let i = index % PAGE_CELLS;
        let (rank, exists) = p.rank(i);
        let old = if exists { p.decode(rank) } else { 0 };
        let value = f(old).ok_or(old)?;
        if old != value {
            p.write(i, rank, exists, value);
        }
        Ok(old)
    }
    pub(super) fn add(&self, start: usize, deltas: &[i64], mask: u8, floor: i32) -> bool {
        let mut changed = false;
        let mut pending = mask;
        while pending != 0 {
            let first = pending.trailing_zeros() as usize;
            let i = (start + first) % PAGE_CELLS;
            let end = deltas.len().min(first + PAGE_CELLS - i);
            let mut bits = pending & ((1u16 << end) - 1) as u8;
            pending &= !bits;
            let create = (first..end).any(|k| bits & (1 << k) != 0 && deltas[k] != 0);
            let Some(page) = self.page(start + first, create) else {
                continue;
            };
            let mut p = page.values.lock().unwrap();
            while bits != 0 {
                let k = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let j = i + k - first;
                let (rank, exists) = p.rank(j);
                let old = if exists { p.decode(rank) } else { 0 };
                let value = i64::from(old)
                    .saturating_add(deltas[k])
                    .clamp(floor as i64, i32::MAX as i64) as i32;
                if old != value {
                    p.write(j, rank, exists, value);
                    changed = true;
                }
            }
        }
        changed
    }
    pub(super) fn restore(&self, start: usize, values: &[i32]) {
        let Some(page) = self.page(start, values.iter().any(|&x| x != 0)) else {
            return;
        };
        let mut p = page.values.lock().unwrap();
        for (j, &value) in values.iter().enumerate() {
            let i = start % PAGE_CELLS + j;
            let (rank, exists) = p.rank(i);
            if exists || value != 0 {
                p.write(i, rank, exists, value);
            }
        }
    }
    pub(super) fn allocated_bytes(&self) -> usize {
        size_of_val(&*self.chunks)
            + self
                .chunks
                .iter()
                .filter_map(OnceLock::get)
                .map(|pages| {
                    size_of_val(&**pages)
                        + pages
                            .iter()
                            .map(|p| p.values.lock().unwrap().data.capacity())
                            .sum::<usize>()
                })
                .sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::super::PackedArena;
    use super::*;
    #[test]
    fn deferred_noops_do_not_force_a_chunk() {
        let a = PackedArena::new_deferred(10000);
        let before = a.allocated_bytes();
        assert_eq!(a.try_update(128, |_| None), Err(0));
        assert_eq!(a.try_update(0, |_| Some(0)), Ok(0));
        assert_eq!(a.fetch_add(1, 0), 0);
        assert_eq!(a.compare_exchange_weak(123, 1, 2), Err(0));
        assert_eq!(a.allocated_bytes(), before);
    }
    #[test]
    fn deferred_group_never_exposes_a_partial_marker_transition() {
        let a = DeferredArena::new(128);
        a.restore(63, &[1, 0]);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for _ in 0..10000 {
                    a.add(63, &[-1, 1], 3, -100);
                    a.add(63, &[1, -1], 3, -100);
                }
            });
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..20000 {
                        let mut pair = [0; 2];
                        a.read(63, &mut pair);
                        assert!(pair == [0, 1] || pair == [1, 0], "{pair:?}");
                    }
                });
            }
        });
    }
    #[test]
    fn deferred_differential_mutations_across_chunks_and_widths() {
        let n = PAGE_CELLS * CHUNK_PAGES + 17;
        let a = PackedArena::new(n);
        let b = PackedArena::new_deferred(n);
        let mut state = 13u64;
        for t in 0..90000 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let start = (state >> 24) as usize % (n - 7);
            let v = [
                0,
                1,
                -1,
                127,
                -128,
                128,
                -129,
                32767,
                32768,
                -32769,
                i32::MAX,
                i32::MIN,
            ][(state as usize >> 10) % 12];
            match t % 6 {
                0 => {
                    a.store(start, v);
                    b.store(start, v);
                }
                1 => assert_eq!(a.fetch_add(start, v), b.fetch_add(start, v)),
                2 => assert_eq!(
                    a.try_update(start, |x| Some(x.saturating_sub(v))),
                    b.try_update(start, |x| Some(x.saturating_sub(v)))
                ),
                3 => assert_eq!(
                    a.compare_exchange_weak(start, 0, v),
                    b.compare_exchange_weak(start, 0, v)
                ),
                4 => {
                    let d = [v as i64, 0, -13, 200, 0, 7, 0, 302];
                    assert_eq!(
                        a.add_bounded_row(start, &d, state as u8, -500),
                        b.add_bounded_row(start, &d, state as u8, -500)
                    );
                }
                _ => {
                    let len = 8.min(PAGE_CELLS - start % PAGE_CELLS);
                    a.restore_page(start, &[v; 8][..len]);
                    b.restore_page(start, &[v; 8][..len]);
                }
            }
            if t % 1000 == 0 || t == 89999 {
                let mut left = vec![0; n];
                let mut right = vec![0; n];
                a.read_row(0, &mut left);
                b.read_row(0, &mut right);
                assert_eq!(left, right);
            }
        }
    }
}
