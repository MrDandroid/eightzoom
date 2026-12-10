//! Lossless, independently writable pages of signed training counters.
//! Two bit planes encode the signed width of each logical cell: zero, i8, i16 or i32.
//! Only nonzero values occupy payload bytes. Offsets never escape a page lock.
use std::mem::size_of;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use crate::store::directory::Directory;

const GROUP_CELLS: usize = 64;
const GROUPS: usize = 2;
pub(crate) const PAGE_CELLS: usize = GROUP_CELLS * GROUPS;
const CHUNK_PAGES: usize = 64;
const INIT_SHARDS: usize = 64;
const CELLS_PER_MARK: usize = PAGE_CELLS / u64::BITS as usize;
const _: () = assert!(CELLS_PER_MARK * u64::BITS as usize == PAGE_CELLS);

#[derive(Default)]
struct Page {
    bytes: Vec<u8>,
    low: [u64; GROUPS],
    high: [u64; GROUPS],
    // Byte offset of the first payload in each 64-cell group.
    start: [u16; GROUPS],
}

impl Page {
    // The two-bit codes 00, 01, 10, 11 represent 0, 1, 2, 4 bytes.
    fn width(&self, group: usize, bit: u64) -> usize {
        let low = usize::from(self.low[group] & bit != 0);
        let high = usize::from(self.high[group] & bit != 0);
        low + 2 * high + (low & high)
    }

    fn position(&self, group: usize, bit: u64) -> usize {
        let earlier = bit - 1;
        let low = self.low[group] & earlier;
        let high = self.high[group] & earlier;
        let bytes_before = low.count_ones() + 2 * high.count_ones() + (low & high).count_ones();
        usize::from(self.start[group]) + bytes_before as usize
    }

    fn load(&self, i: usize) -> i32 {
        let group = i / GROUP_CELLS;
        let bit = 1u64 << (i % GROUP_CELLS);
        let width = self.width(group, bit);
        if width == 0 {
            return 0;
        }
        self.decode(self.position(group, bit), width)
    }

    #[inline]
    fn decode(&self, pos: usize, width: usize) -> i32 {
        match width {
            0 => 0,
            1 => i32::from(self.bytes[pos] as i8),
            2 => i32::from(i16::from_le_bytes(
                self.bytes[pos..pos + 2].try_into().unwrap(),
            )),
            4 => i32::from_le_bytes(self.bytes[pos..pos + 4].try_into().unwrap()),
            _ => unreachable!(),
        }
    }

    // Payloads are contiguous even across 64-cell group boundaries. Compute
    // the prefix popcounts once per page slice, then advance by decoded width.
    fn read_row(&self, start: usize, output: &mut [i32]) {
        let mut pos = self.position(start / GROUP_CELLS, 1 << (start % GROUP_CELLS));
        for (i, value) in output.iter_mut().enumerate() {
            let index = start + i;
            let width = self.width(index / GROUP_CELLS, 1 << (index % GROUP_CELLS));
            *value = self.decode(pos, width);
            pos += width;
        }
    }

    #[inline]
    fn encoded_width(value: i32) -> usize {
        if value == 0 {
            0
        } else if i8::try_from(value).is_ok() {
            1
        } else if i16::try_from(value).is_ok() {
            2
        } else {
            4
        }
    }

    // A complete replacement needs no per-cell insertions or payload shifts.
    // Build in bounded scratch space and allocate just the final payload.
    fn from_full_page(values: &[i32]) -> (Self, u64) {
        debug_assert_eq!(values.len(), PAGE_CELLS);
        let mut page = Self::default();
        let mut bytes = [0u8; PAGE_CELLS * 4];
        let mut len = 0;
        let mut occupied = 0;
        for (group, cells) in values.chunks_exact(GROUP_CELLS).enumerate() {
            page.start[group] = len as u16;
            for (i, &value) in cells.iter().enumerate() {
                if value == 0 {
                    continue;
                }
                let width = Self::encoded_width(value);
                let bit = 1u64 << i;
                page.low[group] |= bit * u64::from(width == 1 || width == 4);
                page.high[group] |= bit * u64::from(width >= 2);
                occupied |= 1u64 << ((group * GROUP_CELLS + i) / CELLS_PER_MARK);
                bytes[len..len + width].copy_from_slice(&value.to_le_bytes()[..width]);
                len += width;
            }
        }
        page.bytes = bytes[..len].to_vec();
        (page, occupied)
    }

    fn store(&mut self, i: usize, value: i32) {
        let group = i / GROUP_CELLS;
        let bit = 1u64 << (i % GROUP_CELLS);
        let old = self.width(group, bit);
        let new = Self::encoded_width(value);
        if old == 0 && new == 0 {
            return;
        }
        let pos = self.position(group, bit);
        if new != old {
            self.resize_span(group, pos, old, new);
            self.low[group] = (self.low[group] & !bit) | (bit * u64::from(new == 1 || new == 4));
            self.high[group] = (self.high[group] & !bit) | (bit * u64::from(new >= 2));
        }
        self.bytes[pos..pos + new].copy_from_slice(&value.to_le_bytes()[..new]);
    }

    fn resize_span(&mut self, group: usize, pos: usize, old: usize, new: usize) {
        let len = self.bytes.len();
        let new_len = len - old + new;
        if new > old {
            // Bounded spare capacity avoids reallocating on each first write.
            if new_len > self.bytes.capacity() {
                self.bytes.reserve_exact(new_len.next_multiple_of(32) - len);
            }
            self.bytes.resize(new_len, 0);
            self.bytes.copy_within(pos + old..len, pos + new);
        } else {
            self.bytes.copy_within(pos + old..len, pos + new);
            self.truncate_payload(new_len);
        }
        for start in &mut self.start[group + 1..] {
            *start = (*start as usize - old + new) as u16;
        }
    }

    fn truncate_payload(&mut self, len: usize) {
        self.bytes.truncate(len);
        if len == 0 {
            self.bytes = Vec::new();
        } else if self.bytes.capacity() - len >= 128 {
            self.bytes.shrink_to(len.next_multiple_of(32));
        }
    }

    fn discount_prefix(&mut self, count: usize, factor: f64) {
        if self.bytes.is_empty() {
            return;
        }
        // The last partial page must keep its suffix. Unusual scale factors
        // can grow signed widths, so use ordinary replacement for those too.
        if count != PAGE_CELLS || !(0.0..=1.0).contains(&factor) {
            for i in 0..count {
                let old = self.load(i);
                let new = (f64::from(old) * factor) as i32;
                if new != old {
                    self.store(i, new);
                }
            }
            return;
        }
        if factor == 0.0 {
            *self = Self::default();
            return;
        }
        // Each scaled value fits in its original width. Compact forward in
        // the same allocation, decoding only set bits and never overwriting
        // the next unread payload. Keep the original f64 multiply and cast.
        let (mut src, mut dst) = (0, 0);
        for group in 0..GROUPS {
            self.start[group] = dst as u16;
            let mut pending = self.low[group] | self.high[group];
            let (mut low, mut high) = (0, 0);
            while pending != 0 {
                let bit = pending & pending.wrapping_neg();
                pending &= pending - 1;
                let old_width = self.width(group, bit);
                let value = (f64::from(self.decode(src, old_width)) * factor) as i32;
                src += old_width;
                let width = Self::encoded_width(value);
                debug_assert!(width <= old_width);
                low |= bit * u64::from(width == 1 || width == 4);
                high |= bit * u64::from(width >= 2);
                self.bytes[dst..dst + width].copy_from_slice(&value.to_le_bytes()[..width]);
                dst += width;
            }
            self.low[group] = low;
            self.high[group] = high;
        }
        debug_assert_eq!(src, self.bytes.len());
        self.truncate_payload(dst);
    }

    // Decode the current span under the same lock as the write. Masked holes
    // retain their bytes, and only the net width change moves the suffix.
    fn add_span(&mut self, start: usize, deltas: &[i64], mask: u8, floor: i32) -> (bool, u64) {
        let group = start / GROUP_CELLS;
        let mut bit = 1u64 << (start % GROUP_CELLS);
        let pos = self.position(group, bit);
        let mut src = pos;
        let mut bytes = [0u8; 32];
        let mut len = 0;
        let mut changed = false;
        let mut occupied = 0;
        let mut low = self.low[group];
        let mut high = self.high[group];
        for (i, &delta) in deltas.iter().enumerate() {
            let width = self.width(group, bit);
            if width == 0 && delta == 0 {
                bit <<= 1;
                continue;
            }
            let old = self.decode(src, width);
            src += width;
            let new = if mask & (1 << i) != 0 {
                i64::from(old).saturating_add(delta).clamp(i64::from(floor), i64::from(i32::MAX)) as i32
            } else {
                old
            };
            let new_width = Self::encoded_width(new);
            changed |= old != new;
            if width != new_width {
                low = (low & !bit) | (bit * u64::from(new_width == 1 || new_width == 4));
                high = (high & !bit) | (bit * u64::from(new_width >= 2));
                if width == 0 {
                    occupied |= 1u64 << ((start + i) / CELLS_PER_MARK);
                }
            }
            // The next value overwrites the unused high bytes.
            bytes[len..len + 4].copy_from_slice(&new.to_le_bytes());
            len += new_width;
            bit <<= 1;
        }
        if changed {
            if src - pos != len {
                self.resize_span(group, pos, src - pos, len);
            }
            self.low[group] = low;
            self.high[group] = high;
            self.bytes[pos..pos + len].copy_from_slice(&bytes[..len]);
        }
        (changed, occupied)
    }
}

#[derive(Default)]
struct SharedPage {
    values: Mutex<Page>,
    // Every bit covers two consecutive logical cells. Only writers holding
    // this page's mutex publish bits, and a published bit is never cleared.
    possibly_nonzero: AtomicU64,
}

impl SharedPage {
    fn write_locked(&self, values: &mut Page, index: usize, value: i32) {
        if value != 0 {
            let bit = 1u64 << (index / CELLS_PER_MARK);
            let previous = self.possibly_nonzero.load(Ordering::Relaxed);
            if previous & bit == 0 {
                self.possibly_nonzero.store(previous | bit, Ordering::Release);
            }
        }
        values.store(index, value);
    }

    fn might_contain_values(&self, first: usize, count: usize) -> bool {
        let last = first + count - 1;
        let groups = (u64::MAX << (first / CELLS_PER_MARK))
            & (u64::MAX >> (63 - last / CELLS_PER_MARK));
        self.possibly_nonzero.load(Ordering::Acquire) & groups != 0
    }
}

type Chunk = Box<[SharedPage]>;

const LANE: usize = 8;
const _: () = assert!(PAGE_CELLS % LANE == 0);

// A newly allocated page otherwise puts unrelated concurrent rows behind the
// same mutex while its variable-width byte vector repeatedly grows. Keep only
// the current append range dense. This is shared live state, never a private
// delta or a deferred update. Existing and overflow pages stay compressed.
#[derive(Default)]
struct AppendPage([Mutex<[i32; LANE]>; PAGE_CELLS / LANE]);

impl AppendPage {
    #[inline]
    fn one<T>(&self, at: usize, f: impl FnOnce(&mut i32) -> T) -> T {
        f(&mut self.0[at / LANE].lock().unwrap()[at % LANE])
    }

    // A row segment fits in at most two stripes. Lock both in address order
    // before reading or changing either, preserving the page-slice snapshot.
    #[inline]
    fn with_row<T>(&self, at: usize, n: usize, f: impl FnOnce(&mut [i32]) -> T) -> T {
        debug_assert!(n <= LANE && at + n <= PAGE_CELLS);
        let stripe = at / LANE;
        let mut lo = self.0[stripe].lock().unwrap();
        let first = &mut lo[at % LANE..];
        if n <= first.len() {
            return f(&mut first[..n]);
        }
        let mut hi = self.0[stripe + 1].lock().unwrap();
        let k = first.len();
        let mut tmp = [0; LANE];
        tmp[..k].copy_from_slice(first);
        tmp[k..n].copy_from_slice(&hi[..n - k]);
        let result = f(&mut tmp[..n]);
        first.copy_from_slice(&tmp[..k]);
        hi[..n - k].copy_from_slice(&tmp[k..n]);
        result
    }

    fn read(&self, at: usize, out: &mut [i32]) {
        for (i, dst) in out.chunks_mut(LANE).enumerate() {
            self.with_row(at + i * LANE, dst.len(), |row| dst.copy_from_slice(row));
        }
    }

    fn add(&self, at: usize, delta: &[i64], mask: u8, floor: i32) -> bool {
        self.with_row(at, delta.len(), |row| {
            let mut changed = false;
            for (i, (v, &d)) in row.iter_mut().zip(delta).enumerate() {
                if mask & (1 << i) == 0 { continue; }
                let next = i64::from(*v).saturating_add(d)
                    .clamp(i64::from(floor), i64::from(i32::MAX)) as i32;
                changed |= next != *v;
                *v = next;
            }
            changed
        })
    }
}

struct AppendWindow {
    first: AtomicUsize,
    count: AtomicUsize,
    pages: OnceLock<Box<[AppendPage]>>,
}

impl AppendWindow {
    fn new() -> Self {
        Self {
            first: AtomicUsize::new(usize::MAX),
            count: AtomicUsize::new(0),
            pages: OnceLock::new(),
        }
    }

    #[inline]
    fn page(&self, index: usize) -> Option<&AppendPage> {
        let number = index / PAGE_CELLS;
        let offset = number.checked_sub(self.first.load(Ordering::Acquire))?;
        if offset >= self.count.load(Ordering::Relaxed) { return None; }
        self.pages.get()?.get(offset)
    }
}

pub struct PackedArena {
    append: AppendWindow,
    capacity: usize,
    chunks: Directory<Chunk>,
    online: bool,
    // Both creation paths must serialize the first update to the same chunk.
    // Fixed stripes keep the directory compact even for huge sparse arenas.
    initialize: [Mutex<()>; INIT_SHARDS],
}

impl PackedArena {
    pub fn new(capacity: usize) -> Self {
        let chunks = capacity.div_ceil(PAGE_CELLS * CHUNK_PAGES);
        Self {
            capacity,
            append: AppendWindow::new(),
            chunks: Directory::new(chunks),
            online: false,
            initialize: std::array::from_fn(|_| Mutex::new(())),
        }
    }

    pub(crate) fn new_online(capacity: usize) -> Self {
        Self { online: true, ..Self::new(capacity) }
    }

    pub(crate) fn growth_bytes(&self, capacity: usize) -> u64 {
        self.chunks.growth_bytes(capacity.div_ceil(PAGE_CELLS * CHUNK_PAGES))
    }

    pub(crate) fn grow(&mut self, capacity: usize) -> std::io::Result<()> {
        if !self.online || capacity < self.capacity || capacity as u64 > 1 << 46 {
            return Err(std::io::Error::other("invalid online arena growth"));
        }
        self.chunks.grow(capacity.div_ceil(PAGE_CELLS * CHUNK_PAGES))?;
        self.capacity = capacity;
        Ok(())
    }

    fn new_chunk(&self, chunk_index: usize) -> Chunk {
        let remaining = self.capacity.div_ceil(PAGE_CELLS) - chunk_index * CHUNK_PAGES;
        let size = if self.online { CHUNK_PAGES } else { remaining.min(CHUNK_PAGES) };
        (0..size)
            .map(|_| SharedPage::default())
            .collect()
    }

    /// Prepare metadata for the requested logical cell range. No cell is
    /// reserved, and empty pages still have no allocated value buffer.
    pub(crate) fn prepare_chunks(&self, start: usize, additional: usize) {
        use rayon::prelude::*;
        const CELLS: usize = PAGE_CELLS * CHUNK_PAGES;
        let end = start.saturating_add(additional).min(self.capacity);
        if start >= end {
            return;
        }
        (start / CELLS..end.div_ceil(CELLS))
            .into_par_iter()
            .for_each(|chunk| {
                if self.chunks[chunk].get().is_none() {
                    // Use the same stripe as concurrent conditional first writes.
                    self.page(chunk * CELLS, true).expect("prepared chunk");
                }
            });
    }

    // Request the directory line while the independent visit flags are read.
    // This hint never reads or publishes a value. The regular lookup still
    // observes OnceLock publication and takes the original page guard.
    #[inline]
    pub(crate) fn prefetch_directory(&self, index: usize) {
        #[cfg(target_arch = "x86_64")]
        if let Some(slot) = self.chunks.existing(index / (PAGE_CELLS * CHUNK_PAGES)) {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            // SAFETY: slot is a live directory entry. SSE is baseline on x86-64.
            unsafe { _mm_prefetch(std::ptr::from_ref(slot).cast(), _MM_HINT_T0) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = index;
    }

    // Only called before dispatch. Never stage the already-live partial page.
    // Size once, reuse across batches, and fall back to normal compressed pages
    // on short allocations, small first batches, or an inaccurate forecast.
    pub(crate) fn prepare_payloads(&self, start: usize, additional: usize) {
        let first = start.div_ceil(PAGE_CELLS);
        let end = start.saturating_add(additional).min(self.capacity).div_ceil(PAGE_CELLS);
        if first >= end { return; }
        let pages = self.append.pages.get_or_init(|| {
            let mut pages = Vec::new();
            if pages.try_reserve_exact(end - first).is_ok() {
                pages.resize_with(end - first, AppendPage::default);
            }
            pages.into_boxed_slice()
        });
        self.append.count.store(pages.len().min(end - first), Ordering::Relaxed);
        self.append.first.store(first, Ordering::Release);
    }

    // All workers have joined. Flush once per page and clear every stripe
    // before reusing it. No callback, discount or checkpoint can see staging.
    pub(crate) fn finish_payloads(&self, start: usize, end: usize) {
        use rayon::prelude::*;
        let first = self.append.first.swap(usize::MAX, Ordering::AcqRel);
        if first == usize::MAX { return; }
        let count = self.append.count.load(Ordering::Relaxed);
        assert_eq!(first, start.div_ceil(PAGE_CELLS));
        assert!(first + count <= end.min(self.capacity).div_ceil(PAGE_CELLS));
        self.append.pages.get().unwrap()[..count].par_iter().enumerate().for_each(|(i, p)| {
            let base = (first + i) * PAGE_CELLS;
            let mut values = [0; PAGE_CELLS];
            for (dst, stripe) in values.chunks_exact_mut(LANE).zip(&p.0) {
                dst.copy_from_slice(&std::mem::take(&mut *stripe.lock().unwrap()));
            }
            if values.iter().any(|&v| v != 0) {
                self.restore_page(base, &values[..PAGE_CELLS.min(self.capacity - base)]);
            }
        });
    }

    fn page(&self, index: usize, create: bool) -> Option<&SharedPage> {
        #[cfg(test)]
        tests::count_page_lookup();
        assert!(index < self.capacity);
        let number = index / PAGE_CELLS;
        let chunk_index = number / CHUNK_PAGES;
        let slot = if create { &self.chunks[chunk_index] } else { self.chunks.existing(chunk_index)? };
        let chunk = if let Some(chunk) = slot.get() {
            chunk
        } else if create {
            let _guard = self.initialize[chunk_index % INIT_SHARDS].lock().unwrap();
            slot.get_or_init(|| self.new_chunk(chunk_index))
        } else {
            return None;
        };
        Some(&chunk[number % CHUNK_PAGES])
    }

    pub fn load(&self, index: usize) -> i32 {
        if let Some(p) = self.append.page(index) {
            assert!(index < self.capacity);
            return p.one(index % PAGE_CELLS, |v| *v);
        }
        let within = index % PAGE_CELLS;
        self.page(index, false)
            .filter(|p| p.might_contain_values(within, 1))
            .map_or(0, |p| p.values.lock().unwrap().load(within))
    }

    /// The trainer joins all workers before discounting. Split the live
    /// prefix into disjoint chunks, locking each touched page just once.
    /// No chunk or occupancy mark is needed for a zero scaled by any factor.
    pub(crate) fn discount_prefix(&self, end: usize, factor: f64) {
        use rayon::prelude::*;
        const CELLS: usize = PAGE_CELLS * CHUNK_PAGES;
        assert!(end <= self.capacity);
        if end == 0 || factor == 1.0 {
            return;
        }
        (0..end.div_ceil(CELLS)).into_par_iter().for_each(|i| {
            let Some(chunk) = self.chunks.existing(i).and_then(OnceLock::get) else { return };
            let live = (end - i * CELLS).min(CELLS);
            for (j, page) in chunk[..live.div_ceil(PAGE_CELLS)].iter().enumerate() {
                if page.possibly_nonzero.load(Ordering::Acquire) != 0 {
                    let n = (live - j * PAGE_CELLS).min(PAGE_CELLS);
                    page.values.lock().unwrap().discount_prefix(n, factor);
                }
            }
        });
    }

    /// Read adjacent logical cells with one guard per occupied page.
    /// Release the current guard before acquiring the next page's guard.
    pub fn read_row(&self, mut start: usize, mut output: &mut [i32]) {
        assert!(start <= self.capacity && output.len() <= self.capacity - start);
        while !output.is_empty() {
            let within = start % PAGE_CELLS;
            let count = output.len().min(PAGE_CELLS - within);
            let (part, rest) = output.split_at_mut(count);
            if let Some(p) = self.append.page(start) {
                p.read(within, part);
            } else if let Some(page) = self.page(start, false)
                .filter(|p| p.might_contain_values(within, count))
            {
                page.values.lock().unwrap().read_row(within, part);
            } else {
                part.fill(0);
            }
            output = rest;
            start += count;
        }
    }

    /// Apply all explored deltas of a compressed row in action order. Never hold
    /// two page locks, even when a row crosses a page or chunk boundary.
    #[inline]
    pub(crate) fn add_bounded_row(
        &self, start: usize, deltas: &[i64], mask: u8, floor: i32,
    ) -> bool {
        assert!(deltas.len() <= 8 && (u16::from(mask) >> deltas.len()) == 0);
        debug_assert!(floor <= 0);
        debug_assert!(start + deltas.len() <= self.capacity);
        let mut changed = false;
        let mut pending = mask;
        while pending != 0 {
            let first = pending.trailing_zeros() as usize;
            let index = start + first;
            let within = index % PAGE_CELLS;
            let end = deltas.len().min(first + PAGE_CELLS - within);
            let mut bits = pending & ((1u16 << end) - 1) as u8;
            pending &= !bits;
            if let Some(p) = self.append.page(index) {
                changed |= p.add(within, &deltas[first..end], bits >> first, floor);
                continue;
            }
            // A zero delta on an absent page is a no-op. On a present page
            // the clamp still applies, including to restored i32::MIN values.
            let page = match self.page(index, deltas[first] != 0) {
                Some(page) => page,
                None => {
                    if (first..end).all(|i| bits & (1 << i) == 0 || deltas[i] == 0) {
                        continue;
                    }
                    self.page(index, true).unwrap()
                }
            };
            let last = 7 - bits.leading_zeros() as usize;
            let span = last - first + 1;
            // Previously touched cells may still need clamping with a zero delta.
            if deltas[first] == 0
                && !page.might_contain_values(within, span)
                && (first..=last).all(|i| bits & (1 << i) == 0 || deltas[i] == 0)
            {
                continue;
            }
            // For very short or sparse masks, decoding holes costs more than
            // editing the selected cells. Group crossings keep the scalar path.
            let grouped = span >= 3
                && 2 * bits.count_ones() as usize >= span
                && within % GROUP_CELLS + span <= GROUP_CELLS;
            let mut values = page.values.lock().unwrap();
            if grouped {
                let (updated, occupied) = values.add_span(
                    within, &deltas[first..=last], bits >> first, floor,
                );
                if occupied != 0 {
                    let previous = page.possibly_nonzero.load(Ordering::Relaxed);
                    if previous & occupied != occupied {
                        page.possibly_nonzero.store(previous | occupied, Ordering::Release);
                    }
                }
                changed |= updated;
                continue;
            }
            while bits != 0 {
                let i = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let pos = within + (i - first);
                let old = values.load(pos);
                let new = i64::from(old).saturating_add(deltas[i])
                    .clamp(i64::from(floor), i64::from(i32::MAX)) as i32;
                if new != old {
                    page.write_locked(&mut values, pos, new);
                    changed = true;
                }
            }
        }
        changed
    }

    pub fn store(&self, index: usize, value: i32) {
        if let Some(p) = self.append.page(index) {
            assert!(index < self.capacity);
            return p.one(index % PAGE_CELLS, |v| *v = value);
        }
        if let Some(page) = self.page(index, value != 0) {
            let mut values = page.values.lock().unwrap();
            page.write_locked(&mut values, index % PAGE_CELLS, value);
        }
    }

    /// Overwrite a nonempty slice of one page. A zero slice must still erase
    /// earlier writes when the destination is already populated.
    pub(crate) fn restore_page(&self, start: usize, values: &[i32]) {
        let within = start % PAGE_CELLS;
        assert!(!values.is_empty() && values.len() <= PAGE_CELLS - within);
        assert!(start < self.capacity && values.len() <= self.capacity - start);
        let nonzero = values.iter().any(|&v| v != 0);
        let Some(page) = self.page(start, nonzero) else { return };
        if !nonzero && !page.might_contain_values(within, values.len()) {
            return;
        }
        let mut current = page.values.lock().unwrap();
        if values.len() == PAGE_CELLS {
            let (replacement, occupied) = Page::from_full_page(values);
            let previous = page.possibly_nonzero.load(Ordering::Relaxed);
            page.possibly_nonzero.store(previous | occupied, Ordering::Release);
            *current = replacement;
        } else {
            for (i, &value) in values.iter().enumerate() {
                page.write_locked(&mut current, within + i, value);
            }
        }
    }

    pub fn fetch_add(&self, index: usize, delta: i32) -> i32 {
        if delta == 0 {
            return self.load(index);
        }
        if let Some(p) = self.append.page(index) {
            assert!(index < self.capacity);
            return p.one(index % PAGE_CELLS, |v| {
                let old = *v;
                *v = old.wrapping_add(delta);
                old
            });
        }
        let page = self.page(index, true).unwrap();
        let mut values = page.values.lock().unwrap();
        let i = index % PAGE_CELLS;
        let old = values.load(i);
        page.write_locked(&mut values, i, old.wrapping_add(delta));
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
        if let Some(p) = self.append.page(index) {
            assert!(index < self.capacity);
            return p.one(i, |v| {
                let old = *v;
                *v = update(old).ok_or(old)?;
                Ok(old)
            });
        }
        let page = if let Some(page) = self.page(index, false) {
            page
        } else {
            let number = index / PAGE_CELLS;
            let chunk_index = number / CHUNK_PAGES;
            let _guard = self.initialize[chunk_index % INIT_SHARDS].lock().unwrap();
            if let Some(page) = self.page(index, false) {
                page
            } else {
                let value = update(0).ok_or(0)?;
                if value != 0 {
                    let mut chunk = self.new_chunk(chunk_index);
                    let new = &mut chunk[number % CHUNK_PAGES];
                    *new.possibly_nonzero.get_mut() = 1u64 << (i / CELLS_PER_MARK);
                    new.values.get_mut().unwrap().store(i, value);
                    assert!(self.chunks[chunk_index].set(chunk).is_ok());
                }
                return Ok(0);
            }
        };
        let mut values = page.values.lock().unwrap();
        let old = values.load(i);
        let value = update(old).ok_or(old)?;
        page.write_locked(&mut values, i, value);
        Ok(old)
    }

    pub fn compare_exchange_weak(&self, index: usize, expected: i32, new: i32) -> Result<i32, i32> {
        if let Some(p) = self.append.page(index) {
            assert!(index < self.capacity);
            return p.one(index % PAGE_CELLS, |v| {
                if *v != expected { return Err(*v); }
                *v = new;
                Ok(expected)
            });
        }
        let Some(page) = self.page(index, expected == 0 && new != 0) else {
            return if expected == 0 { Ok(0) } else { Err(0) };
        };
        let mut values = page.values.lock().unwrap();
        let i = index % PAGE_CELLS;
        let old = values.load(i);
        if old != expected {
            return Err(old);
        }
        page.write_locked(&mut values, i, new);
        Ok(old)
    }

    /// Includes directory, page locks/metadata and current allocated byte-buffer capacities.
    /// The platform allocator's own bookkeeping is reflected separately in process RSS.
    pub fn allocated_bytes(&self) -> usize {
        // Called at the joined checkpoint barrier. Count disjoint ranges of the
        // directory in parallel without extra atomics on every page resize.
        let payload = |group: &[OnceLock<Chunk>]| {
            group.iter().filter_map(OnceLock::get).map(|chunk| {
                size_of_val(&**chunk) + chunk.iter()
                    .map(|p| p.values.lock().unwrap().bytes.capacity())
                    .sum::<usize>()
            }).sum::<usize>()
        };
        let bytes = self.chunks.allocated_bytes(payload);
        let scratch = self.append.pages.get().map_or(0, |p| size_of_val(&**p));
        size_of::<Self>() + bytes + scratch
    }
}

#[cfg(test)]
mod tests {
    use super::PackedArena;
    use crate::store::{Slot, Store};
    use std::cell::Cell;
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::Barrier;

    #[test]
    fn online_arena_grows_past_partial_chunk_without_moving_live_values() {
        let cells = super::CHUNK_PAGES * super::PAGE_CELLS;
        let mut arena = PackedArena::new_online(cells + 1);
        arena.store(cells, -12345);
        let original = arena.page(cells, false).unwrap() as *const _;
        for end in [cells * 3, cells * 6 + 17, cells * 10000] {
            arena.grow(end).unwrap();
            assert_eq!(arena.page(cells, false).unwrap() as *const _, original);
            assert_eq!(arena.load(cells), -12345);
            assert_eq!(arena.load(end - 1), 0);
            arena.store(end - 1, 5678);
        }
        assert_eq!(arena.load(cells * 3 - 1), 5678);
        assert!(arena.allocated_bytes() < 2 << 20);
    }

    thread_local! { static PAGE_LOOKUPS: Cell<usize> = const { Cell::new(0) }; }

    pub(super) fn count_page_lookup() {
        PAGE_LOOKUPS.with(|n| n.set(n.get() + 1));
    }

    #[test]
    fn unrelated_pairs_do_not_force_zero_reads_through_the_page_lock() {
        let arena = PackedArena::new(256);
        arena.store(0, 7);
        let p = arena.page(0, false).unwrap();
        assert!(!p.might_contain_values(2, 6));
        assert!(arena.add_bounded_row(124, &[0, 0, 4, 5], 15, -500));
        assert!(!p.might_contain_values(2, 124));
        assert!(p.might_contain_values(125, 2));
        assert!(p.might_contain_values(127, 1));
        let mut full = [0; 128];
        full[127] = -41;
        arena.restore_page(128, &full);
        let p = arena.page(128, false).unwrap();
        assert_eq!(p.possibly_nonzero.load(Relaxed), 1 << 63);
        assert_eq!(arena.load(255), -41);
    }

    #[test]
    fn prepared_tail_keeps_scalar_and_row_operations_live_until_join() {
        let a = PackedArena::new(5 * 128 + 3);
        a.store(11, 12345);
        a.prepare_chunks(12, 2 * 128);
        a.prepare_payloads(12, 2 * 128);
        a.store(128, 4);
        assert_eq!(a.fetch_add(128, 3), 4);
        assert_eq!(a.try_update(128, |v| Some(2 * v)), Ok(7));
        assert_eq!(a.compare_exchange_weak(128, 15, 99), Err(14));
        assert_eq!(a.compare_exchange_weak(128, 14, -9), Ok(14));
        assert_eq!(a.load(128), -9);
        assert!(a.add_bounded_row(128, &[3; 8], 0xad, -5));
        // Neither the old partial page nor the post-forecast suffix is staged.
        a.store(12, 77);
        a.store(642, 4567);
        assert_eq!(a.page(128, false).unwrap().values.lock().unwrap().bytes.len(), 0);
        let mut expected = vec![0; 643];
        expected[11..13].copy_from_slice(&[12345, 77]);
        expected[128..136].copy_from_slice(&[-5, 0, 3, 3, 0, 3, 0, 3]);
        expected[642] = 4567;
        let mut actual = vec![0; 643];
        a.read_row(0, &mut actual);
        assert_eq!(actual, expected);
        a.finish_payloads(12, 12 + 2 * 128);
        a.prepare_payloads(384, 128);
        assert_eq!(a.load(384), 0, "previous window must not leak");
        a.store(395, i32::MIN);
        a.finish_payloads(384, 512);
        expected[395] = i32::MIN;
        a.read_row(0, &mut actual);
        assert_eq!(actual, expected);
    }

    #[test]
    fn prepared_and_demand_pages_agree_across_parallel_batch_boundaries() {
        let workers = std::env::var("V7_TEST_WORKERS").map_or(16, |s| s.parse().unwrap());
        assert!((1..=512).contains(&workers));
        let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
        let capacity = 8192 + workers * 8 + 131;
        let run = |prepared: bool| {
            let a = PackedArena::new(capacity);
            if prepared {
                a.prepare_chunks(0, capacity + 128);
                a.prepare_payloads(0, capacity + 128);
            }
            a.store(capacity - 1, 9999);
            pool.broadcast(|ctx| {
                // Cross both a page and a chunk. The common increments commute.
                for _ in 0..128 {
                    assert!(a.add_bounded_row(124, &[3; 8], 255, -500));
                    assert!(a.add_bounded_row(8190 + ctx.index() * 8, &[1234; 8], 0xad, -500));
                    let mut row = [0; 8];
                    assert!(a.add_bounded_row(133, &[7; 8], 255, -500));
                    a.read_row(133, &mut row);
                    assert!(row.iter().all(|v| *v == row[0]));
                    a.read_row(124, &mut row);
                    for part in row.chunks_exact(4) {
                        assert!(part.iter().all(|v| *v == part[0]));
                    }
                }
            });
            let mut before = vec![0; capacity];
            a.read_row(0, &mut before);
            assert_eq!(&before[124..132], &[workers as i32 * 128 * 3; 8]);
            if prepared {
                a.finish_payloads(0, capacity + 128);
                assert_eq!(a.load(capacity - 1), 9999);
            }
            let mut after = vec![0; capacity];
            a.read_row(0, &mut after);
            assert_eq!(before, after);
            after
        };
        assert_eq!(run(false), run(true));
    }

    #[test]
    fn discount_visits_chunks_directly_and_preserves_partial_page_tail() {
        const CHUNK: usize = super::PAGE_CELLS * super::CHUNK_PAGES;
        let end = 3 * CHUNK + 61;
        let store = Store::with_packed_index(end + super::PAGE_CELLS, 32);
        let pattern = [0, 1, -1, 127, -128, 128, -129, 32767, -32768, 32768, -32769,
                       i32::MIN, i32::MAX, 16777217];
        let mut expected = vec![0; store.capacity()];
        for i in (0..CHUNK).chain((3 * CHUNK - 3)..end + 5) {
            expected[i] = pattern[i % pattern.len()];
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        for factor in [0.5, 2.0 / 3.0, 0.999999999, 1., 0., -2., f64::NAN, f64::INFINITY] {
            store.set_arena_prefix(0, &expected[..end]);
            let cells = store.raw(0, store.capacity());
            for i in end..end + 5 {
                cells.at(i).store(expected[i], Relaxed);
            }
            pool.install(|| {
                PAGE_LOOKUPS.with(|n| n.set(0));
                store.discount(factor);
                assert_eq!(PAGE_LOOKUPS.with(Cell::get), 0, "per-cell page lookup");
            });
            assert_eq!(store.used_slots(), end as u64);
            for (i, &v) in expected.iter().enumerate() {
                let scaled = if i < end { (f64::from(v) * factor) as i32 } else { v };
                assert_eq!(cells.at(i).load(Relaxed), scaled, "cell {i}, factor {factor}");
            }
        }
    }

    #[test]
    fn masked_first_update_and_average_each_visit_one_page() {
        let arena = PackedArena::new(128);
        PAGE_LOOKUPS.with(|n| n.set(0));
        assert!(arena.add_bounded_row(8, &[1, -1, 0, 2], 0b1010, -500));
        assert_eq!(PAGE_LOOKUPS.with(Cell::get), 1);

        let packed = Store::with_packed_index(256, 32);
        let slot = packed.infoset(7, 2, 4, 8, true);
        for (i, count) in [1, 2, 3, 4].into_iter().enumerate() {
            packed.avg(slot).at(i).store(count, Relaxed);
        }
        PAGE_LOOKUPS.with(|n| n.set(0));
        let mut weights = [0.; 4];
        packed.average(slot, &mut weights);
        assert_eq!(weights, [0.1, 0.2, 0.3, 0.4]);
        assert_eq!(PAGE_LOOKUPS.with(Cell::get), 1);
    }

    #[test]
    fn packed_average_increment_checks_the_limit_under_one_guard() {
        let store = Store::with_packed_index(128, 32);
        let slot = store.infoset(7, 2, 4, 8, true);
        let cell = store.avg(slot).at(1);
        for old in [0, 127, 32767, i32::MAX - 1, i32::MAX] {
            cell.store(old, Relaxed);
            PAGE_LOOKUPS.with(|n| n.set(0));
            store.bump_avg(slot, 1);
            assert_eq!(PAGE_LOOKUPS.with(Cell::get), 1);
            assert_eq!(cell.load(Relaxed), old.saturating_add(1));
        }
    }

    #[test]
    fn unselected_nonzero_delta_does_not_lock_an_untouched_row() {
        let arena = PackedArena::new(super::PAGE_CELLS);
        arena.store(0, 1);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let guard = arena.page(0, false).unwrap().values.lock().unwrap();
            scope.spawn(|| tx.send(arena.add_bounded_row(8, &[0, 88, 0], 0b101, -500)).unwrap());
            let result = rx.recv_timeout(std::time::Duration::from_secs(2));
            drop(guard);
            assert_eq!(result, Ok(false));
        });
    }

    #[test]
    fn prepare_chunks_clamps_boundaries_and_leaves_payloads_sparse() {
        const N: usize = super::PAGE_CELLS * super::CHUNK_PAGES;
        PackedArena::new(0).prepare_chunks(0, usize::MAX);
        let arena = PackedArena::new(4 * N + 1);
        let present = || arena.chunks.iter().map(|c| c.get().is_some()).collect::<Vec<_>>();
        arena.prepare_chunks(12, 0);
        arena.prepare_chunks(4 * N + 1, 10);
        arena.prepare_chunks(usize::MAX, usize::MAX);
        assert_eq!(present(), [false; 5]);
        arena.prepare_chunks(N + 7, N - 7);
        assert_eq!(present(), [false, true, false, false, false]);
        arena.prepare_chunks(3 * N - 1, 2);
        assert_eq!(present(), [false, true, true, true, false]);
        arena.prepare_chunks(4 * N, usize::MAX);
        assert_eq!(present(), [false, true, true, true, true]);
        assert_eq!(arena.chunks[4].get().unwrap().len(), 1);
        for chunk in arena.chunks.iter().filter_map(|c| c.get()) {
            for page in chunk.iter() {
                assert_eq!(page.possibly_nonzero.load(Relaxed), 0);
                assert_eq!(page.values.lock().unwrap().bytes.capacity(), 0);
            }
        }
    }

    #[test]
    fn prepare_chunks_preserves_values_and_conditional_update_results() {
        const N: usize = super::PAGE_CELLS * super::CHUNK_PAGES;
        let a = PackedArena::new(2 * N + 3);
        let b = PackedArena::new(2 * N + 3);
        a.prepare_chunks(N, N);
        for arena in [&a, &b] {
            arena.store(N - 1, -123456);
            assert_eq!(arena.try_update(N, |_| None), Err(0));
            assert_eq!(arena.try_update(N, |v| Some(v + 400)), Ok(0));
            assert!(arena.add_bounded_row(N - 2, &[1, 3, -10, 4], 15, i32::MIN));
        }
        a.prepare_chunks(0, 2 * N + 3);
        let before = a.allocated_bytes();
        a.prepare_chunks(0, usize::MAX);
        assert_eq!(a.allocated_bytes(), before);
        let mut left = vec![0; 2 * N + 3];
        let mut right = left.clone();
        a.read_row(0, &mut left);
        b.read_row(0, &mut right);
        assert_eq!(left, right);
    }

    #[test]
    fn prepare_chunks_races_with_first_writers_without_losing_updates() {
        const N: usize = super::PAGE_CELLS * super::CHUNK_PAGES;
        let arena = PackedArena::new(N * 32);
        let barrier = Barrier::new(17);
        std::thread::scope(|scope| {
            for worker in 0..16 {
                let barrier = &barrier;
                let arena = &arena;
                scope.spawn(move || {
                    barrier.wait();
                    for i in 0..32 {
                        if worker % 2 == 0 {
                            arena.try_update(i * N, |v| Some(v + 1)).unwrap();
                        } else {
                            arena.fetch_add(i * N, 1);
                        }
                    }
                });
            }
            barrier.wait();
            arena.prepare_chunks(0, 32 * N);
        });
        for i in 0..32 {
            assert_eq!(arena.load(i * N), 16);
            assert_eq!(arena.load(i * N + 1), 0);
        }
    }

    #[test]
    fn adjacent_128_cell_pages_allow_independent_reads_and_writes() {
        const BOUNDARY: usize = 128;
        let arena = PackedArena::new(2 * BOUNDARY);
        arena.store(BOUNDARY - 1, 17);
        arena.store(BOUNDARY, 127);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let guard = arena.page(BOUNDARY - 1, false).unwrap().values.lock().unwrap();
            scope.spawn(|| {
                let old = arena.fetch_add(BOUNDARY, 1);
                let mut row = [0; 8];
                arena.read_row(BOUNDARY, &mut row);
                tx.send((old, row)).unwrap();
            });
            let result = rx.recv_timeout(std::time::Duration::from_secs(3));
            drop(guard);
            assert_eq!(result, Ok((127, [128, 0, 0, 0, 0, 0, 0, 0])));
        });
        assert_eq!(arena.load(BOUNDARY - 1), 17);
        assert_eq!(super::PAGE_CELLS, BOUNDARY);
    }

    #[test]
    fn zero_row_on_an_untouched_group_skips_the_lock_but_still_clamps_existing_cells() {
        let arena = PackedArena::new(super::PAGE_CELLS);
        arena.store(0, i32::MIN);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let guard = arena.page(0, false).unwrap().values.lock().unwrap();
            scope.spawn(|| tx.send(arena.add_bounded_row(8, &[0; 8], 255, -500)).unwrap());
            let result = rx.recv_timeout(std::time::Duration::from_secs(3));
            drop(guard);
            assert_eq!(result, Ok(false));
        });
        assert!(arena.add_bounded_row(0, &[0; 8], 255, -500));
        assert_eq!(arena.load(0), -500);
    }

    #[test]
    fn packed_restore_visits_each_page_once_and_preserves_partial_overwrites() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        pool.install(|| {
            let chunk = super::PAGE_CELLS * super::CHUNK_PAGES;
            let capacity = 2 * chunk + 9;
            let store = Store::with_packed_index(capacity, 8);
            let empty = store.allocated_arena_bytes();
            store.set_arena_prefix(0, &vec![0; chunk]);
            assert_eq!(store.allocated_arena_bytes(), empty);
            assert_eq!(store.used_slots(), chunk as u64);

            let start = chunk - 3;
            let mut expected = vec![0; capacity];
            let pattern = [0, 1, -128, 127, 128, -129, -32768, 32767, -32769, 32768, i32::MIN, i32::MAX];
            for i in start..capacity {
                expected[i] = pattern[i % pattern.len()];
            }
            PAGE_LOOKUPS.with(|n| n.set(0));
            store.set_arena_prefix(start, &expected[start..]);
            assert_eq!(PAGE_LOOKUPS.with(Cell::get), super::CHUNK_PAGES + 2);
            assert_eq!(store.used_slots(), capacity as u64);
            let cells = store.raw(0, capacity);
            for (i, &value) in expected.iter().enumerate() {
                assert_eq!(cells.at(i).load(Relaxed), value, "restored cell {i}");
            }
            // A zero overwrite must clear old payloads without disturbing either edge.
            expected[chunk - 1..capacity - 1].fill(0);
            store.set_arena_prefix(chunk - 1, &expected[chunk - 1..capacity - 1]);
            store.set_arena_prefix(capacity, &[]);
            assert_eq!(store.used_slots(), capacity as u64);
            for (i, &value) in expected.iter().enumerate() {
                assert_eq!(cells.at(i).load(Relaxed), value, "overwritten cell {i}");
            }
        });
    }

    #[test]
    fn untouched_groups_can_be_read_while_the_page_is_busy() {
        let arena = PackedArena::new(super::PAGE_CELLS);
        arena.store(0, 1);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let guard = arena.page(0, false).unwrap().values.lock().unwrap();
            scope.spawn(|| tx.send(arena.load(8)).unwrap());
            let read = rx.recv_timeout(std::time::Duration::from_secs(3));
            drop(guard);
            assert_eq!(read, Ok(0));
        });
    }

    #[test]
    fn unrelated_chunks_can_be_published_during_a_first_update() {
        let chunk = super::PAGE_CELLS * super::CHUNK_PAGES;
        let arena = PackedArena::new(chunk + 1);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            let result = arena.try_update(0, |_| {
                scope.spawn(|| tx.send(arena.fetch_add(chunk, 42)).unwrap());
                rx.recv_timeout(std::time::Duration::from_secs(3)).ok()
            });
            assert_eq!(result, Ok(0));
        });
        assert_eq!(arena.load(chunk), 42);
        assert!(arena.page(0, false).is_none());
    }

    #[test]
    fn contiguous_decode_matches_scalar_at_all_offsets_and_widths() {
        const LONG_ROW: usize = 4 * super::PAGE_CELLS;
        let capacity = 2 * LONG_ROW + 3;
        let arena = PackedArena::new(capacity);
        let pattern = [0, -128, 127, -129, 128, 0, -32768, 32767, -32769, 32768, i32::MIN, i32::MAX];
        for i in 0..capacity {
            if (i / super::GROUP_CELLS) % 3 != 1 {
                arena.store(i, pattern[i % pattern.len()]);
            }
        }
        let expected: Vec<_> = (0..capacity).map(|i| arena.load(i)).collect();
        for start in 0..capacity {
            for n in [1, 2, 5, 8, super::GROUP_CELLS, super::PAGE_CELLS, LONG_ROW] {
                let mut output = [42; LONG_ROW];
                let row = &mut output[..n.min(capacity - start)];
                arena.read_row(start, row);
                assert_eq!(row, &expected[start..start + row.len()], "start {start}");
            }
        }
    }

    #[test]
    fn contended_and_disjoint_cells_keep_every_update() {
        let arena = PackedArena::new(super::PAGE_CELLS * 8);
        let ready = Barrier::new(8);
        std::thread::scope(|scope| {
            for worker in 0..8 {
                let arena = &arena;
                let ready = &ready;
                scope.spawn(move || {
                    let disjoint = worker * super::PAGE_CELLS + 1;
                    ready.wait();
                    for step in 0..2048 {
                        assert_eq!(arena.fetch_add(disjoint, 17), step * 17);
                        arena.fetch_add(0, -3);
                        assert_eq!(arena.load(disjoint), (step + 1) * 17);
                    }
                });
            }
        });
        assert_eq!(arena.load(0), -8 * 2048 * 3);
        for worker in 0..8 {
            assert_eq!(arena.load(worker * super::PAGE_CELLS + 1), 2048 * 17);
        }
    }

    #[test]
    fn strategy_evidence_uses_the_same_read_and_division_as_the_weights() {
        let packed = Store::with_packed_index(256, 100);
        let native = Store::with_index(256, 100);
        for store in [&packed, &native] {
            for offset in [0, 125] {
                let slot = Slot { offset, n_actions: 8, with_avg: true };
                for values in [
                    [0; 8],
                    [-1; 8],
                    [1; 8],
                    [i32::MAX, -129, 1, 3, 16777217, i32::MIN, 127, 32856],
                ] {
                    let mut expected = values.map(|v| v.max(0) as f32);
                    let sum = expected.iter().sum::<f32>();
                    for (i, w) in expected.iter_mut().enumerate() {
                        store.regrets(slot).at(i).store(values[i], Relaxed);
                        *w = if sum > 0. { *w / sum } else { 1. / 8. };
                    }
                    PAGE_LOOKUPS.with(|n| n.set(0));
                    let mut weights = [f32::NAN; 8];
                    assert_eq!(store.strategy_with_positive(slot, &mut weights), sum > 0.);
                    assert_eq!(weights.map(f32::to_bits), expected.map(f32::to_bits));
                    if store.is_packed() {
                        assert_eq!(PAGE_LOOKUPS.with(Cell::get), if offset == 0 { 1 } else { 2 });
                    }
                }
            }
        }
    }

    #[test]
    fn packed_strategy_reads_only_the_pages_spanned_by_its_row() {
        let capacity = 3 * super::PAGE_CELLS;
        let packed = Store::with_packed_index(capacity, 100);
        let native = Store::with_index(capacity, 100);
        let values = [i32::MIN, -129, -128, 0, 127, 128, 32767, 32768];
        for (offset, pages) in [(0, 1), (super::PAGE_CELLS - 3, 2), (capacity - 8, 1)] {
            let slot = Slot { offset: offset as u64, n_actions: 8, with_avg: false };
            for store in [&packed, &native] {
                let row = store.regrets(slot);
                for (i, &value) in values.iter().enumerate() {
                    row.at(i).store(value, Relaxed);
                }
            }
            let mut expected = [0.0; 8];
            native.strategy(slot, &mut expected);
            let mut actual = [0.0; 8];
            PAGE_LOOKUPS.with(|n| n.set(0));
            packed.strategy(slot, &mut actual);
            assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
            assert_eq!(PAGE_LOOKUPS.with(Cell::get), pages, "row starting at {offset}");
        }
    }

    #[test]
    fn reading_rows_across_unallocated_chunks_preserves_sparse_storage() {
        let chunk = super::PAGE_CELLS * super::CHUNK_PAGES;
        let capacity = chunk * 2;
        let arena = PackedArena::new(capacity);
        let mut row = [1; 8];

        let empty_bytes = arena.allocated_bytes();
        arena.read_row(chunk - 3, &mut row);
        assert_eq!(row, [0; 8]);
        arena.read_row(capacity, &mut []);
        assert_eq!(arena.allocated_bytes(), empty_bytes);

        arena.store(chunk - 2, i32::MIN);
        arena.store(chunk - 1, -129);
        let first_chunk_bytes = arena.allocated_bytes();
        arena.read_row(chunk - 3, &mut row);
        assert_eq!(row, [0, i32::MIN, -129, 0, 0, 0, 0, 0]);
        assert_eq!(arena.allocated_bytes(), first_chunk_bytes);

        arena.store(chunk, -128);
        arena.store(chunk + 1, 127);
        arena.store(chunk + 2, 128);
        arena.store(chunk + 3, i32::MAX);
        arena.read_row(chunk - 3, &mut row);
        assert_eq!(row, [0, i32::MIN, -129, -128, 127, 128, i32::MAX, 0]);
    }

    #[test]
    fn concurrent_nonzero_marks_preserve_every_writer_and_writes_across_pages() {
        let boundary = super::PAGE_CELLS;
        let arena = PackedArena::new(2 * boundary);
        let writers = 2 * boundary / 8;
        let ready = Barrier::new(writers);
        std::thread::scope(|scope| {
            for worker in 0..writers {
                let arena = &arena;
                let ready = &ready;
                scope.spawn(move || {
                    let i = worker * 8;
                    ready.wait();
                    match worker % 4 {
                        0 => arena.store(i, -32769),
                        1 => { assert_eq!(arena.fetch_add(i, -32769), 0); },
                        2 => { assert_eq!(arena.try_update(i, |_| Some(-32769)), Ok(0)); },
                        _ => { assert_eq!(arena.compare_exchange_weak(i, 0, -32769), Ok(0)); },
                    }
                    ready.wait();
                    let mut row = [0; 8];
                    arena.read_row(i, &mut row);
                    assert_eq!(row, [-32769, 0, 0, 0, 0, 0, 0, 0]);
                });
            }
        });
        for start in [0, boundary] {
            let page = arena.page(start, false).unwrap();
            // Writers are eight cells apart, so each sets every fourth mark.
            let all_marks = 0x1111_1111_1111_1111;
            assert_eq!(page.possibly_nonzero.load(super::Ordering::Acquire), all_marks);
        }
        arena.store(boundary - 1, i32::MAX);
        arena.store(boundary, 0);
        arena.store(boundary + 1, i32::MIN);
        let mut row = [0; 8];
        arena.read_row(boundary - 2, &mut row);
        assert_eq!(row, [0, i32::MAX, 0, i32::MIN, 0, 0, 0, 0]);
        arena.store(boundary - 1, 0);
        arena.read_row(boundary - 2, &mut row);
        assert_eq!(row, [0, 0, 0, i32::MIN, 0, 0, 0, 0]);
    }

    #[test]
    fn an_occupied_page_only_stores_nonzero_action_values() {
        const LAST: usize = super::PAGE_CELLS - 1;
        let mut page = super::Page::default();
        for (index, value) in [(LAST, -127), (0, 128), (super::GROUP_CELLS, -32_769)] {
            page.store(index, value);
        }
        assert_eq!(
            page.bytes.len(),
            7,
            "only the i8, i16 and i32 payloads use bytes"
        );
        for (index, value) in [(super::GROUP_CELLS, 0), (1, 1), (LAST, 32_768), (0, -128)] {
            page.store(index, value);
        }
        assert_eq!(page.bytes.len(), 6);
        for i in 0..super::PAGE_CELLS {
            let expected = match i {
                0 => -128,
                1 => 1,
                LAST => 32_768,
                _ => 0,
            };
            assert_eq!(page.load(i), expected);
        }
        for index in [0, LAST, 1] {
            page.store(index, 0);
        }
        assert_eq!(
            page.bytes.capacity(),
            0,
            "release the payload of an all-zero page"
        );
    }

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
        let mut expected = vec![0; 8 * super::PAGE_CELLS + 1];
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
                let i = j * 439 % expected.len();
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

#[cfg(test)]
mod row_tests {
    use super::*;

    #[test]
    fn balanced_width_changes_do_not_grow_the_payload_or_move_the_suffix() {
        let arena = PackedArena::new(PAGE_CELLS);
        let mut row = [0; PAGE_CELLS];
        row[6] = 1;
        row[7] = -129;
        row[8] = 32768;
        row[GROUP_CELLS] = i32::MAX;
        row[PAGE_CELLS - 1] = -1;
        arena.restore_page(0, &row);
        let before = arena.allocated_bytes();
        assert!(arena.add_bounded_row(6, &[32767, 1, -32767], 0b101, i32::MIN));
        row.swap(6, 8);
        let mut actual = [0; PAGE_CELLS];
        arena.read_row(0, &mut actual);
        assert_eq!(actual, row);
        assert_eq!(arena.allocated_bytes(), before);
    }

    #[test]
    fn masked_row_edits_match_scalar_payload_and_every_group_offset() {
        let arena = PackedArena::new(PAGE_CELLS);
        let mut reference = Page::default();
        let pattern = [0, -128, 127, -129, 128, -32768, 32767, -32769, 32768, i32::MIN, i32::MAX];
        for i in 0..PAGE_CELLS {
            let value = pattern[i % pattern.len()];
            arena.store(i, value);
            reference.store(i, value);
        }
        for start in 0..=PAGE_CELLS - 8 {
            for mask in 0..=u8::MAX {
                let mut changed = false;
                let mut deltas = [0i64; 8];
                for (i, delta) in deltas.iter_mut().enumerate() {
                    let old = reference.load(start + i);
                    let target = pattern[(start + i + usize::from(mask)) % pattern.len()];
                    *delta = i64::from(target) - i64::from(old);
                    if mask & (1 << i) != 0 {
                        reference.store(start + i, target);
                        changed |= old != target;
                    }
                }
                assert_eq!(arena.add_bounded_row(start, &deltas, mask, i32::MIN), changed);
                let page = arena.page(start, false).unwrap().values.lock().unwrap();
                assert_eq!(page.start, reference.start);
                assert_eq!(page.low, reference.low);
                assert_eq!(page.high, reference.high);
                assert_eq!(page.bytes, reference.bytes);
            }
        }
    }

    #[test]
    fn concurrent_rows_publish_complete_values_with_no_lost_updates() {
        let arena = PackedArena::new(PAGE_CELLS);
        let ready = std::sync::Barrier::new(9);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    ready.wait();
                    for _ in 0..5000 {
                        assert!(arena.add_bounded_row(5, &[1; 8], 0xff, -500));
                    }
                });
            }
            ready.wait();
            let mut row = [0; 8];
            for _ in 0..5000 {
                arena.read_row(5, &mut row);
                assert_eq!(row, [row[0]; 8]);
            }
        });
        let mut row = [0; 8];
        arena.read_row(5, &mut row);
        assert_eq!(row, [40_000; 8]);
    }

    #[test]
    fn bounded_row_crosses_page_and_chunk_and_preserves_mask_and_saturation() {
        let start = CHUNK_PAGES * PAGE_CELLS - 4;
        let a = PackedArena::new(start + 8);
        let init = [i32::MIN, 4000, -2, 127, -128, 32767, i32::MAX, 41];
        for (i, v) in init.into_iter().enumerate() { a.store(start+i, v); }
        assert!(a.add_bounded_row(start, &[0, 21, 2, 1, -1, 1, i64::MAX, i64::MIN], 0b11111101, -500));
        let mut row = [0; 8];
        a.read_row(start, &mut row);
        assert_eq!(row, [-500,4000,0,128,-129,32768,i32::MAX,-500]);
        assert!(!a.add_bounded_row(start, &[0;8], 255, -500));
        assert!(!a.add_bounded_row(start, &[999;8], 0, -500));
        let blank = PackedArena::new(16);
        let allocated = blank.allocated_bytes();
        assert!(!blank.add_bounded_row(1,&[0;8],255,-500));
        assert_eq!(blank.allocated_bytes(), allocated);
    }

    #[test]
    #[should_panic]
    fn malformed_row_mask_is_rejected_before_any_write() {
        PackedArena::new(8).add_bounded_row(0, &[1], 0b10, -500);
    }

    #[test]
    fn grouped_updates_equal_scalar_reference_for_every_mask_and_width() {
        let mut expected = [i32::MIN, -32769, -129, 0, 127, 32767, 32768, i32::MAX];
        let a = PackedArena::new(PAGE_CELLS + 8);
        let start = PAGE_CELLS - 3;
        for (i, v) in expected.iter().enumerate() { a.store(start + i, *v); }
        for n in 1..=8 {
            for mask in 0..(1u16 << n) {
                let old = expected;
                let deltas = std::array::from_fn::<i64, 8, _>(|i| {
                    [-1, 0, 1, 128, -32768, i64::MAX, i64::MIN, 70000][(mask as usize + i) % 8]
                });
                for i in 0..n {
                    if mask & (1 << i) != 0 {
                        expected[i] = (i128::from(expected[i]) + i128::from(deltas[i]))
                            .clamp(-300_000_000, i128::from(i32::MAX)) as i32;
                    }
                }
                assert_eq!(a.add_bounded_row(start, &deltas[..n], mask as u8, -300_000_000), old != expected);
                let mut row = [0; 8];
                a.read_row(start, &mut row);
                assert_eq!(row, expected);
            }
        }
    }

    #[test]
    fn twenty_workers_never_lose_mixed_single_cell_and_row_updates() {
        let a = PackedArena::new(2 * PAGE_CELLS);
        let start = PAGE_CELLS - 2;
        std::thread::scope(|s| {
            for worker in 0..20 {
                let arena = &a;
                s.spawn(move || {
                    for _ in 0..2000 {
                        assert!(arena.add_bounded_row(start, &[1,1,1,1], 15, -500));
                        arena.fetch_add(start + worker % 4, 1);
                    }
                });
            }
        });
        let mut row=[0;4];
        a.read_row(start, &mut row);
        assert_eq!(row, [50_000;4]);
    }
}
