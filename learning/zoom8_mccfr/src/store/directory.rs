//! Appendable address directory. The initial table retains its single-array
//! fast path; growing extends only the short list of lazy directory blocks.
use rayon::prelude::*;
use std::{io, mem::size_of, ops::Index, sync::OnceLock};

const BLOCK: usize = 4096;
type Slots<T> = Box<[OnceLock<T>]>;

pub(crate) struct Directory<T> {
    initial: Slots<T>,
    extra: Vec<OnceLock<Slots<T>>>,
    len: usize,
}

impl<T> Directory<T> {
    pub(crate) fn new(len: usize) -> Self {
        Self {
            initial: (0..len).map(|_| OnceLock::new()).collect(),
            extra: Vec::new(),
            len,
        }
    }

    #[cfg(test)]
    pub(crate) fn iter(&self) -> impl Iterator<Item = &OnceLock<T>> {
        (0..self.len).map(|i| &self[i])
    }

    #[inline]
    pub(crate) fn existing(&self, i: usize) -> Option<&OnceLock<T>> {
        if let Some(s) = self.initial.get(i) {
            return Some(s);
        }
        if i >= self.len {
            return None;
        }
        let ext = i - self.initial.len();
        Some(&self.extra[ext / BLOCK].get()?[ext % BLOCK])
    }

    pub(crate) fn growth_bytes(&self, len: usize) -> u64 {
        if len <= self.len {
            return 0;
        }
        let blocks = len.saturating_sub(self.initial.len()).div_ceil(BLOCK);
        // In addition to a possible new pointer vector, conservatively charge
        // every added directory block although it is committed only on use.
        (blocks * size_of::<OnceLock<Slots<T>>>()
            + (blocks - self.extra.len()) * BLOCK * size_of::<OnceLock<T>>()) as u64
    }

    pub(crate) fn grow(&mut self, len: usize) -> io::Result<()> {
        if len <= self.len {
            return Ok(());
        }
        let blocks = (len - self.initial.len()).div_ceil(BLOCK);
        self.extra
            .try_reserve_exact(blocks - self.extra.len())
            .map_err(io::Error::other)?;
        self.extra.resize_with(blocks, OnceLock::new);
        self.len = len;
        Ok(())
    }

    pub(crate) fn allocated_bytes(&self, payload: impl Fn(&[OnceLock<T>]) -> usize + Sync) -> usize
    where
        T: Send + Sync,
    {
        let total = |slots: &[OnceLock<T>]| -> usize {
            size_of_val(slots)
                + if slots.len() < BLOCK {
                    payload(slots)
                } else {
                    slots.par_chunks(256).map(&payload).sum()
                }
        };
        total(&self.initial)
            + self.extra.capacity() * size_of::<OnceLock<Slots<T>>>()
            + self
                .extra
                .par_iter()
                .filter_map(OnceLock::get)
                .map(|s| total(s))
                .sum::<usize>()
    }
}

impl<T> Index<usize> for Directory<T> {
    type Output = OnceLock<T>;
    #[inline]
    fn index(&self, i: usize) -> &Self::Output {
        if let Some(s) = self.initial.get(i) {
            return s;
        }
        assert!(i < self.len);
        let ext = i - self.initial.len();
        &self.extra[ext / BLOCK].get_or_init(|| (0..BLOCK).map(|_| OnceLock::new()).collect())
            [ext % BLOCK]
    }
}
