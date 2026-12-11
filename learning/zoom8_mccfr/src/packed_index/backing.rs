use std::{ops::Deref, ptr::NonNull, sync::atomic::AtomicU64};

const HUGE: usize = 2 << 20;

// Dereferencing either allocation needs only the shared slice pointer. There
// is no backing-type branch on a normal lookup or a training update.
pub(super) struct Words {
    words: NonNull<[AtomicU64]>,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    mapped_bytes: usize,
}

// Only AtomicU64 cells are shared; the owner uniquely frees them at drop.
unsafe impl Send for Words {}
unsafe impl Sync for Words {}

impl Words {
    pub(super) fn growth_padding(width: usize) -> usize {
        let bytes = width.div_ceil(16) * 192 + 56;
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) && bytes >= HUGE {
            bytes.next_multiple_of(HUGE) - bytes
        } else { 0 }
    }

    pub(super) fn new(len: usize, growing: bool) -> Self {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if growing && len >= HUGE / size_of::<AtomicU64>() {
            if let Some(words) = Self::map_aligned(len) {
                return words;
            }
        }
        let _ = growing;
        // SAFETY: zero is a valid initialized atomic value.
        let boxed = unsafe { Box::<[AtomicU64]>::new_zeroed_slice(len).assume_init() };
        Self {
            words: NonNull::from(Box::leak(boxed)),
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            mapped_bytes: 0,
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn map_aligned(len: usize) -> Option<Self> {
        use rayon::prelude::*;
        use std::sync::atomic::Ordering::Relaxed;
        let span = len
            .checked_mul(size_of::<AtomicU64>())?
            .div_ceil(HUGE)
            .checked_mul(HUGE)?;
        let total = span.checked_add(HUGE)?;
        // SAFETY: the kernel chooses a new private mapping; unmap only its
        // leading and trailing padding. No MAP_FIXED operation can overwrite
        // unrelated mappings. The retained whole huge-page range is zeroed.
        unsafe {
            let raw = libc::mmap(
                std::ptr::null_mut(),
                total,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_ANONYMOUS | libc::MAP_PRIVATE,
                -1,
                0,
            );
            if raw == libc::MAP_FAILED {
                return None;
            }
            if raw.is_null() {
                libc::munmap(raw, total);
                return None;
            }
            let start = raw as usize;
            let aligned = start.next_multiple_of(HUGE);
            let leading = aligned - start;
            let trailing = total - span - leading;
            if leading > 0 {
                assert_eq!(libc::munmap(raw, leading), 0);
            }
            if trailing > 0 {
                assert_eq!(libc::munmap((aligned + span) as *mut _, trailing), 0);
            }
            let ptr = aligned as *mut AtomicU64;
            libc::madvise(ptr.cast(), span, libc::MADV_HUGEPAGE);
            let slice = std::slice::from_raw_parts(ptr, span / size_of::<AtomicU64>());
            // One worker faults each huge page. Touch every base page as
            // well so failed THP allocation cannot defer faults to training.
            slice
                .par_chunks(HUGE / size_of::<AtomicU64>())
                .for_each(|page| {
                    for cell in page.iter().step_by(4096 / size_of::<AtomicU64>()) {
                        cell.store(0, Relaxed);
                    }
                });
            Some(Self {
                words: NonNull::slice_from_raw_parts(NonNull::new(ptr)?, len),
                mapped_bytes: span,
            })
        }
    }

    pub(super) fn allocated_bytes(&self) -> usize {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if self.mapped_bytes != 0 {
            return self.mapped_bytes;
        }
        std::mem::size_of_val(&**self)
    }
}

impl Deref for Words {
    type Target = [AtomicU64];
    fn deref(&self) -> &Self::Target {
        // SAFETY: length is established at allocation and outlives the borrow.
        unsafe { self.words.as_ref() }
    }
}

impl Drop for Words {
    fn drop(&mut self) {
        // SAFETY: each ownership path releases exactly the allocation it made.
        unsafe {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            if self.mapped_bytes != 0 {
                let rc = libc::munmap(
                    self.words.as_ptr() as *mut AtomicU64 as *mut _,
                    self.mapped_bytes,
                );
                debug_assert_eq!(rc, 0);
                return;
            }
            drop(Box::from_raw(self.words.as_ptr()));
        }
    }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    #[test]
    fn mapped_growth_words_are_aligned_resident_and_zeroed() {
        let len = HUGE / 8 + 509;
        let words = Words::map_aligned(len).expect("anonymous index mapping");
        let ptr = words.as_ptr();
        assert_eq!(ptr as usize % HUGE, 0);
        assert_eq!(words.allocated_bytes(), 2 * HUGE);
        let mut resident = vec![0u8; words.allocated_bytes() / 4096];
        assert_eq!(
            unsafe {
                libc::mincore(
                    ptr as *mut _,
                    words.allocated_bytes(),
                    resident.as_mut_ptr(),
                )
            },
            0
        );
        assert!(resident.iter().all(|bits| bits & 1 == 1));
        assert!(words.iter().all(|v| v.load(Relaxed) == 0));
        words[len - 1].store(123, Relaxed);
        assert_eq!(words[len - 1].load(Relaxed), 123);
    }
}
