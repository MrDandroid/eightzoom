//! Each worker claims the next piece of the encoder's *single* ordered byte
//! stream, then releases the reader lock before submitting and waiting for IO.
use std::io::{self, Read};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Mutex,
};
use std::thread;

const WRITERS: usize = 4;

fn transfer(
    source: impl Read + Send,
    chunk: usize,
    write: impl Fn(u64, &[u8]) -> io::Result<()> + Sync,
) -> io::Result<u64> {
    let cursor = Mutex::new((source, 0u64));
    let failed = AtomicBool::new(false);
    let work = || -> io::Result<()> {
        let mut buf = vec![0; chunk];
        loop {
            let (offset, n) = {
                let mut state = cursor
                    .lock()
                    .map_err(|_| io::Error::other("encoder reader panicked"))?;
                if failed.load(Ordering::Acquire) {
                    return Ok(());
                }
                let mut n = 0;
                while n < buf.len() {
                    match state.0.read(&mut buf[n..]) {
                        Ok(0) => break,
                        Ok(k) => n += k,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(e),
                    }
                }
                if n == 0 {
                    return Ok(());
                }
                let offset = state.1;
                state.1 = offset
                    .checked_add(n as u64)
                    .filter(|end| *end <= i64::MAX as u64)
                    .ok_or_else(|| io::Error::other("compressed file offset overflow"))?;
                (offset, n)
            };
            write(offset, &buf[..n])?;
        }
    };
    thread::scope(|scope| -> io::Result<()> {
        let mut workers = Vec::with_capacity(WRITERS);
        for _ in 0..WRITERS {
            let worker = thread::Builder::new()
                .name("v7-checkpoint-io".into())
                .spawn_scoped(scope, || {
                    let result = work();
                    if result.is_err() {
                        failed.store(true, Ordering::Release);
                    }
                    result
                });
            match worker {
                Ok(handle) => workers.push(handle),
                Err(e) => {
                    failed.store(true, Ordering::Release);
                    return Err(e);
                }
            }
        }
        for w in workers {
            w.join()
                .map_err(|_| io::Error::other("checkpoint writer panicked"))??;
        }
        Ok(())
    })?;
    Ok(cursor
        .into_inner()
        .map_err(|_| io::Error::other("encoder reader panicked"))?
        .1)
}

#[cfg(target_os = "linux")]
pub(super) fn drain(source: impl Read + Send, file: &std::fs::File) -> io::Result<u64> {
    use std::os::{fd::AsRawFd, unix::fs::FileExt};
    let fd = file.as_raw_fd();
    fn optional_syscall(supported: &AtomicBool, mut call: impl FnMut() -> i32) -> io::Result<()> {
        if !supported.load(Ordering::Relaxed) {
            return Ok(());
        }
        loop {
            if call() == 0 {
                return Ok(());
            }
            let e = io::Error::last_os_error();
            if matches!(e.raw_os_error(), Some(libc::ENOSYS | libc::EOPNOTSUPP)) {
                // Buffered pwrite + final sync_all works without this hint.
                // Preserve real allocation, flush and writeback errors.
                supported.store(false, Ordering::Relaxed);
                return Ok(());
            }
            if e.kind() != io::ErrorKind::Interrupted {
                return Err(e);
            }
        }
    }
    let preallocation = AtomicBool::new(true);
    let range_sync = AtomicBool::new(true);
    transfer(source, 4 << 20, |offset, bytes| {
        let len = bytes.len() as i64;
        // Reserve only bytes actually produced. No estimate of final compressed
        // length, holes at EOF or full-checkpoint-sized working copy is needed.
        optional_syscall(&preallocation, || unsafe {
            libc::fallocate(fd, 0, offset as i64, len)
        })?;
        file.write_all_at(bytes, offset)?;
        // Throttle each writer to its own range. The subsequent file.sync_all
        // is still required for metadata, cache flushes and late write errors.
        optional_syscall(&range_sync, || unsafe {
            libc::sync_file_range(
                fd,
                offset as i64,
                len,
                libc::SYNC_FILE_RANGE_WRITE | libc::SYNC_FILE_RANGE_WAIT_AFTER,
            )
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{self, Read};
    use std::sync::Mutex;

    struct Fragmented<'a> {
        data: &'a [u8],
        interrupted: bool,
    }
    impl Read for Fragmented<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.interrupted = !self.interrupted;
            if self.interrupted {
                return Err(io::ErrorKind::Interrupted.into());
            }
            let n = buf.len().min(37);
            self.data.read(&mut buf[..n])
        }
    }

    #[test]
    fn all_bytes_once_at_the_original_offsets_including_short_tail() {
        for n in [0, 1, 2048, 9231] {
            let data: Vec<u8> = (0..n).map(|i| (i * 137) as u8).collect();
            let output = Mutex::new((vec![0u8; n], vec![false; n]));
            let bytes = transfer(
                Fragmented {
                    data: &data,
                    interrupted: false,
                },
                512,
                |offset, buf| {
                    let start = offset as usize;
                    let (actual, seen) = &mut *output.lock().unwrap();
                    assert!(seen[start..start + buf.len()]
                        .iter()
                        .all(|visited| !visited));
                    actual[start..start + buf.len()].copy_from_slice(buf);
                    seen[start..start + buf.len()].fill(true);
                    Ok(())
                },
            )
            .unwrap();
            let (actual, seen) = output.into_inner().unwrap();
            assert_eq!(bytes, n as u64);
            assert_eq!(data, actual);
            assert!(seen.into_iter().all(|visited| visited));
        }
    }

    #[test]
    fn sink_failure_stops_reading_an_unbounded_source() {
        let error = transfer(io::repeat(7), 73, |_, _| {
            Err(io::Error::from_raw_os_error(28))
        })
        .unwrap_err();
        assert_eq!(error.raw_os_error(), Some(28));
    }
}
