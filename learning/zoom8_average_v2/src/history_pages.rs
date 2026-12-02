//! Shared bounded payload cache for positional history reads, not an mmap/RSS claim.
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    sync::Mutex,
};
#[cfg(windows)]
use zoom8_mccfr::windows_compat::FileExt;
pub(super) const PAGE: usize = 4096;
#[derive(Clone, Copy, Default, Debug, serde::Serialize)]
pub struct CacheStats {
    pub resident_bytes: usize,
    pub peak_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub file_read_bytes: u64,
}
struct Cache {
    pages: HashMap<(usize, u64), (Vec<u8>, u64)>,
    order: BTreeMap<u64, (usize, u64)>,
    clock: u64,
    stats: CacheStats,
}
pub(super) struct Pages {
    limit: usize,
    inner: Mutex<Cache>,
}
impl Pages {
    pub fn new(limit: usize) -> Result<Self, String> {
        if !(PAGE..=1024 * 1024 * 1024).contains(&limit) {
            return Err("history cache budget must be4KiB..1GiB".into());
        }
        Ok(Self {
            limit: limit / PAGE * PAGE,
            inner: Mutex::new(Cache {
                pages: HashMap::new(),
                order: BTreeMap::new(),
                clock: 0,
                stats: CacheStats::default(),
            }),
        })
    }
    pub fn stats(&self) -> CacheStats {
        self.inner.lock().unwrap().stats
    }
    pub fn read(
        &self,
        file: &File,
        id: usize,
        file_len: u64,
        offset: u64,
        n: usize,
    ) -> Result<Vec<u8>, String> {
        if offset
            .checked_add(n as u64)
            .is_none_or(|end| end > file_len)
        {
            return Err("history positional read out of bounds".into());
        }
        let mut out = vec![0; n];
        let mut done = 0;
        let mut c = self.inner.lock().map_err(|_| "history cache poisoned")?;
        while done < n {
            let position = offset + done as u64;
            let page = position / PAGE as u64;
            let key = (id, page);
            c.clock = c
                .clock
                .checked_add(1)
                .ok_or("history cache clock overflow")?;
            let stamp = c.clock;
            if let Some((_, old)) = c.pages.get(&key) {
                let old = *old;
                c.order.remove(&old);
                c.stats.hits += 1;
            } else {
                while c.pages.len() >= self.limit / PAGE {
                    let (_, victim) = c.order.pop_first().ok_or("history cache LRU invariant")?;
                    let (v, _) = c
                        .pages
                        .remove(&victim)
                        .ok_or("history cache page invariant")?;
                    c.stats.resident_bytes -= v.len();
                }
                let start = page * PAGE as u64;
                let bytes = (file_len - start).min(PAGE as u64) as usize;
                let mut data = vec![0; bytes];
                file.read_exact_at(&mut data, start)
                    .map_err(|e| e.to_string())?;
                c.stats.misses += 1;
                c.stats.file_read_bytes += bytes as u64;
                c.stats.resident_bytes += bytes;
                c.stats.peak_bytes = c.stats.peak_bytes.max(c.stats.resident_bytes);
                c.pages.insert(key, (data, stamp));
            }
            c.order.insert(stamp, key);
            let (data, old) = c.pages.get_mut(&key).unwrap();
            *old = stamp;
            let within = (position % PAGE as u64) as usize;
            let k = (n - done).min(data.len() - within);
            out[done..done + k].copy_from_slice(&data[within..within + k]);
            done += k;
        }
        Ok(out)
    }
}
