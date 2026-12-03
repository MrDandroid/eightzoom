//! Immutable temporal segments and bounded on-demand history queries.
//! Trusted index digest binds immutable segments previously verified on import/seal.
//! Neither resume nor inference reconstructs the old cumulative Builder.
use super::*;
use std::sync::Arc;
#[path = "history_pages.rs"]
mod pages;
pub use pages::CacheStats;
use temporal::{Archive, ArchiveHeader, Builder};
pub const FORMAT: &str = "zoom8-segmented-temporal-f32-v1";
pub const CACHE_BYTES: usize = 16 * 1024 * 1024;
pub const SEGMENT_BYTES: u64 = 512 * 1024 * 1024;
pub const WINDOW: usize = 16;
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Chunk {
    path: String,
    sha256: String,
    bytes: u64,
    first_frame: usize,
    frames: usize,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    format: String,
    profile: Profile,
    frames: usize,
    chunks: Vec<Chunk>,
}
pub fn sha_file(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| e.to_string())?;
    let mut h = ring::digest::Context::new(&ring::digest::SHA256);
    let mut b = [0; 65536];
    loop {
        let n = f.read(&mut b).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        h.update(&b[..n]);
    }
    Ok(hex(h.finish().as_ref()))
}
fn u32b(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}
fn u64b(b: &[u8]) -> u64 {
    u64::from_le_bytes(b[..8].try_into().unwrap())
}
fn end(start: u64, n: u64, width: u64) -> Result<u64, String> {
    n.checked_mul(width)
        .and_then(|v| start.checked_add(v))
        .ok_or("disk history layout overflow".into())
}
struct DiskArchive {
    file: File,
    resident: Option<Vec<u8>>,
    len: u64,
    id: usize,
    header: ArchiveHeader,
    keys: u64,
    events: u64,
    mixed: u64,
    payload: u64,
    cache: Arc<pages::Pages>,
}
impl DiskArchive {
    fn open(
        c: &Chunk,
        profile: &Profile,
        id: usize,
        cache: Arc<pages::Pages>,
    ) -> Result<Self, String> {
        let path = Path::new(&c.path);
        let mut file = File::open(path).map_err(|e| e.to_string())?;
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        if len != c.bytes || len < 44 || sha_file(path)? != c.sha256 {
            return Err("history segment length/SHA mismatch".into());
        }
        let mut prefix = [0; 12];
        file.read_exact(&mut prefix).map_err(|e| e.to_string())?;
        let size = u32b(&prefix[8..]) as usize;
        if &prefix[..8] != b"Z8TMP001" || size > 16 * 1024 * 1024 || size as u64 > len - 44 {
            return Err("history segment metadata bounds".into());
        }
        let mut bytes = vec![0; size];
        file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        let h: ArchiveHeader = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if h.format != "zoom8-lossless-temporal-f32-v1"
            || h.profile != *profile
            || h.first_frame != c.first_frame
            || h.frames.len() != c.frames
            || c.frames == 0
            || h.mixed >= 1 << 31
        {
            return Err("history segment profile/frame mismatch".into());
        }
        for (i, f) in h.frames.iter().enumerate() {
            let source: Header = serde_json::from_str(&f.header_json).map_err(|e| e.to_string())?;
            let global = c
                .first_frame
                .checked_add(i)
                .ok_or("history frame overflow")?;
            let boundary = profile
                .interval
                .checked_mul(global as u64)
                .and_then(|n| profile.first_boundary.checked_add(n))
                .ok_or("history boundary overflow")?;
            if source.profile != *profile
                || f.boundary != boundary
                || source.boundary != boundary
                || source.format != if f.incremental {temporal::DELTA_FORMAT} else {super::FORMAT}
                || f.sha256.len() != 64
            {
                return Err("history source metadata mismatch".into());
            }
        }
        let keys = 12 + size as u64;
        let events = end(keys, h.keys, 24)?;
        let mixed = end(events, h.events, 8)?;
        let payload = end(mixed, h.mixed, 16)?;
        if payload.checked_add(h.payload_bytes) != Some(len - 32) {
            return Err("history section bounds".into());
        }
        Ok(Self {
            file,
            resident: None,
            len,
            id,
            header: h,
            keys,
            events,
            mixed,
            payload,
            cache,
        })
    }
    fn read(&self, offset: u64, n: usize) -> Result<Vec<u8>, String> {
        if let Some(data) = &self.resident {
            let start = usize::try_from(offset).map_err(|_| "resident offset overflow")?;
            let stop = start.checked_add(n).ok_or("resident span overflow")?;
            return data.get(start..stop).map(|s| s.to_vec()).ok_or("resident read out of bounds".into());
        }
        self.cache.read(&self.file, self.id, self.len, offset, n)
    }
    fn key(&self, i: usize) -> Result<(u64, u64, usize), String> {
        if i as u64 >= self.header.keys {
            return Err("history key bound".into());
        }
        let b = self.read(self.keys + i as u64 * 24, 24)?;
        let start = u64b(&b[8..]);
        let n = u32b(&b[16..]) as usize;
        if start
            .checked_add(n as u64)
            .is_none_or(|v| v > self.header.events)
            || n == 0
            || u32b(&b[20..]) != 0
        {
            return Err("history event bounds".into());
        }
        Ok((u64b(&b), start, n))
    }
    fn event(&self, i: u64) -> Result<(usize, u32), String> {
        if i >= self.header.events {
            return Err("history event index".into());
        }
        let b = self.read(self.events + i * 8, 8)?;
        Ok((u32b(&b) as usize, u32b(&b[4..])))
    }
    fn policy(&self, frame: usize, key: u64, n: usize) -> Result<Policy, String> {
        if frame >= self.header.frames.len() || !(1..=MAX_ACTIONS).contains(&n) {
            return Err("disk policy bounds".into());
        }
        let (mut lo, mut hi) = (0, self.header.keys as usize);
        while lo < hi {
            let m = lo + (hi - lo) / 2;
            if self.key(m)?.0 < key {
                lo = m + 1
            } else {
                hi = m
            }
        }
        let mut code = 0;
        if lo < self.header.keys as usize {
            let (k, start, count) = self.key(lo)?;
            if k == key {
                let (mut a, mut b) = (0, count);
                while a < b {
                    let m = a + (b - a) / 2;
                    if self.event(start + m as u64)?.0 <= frame {
                        a = m + 1
                    } else {
                        b = m
                    }
                }
                if a > 0 {
                    code = self.event(start + a as u64 - 1)?.1;
                }
            }
        }
        if code == 0 {
            let mut p = Policy {
                sigma: [0.; MAX_ACTIONS],
                n,
                positive: false,
                present: false,
            };
            p.sigma[..n].fill(1. / n as f32);
            return Ok(p);
        }
        let record = if code & (1 << 31) != 0 {
            let id = (code & !(1 << 31)) as u64;
            if id >= self.header.mixed {
                return Err("disk mixed code bound".into());
            }
            let b = self.read(self.mixed + id * 16, 16)?;
            let offset = u64b(&b);
            let size = u32b(&b[8..]) as usize;
            if !(4..=4 + 4 * MAX_ACTIONS).contains(&size)
                || offset
                    .checked_add(size as u64)
                    .is_none_or(|v| v > self.header.payload_bytes)
                || u32b(&b[12..]) != 0
            {
                return Err("disk mixed record bounds".into());
            }
            Some(self.read(self.payload + offset, size)?)
        } else {
            None
        };
        let meta = record.as_ref().map_or(code, |r| u32b(r));
        let actions = (meta & 255) as usize;
        let mode = (meta >> 8) & 3;
        let selected = ((meta >> 11) & 255) as usize;
        if actions != n || meta >> 19 != 0 || (meta >> 10) & 1 != 1 {
            return Err("disk policy menu/meta mismatch".into());
        }
        let mut p = Policy {
            sigma: [0.; MAX_ACTIONS],
            n,
            positive: true,
            present: true,
        };
        if let Some(r) = record {
            if mode != 2 || selected != 0 || r.len() != 4 + n * 4 {
                return Err("disk policy mixed shape".into());
            }
            for (i, x) in p.sigma[..n].iter_mut().enumerate() {
                *x = f32::from_bits(u32b(&r[4 + i * 4..]));
            }
            if p.mode() != 2
                || p.sigma[..n]
                    .iter()
                    .any(|v| !v.is_finite() || *v < 0. || *v > 1.)
                || (p.sigma[..n].iter().map(|&v| v as f64).sum::<f64>() - 1.).abs() > 1e-6
            {
                return Err("disk policy probability".into());
            }
        } else {
            if mode != 1 || selected >= n {
                return Err("disk pure policy shape".into());
            }
            p.sigma[selected] = 1.;
        }
        Ok(p)
    }
}
pub struct Reader {
    index: Index,
    segments: Vec<DiskArchive>,
    cache: Arc<pages::Pages>,
}
impl Reader {
    /// expected_sha is the trusted outer checkpoint binding, not a self-asserted digest.
    pub fn open(
        path: &Path,
        expected_sha: &str,
        profile: &Profile,
        cache_bytes: usize,
    ) -> Result<Self, String> {
        profile.validate()?;
        let cache = Arc::new(pages::Pages::new(cache_bytes)?);
        if fs::metadata(path).map_err(|e| e.to_string())?.len() > 64 * 1024 * 1024
            || sha_file(path)? != expected_sha
        {
            return Err("history index size/SHA mismatch".into());
        }
        let index: Index = serde_json::from_reader(File::open(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
        if index.format != FORMAT
            || index.profile != *profile
            || index.chunks.is_empty()
            || index.frames == 0
        {
            return Err("history index profile/format".into());
        }
        let mut next = 0;
        let mut segments = Vec::new();
        for (i, c) in index.chunks.iter().enumerate() {
            if c.first_frame != next {
                return Err("history index gap/overlap".into());
            }
            next = next.checked_add(c.frames).ok_or("history count overflow")?;
            segments.push(DiskArchive::open(c, profile, i, cache.clone())?);
        }
        if next != index.frames {
            return Err("history total frames mismatch".into());
        }
        Ok(Self {
            index,
            segments,
            cache,
        })
    }
    pub fn frame_count(&self) -> usize {
        self.index.frames
    }
    pub fn frame_sha(&self, frame: usize) -> Option<&str> {
        self.segments
            .iter()
            .find(|s| {
                frame >= s.header.first_frame
                    && frame - s.header.first_frame < s.header.frames.len()
            })
            .map(|s| {
                s.header.frames[frame - s.header.first_frame]
                    .sha256
                    .as_str()
            })
    }
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }
    /// Stage only segments used by the fixed range-likelihood quadrature before play.
    /// The usual validated decoder and seek offsets are identical for both read paths.
    pub(super) fn stage(&mut self, frames: &[usize], limit_bytes: u64) -> Result<u64, String> {
        let mut total = 0u64;
        for (chunk, segment) in self.index.chunks.iter().zip(&mut self.segments) {
            if !frames.iter().any(|f| (chunk.first_frame..chunk.first_frame + chunk.frames).contains(f)) {
                continue;
            }
            total = total.checked_add(chunk.bytes).ok_or("resident size overflow")?;
            if total > limit_bytes { return Err("range likelihood staging exceeds memory allowance".into()); }
            if segment.resident.is_none() {
                let data = fs::read(&chunk.path).map_err(|e| e.to_string())?;
                if data.len() as u64 != chunk.bytes || hex(ring::digest::digest(&ring::digest::SHA256, &data).as_ref()) != chunk.sha256 {
                    return Err("staged history segment SHA mismatch".into());
                }
                segment.resident = Some(data);
            }
        }
        Ok(total)
    }
    pub(super) fn policy(&self, frame: usize, key: u64, n: usize) -> Result<Policy, String> {
        let i = self
            .index
            .chunks
            .partition_point(|c| c.first_frame <= frame);
        if i == 0 || frame >= self.index.frames {
            return Err("history query frame bound".into());
        }
        let s = &self.segments[i - 1];
        s.policy(frame - s.header.first_frame, key, n)
    }
    pub fn verify_all(&self) -> Result<(), String> {
        for c in &self.index.chunks {
            let a = Archive::load(Path::new(&c.path), &self.index.profile, c.bytes)?;
            a.verify_prefix(a.frame_count())?;
        }
        Ok(())
    }
    pub fn referenced_bytes(&self) -> u64 {
        self.index.chunks.iter().map(|c| c.bytes).sum()
    }
    pub fn dependencies(&self) -> Vec<(PathBuf, String)> {
        self.index
            .chunks
            .iter()
            .map(|c| (PathBuf::from(&c.path), c.sha256.clone()))
            .collect()
    }
}
#[derive(Serialize)]
pub struct Report {
    pub frames: usize,
    pub segments: usize,
    pub physical_bytes: u64,
    pub cache_limit_bytes: usize,
}
pub struct Writer {
    index: Index,
    current: Builder,
    pending: usize,
    work: PathBuf,
    window: usize,
    cache_bytes: usize,
    last: Option<SnapshotMetadata>,
    frame_shas: Vec<String>,
}
impl Writer {
    pub fn new(
        profile: &Profile,
        work: &Path,
        window: usize,
        cache_bytes: usize,
    ) -> Result<Self, String> {
        profile.validate()?;
        pages::Pages::new(cache_bytes)?;
        if !(1..=WINDOW).contains(&window) {
            return Err("history window must be1..16".into());
        }
        fs::create_dir_all(work).map_err(|e| e.to_string())?;
        Ok(Self {
            index: Index {
                format: FORMAT.into(),
                profile: profile.clone(),
                frames: 0,
                chunks: vec![],
            },
            current: Builder::new(profile.clone())?,
            pending: 0,
            work: work.to_path_buf(),
            window,
            cache_bytes,
            last: None,
            frame_shas: vec![],
        })
    }
    pub fn import_legacy(
        path: &Path,
        digest: &str,
        profile: &Profile,
        work: &Path,
        window: usize,
        cache_bytes: usize,
    ) -> Result<Self, String> {
        if sha_file(path)? != digest {
            return Err("legacy source digest mismatch".into());
        }
        let a = Archive::load(path, profile, 4 * 1024 * 1024 * 1024)?;
        if a.first_frame() != 0 {
            return Err("legacy import must start at0".into());
        }
        a.verify_prefix(a.frame_count())?;
        let mut w = Self::new(profile, work, window, cache_bytes)?;
        w.frame_shas = (0..a.frame_count())
            .map(|i| a.frame_sha(i).unwrap().to_owned())
            .collect();
        w.index.frames = a.frame_count();
        w.index.chunks.push(Chunk {
            path: fs::canonicalize(path)
                .map_err(|e| e.to_string())?
                .to_string_lossy()
                .into_owned(),
            sha256: digest.into(),
            bytes: fs::metadata(path).map_err(|e| e.to_string())?.len(),
            first_frame: 0,
            frames: a.frame_count(),
        });
        w.current = Builder::new_segment(profile.clone(), w.index.frames)?;
        Ok(w)
    }
    pub fn resume(
        path: &Path,
        digest: &str,
        profile: &Profile,
        work: &Path,
        window: usize,
        cache_bytes: usize,
    ) -> Result<Self, String> {
        let reader = Reader::open(path, digest, profile, cache_bytes)?;
        let mut w = Self::new(profile, work, window, cache_bytes)?;
        w.frame_shas = (0..reader.frame_count())
            .map(|i| reader.frame_sha(i).unwrap().to_owned())
            .collect();
        w.index = reader.index.clone();
        w.current = Builder::new_segment(profile.clone(), w.index.frames)?;
        Ok(w)
    }
    pub fn frame_count(&self) -> usize {
        self.index.frames + self.pending
    }
    pub fn frame_sha(&self, frame: usize) -> Option<&str> {
        self.frame_shas.get(frame).map(String::as_str)
    }
    pub fn last_metadata(&self) -> Result<SnapshotMetadata, String> {
        self.last
            .clone()
            .ok_or("no new disk history snapshot".into())
    }
    pub fn needs_anchor(&self) -> bool {
        self.pending == 0 || self.pending == self.window || !self.current.is_incremental()
    }
    pub fn push_delta(&mut self, frame: &crate::DeltaFrame) -> Result<(), String> {
        if !frame.full && self.needs_anchor() {
            return Err("incremental segment requires a full anchor".into());
        }
        if frame.full && self.pending != 0 {
            self.seal()?;
        }
        self.current.push_delta(frame)?;
        self.record_latest()
    }
    pub fn push_policy(&mut self, source: &FrozenPolicy) -> Result<(), String> {
        if self.pending == self.window || self.current.is_incremental() {
            self.seal()?;
        }
        self.current.push_policy(source)?;
        self.record_latest()
    }
    fn record_latest(&mut self) -> Result<(),String> {
        let meta = self.current.last_metadata()?;
        self.frame_shas.push(meta.sha256.clone());
        self.last = Some(meta);
        self.pending += 1;
        Ok(())
    }
    fn seal(&mut self) -> Result<(), String> {
        if self.pending == 0 {
            return Ok(());
        }
        let name = format!(
            "segment-{}-{}-{}.pack",
            self.index.frames,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|e| e.to_string())?
                .as_nanos()
        );
        let path = self.work.join(name);
        let stats = self.current.save_new(&path)?;
        if stats.bytes > SEGMENT_BYTES {
            return Err(
                "single history segment exceeds512MiB; previous durable checkpoint retained".into(),
            );
        }
        let a = Archive::load(&path, &self.index.profile, SEGMENT_BYTES)?;
        a.verify_prefix(a.frame_count())?;
        self.index.chunks.push(Chunk {
            path: fs::canonicalize(&path)
                .map_err(|e| e.to_string())?
                .to_string_lossy()
                .into_owned(),
            sha256: sha_file(&path)?,
            bytes: stats.bytes,
            first_frame: self.index.frames,
            frames: self.pending,
        });
        self.index.frames += self.pending;
        self.pending = 0;
        self.current = Builder::new_segment(self.index.profile.clone(), self.index.frames)?;
        Ok(())
    }
    pub fn save_new(&mut self, path: &Path) -> Result<Report, String> {
        if path.exists() {
            return Err("immutable history index exists".into());
        }
        self.seal()?;
        if self.index.frames == 0 {
            return Err("empty history".into());
        }
        let bytes = serde_json::to_vec_pretty(&self.index).map_err(|e| e.to_string())?;
        if bytes.len() > 64 * 1024 * 1024 {
            return Err("history metadata budget exceeded".into());
        }
        temporal::publish_new(path, |f| f.write_all(&bytes).map_err(|e| e.to_string()))?;
        Ok(Report {
            frames: self.index.frames,
            segments: self.index.chunks.len(),
            physical_bytes: self.index.chunks.iter().map(|c| c.bytes).sum::<u64>()
                + bytes.len() as u64,
            cache_limit_bytes: self.cache_bytes,
        })
    }
}
#[cfg(test)]
#[path = "disk_history_tests.rs"]
mod tests;
