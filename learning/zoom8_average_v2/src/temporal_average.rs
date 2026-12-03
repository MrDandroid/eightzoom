//! Lossless temporal storage of canonical frozen policies.
use super::*;
use std::collections::HashMap;
#[path = "incremental_archive.rs"]
mod incremental;
pub(super) use incremental::DELTA_FORMAT;
const ARCH_MAGIC: &[u8; 8] = b"Z8TMP001";
const ARCH_FORMAT: &str = "zoom8-lossless-temporal-f32-v1";
const MAX_ARCH_META: usize = 16 * 1024 * 1024;
const MIXED: u32 = 1 << 31;
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Frame {
    pub(super) boundary: u64,
    pub(super) sha256: String,
    pub(super) file_bytes: u64,
    pub(super) header_json: String,
    #[serde(default,skip_serializing_if="std::ops::Not::not")]
    pub(super) incremental: bool,
}
#[derive(Serialize, Deserialize)]
pub(super) struct ArchiveHeader {
    pub(super) format: String,
    pub(super) profile: Profile,
    #[serde(default,skip_serializing_if="is_zero")]
    pub(super) first_frame: usize,
    pub(super) frames: Vec<Frame>,
    pub(super) keys: u64,
    pub(super) events: u64,
    pub(super) mixed: u64,
    pub(super) payload_bytes: u64,
}
fn is_zero(n:&usize)->bool{*n==0}
#[derive(Clone, Copy)]
struct Event {
    key: u64,
    frame: u32,
    code: u32,
}
pub struct Builder {
    profile: Profile,
    first_frame: usize,
    frames: Vec<Frame>,
    previous: Vec<(u64, u32)>,
    delta: Option<incremental::State>,
    events: Vec<Event>,
    mixed: Vec<Vec<u8>>,
    intern: HashMap<Vec<u8>, u32>,
}
#[derive(Debug, Serialize)]
pub struct ArchiveReport {
    pub frames: usize,
    pub keys: u64,
    pub events: u64,
    pub mixed: u64,
    pub bytes: u64,
}
pub struct Archive {
    bytes: Vec<u8>,
    header: ArchiveHeader,
    keys_start: usize,
    events_start: usize,
    mixed_start: usize,
    payload_start: usize,
}
fn u32_at(b: &[u8], p: usize) -> u32 {
    u32::from_le_bytes(b[p..p + 4].try_into().unwrap())
}
fn u64_at(b: &[u8], p: usize) -> u64 {
    u64::from_le_bytes(b[p..p + 8].try_into().unwrap())
}
fn checked_end(start: u64, n: u64, width: u64) -> Result<u64, String> {
    n.checked_mul(width)
        .and_then(|v| start.checked_add(v))
        .ok_or("archive layout overflow".into())
}
fn valid_hash(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit())
}
pub(super) fn publish_new(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<&mut File>) -> Result<(), String>,
) -> Result<(), String> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if path.exists() {
        return Err("immutable archive/restore path exists".into());
    }
    let tmp = path.with_file_name(format!(
        ".temporal-{}-{}.part",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| e.to_string())?;
    let result = (|| {
        let mut w = BufWriter::new(&mut f);
        write(&mut w)?;
        w.flush().map_err(|e| e.to_string())?;
        drop(w);
        f.sync_all().map_err(|e| e.to_string())
    })();
    drop(f);
    let result = result.and_then(|_| fs::hard_link(&tmp, path).map_err(|e| e.to_string()));
    let _ = fs::remove_file(tmp);
    result
}
impl Builder {
    pub fn last_metadata(&self)->Result<SnapshotMetadata,String>{
        let f=self.frames.last().ok_or("no builder frame")?;let h:Header=serde_json::from_str(&f.header_json).map_err(|e|e.to_string())?;
        Ok(SnapshotMetadata{identity_format:f.incremental.then(|| DELTA_FORMAT.into()),boundary:f.boundary,profile:h.profile,source_fingerprint:h.source_fingerprint,rows:h.rows,total_source_rows:h.total_source_rows,omitted_uniform:h.omitted_uniform,file_bytes:f.file_bytes,sha256:f.sha256.clone()})
    }
    pub fn new(profile: Profile) -> Result<Self, String> {
        Self::new_segment(profile,0)
    }
    pub fn new_segment(profile:Profile,first_frame:usize)->Result<Self,String>{
        profile.validate()?;
        if first_frame>u32::MAX as usize{return Err("segment first frame limit".into())}
        Ok(Self {
            profile,
            first_frame,
            frames: vec![],
            previous: vec![],
            delta: None,
            events: vec![],
            mixed: vec![],
            intern: HashMap::new(),
        })
    }
    pub fn push_file(&mut self, path: &Path, max_bytes: u64) -> Result<(), String> {
        self.push_snapshot(Snapshot::load(path, max_bytes)?)
    }
    /// Serialize the same canonical snapshot in memory; no full duplicate disk file.
    pub fn push_policy(&mut self, source: &FrozenPolicy) -> Result<(), String> {
        let mut bytes = Vec::new();
        write_snapshot(source, &mut bytes)?;
        self.push_snapshot(Snapshot::from_bytes(bytes, u64::MAX)?)
    }
    fn push_snapshot(&mut self, s: Snapshot) -> Result<(), String> {
        let frame = u32::try_from(self.frames.len()).map_err(|_| "too many frames")?;
        let boundary = self
            .profile
            .interval
            .checked_mul((self.first_frame as u64).checked_add(frame as u64).ok_or("frame overflow")?)
            .and_then(|v| self.profile.first_boundary.checked_add(v))
            .ok_or("frame boundary overflow")?;
        if s.header.profile != self.profile || s.header.boundary != boundary {
            return Err("temporal source profile/boundary mismatch".into());
        }
        let mut current = Vec::with_capacity(s.header.rows as usize);
        for i in 0..s.header.rows as usize {
            let (key, meta) = s.entry(i);
            let low = (meta & ((1 << OFFSET_SHIFT) - 1)) as u32;
            let code = if (meta >> 8) & 3 == 1 {
                low
            } else {
                let n = (meta & 255) as usize;
                let start = s.payload_start + (meta >> OFFSET_SHIFT) as usize;
                let mut record = Vec::with_capacity(4 + n * 4);
                record.extend(low.to_le_bytes());
                record.extend_from_slice(&s.bytes[start..start + n * 4]);
                if let Some(&id) = self.intern.get(&record) {
                    MIXED | id
                } else {
                    let id = u32::try_from(self.mixed.len())
                        .map_err(|_| "mixed policy dictionary limit")?;
                    if id >= MIXED {
                        return Err("mixed policy dictionary limit".into());
                    }
                    self.intern.insert(record.clone(), id);
                    self.mixed.push(record);
                    MIXED | id
                }
            };
            current.push((key, code));
        }
        let (mut a, mut b) = (0, 0);
        while a < self.previous.len() || b < current.len() {
            if b == current.len() || (a < self.previous.len() && self.previous[a].0 < current[b].0)
            {
                self.events.push(Event {
                    key: self.previous[a].0,
                    frame,
                    code: 0,
                });
                a += 1;
            } else if a == self.previous.len() || current[b].0 < self.previous[a].0 {
                self.events.push(Event {
                    key: current[b].0,
                    frame,
                    code: current[b].1,
                });
                b += 1;
            } else {
                if self.previous[a].1 != current[b].1 {
                    self.events.push(Event {
                        key: current[b].0,
                        frame,
                        code: current[b].1,
                    });
                }
                a += 1;
                b += 1;
            }
        }
        let len = u32_at(&s.bytes, 8) as usize;
        self.frames.push(Frame {
            boundary,
            sha256: hex(ring::digest::digest(&ring::digest::SHA256, &s.bytes).as_ref()),
            file_bytes: s.bytes.len() as u64,
            incremental: false,
            header_json: String::from_utf8(s.bytes[12..12 + len].to_vec())
                .map_err(|e| e.to_string())?,
        });
        self.previous = current;
        Ok(())
    }
    pub fn resume(a: &Archive) -> Result<Self, String> {
        if a.header.frames[0].incremental { return Err("resume incremental histories through their segmented writer".into()); }
        let mut b = Self::new_segment(a.header.profile.clone(),a.first_frame())?;
        b.frames = a.header.frames.clone();
        for i in 0..a.header.mixed as usize {
            let record = a.mixed_record(i).to_vec();
            b.intern.insert(record.clone(), i as u32);
            b.mixed.push(record);
        }
        for i in 0..a.header.keys as usize {
            let (key, start, n) = a.key(i);
            for j in 0..n {
                let (frame, code) = a.event(start + j);
                b.events.push(Event { key, frame, code });
            }
            let code = a.code_at(start, n, a.frame_count() - 1);
            if code != 0 {
                b.previous.push((key, code));
            }
        }
        Ok(b)
    }
    pub fn save_new(&mut self, path: &Path) -> Result<ArchiveReport, String> {
        if self.delta.as_ref().is_some_and(|d| d.invalid) { return Err("invalid incremental segment".into()); }
        if self.frames.is_empty() {
            return Err("empty temporal archive".into());
        }
        self.events.sort_unstable_by_key(|e| (e.key, e.frame));
        let mut groups = vec![];
        let mut at = 0;
        while at < self.events.len() {
            let start = at;
            let key = self.events[at].key;
            while at < self.events.len() && self.events[at].key == key {
                at += 1;
            }
            let n = u32::try_from(at - start).map_err(|_| "too many key changes")?;
            groups.push((key, start as u64, n));
        }
        let payload_bytes = self.mixed.iter().try_fold(0u64, |v, r| {
            v.checked_add(r.len() as u64).ok_or("payload overflow")
        })?;
        let h = ArchiveHeader {
            format: ARCH_FORMAT.into(),
            profile: self.profile.clone(),
            first_frame:self.first_frame,
            frames: self.frames.clone(),
            keys: groups.len() as u64,
            events: self.events.len() as u64,
            mixed: self.mixed.len() as u64,
            payload_bytes,
        };
        let json = serde_json::to_vec(&h).map_err(|e| e.to_string())?;
        if json.len() > MAX_ARCH_META {
            return Err("archive metadata limit".into());
        }
        publish_new(path, |out| {
            let mut w = Hashed {
                out,
                hash: ring::digest::Context::new(&ring::digest::SHA256),
            };
            let mut write = || -> io::Result<()> {
                w.write_all(ARCH_MAGIC)?;
                w.write_all(&(json.len() as u32).to_le_bytes())?;
                w.write_all(&json)?;
                for &(key, start, n) in &groups {
                    w.write_all(&key.to_le_bytes())?;
                    w.write_all(&start.to_le_bytes())?;
                    w.write_all(&n.to_le_bytes())?;
                    w.write_all(&0u32.to_le_bytes())?;
                }
                for e in &self.events {
                    w.write_all(&e.frame.to_le_bytes())?;
                    w.write_all(&e.code.to_le_bytes())?;
                }
                let mut offset = 0u64;
                for r in &self.mixed {
                    w.write_all(&offset.to_le_bytes())?;
                    w.write_all(&(r.len() as u32).to_le_bytes())?;
                    w.write_all(&0u32.to_le_bytes())?;
                    offset += r.len() as u64;
                }
                for r in &self.mixed {
                    w.write_all(r)?;
                }
                Ok(())
            };
            write().map_err(|e| e.to_string())?;
            let digest = w.hash.finish();
            w.out.write_all(digest.as_ref()).map_err(|e| e.to_string())
        })?;
        Ok(ArchiveReport {
            frames: h.frames.len(),
            keys: h.keys,
            events: h.events,
            mixed: h.mixed,
            bytes: fs::metadata(path).map_err(|e| e.to_string())?.len(),
        })
    }
}
impl Archive {
    pub(super) fn matches_profile(&self,p:&Profile)->bool{&self.header.profile==p}
    pub fn verify_prefix(&self,frames:usize)->Result<(),String>{
        if frames==0||frames>self.frame_count(){return Err("archive verification prefix bound".into());}
        for i in 0..frames {
            if !self.header.frames[i].incremental { self.restore_into(i,std::io::sink())?; }
        }
        // Incremental identities were verified in one event scan during load.
        Ok(())
    }
    /// Validates container/checksum/encoding. Call verify_prefix before treating
    /// advertised original-snapshot hashes as verified lineage. LazyAverage's
    /// archive entry points do that automatically on this same in-memory object.
    pub fn load(path: &Path, expected: &Profile, max_bytes: u64) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| e.to_string())?;
        let n = f.metadata().map_err(|e| e.to_string())?.len();
        if n < 44 || n > max_bytes || n > usize::MAX as u64 {
            return Err("archive byte budget/truncation".into());
        }
        let mut bytes = vec![0; n as usize];
        f.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        let body = bytes.len() - 32;
        if &bytes[..8] != ARCH_MAGIC
            || ring::digest::digest(&ring::digest::SHA256, &bytes[..body]).as_ref()
                != &bytes[body..]
        {
            return Err("archive magic/checksum".into());
        }
        let len = u32_at(&bytes, 8) as usize;
        if len > MAX_ARCH_META || len > body - 12 {
            return Err("archive metadata bounds".into());
        }
        let h: ArchiveHeader =
            serde_json::from_slice(&bytes[12..12 + len]).map_err(|e| e.to_string())?;
        h.profile.validate()?;
        if h.format != ARCH_FORMAT
            || &h.profile != expected
            || h.frames.is_empty()
            || h.frames.len() > u32::MAX as usize
            || h.mixed >= MIXED as u64
        {
            return Err("archive format/profile/count".into());
        }
        for (i, frame) in h.frames.iter().enumerate() {
            let expected_boundary = h
                .profile
                .interval
                .checked_mul((h.first_frame as u64).checked_add(i as u64).ok_or("frame overflow")?)
                .and_then(|v| h.profile.first_boundary.checked_add(v))
                .ok_or("boundary overflow")?;
            let source: Header =
                serde_json::from_str(&frame.header_json).map_err(|e| e.to_string())?;
            let raw = checked_end(12 + frame.header_json.len() as u64, source.rows, 16)?
                .checked_add(source.payload_bytes)
                .and_then(|v| v.checked_add(32))
                .ok_or("source size overflow")?;
            if frame.boundary != expected_boundary
                || source.boundary != frame.boundary
                || source.profile != h.profile
                || frame.incremental != h.frames[0].incremental
                || source.format != if frame.incremental {DELTA_FORMAT} else {FORMAT}
                || !valid_hash(&source.source_fingerprint)
                || !valid_hash(&frame.sha256)
                || (!frame.incremental && raw != frame.file_bytes)
                || source.rows.checked_add(source.omitted_uniform) != Some(source.total_source_rows)
            {
                return Err("archive source lineage/size".into());
            }
        }
        let keys_start = 12 + len;
        let events_start = checked_end(keys_start as u64, h.keys, 24)?;
        let mixed_start = checked_end(events_start, h.events, 8)?;
        let payload_start = checked_end(mixed_start, h.mixed, 16)?;
        if payload_start.checked_add(h.payload_bytes) != Some(body as u64) {
            return Err("archive section bounds".into());
        }
        let a = Self {
            bytes,
            header: h,
            keys_start,
            events_start: events_start as usize,
            mixed_start: mixed_start as usize,
            payload_start: payload_start as usize,
        };
        let mut payload = 0u64;
        for i in 0..a.header.mixed as usize {
            let start = a.mixed_start + i * 16;
            let offset = u64_at(&a.bytes, start);
            let len = u32_at(&a.bytes, start + 8) as u64;
            if offset != payload
                || u32_at(&a.bytes, start + 12) != 0
                || len < 4
                || len > 4 + 4 * MAX_ACTIONS as u64
            {
                return Err("archive mixed record bounds".into());
            }
            payload = payload.checked_add(len).ok_or("payload overflow")?;
            if payload > a.header.payload_bytes {
                return Err("mixed payload out of bounds".into());
            }
            a.decode(MIXED | i as u32)?;
        }
        if payload != a.header.payload_bytes {
            return Err("unused archive payload".into());
        }
        let mut verification = incremental::Verification::new(&a.header)?;
        let mut previous = None;
        let mut event_start = 0;
        for i in 0..a.header.keys as usize {
            let (key, start, n) = a.key(i);
            if previous.is_some_and(|k| key <= k)
                || start != event_start
                || n == 0
                || n > a.frame_count()
                || start
                    .checked_add(n)
                    .is_none_or(|v| v > a.header.events as usize)
                || u32_at(&a.bytes, a.keys_start + i * 24 + 20) != 0
            {
                return Err("archive key/event bounds".into());
            }
            let mut prev = None;
            for j in 0..n {
                let (frame, code) = a.event(start + j);
                if frame as usize >= a.frame_count()
                    || prev.is_some_and(|(f, c)| frame <= f || code == c)
                    || (j == 0 && code == 0)
                {
                    return Err("archive event ordering/reset".into());
                }
                if code != 0 {
                    a.decode(code)?;
                }
                if let Some(v) = verification.as_mut() { v.event(&a, key, frame, prev.map_or(0, |(_,c)| c), code); }
                prev = Some((frame, code));
            }
            previous = Some(key);
            event_start += n;
        }
        if event_start != a.header.events as usize {
            return Err("unused archive events".into());
        }
        if let Some(v) = verification { v.finish(&a.header)?; }
        Ok(a)
    }
    pub fn frame_count(&self) -> usize {
        self.header.frames.len()
    }
    pub fn first_frame(&self)->usize{self.header.first_frame}
    pub fn event_count(&self) -> u64 {
        self.header.events
    }
    pub fn frame_sha(&self, frame: usize) -> Option<&str> {
        self.header.frames.get(frame).map(|f| f.sha256.as_str())
    }
    pub fn report(&self) -> ArchiveReport {
        ArchiveReport {
            frames: self.frame_count(),
            keys: self.header.keys,
            events: self.header.events,
            mixed: self.header.mixed,
            bytes: self.bytes.len() as u64,
        }
    }
    fn key(&self, i: usize) -> (u64, usize, usize) {
        let p = self.keys_start + i * 24;
        (
            u64_at(&self.bytes, p),
            u64_at(&self.bytes, p + 8) as usize,
            u32_at(&self.bytes, p + 16) as usize,
        )
    }
    fn event(&self, i: usize) -> (u32, u32) {
        let p = self.events_start + i * 8;
        (u32_at(&self.bytes, p), u32_at(&self.bytes, p + 4))
    }
    fn mixed_record(&self, i: usize) -> &[u8] {
        let p = self.mixed_start + i * 16;
        let off = u64_at(&self.bytes, p) as usize;
        let len = u32_at(&self.bytes, p + 8) as usize;
        &self.bytes[self.payload_start + off..self.payload_start + off + len]
    }
    fn decode(&self, code: u32) -> Result<Policy, String> {
        let record = if code & MIXED != 0 {
            let id = (code & !MIXED) as usize;
            if id >= self.header.mixed as usize {
                return Err("mixed dictionary code bound".into());
            }
            Some(self.mixed_record(id))
        } else {
            None
        };
        let meta = record.map_or(code, |r| u32_at(r, 0));
        let n = (meta & 255) as usize;
        let mode = (meta >> 8) & 3;
        let selected = ((meta >> 11) & 255) as usize;
        if !(1..=MAX_ACTIONS).contains(&n) || meta >> 19 != 0 || (meta >> 10) & 1 != 1 {
            return Err("archive policy meta".into());
        }
        let mut p = Policy {
            sigma: [0.; MAX_ACTIONS],
            n,
            positive: true,
            present: true,
        };
        if let Some(r) = record {
            if mode != 2 || selected != 0 || r.len() != 4 + n * 4 {
                return Err("archive mixed shape".into());
            }
            for (i, v) in p.sigma[..n].iter_mut().enumerate() {
                *v = f32::from_bits(u32_at(r, 4 + i * 4));
            }
            let sum = p.sigma[..n].iter().map(|&v| v as f64).sum::<f64>();
            if p.mode() != 2
                || p.sigma[..n]
                    .iter()
                    .any(|v| !v.is_finite() || *v < 0. || *v > 1.)
                || (sum - 1.).abs() > 1e-6
            {
                return Err("archive mixed probability".into());
            }
        } else {
            if mode != 1 || selected >= n {
                return Err("archive pure shape".into());
            }
            p.sigma[selected] = 1.;
        }
        Ok(p)
    }
    fn code_at(&self, start: usize, n: usize, frame: usize) -> u32 {
        let (mut lo, mut hi) = (0, n);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.event(start + mid).0 as usize <= frame {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            0
        } else {
            self.event(start + lo - 1).1
        }
    }
    pub(super) fn policy(&self, frame: usize, key: u64, n: usize) -> Result<Policy, String> {
        if frame >= self.frame_count() || !(1..=MAX_ACTIONS).contains(&n) {
            return Err("archive query bounds".into());
        }
        let (mut lo, mut hi) = (0, self.header.keys as usize);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.key(mid).0 < key {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let code = if lo < self.header.keys as usize && self.key(lo).0 == key {
            let (_, s, c) = self.key(lo);
            self.code_at(s, c, frame)
        } else {
            0
        };
        if code == 0 {
            let mut p = Policy {
                sigma: [0.; MAX_ACTIONS],
                n,
                positive: false,
                present: false,
            };
            p.sigma[..n].fill(1. / n as f32);
            Ok(p)
        } else {
            let p = self.decode(code)?;
            if p.n != n {
                return Err("archive query menu mismatch".into());
            }
            Ok(p)
        }
    }
    pub fn restore_into(&self, frame: usize, out: impl Write) -> Result<String, String> {
        let f = self.header.frames.get(frame).ok_or("restore frame bound")?;
        let h: Header = serde_json::from_str(&f.header_json).map_err(|e| e.to_string())?;
        let export_header = if f.incremental {
            let mut exported: Header=serde_json::from_str(&f.header_json).map_err(|e|e.to_string())?;
            exported.format=FORMAT.into();
            serde_json::to_string(&exported).map_err(|e|e.to_string())?
        } else { f.header_json.clone() };
        let mut rows = vec![];
        for i in 0..self.header.keys as usize {
            let (key, s, n) = self.key(i);
            let code = self.code_at(s, n, frame);
            if code != 0 {
                rows.push((key, code));
            }
        }
        if rows.len() as u64 != h.rows {
            return Err("restore row count mismatch".into());
        }
        let mut w = Hashed {
            out,
            hash: ring::digest::Context::new(&ring::digest::SHA256),
        };
        let mut write = || -> io::Result<()> {
            w.write_all(MAGIC)?;
            w.write_all(&(export_header.len() as u32).to_le_bytes())?;
            w.write_all(export_header.as_bytes())?;
            let mut offset = 0u64;
            for &(key, code) in &rows {
                let meta = if code & MIXED != 0 {
                    let r = self.mixed_record((code & !MIXED) as usize);
                    let low = u32_at(r, 0) as u64;
                    let m = low | (offset << OFFSET_SHIFT);
                    offset += (r.len() - 4) as u64;
                    m
                } else {
                    code as u64
                };
                w.write_all(&key.to_le_bytes())?;
                w.write_all(&meta.to_le_bytes())?;
            }
            if offset != h.payload_bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "restore payload mismatch",
                ));
            }
            for &(_, code) in &rows {
                if code & MIXED != 0 {
                    w.write_all(&self.mixed_record((code & !MIXED) as usize)[4..])?;
                }
            }
            Ok(())
        };
        write().map_err(|e| e.to_string())?;
        let footer = w.hash.clone().finish();
        w.write_all(footer.as_ref()).map_err(|e| e.to_string())?;
        let hash = hex(w.hash.finish().as_ref());
        if !f.incremental && hash != f.sha256 {
            return Err("restored original SHA mismatch".into());
        }
        Ok(hash)
    }
    pub fn restore_new(&self, frame: usize, path: &Path) -> Result<(), String> {
        publish_new(path, |out| self.restore_into(frame, out).map(|_| ()))
    }
}
#[cfg(test)]
#[path = "temporal_average_tests.rs"]
mod tests;
