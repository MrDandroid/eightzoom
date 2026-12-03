//! Append canonical rows changed during a training batch to a self-contained segment.
//! Each segment starts with one full non-uniform anchor. Subsequent lookups use
//! only a small overlay plus the sorted anchor, without scanning untouched keys.
use super::*;

pub(in crate::lazy_average) const DELTA_FORMAT: &str = "zoom8-preflop-policy-delta-v1";

#[derive(Default)]
pub(super) struct State {
    overrides: HashMap<u64, u32>,
    rows: u64,
    payload: u64,
    pub(super) invalid: bool,
}

// Hash actual ordered probability changes, not builder-local dictionary IDs.
// Hashing includes the profile and preceding identity; the outer index binds
// the ordering of independently anchored segments.
struct Digest {
    hash: ring::digest::Context,
    buffer: Vec<u8>,
    bytes: u64,
}
impl Digest {
    fn new(profile: &Profile, boundary: u64, total: u64, previous: &str) -> Result<Self, String> {
        let profile = serde_json::to_vec(profile).map_err(|e| e.to_string())?;
        let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
        let mut bytes = 0;
        for data in [
            DELTA_FORMAT.as_bytes(),
            &(profile.len() as u64).to_le_bytes(),
            &profile,
            &boundary.to_le_bytes(),
            &total.to_le_bytes(),
            previous.as_bytes(),
        ] {
            hash.update(data);
            bytes += data.len() as u64;
        }
        Ok(Self {
            hash,
            buffer: Vec::with_capacity(65536),
            bytes,
        })
    }
    fn row(&mut self, key: u64, meta: u32, payload: &[u8]) {
        if self.buffer.len() + 12 + payload.len() > 65536 {
            self.hash.update(&self.buffer);
            self.buffer.clear();
        }
        self.buffer.extend_from_slice(&key.to_le_bytes());
        self.buffer.extend_from_slice(&meta.to_le_bytes());
        self.buffer.extend_from_slice(payload);
        self.bytes += 12 + payload.len() as u64;
    }
    fn finish(mut self) -> (String, u64) {
        self.hash.update(&self.buffer);
        (hex(self.hash.finish().as_ref()), self.bytes)
    }
}

fn mixed_span(code: u32, mixed: &[Vec<u8>]) -> u64 {
    if code & MIXED == 0 {
        0
    } else {
        (mixed[(code & !MIXED) as usize].len() - 4) as u64
    }
}

impl Builder {
    pub(in crate::lazy_average) fn is_incremental(&self) -> bool {
        self.delta.is_some()
    }
    pub(in crate::lazy_average) fn push_delta(
        &mut self,
        f: &crate::DeltaFrame,
    ) -> Result<(), String> {
        let count = self.frames.len();
        let boundary = self
            .profile
            .interval
            .checked_mul((self.first_frame + count) as u64)
            .and_then(|offset| self.profile.first_boundary.checked_add(offset))
            .ok_or("boundary overflow")?;
        if f.full != (count == 0) || boundary != f.boundary || count > 0 && self.delta.is_none() {
            return Err("incremental anchor/boundary mismatch".into());
        }
        let mut state = self.delta.take().unwrap_or_default();
        if state.invalid {
            self.delta = Some(state);
            return Err("invalid incremental segment".into());
        }
        let result = self.append_delta(f, &mut state);
        state.invalid = result.is_err();
        self.delta = Some(state);
        result
    }
    fn append_delta(&mut self, f: &crate::DeltaFrame, state: &mut State) -> Result<(), String> {
        let frame = self.frames.len() as u32;
        let previous = self.frames.last().map_or("", |x| x.sha256.as_str());
        let mut hash = Digest::new(&self.profile, f.boundary, f.total_source_rows, previous)?;
        if f.full {
            self.previous.reserve_exact(f.rows.len());
            self.events.reserve_exact(f.rows.len());
        }
        let mut prev_key = None;
        for &(key, raw_meta) in &f.rows {
            if prev_key.is_some_and(|k| key <= k) {
                return Err("unsorted incremental keys".into());
            }
            prev_key = Some(key);
            let low = (raw_meta & ((1u64 << OFFSET_SHIFT) - 1)) as u32;
            let n = (low & 255) as usize;
            let mode = (low >> 8) & 3;
            let selected = (low >> 11) as usize;
            let payload = if raw_meta == 0 {
                if f.full {
                    return Err("uniform tombstone in full anchor".into());
                }
                &[][..]
            } else {
                if !(1..=MAX_ACTIONS).contains(&n) || (low >> 10) & 1 != 1 {
                    return Err("incremental menu/flags".into());
                }
                if mode == 1 && selected < n && n > 1 && raw_meta >> OFFSET_SHIFT == 0 {
                    &[][..]
                } else if mode == 2 && selected == 0 {
                    let pos = (raw_meta >> OFFSET_SHIFT) as usize;
                    let bytes = f
                        .payload
                        .get(pos..pos.checked_add(n * 4).ok_or("mixed offset overflow")?)
                        .ok_or("incremental mixed bounds")?;
                    bytes
                } else {
                    return Err("invalid incremental code".into());
                }
            };
            let code = if mode == 2 {
                let mut record = Vec::with_capacity(4 + payload.len());
                record.extend_from_slice(&low.to_le_bytes());
                record.extend_from_slice(payload);
                if let Some(&i) = self.intern.get(&record) {
                    MIXED | i
                } else {
                    let mut policy = Policy {
                        n,
                        sigma: [0.; MAX_ACTIONS],
                        present: true,
                        positive: true,
                    };
                    for (x, b) in policy.sigma[..n].iter_mut().zip(payload.chunks_exact(4)) {
                        *x = f32::from_le_bytes(b.try_into().unwrap());
                    }
                    if policy.mode() != 2
                        || policy.sigma[..n]
                            .iter()
                            .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
                        || (policy.sigma[..n].iter().map(|&v| v as f64).sum::<f64>() - 1.).abs()
                            > 1e-6
                    {
                        return Err("invalid incremental mixed policy".into());
                    }
                    let i = u32::try_from(self.mixed.len()).map_err(|_| "mixed limit")?;
                    if i >= MIXED {
                        return Err("mixed limit".into());
                    }
                    self.intern.insert(record.clone(), i);
                    self.mixed.push(record);
                    MIXED | i
                }
            } else {
                low
            };
            let old = if f.full {
                0
            } else {
                state.overrides.get(&key).copied().unwrap_or_else(|| {
                    self.previous
                        .binary_search_by_key(&key, |r| r.0)
                        .map(|i| self.previous[i].1)
                        .unwrap_or(0)
                })
            };
            if old != code {
                if f.full {
                    self.previous.push((key, code));
                } else {
                    state.overrides.insert(key, code);
                }
                self.events.push(Event { key, frame, code });
                state.rows = state.rows - (old != 0) as u64 + (code != 0) as u64;
                state.payload = state.payload - mixed_span(old, &self.mixed) + payload.len() as u64;
                hash.row(key, low, payload);
            }
        }
        let (identity, bytes) = hash.finish();
        let header = Header {
            format: DELTA_FORMAT.into(),
            boundary: f.boundary,
            profile: self.profile.clone(),
            source_fingerprint: identity.clone(),
            rows: state.rows,
            total_source_rows: f.total_source_rows,
            omitted_uniform: f
                .total_source_rows
                .checked_sub(state.rows)
                .ok_or("delta row count")?,
            payload_bytes: state.payload,
        };
        self.frames.push(Frame {
            boundary: f.boundary,
            sha256: identity,
            file_bytes: bytes,
            incremental: true,
            header_json: serde_json::to_string(&header).map_err(|e| e.to_string())?,
        });
        Ok(())
    }
}

pub(super) struct Verification {
    digests: Vec<Digest>,
    row_diffs: Vec<i64>,
    payload_diffs: Vec<i64>,
}
impl Verification {
    pub(super) fn new(h: &ArchiveHeader) -> Result<Option<Self>, String> {
        if !h.frames[0].incremental {
            return Ok(None);
        }
        let mut digests = Vec::with_capacity(h.frames.len());
        let mut previous = "";
        for f in &h.frames {
            let hdr: Header = serde_json::from_str(&f.header_json).map_err(|e| e.to_string())?;
            digests.push(Digest::new(
                &h.profile,
                f.boundary,
                hdr.total_source_rows,
                previous,
            )?);
            previous = &f.sha256;
        }
        Ok(Some(Self {
            digests,
            row_diffs: vec![0; h.frames.len()],
            payload_diffs: vec![0; h.frames.len()],
        }))
    }
    pub(super) fn event(&mut self, a: &Archive, key: u64, frame: u32, old: u32, code: u32) {
        let f = frame as usize;
        let (low, bytes) = a.canonical_code(code);
        let old_payload = a.canonical_code(old).1.len();
        self.digests[f].row(key, low, bytes);
        self.row_diffs[f] += (code != 0) as i64 - (old != 0) as i64;
        self.payload_diffs[f] += bytes.len() as i64 - old_payload as i64;
    }
    pub(super) fn finish(self, h: &ArchiveHeader) -> Result<(), String> {
        let (mut rows, mut payload) = (0i64, 0i64);
        for (i, digest) in self.digests.into_iter().enumerate() {
            let f = &h.frames[i];
            let hdr: Header = serde_json::from_str(&f.header_json).map_err(|e| e.to_string())?;
            let (sha, bytes) = digest.finish();
            rows += self.row_diffs[i];
            payload += self.payload_diffs[i];
            if sha != f.sha256
                || sha != hdr.source_fingerprint
                || bytes != f.file_bytes
                || rows as u64 != hdr.rows
                || payload as u64 != hdr.payload_bytes
            {
                return Err("incremental frame identity/size mismatch".into());
            }
        }
        Ok(())
    }
}
impl Archive {
    fn canonical_code(&self, code: u32) -> (u32, &[u8]) {
        if code & MIXED == 0 {
            (code, &[])
        } else {
            let record = self.mixed_record((code & !MIXED) as usize);
            (u32_at(record, 0), &record[4..])
        }
    }
    pub fn for_each_policy(
        &self,
        frame: usize,
        mut visit: impl FnMut(u64, &[f32]),
    ) -> Result<(), String> {
        if frame >= self.frame_count() {
            return Err("policy frame out of bounds".into());
        }
        for i in 0..self.header.keys as usize {
            let (key, s, n) = self.key(i);
            let code = self.code_at(s, n, frame);
            if code != 0 {
                let p = self.decode(code)?;
                visit(key, &p.sigma[..p.n]);
            }
        }
        Ok(())
    }
}
