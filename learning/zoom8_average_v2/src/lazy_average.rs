//! Exact lazy own-reach mean of selected frozen current preflop policies.
//! This removes sampled hole-class gaps in the earlier overlay. It does not add
//! training iterations or establish a multiplayer equilibrium guarantee.
//! It deterministically integrates selected f32 snapshot policies using f64 own
//! reach arithmetic, not every training iteration or exact rational arithmetic.
//! Native f32 strategy rounding is retained (probability sums within 1e-6).
//! Each snapshot omits uniform rows; missing always means fresh uniform for that
//! snapshot. Omitted visited-uniform rows are never labeled informed support.
use crate::{FrozenPolicy, Profile};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
use zoom8_mccfr::{
    game::{abstract_actions, ActionList, HistKey, State, Street, MAX_ACTIONS},
    store::infoset_key,
};
#[path = "temporal_average.rs"]
pub mod temporal;
#[path = "disk_history.rs"]
pub mod disk_history;
#[path = "history_equivalence.rs"]
pub mod equivalence;
const MAGIC: &[u8; 8] = b"Z8LZY001";
const FORMAT: &str = "zoom8-frozen-preflop-current-f32-v1";
const MAX_METADATA: usize = 1024 * 1024;
const OFFSET_SHIFT: u32 = 19;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SnapshotMetadata {
    pub boundary: u64,
    pub profile: Profile,
    pub source_fingerprint: String,
    pub rows: u64,
    pub total_source_rows: u64,
    pub omitted_uniform: u64,
    pub file_bytes: u64,
    /// Omitted on legacy full snapshot hashes; incremental hashes identify canonical changes.
    #[serde(default, skip_serializing_if="Option::is_none")]
    pub identity_format: Option<String>,
    /// Legacy snapshot file SHA256, or domain-separated incremental event identity.
    pub sha256: String,
}
#[derive(Debug, Serialize, PartialEq)]
pub struct LazyQuery {
    pub probabilities: Vec<f64>,
    pub status: String,
    pub own_reach_sum: f64,
    pub snapshots: usize,
    pub current_rows: usize,
    /// Positive-regret current rows in snapshots with positive own reach.
    pub positive_current_snapshots: usize,
    pub nonuniform_current_snapshots: usize,
    pub informed_weight_sum: f64,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    format: String,
    boundary: u64,
    profile: Profile,
    source_fingerprint: String,
    rows: u64,
    total_source_rows: u64,
    omitted_uniform: u64,
    payload_bytes: u64,
}
struct Snapshot {
    bytes: Vec<u8>,
    header: Header,
    index_start: usize,
    payload_start: usize,
}
pub struct LazyAverage {
    profile: Profile,
    snapshots: Vec<Snapshot>,
    archive: Option<(temporal::Archive,usize)>,
    disk_archive:Option<(disk_history::Reader,usize)>,
}
struct Policy {
    sigma: [f32; MAX_ACTIONS],
    n: usize,
    positive: bool,
    present: bool,
}
impl Policy {
    fn mode(&self) -> u64 {
        if self.sigma[..self.n]
            .iter()
            .all(|&p| p.to_bits() == (1f32 / self.n as f32).to_bits())
        {
            0
        } else if self.sigma[..self.n].iter().filter(|&&x| x == 1.).count() == 1
            && self.sigma[..self.n].iter().all(|&x| x == 0. || x == 1.)
        {
            1
        } else {
            2
        }
    }
    fn nonuniform(&self) -> bool {
        self.mode() != 0
    }
}
/// Same casts, sequential f32 summation and division as Store::strategy.
fn strategy(regrets: &[i32]) -> Result<Policy, String> {
    if !(1..=MAX_ACTIONS).contains(&regrets.len()) {
        return Err("invalid snapshot menu size".into());
    }
    let mut p = Policy {
        sigma: [0.; MAX_ACTIONS],
        n: regrets.len(),
        positive: false,
        present: true,
    };
    let mut sum = 0f32;
    for (out, &r) in p.sigma[..p.n].iter_mut().zip(regrets) {
        *out = r.max(0) as f32;
        sum += *out;
    }
    p.positive = sum > 0.;
    if p.positive {
        p.sigma[..p.n].iter_mut().for_each(|x| *x /= sum);
    } else {
        p.sigma[..p.n].fill(1. / p.n as f32);
    }
    Ok(p)
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
struct Hashed<W> {
    out: W,
    hash: ring::digest::Context,
}
impl<W: Write> Write for Hashed<W> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        let n = self.out.write(b)?;
        self.hash.update(&b[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}
pub(crate) fn write_snapshot(source:&FrozenPolicy,out:impl Write)->Result<(),String>{
    if source.rows.len()<4096{write_snapshot_serial_reference(source,out)}
    else{write_snapshot_parallel(source,out)}
}

/// Per-row f32 operations retain their original order; only independent rows
/// run concurrently. Chunk order and integer payload prefixes are canonical.
fn write_snapshot_parallel(source:&FrozenPolicy,out:impl Write)->Result<(),String>{
    use rayon::prelude::*;
    source.profile.validate()?;
    struct Encoded {index:Vec<(u64,u64)>,payload:Vec<u8>}
    let entries:Vec<_>=source.rows.iter().collect();
    let chunks:Vec<Encoded>=entries.par_chunks(1<<16).map(|entries|->Result<_,String>{
        let mut chunk=Encoded{index:vec![],payload:vec![]};
        for &(key,regrets) in entries{
            let p=strategy(regrets)?;let mode=p.mode();
            if mode==0{continue;}
            let selected=if mode==1{p.sigma[..p.n].iter().position(|&x|x==1.).unwrap()as u64}else{0};
            let meta=p.n as u64|(mode<<8)|((p.positive as u64)<<10)|(selected<<11)
                |(if mode==2{(chunk.payload.len()as u64)<<OFFSET_SHIFT}else{0});
            chunk.index.push((*key,meta));
            if mode==2{for &x in &p.sigma[..p.n]{chunk.payload.extend_from_slice(&x.to_bits().to_le_bytes());}}
        }Ok(chunk)
    }).collect::<Result<_,_>>()?;
    drop(entries); // Do not retain the reference vector while allocating output.
    let rows=chunks.iter().map(|c|c.index.len()as u64).sum();
    let payload_bytes=chunks.iter().try_fold(0u64,|n,c|n.checked_add(c.payload.len()as u64)
        .ok_or("snapshot payload offset limit"))?;
    if payload_bytes>=(1u64<<(64-OFFSET_SHIFT)){return Err("snapshot payload offset limit".into());}
    let header=Header{format:FORMAT.into(),boundary:source.boundary,profile:source.profile.clone(),
        source_fingerprint:source.fingerprint.clone(),rows,total_source_rows:source.rows.len()as u64,
        omitted_uniform:source.rows.len()as u64-rows,payload_bytes};
    let json=serde_json::to_vec(&header).map_err(|e|e.to_string())?;
    if json.len()>MAX_METADATA{return Err("snapshot metadata size limit".into());}
    let mut w=BufWriter::with_capacity(64*1024,Hashed{out,hash:ring::digest::Context::new(&ring::digest::SHA256)});
    (||->io::Result<()>{
        w.write_all(MAGIC)?;w.write_all(&(json.len()as u32).to_le_bytes())?;w.write_all(&json)?;
        let mut base=0u64;
        for chunk in &chunks {
            for &(key,meta) in &chunk.index {
                let meta=if (meta>>8)&3==2 {meta+(base<<OFFSET_SHIFT)}else{meta};
                w.write_all(&key.to_le_bytes())?;w.write_all(&meta.to_le_bytes())?;
            }
            base+=chunk.payload.len()as u64;
        }
        for chunk in &chunks{w.write_all(&chunk.payload)?;}
        w.flush()
    })().map_err(|e|e.to_string())?;
    let mut w=w.into_inner().map_err(|e|e.to_string())?;
    let digest=w.hash.finish();w.out.write_all(digest.as_ref()).map_err(|e|e.to_string())
}

// Retained old three-pass encoder as fallback and independent exact reference.
fn write_snapshot_serial_reference(source: &FrozenPolicy, out: impl Write) -> Result<(), String> {
    source.profile.validate()?;
    let mut payload_bytes = 0u64;
    let mut rows = 0u64;
    for regrets in source.rows.values() {
        let p = strategy(regrets)?;
        if p.mode() != 0 {
            rows += 1;
        }
        if p.mode() == 2 {
            payload_bytes += 4 * p.n as u64;
        }
    }
    if payload_bytes >= (1u64 << (64 - OFFSET_SHIFT)) {
        return Err("snapshot payload offset limit".into());
    }
    let header = Header {
        format: FORMAT.into(),
        boundary: source.boundary,
        profile: source.profile.clone(),
        source_fingerprint: source.fingerprint.clone(),
        rows,
        total_source_rows: source.rows.len() as u64,
        omitted_uniform: source.rows.len() as u64 - rows,
        payload_bytes,
    };
    let json = serde_json::to_vec(&header).map_err(|e| e.to_string())?;
    if json.len() > MAX_METADATA {
        return Err("snapshot metadata size limit".into());
    }
    let sink = Hashed {
        out,
        hash: ring::digest::Context::new(&ring::digest::SHA256),
    };
    // Hash exactly the same stream in blocks instead of millions of tiny calls.
    let mut w=BufWriter::with_capacity(64*1024,sink);
    let write_result = (|| -> io::Result<()> {
        w.write_all(MAGIC)?;
        w.write_all(&(json.len() as u32).to_le_bytes())?;
        w.write_all(&json)?;
        let mut offset = 0u64;
        for (&key, regrets) in &source.rows {
            let p = strategy(regrets).map_err(io::Error::other)?;
            let mode = p.mode();
            if mode == 0 {
                continue;
            }
            let selected = if mode == 1 {
                p.sigma[..p.n].iter().position(|&x| x == 1.).unwrap() as u64
            } else {
                0
            };
            let meta = p.n as u64
                | (mode << 8)
                | ((p.positive as u64) << 10)
                | (selected << 11)
                | (if mode == 2 { offset << OFFSET_SHIFT } else { 0 });
            w.write_all(&key.to_le_bytes())?;
            w.write_all(&meta.to_le_bytes())?;
            if mode == 2 {
                offset += 4 * p.n as u64;
            }
        }
        for regrets in source.rows.values() {
            let p = strategy(regrets).map_err(io::Error::other)?;
            if p.mode() == 2 {
                for &x in &p.sigma[..p.n] {
                    w.write_all(&x.to_bits().to_le_bytes())?;
                }
            }
        }
        Ok(())
    })();
    write_result.map_err(|e| e.to_string())?;
    w.flush().map_err(|e|e.to_string())?;
    let mut w=w.into_inner().map_err(|e|e.to_string())?;
    let digest = w.hash.finish();
    w.out.write_all(digest.as_ref()).map_err(|e| e.to_string())
}
/// Immutable atomic publication. The compact file has a fixed 16-byte sorted
/// index per present row and f32 payload only for mixed policies.
pub fn save_snapshot_new(path: &Path, source: &FrozenPolicy) -> Result<SnapshotMetadata, String> {
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_file_name(format!(
        ".zoom8-lazy-{}-{}.part",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| e.to_string())?;
    let result = (|| -> Result<(), String> {
        let mut w = BufWriter::new(&mut f);
        write_snapshot(source, &mut w)?;
        w.flush().map_err(|e| e.to_string())?;
        drop(w);
        f.sync_all().map_err(|e| e.to_string())
    })();
    drop(f);
    let result = result.and_then(|_| fs::hard_link(&tmp, path).map_err(|e| e.to_string()));
    let _ = fs::remove_file(&tmp);
    result?;
    let mut r = BufReader::new(File::open(path).map_err(|e| e.to_string())?);
    let mut digest = ring::digest::Context::new(&ring::digest::SHA256);
    let mut buf = [0; 65536];
    loop {
        let n = r.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        digest.update(&buf[..n]);
    }
    let rows = source
        .rows
        .values()
        .filter(|r| strategy(r).expect("validated policy").mode() != 0)
        .count() as u64;
    Ok(SnapshotMetadata {
        boundary: source.boundary,
        profile: source.profile.clone(),
        source_fingerprint: source.fingerprint.clone(),
        rows,
        total_source_rows: source.rows.len() as u64,
        omitted_uniform: source.rows.len() as u64 - rows,
        file_bytes: r.get_ref().metadata().map_err(|e| e.to_string())?.len(),
        identity_format: None,
        sha256: hex(digest.finish().as_ref()),
    })
}
impl Snapshot {
    fn load(path: &Path, max_bytes: u64) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| e.to_string())?;
        let size = f.metadata().map_err(|e| e.to_string())?.len();
        if size < 44 || size > max_bytes || size > usize::MAX as u64 {
            return Err("snapshot byte budget or truncated file".into());
        }
        let mut bytes = vec![0; size as usize];
        f.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        Self::from_bytes(bytes,max_bytes)
    }
    fn from_bytes(bytes:Vec<u8>,max_bytes:u64)->Result<Self,String>{
        if bytes.len()<44||bytes.len()as u64>max_bytes{return Err("snapshot byte budget or truncated file".into());}
        let body = bytes.len() - 32;
        let digest = ring::digest::digest(&ring::digest::SHA256, &bytes[..body]);
        if digest.as_ref() != &bytes[body..] || &bytes[..8] != MAGIC {
            return Err("snapshot checksum or magic mismatch".into());
        }
        let len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        if len > MAX_METADATA || len > body - 12 {
            return Err("snapshot metadata length bound".into());
        }
        let header: Header =
            serde_json::from_slice(&bytes[12..12 + len]).map_err(|e| e.to_string())?;
        header.profile.validate()?;
        if header.format != FORMAT
            || header.source_fingerprint.len() != 64
            || !header
                .source_fingerprint
                .bytes()
                .all(|x| x.is_ascii_hexdigit())
        {
            return Err("snapshot format or source identity".into());
        }
        if header.rows.checked_add(header.omitted_uniform) != Some(header.total_source_rows) {
            return Err("snapshot source row counts mismatch".into());
        }
        let index_start = 12 + len;
        let payload_start = (header
            .rows
            .checked_mul(16)
            .and_then(|x| x.checked_add(index_start as u64)))
        .ok_or("snapshot index overflow")?;
        if payload_start.checked_add(header.payload_bytes) != Some(body as u64) {
            return Err("snapshot index or payload length bound".into());
        }
        let snapshot = Self {
            bytes,
            header,
            index_start,
            payload_start: payload_start as usize,
        };
        let mut previous = None;
        let mut expected_offset = 0u64;
        for i in 0..snapshot.header.rows as usize {
            let (key, meta) = snapshot.entry(i);
            if previous.is_some_and(|old| key <= old) {
                return Err("snapshot duplicate or unsorted key".into());
            }
            previous = Some(key);
            let p = snapshot.decode(meta)?;
            if p.mode() == 2 {
                let offset = meta >> OFFSET_SHIFT;
                if offset != expected_offset {
                    return Err("snapshot noncanonical mixed offset".into());
                }
                expected_offset += p.n as u64 * 4;
            }
        }
        if expected_offset != snapshot.header.payload_bytes {
            return Err("snapshot unused payload".into());
        }
        Ok(snapshot)
    }
    fn entry(&self, i: usize) -> (u64, u64) {
        let start = self.index_start + i * 16;
        (
            u64::from_le_bytes(self.bytes[start..start + 8].try_into().unwrap()),
            u64::from_le_bytes(self.bytes[start + 8..start + 16].try_into().unwrap()),
        )
    }
    fn decode(&self, meta: u64) -> Result<Policy, String> {
        let n = (meta & 255) as usize;
        let mode = (meta >> 8) & 3;
        let positive = (meta >> 10) & 1 == 1;
        let selected = ((meta >> 11) & 255) as usize;
        let offset = meta >> OFFSET_SHIFT;
        if !(1..=MAX_ACTIONS).contains(&n)
            || mode == 0
            || mode == 3
            || (!positive && mode != 0)
            || (mode != 1 && selected != 0)
            || (mode != 2 && offset != 0)
        {
            return Err("snapshot row mode or action shape".into());
        }
        let mut p = Policy {
            sigma: [0.; MAX_ACTIONS],
            n,
            positive,
            present: true,
        };
        match mode {
            0 => p.sigma[..n].fill(1. / n as f32),
            1 => {
                if selected >= n {
                    return Err("snapshot onehot action bound".into());
                }
                p.sigma[selected] = 1.;
            }
            2 => {
                let end = offset
                    .checked_add(n as u64 * 4)
                    .ok_or("snapshot payload overflow")?;
                if end > self.header.payload_bytes {
                    return Err("snapshot mixed payload bound".into());
                }
                for (i, x) in p.sigma[..n].iter_mut().enumerate() {
                    let start = self.payload_start + offset as usize + i * 4;
                    *x = f32::from_bits(u32::from_le_bytes(
                        self.bytes[start..start + 4].try_into().unwrap(),
                    ));
                }
                let sum: f64 = p.sigma[..n].iter().map(|&x| x as f64).sum();
                if p.sigma[..n]
                    .iter()
                    .any(|x| !x.is_finite() || *x < 0. || *x > 1.)
                    || (sum - 1.).abs() > 1e-6
                    || p.mode() != 2
                {
                    return Err("snapshot invalid mixed probabilities".into());
                }
            }
            _ => unreachable!(),
        }
        Ok(p)
    }
    fn policy(&self, key: u64, n: usize) -> Result<Policy, String> {
        let mut low = 0usize;
        let mut high = self.header.rows as usize;
        while low < high {
            let mid = low + (high - low) / 2;
            let (k, meta) = self.entry(mid);
            if k < key {
                low = mid + 1;
            } else if k > key {
                high = mid;
            } else {
                let p = self.decode(meta)?;
                if p.n != n {
                    return Err("lazy snapshot query menu mismatch".into());
                }
                return Ok(p);
            }
        }
        let mut p = Policy {
            sigma: [0.; MAX_ACTIONS],
            n,
            positive: false,
            present: false,
        };
        p.sigma[..n].fill(1. / n as f32);
        Ok(p)
    }
}
impl LazyAverage {
    /// Loads contiguous equally weighted completed boundaries. max_bytes bounds
    /// the sum of file buffers; indexes stay inside those buffers without maps.
    pub fn load(paths: &[PathBuf], expected: &Profile, max_bytes: u64) -> Result<Self, String> {
        expected.validate()?;
        if paths.is_empty() {
            return Err("at least one frozen snapshot required".into());
        }
        let mut remaining = max_bytes;
        let mut snapshots = Vec::new();
        for (i, path) in paths.iter().enumerate() {
            let s = Snapshot::load(path, remaining)?;
            let boundary = (i as u64)
                .checked_mul(expected.interval)
                .and_then(|x| x.checked_add(expected.first_boundary))
                .ok_or("lazy boundary overflow")?;
            if s.header.profile != *expected || s.header.boundary != boundary {
                return Err("lazy snapshot profile or boundary mismatch".into());
            }
            remaining = remaining
                .checked_sub(s.bytes.len() as u64)
                .ok_or("lazy byte budget")?;
            snapshots.push(s);
        }
        Ok(Self {
            profile: expected.clone(),
            snapshots,
            archive:None,
            disk_archive:None,
        })
    }
    pub fn load_archive(path:&Path,expected:&Profile,max_bytes:u64,frames:usize)->Result<Self,String>{
        let a=temporal::Archive::load(path,expected,max_bytes)?;
        Self::from_archive(a,expected,frames)
    }
    pub fn from_archive(a:temporal::Archive,expected:&Profile,frames:usize)->Result<Self,String>{
        if !a.matches_profile(expected)||frames==0||frames>a.frame_count(){return Err("archive prefix/profile bound".into());}
        a.verify_prefix(frames)?;
        if a.first_frame()!=0{return Err("single archive must begin at frame0".into())}
        Ok(Self{profile:expected.clone(),snapshots:vec![],archive:Some((a,frames)),disk_archive:None})
    }
    pub fn load_segmented(path:&Path,digest:&str,expected:&Profile,cache_bytes:usize,frames:usize)->Result<Self,String>{
        let a=disk_history::Reader::open(path,digest,expected,cache_bytes)?;
        if frames==0||frames>a.frame_count(){return Err("disk history prefix bound".into())}
        Ok(Self{profile:expected.clone(),snapshots:vec![],archive:None,disk_archive:Some((a,frames))})
    }
    pub fn history_cache_stats(&self)->Option<disk_history::CacheStats>{self.disk_archive.as_ref().map(|(a,_)|a.cache_stats())}
    pub fn history_dependencies(&self)->Vec<(PathBuf,String)>{self.disk_archive.as_ref().map_or(vec![],|(a,_)|a.dependencies())}
    pub fn load_bound_history(path:&Path,digest:&str,format:&str,expected:&Profile,hashes:&[String],legacy_budget:u64,cache_bytes:usize)->Result<Self,String>{
        if hashes.is_empty(){return Err("history requires snapshot lineage".into())}
        if format==disk_history::FORMAT{
            let a=disk_history::Reader::open(path,digest,expected,cache_bytes)?;
            if a.frame_count()<hashes.len(){return Err("history prefix count".into())}
            for(i,hash)in hashes.iter().enumerate(){if a.frame_sha(i)!=Some(hash.as_str()){return Err("disk history source hash mismatch".into())}}
            Ok(Self{profile:expected.clone(),snapshots:vec![],archive:None,disk_archive:Some((a,hashes.len()))})
        }else if format=="zoom8-lossless-temporal-f32-v1"{
            if disk_history::sha_file(path)?!=digest{return Err("legacy history digest mismatch".into())}
            let a=temporal::Archive::load(path,expected,legacy_budget)?;
            for(i,hash)in hashes.iter().enumerate(){if a.frame_sha(i)!=Some(hash.as_str()){return Err("legacy history source hash mismatch".into())}}
            Self::from_archive(a,expected,hashes.len())
        }else{Err("unknown history storage format".into())}
    }
    pub fn query(&self, history: &[usize], hero: usize, bucket: u8) -> Result<LazyQuery, String> {
        self.query_frames(history, hero, bucket, usize::MAX, None)
    }

    pub fn stage_midpoint_frames(&mut self, limit: usize, bytes: u64) -> Result<u64, String> {
        if limit == 0 { return Err("empty frame budget".into()); }
        let Some((archive, frames)) = &mut self.disk_archive else { return Ok(0) };
        let used = (*frames).min(limit);
        let selected = (0..used).map(|i| Self::midpoint(i, *frames, used)).collect::<Vec<_>>();
        archive.stage(&selected, bytes)
    }
    fn midpoint(i: usize, frames: usize, used: usize) -> usize {
        ((2 * i as u128 + 1) * frames as u128 / (2 * used as u128)) as usize
    }
    /// Equally spaced midpoint frames for an approximate action likelihood in online search.
    /// Exact policy decisions request every frame. Stop before a partial average can escape.
    pub fn query_frames(&self, history: &[usize], hero: usize, bucket: u8, limit: usize,
        deadline: Option<std::time::Instant>) -> Result<LazyQuery,String> {
        if limit == 0 { return Err("empty frame budget".into()); }
        if hero >= 8 || bucket >= 169 {
            return Err("lazy hero or preflop class out of bounds".into());
        }
        let mut state = State::new(&self.profile.game);
        let mut hist = HistKey::new();
        let mut menu = ActionList::new();
        let mut own_steps = Vec::new();
        for &index in history {
            if state.is_terminal() || state.street() != Street::Preflop {
                return Err("lazy history leaves preflop".into());
            }
            abstract_actions(&state, &self.profile.sizing, &mut menu);
            if index >= menu.len() {
                return Err("lazy illegal public action index".into());
            }
            if state.to_act() == Some(hero) {
                own_steps.push((
                    infoset_key(hist.key(), u32::from(bucket)),
                    menu.len(),
                    index,
                ));
            }
            state.apply(menu.get(index));
            hist = hist.pushed(index);
        }
        if state.is_terminal() || state.street() != Street::Preflop || state.to_act() != Some(hero)
        {
            return Err("lazy query requires current preflop hero decision".into());
        }
        abstract_actions(&state, &self.profile.sizing, &mut menu);
        let n = menu.len();
        if n == 0 {
            return Err("lazy empty legal menu".into());
        }
        let key = infoset_key(hist.key(), u32::from(bucket));
        let frames=self.disk_archive.as_ref().map(|(_,n)|*n).unwrap_or_else(||self.archive.as_ref().map_or(self.snapshots.len(),|(_,n)|*n));
        let mut q = LazyQuery {
            probabilities: vec![0.; n],
            status: "low_support".into(),
            own_reach_sum: 0.,
            snapshots: frames,
            current_rows: 0,
            positive_current_snapshots: 0,
            nonuniform_current_snapshots: 0,
            informed_weight_sum: 0.,
        };
        let used=frames.min(limit);
        q.snapshots=used;
        for i in 0..used {
            if i%8==0 && deadline.is_some_and(|t|std::time::Instant::now()>=t){return Err("decision deadline".into());}
            let frame = Self::midpoint(i, frames, used);
            let policy=|key,n|if let Some((a,_))=&self.disk_archive{a.policy(frame,key,n)}else{match &self.archive{Some((a,_))=>a.policy(frame,key,n),None=>self.snapshots[frame].policy(key,n)}};
            let mut reach = 1.;
            for &(key, n, index) in &own_steps {
                reach *= policy(key, n)?.sigma[index] as f64;
            }
            let p = policy(key, n)?;
            q.current_rows += usize::from(p.present);
            if reach > 0. && p.positive {
                q.positive_current_snapshots += 1;
                q.informed_weight_sum += reach;
                if p.nonuniform() {
                    q.nonuniform_current_snapshots += 1;
                }
            }
            q.own_reach_sum += reach;
            for (out, &sigma) in q.probabilities.iter_mut().zip(&p.sigma[..n]) {
                *out += reach * sigma as f64;
            }
        }
        if q.own_reach_sum > 0. {
            for x in &mut q.probabilities {
                *x /= q.own_reach_sum;
            }
            if q.positive_current_snapshots > 0 {
                q.status = "informed".into();
            }
        } else {
            q.probabilities.fill((1f32 / n as f32) as f64);
        }
        Ok(q)
    }
}
#[cfg(test)]
#[path = "lazy_average_tests.rs"]
mod tests;
