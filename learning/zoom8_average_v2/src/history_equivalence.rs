//! Read-only audit of every normalized policy row from one actual training stream.
use super::*;

#[derive(Clone, Debug)]
pub struct FrameProof {
    pub boundary: u64,
    pub rows: u64,
    pub sha256: String,
}

/// Hash the same sorted (key, menu length, f32 probabilities) stream independently of
/// either container or its row dictionary. Both readers omit uniform rows by contract.
struct PolicyDigest {
    hash: ring::digest::Context,
    buffer: Vec<u8>,
    rows: u64,
}
impl PolicyDigest {
    fn new() -> Self {
        let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
        hash.update(b"zoom8-sorted-nonuniform-policy-f32-v1");
        Self { hash, buffer: Vec::with_capacity(64 * 1024), rows: 0 }
    }
    fn add(&mut self, key: u64, probabilities: &[f32]) {
        self.buffer.extend(key.to_le_bytes());
        self.buffer.push(probabilities.len() as u8);
        for p in probabilities { self.buffer.extend(p.to_bits().to_le_bytes()); }
        self.rows += 1;
        if self.buffer.len() >= 64 * 1024 {
            self.hash.update(&self.buffer);
            self.buffer.clear();
        }
    }
    fn finish(mut self, boundary: u64) -> FrameProof {
        self.hash.update(&self.buffer);
        FrameProof { boundary, rows: self.rows, sha256: hex(self.hash.finish().as_ref()) }
    }
}

pub fn reference(source: &FrozenPolicy) -> Result<FrameProof, String> {
    let mut bytes = Vec::new();
    write_snapshot(source, &mut bytes)?;
    let snapshot = Snapshot::from_bytes(bytes, u64::MAX)?;
    let mut digest = PolicyDigest::new();
    for index in 0..snapshot.header.rows as usize {
        let (key, meta) = snapshot.entry(index);
        let policy = snapshot.decode(meta)?;
        digest.add(key, &policy.sigma[..policy.n]);
    }
    Ok(digest.finish(snapshot.header.boundary))
}

fn check_frame(archive: &temporal::Archive, frame: usize, expected: &FrameProof) -> Result<(), String> {
    let mut digest = PolicyDigest::new();
    archive.for_each_policy(frame, |key, values| digest.add(key, values))?;
    let actual = digest.finish(expected.boundary);
    if actual.rows != expected.rows || actual.sha256 != expected.sha256 {
        return Err(format!("persisted policy differs at {}: {} rows {} vs reference {} rows {}",
            expected.boundary, actual.rows, actual.sha256, expected.rows, expected.sha256));
    }
    Ok(())
}

/// The normal checkpoint path has verified this index and its immutable dependencies.
/// Reopen only the segments for newly observed boundaries while the manifest is private.
pub fn verify_generation(index: &Path, profile: &Profile, expected: &[FrameProof]) -> Result<(), String> {
    #[derive(Deserialize)]
    struct Segment { path: PathBuf, bytes: u64, first_frame: usize, frames: usize }
    #[derive(Deserialize)]
    struct Segments { chunks: Vec<Segment> }
    let file = File::open(index).map_err(|e| e.to_string())?;
    let segments: Segments = serde_json::from_reader(BufReader::new(file)).map_err(|e| e.to_string())?;
    let mut next = 0;
    for segment in segments.chunks {
        if next == expected.len() { break; }
        let start = segment.first_frame;
        let end = start.checked_add(segment.frames).ok_or("shadow segment overflow")?;
        let frame_of = |proof: &FrameProof| -> Result<usize,String> {
            let offset = proof.boundary.checked_sub(profile.first_boundary).ok_or("shadow boundary below start")?;
            if profile.interval == 0 || offset % profile.interval != 0 { return Err("shadow boundary alignment".into()); }
            usize::try_from(offset / profile.interval).map_err(|_| "shadow frame overflow".into())
        };
        if frame_of(&expected[next])? >= end { continue; }
        let archive = temporal::Archive::load(&segment.path, profile, segment.bytes)?;
        if archive.first_frame() != start || archive.frame_count() != segment.frames {
            return Err("shadow archive index mismatch".into());
        }
        while let Some(proof) = expected.get(next) {
            let frame = frame_of(proof)?;
            if frame >= end { break; }
            check_frame(&archive, frame.checked_sub(start).ok_or("missing shadow segment")?, proof)?;
            next += 1;
        }
    }
    if next != expected.len() { return Err("unverified incremental frames".into()); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use zoom8_mccfr::game::{BetSizing, GameConfig};

    #[test]
    fn reference_digest_separates_a_changed_action_and_agrees_with_reopened_archive() {
        let profile = Profile::initial(GameConfig::default(), BetSizing::default(), 11).unwrap();
        let mut builder = temporal::Builder::new(profile.clone()).unwrap();
        let file = std::env::temp_dir().join(format!("z8-proof-{}.pack", std::process::id()));
        let mut proofs = vec![];
        for i in 0..2 {
            let rows = [(11, vec![0,0]), (12, vec![1,3]), (13, vec![i,1-i])].into_iter().collect();
            let source = FrozenPolicy::from_rows(&profile, profile.first_boundary + i as u64 * profile.interval, rows).unwrap();
            proofs.push(reference(&source).unwrap());
            builder.push_policy(&source).unwrap();
        }
        builder.save_new(&file).unwrap();
        let archived = temporal::Archive::load(&file, &profile, u64::MAX).unwrap();
        for (i, proof) in proofs.iter().enumerate() {
            assert_eq!(proof.rows, 2);
            check_frame(&archived, i, proof).unwrap();
        }
        let altered = FrameProof { sha256: proofs[1].sha256.clone(), ..proofs[0].clone() };
        assert!(check_frame(&archived, 0, &altered).is_err());
        fs::remove_file(file).unwrap();
    }
}
