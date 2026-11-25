//! Binary v1: magic, bounded JSON metadata, ordered exact packed rows, SHA256 footer.
//! Checksum is verified in a streaming pass before allocating any decoded rows.
use super::{Counts, Data, FORMAT};
use crate::{count_row::CountRow, Profile};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{self, BufReader, Read, Seek, Write},
    path::Path,
};
const MAGIC: &[u8; 8] = b"Z8AVG001";
const MAX_BLOCK: u64 = 16 * 1024 * 1024;
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    format: String,
    profile: Profile,
    snapshots: Vec<(u64, String)>,
}
struct Hashed<W> {
    out: W,
    hash: ring::digest::Context,
}
impl<W: Write> Write for Hashed<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let n = self.out.write(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.out.flush()
    }
}
struct HashedRead<R> {
    inner: R,
    hash: ring::digest::Context,
}
impl<R: Read> Read for HashedRead<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(bytes)?;
        self.hash.update(&bytes[..n]);
        Ok(n)
    }
}
pub(super) fn write(data: &Data, out: impl Write) -> io::Result<()> {
    let mut w = Hashed {
        out,
        hash: ring::digest::Context::new(&ring::digest::SHA256),
    };
    w.write_all(MAGIC)?;
    let meta = serde_json::to_vec(&Metadata {
        format: FORMAT.into(),
        profile: data.profile.clone(),
        snapshots: data.snapshots.clone(),
    })?;
    if meta.len() as u64 > MAX_BLOCK {
        return Err(io::Error::other("metadata limit"));
    }
    w.write_all(&(meta.len() as u32).to_le_bytes())?;
    w.write_all(&meta)?;
    w.write_all(&(data.counts.len() as u64).to_le_bytes())?;
    for (key, row) in &data.counts {
        if row.packed().len() as u64 > MAX_BLOCK {
            return Err(io::Error::other("row limit"));
        }
        w.write_all(&key.to_le_bytes())?;
        w.write_all(&(row.packed().len() as u32).to_le_bytes())?;
        w.write_all(row.packed())?;
    }
    let digest = w.hash.finish();
    w.out.write_all(digest.as_ref())
}
fn take(r: &mut impl Read, remaining: &mut u64, n: usize) -> Result<Vec<u8>, String> {
    if n as u64 > *remaining || n as u64 > MAX_BLOCK {
        return Err("binary length exceeds remaining bytes or bound".into());
    }
    let mut bytes = vec![0; n];
    r.read_exact(&mut bytes).map_err(|e| e.to_string())?;
    *remaining -= n as u64;
    Ok(bytes)
}
pub(super) fn read(path: &Path) -> Result<Data, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    if size < 8 + 4 + 8 + 32 {
        return Err("truncated binary overlay".into());
    }
    let mut r = BufReader::new(file);
    let mut hash = ring::digest::Context::new(&ring::digest::SHA256);
    let mut remaining = size - 32;
    let mut buf = [0; 65536];
    while remaining > 0 {
        let n = (remaining as usize).min(buf.len());
        r.read_exact(&mut buf[..n]).map_err(|e| e.to_string())?;
        hash.update(&buf[..n]);
        remaining -= n as u64;
    }
    let mut digest = [0; 32];
    r.read_exact(&mut digest).map_err(|e| e.to_string())?;
    if digest.as_slice() != hash.finish().as_ref() {
        return Err("binary overlay checksum mismatch".into());
    }
    r.rewind().map_err(|e| e.to_string())?;
    let mut r = HashedRead {
        inner: r,
        hash: ring::digest::Context::new(&ring::digest::SHA256),
    };
    let mut remaining = size - 32;
    if take(&mut r, &mut remaining, 8)? != MAGIC {
        return Err("binary overlay magic mismatch".into());
    }
    let n = u32::from_le_bytes(take(&mut r, &mut remaining, 4)?.try_into().unwrap()) as usize;
    let meta: Metadata =
        serde_json::from_slice(&take(&mut r, &mut remaining, n)?).map_err(|e| e.to_string())?;
    let rows = u64::from_le_bytes(take(&mut r, &mut remaining, 8)?.try_into().unwrap());
    if rows > remaining / 22 {
        return Err("binary overlay row count bound".into());
    }
    let mut counts = Counts::new();
    for _ in 0..rows {
        let key = u64::from_le_bytes(take(&mut r, &mut remaining, 8)?.try_into().unwrap());
        let n = u32::from_le_bytes(take(&mut r, &mut remaining, 4)?.try_into().unwrap()) as usize;
        let row = CountRow::from_packed(take(&mut r, &mut remaining, n)?)?;
        if counts.insert(key, row).is_some() {
            return Err("duplicate overlay key".into());
        }
    }
    if remaining != 0 {
        return Err("trailing binary overlay bytes".into());
    }
    let mut footer = [0; 32];
    r.inner.read_exact(&mut footer).map_err(|e| e.to_string())?;
    if footer != digest || r.hash.finish().as_ref() != footer.as_slice() {
        return Err("binary overlay changed during recovery".into());
    }
    Ok(Data {
        format: meta.format,
        profile: meta.profile,
        snapshots: meta.snapshots,
        counts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use zoom8_mccfr::game::{BetSizing, GameConfig};
    fn checksum(bytes: &mut Vec<u8>) {
        bytes.truncate(bytes.len() - 32);
        let hash = ring::digest::digest(&ring::digest::SHA256, bytes);
        bytes.extend_from_slice(hash.as_ref());
    }
    #[test]
    fn checksummed_duplicate_rows_and_oversized_lengths_are_rejected() {
        let p = Profile::initial(GameConfig::default(), BetSizing::default(), 11).unwrap();
        let mut data = Data {
            format: FORMAT.into(),
            profile: p,
            snapshots: vec![],
            counts: Counts::new(),
        };
        data.counts.insert(123, CountRow::new(&[1], 2, vec![3, 4]));
        let mut good = Vec::new();
        write(&data, &mut good).unwrap();
        let meta_len = u32::from_le_bytes(good[8..12].try_into().unwrap()) as usize;
        let count_offset = 12 + meta_len;
        let row_offset = count_offset + 8;
        let path =
            std::env::temp_dir().join(format!("zoom8-codec-invalid-{}.bin", std::process::id()));
        let mut duplicate = good[..good.len() - 32].to_vec();
        duplicate[count_offset..count_offset + 8].copy_from_slice(&2u64.to_le_bytes());
        duplicate.extend_from_slice(&good[row_offset..good.len() - 32]);
        duplicate.extend_from_slice(&[0; 32]);
        checksum(&mut duplicate);
        fs_write(&path, &duplicate);
        assert!(read(&path).unwrap_err().contains("duplicate"));
        for offset in [8, row_offset + 8] {
            let mut bad = good.clone();
            bad[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            checksum(&mut bad);
            fs_write(&path, &bad);
            assert!(read(&path).is_err());
        }
        let mut count = good.clone();
        count[count_offset..count_offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        checksum(&mut count);
        fs_write(&path, &count);
        assert!(read(&path).is_err());
        let mut trailing = good.clone();
        trailing.insert(trailing.len() - 32, 0);
        checksum(&mut trailing);
        fs_write(&path, &trailing);
        assert!(read(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }
    fn fs_write(path: &Path, bytes: &[u8]) {
        std::fs::write(path, bytes).unwrap();
    }
}
