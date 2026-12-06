//! The pilot keeps the frozen stats as its baseline and records exact XOR blocks.
use std::fs::{File, OpenOptions};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use zlib_rs::{compress_slice, decompress_slice, DeflateConfig, InflateConfig, ReturnCode};

const BLOCK: usize = 65536;
const MAGIC: &[u8; 8] = b"Z8PZIP01";

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid pilot compressed block")
}

fn xor_base(data: &mut [u8], base: &mut Option<BufReader<File>>, buf: &mut [u8]) -> io::Result<()> {
    if let Some(source) = base {
        let mut n = 0;
        while n < data.len() {
            let read = source.read(&mut buf[n..data.len()])?;
            if read == 0 {
                break;
            }
            n += read;
        }
        for (v, b) in data[..n].iter_mut().zip(&buf[..n]) {
            *v ^= b;
        }
    }
    Ok(())
}

pub fn transform(source: &Path, target: &Path, base: Option<&Path>, pack: bool) -> io::Result<()> {
    let source = File::open(source)?;
    let bytes = source.metadata()?.len();
    let mut r = BufReader::new(source);
    let mut w = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(target)?,
    );
    let mut base = base.map(File::open).transpose()?.map(BufReader::new);
    let mut size_buf = [0u8; 8];
    let mut remaining = if pack {
        w.write_all(MAGIC)?;
        w.write_all(&bytes.to_le_bytes())?;
        bytes
    } else {
        r.read_exact(&mut size_buf)?;
        if &size_buf != MAGIC {
            return Err(invalid());
        }
        r.read_exact(&mut size_buf)?;
        u64::from_le_bytes(size_buf)
    };
    if remaining > (1 << 33) {
        return Err(invalid());
    }
    let mut block = vec![0; BLOCK];
    let mut aux = vec![0; BLOCK + 512];
    let mut base_buf = vec![0; BLOCK];
    while remaining > 0 {
        let n = remaining.min(BLOCK as u64) as usize;
        let b = &mut block[..n];
        if pack {
            r.read_exact(b)?;
            xor_base(b, &mut base, &mut base_buf)?;
            if b.iter().all(|&x| x == 0) {
                w.write_all(&0u32.to_le_bytes())?;
            } else {
                let (encoded, rc) = compress_slice(&mut aux, b, DeflateConfig::new(1));
                if rc != ReturnCode::Ok {
                    return Err(invalid());
                }
                let stored = if encoded.len() < n { encoded } else { b };
                w.write_all(&(stored.len() as u32).to_le_bytes())?;
                w.write_all(stored)?;
            }
        } else {
            let mut len_buf = [0; 4];
            r.read_exact(&mut len_buf)?;
            let len = u32::from_le_bytes(len_buf) as usize;
            if len == 0 {
                b.fill(0);
            } else if len == n {
                r.read_exact(b)?;
            } else if len < n {
                r.read_exact(&mut aux[..len])?;
                let (decoded, rc) = decompress_slice(b, &aux[..len], InflateConfig::default());
                if rc != ReturnCode::Ok || decoded.len() != n {
                    return Err(invalid());
                }
            } else {
                return Err(invalid());
            }
            xor_base(b, &mut base, &mut base_buf)?;
            w.write_all(b)?;
        }
        remaining -= n as u64;
    }
    if r.read(&mut [0u8])? != 0 {
        return Err(invalid());
    }
    w.flush()?;
    w.get_ref().sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn xor_codec_restores_new_tail_one_modified_byte_and_zero_block() {
        let dir = std::env::temp_dir().join(format!("v7-pilot-codec-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let base = dir.join("base");
        let mut data = vec![177; 2 * BLOCK];
        std::fs::write(&base, &data).unwrap();
        data[BLOCK + 29] = 66;
        data.extend([200, 0, 87]);
        let source = dir.join("source");
        std::fs::write(&source, &data).unwrap();
        for (i, base) in [None, Some(base.as_path())].into_iter().enumerate() {
            let saved = dir.join(format!("packed{i}"));
            let restored = dir.join(format!("restored{i}"));
            transform(&source, &saved, base, true).unwrap();
            transform(&saved, &restored, base, false).unwrap();
            assert_eq!(std::fs::read(&restored).unwrap(), data);
            for f in [saved, restored] {
                std::fs::remove_file(f).unwrap();
            }
        }
        for f in [source, base] {
            std::fs::remove_file(f).unwrap();
        }
        std::fs::remove_dir(dir).unwrap();
    }
}
