fn covered(ranges: &[(u64, u64)], start: u64, len: u64) -> bool {
    let Some(end) = start.checked_add(len) else {
        return false;
    };
    let mut cursor = start;
    for &(a, b) in ranges {
        if a > cursor {
            break;
        }
        if b > cursor {
            cursor = b;
        }
        if cursor >= end {
            return true;
        }
    }
    len == 0
}
fn validate_distribution(q: &[u8], n: usize) -> io::Result<()> {
    if n == 0 || q.len() != n {
        return Err(bad("action_count_mismatch"));
    }
    if q.iter().map(|&x| x as usize).sum::<usize>() != 255 {
        return Err(bad("invalid_probability_sum"));
    }
    Ok(())
}
struct Guard {
    file: File,
    ranges: Vec<(u64, u64)>,
}
impl Guard {
    fn read(&mut self, off: u64, len: u64) -> io::Result<Vec<u8>> {
        if !covered(&self.ranges, off, len) {
            return Err(bad(format!("unhydrated_range:{off}:{}", off + len)));
        }
        let mut bytes = vec![0u8; usize::try_from(len).map_err(|_| bad("range too large"))?];
        self.file.seek(SeekFrom::Start(off))?;
        self.file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
    fn u64(&mut self, off: u64) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.read(off, 8)?.try_into().unwrap()))
    }
}
struct Proof {
    index: Option<usize>,
    q: Vec<u8>,
    offsets: Value,
}
fn prove(path: &Path, ranges: &[(u64, u64)], key: u64) -> io::Result<Proof> {
    let mut g = Guard {
        file: File::open(path)?,
        ranges: ranges.to_vec(),
    };
    let h = g.read(0, 4096)?;
    if &h[..8] != b"PLCP1\0\0\0" {
        return Err(bad("bad PLCP1 header"));
    }
    let u = |i: usize| u64::from_le_bytes(h[i * 8..i * 8 + 8].try_into().unwrap());
    let n = u(1);
    let d = u(2);
    let off = [u(4), u(5), u(6), u(7), u(8)];
    let size = g.file.metadata()?.len();
    if d == 0 || d >= 40 || u(14) != size || off.iter().any(|x| x % 4096 != 0) {
        return Err(bad("invalid header"));
    }
    let b = key >> (64 - d);
    let lo = g.u64(off[0] + b * 8)?;
    let hi = g.u64(off[0] + (b + 1) * 8)?;
    if lo > hi || hi > n || (hi - lo) > 1_000_000 {
        return Err(bad("invalid directory interval"));
    }
    // Cover the ENTIRE candidate span: std binary_search uses branch-independent probes.
    let keys = g.read(off[1] + lo * 8, (hi - lo) * 8)?;
    let vals: Vec<u64> = keys
        .chunks_exact(8)
        .map(|x| u64::from_le_bytes(x.try_into().unwrap()))
        .collect();
    let Ok(local) = vals.binary_search(&key) else {
        return Ok(Proof {
            index: None,
            q: vec![],
            offsets: json!({"directory":off[0]+b*8,"key_start":off[1]+lo*8,"key_end":off[1]+hi*8}),
        });
    };
    let index = lo + local as u64;
    let block = index / 64;
    let na = g.read(off[2] + block * 64, index - block * 64 + 1)?;
    let base = g.u64(off[3] + block * 8)?;
    let rel = base + na[..na.len() - 1].iter().map(|&x| x as u64).sum::<u64>();
    let len = *na.last().unwrap() as u64;
    if len == 0 || len > 24 || rel + len > u(3) {
        return Err(bad("invalid policy entry"));
    }
    let q = g.read(off[4] + rel, len)?;
    Ok(Proof {
        index: Some(index as usize),
        q,
        offsets: json!({"directory":off[0]+b*8,"key_start":off[1]+lo*8,"key_end":off[1]+hi*8,"key":off[1]+index*8,"na_start":off[2]+block*64,"na_end":off[2]+index+1,"base":off[3]+block*8,"blob_start":off[4]+rel,"blob_end":off[4]+rel+len}),
    })
}
