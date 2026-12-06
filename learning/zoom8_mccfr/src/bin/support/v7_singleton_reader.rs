//! Read-only policy and visit lookup for the frozen seed-11 checkpoint, preceding the
//! first average snapshot. Raw regrets and the policy exported by V7 are distinct.
#[allow(dead_code)]
#[path = "../../compact_disk_index.rs"]
mod compact_disk_index;

use compact_disk_index::CompactIndex;
use memmap2::Mmap;
use serde_json::Value;
use std::{fs, fs::File, io, path::Path};
use zoom8_mccfr::{snapshot::EXPORT_SCALE, store::infoset_key};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
fn word(bytes: &[u8]) -> u64 {
    u64::from_le_bytes(bytes.try_into().unwrap())
}

struct VisitFlags {
    pages: Vec<Option<usize>>,
}
impl VisitFlags {
    fn parse(bytes: &[u8], iteration: u64, rows: u64, slots: u64) -> io::Result<Self> {
        // V7STAT01: epoch, baseline, and street totals must classify every stored row.
        const HEADER: usize = (1 + 5 + 16) * 8;
        if bytes.len() < HEADER
            || &bytes[..8] != b"V7STAT01"
            || word(&bytes[8..16]) != iteration
            || word(&bytes[16..24]) != 0
            || word(&bytes[24..32]) != 0
            || word(&bytes[32..40]) != rows
            || word(&bytes[40..48]) != slots
            || (0..4)
                .map(|s| word(&bytes[48 + 32 * s..56 + 32 * s]) as u128)
                .sum::<u128>()
                != u128::from(rows)
        {
            return Err(invalid("incomplete epoch or unmatched V7 visit sidecar"));
        }
        let words = usize::try_from(slots.div_ceil(32)).map_err(|_| invalid("offset overflow"))?;
        let mut pages = Vec::with_capacity(words.div_ceil(1024));
        let mut cursor = HEADER;
        for first in (0..words).step_by(1024) {
            let present = bytes
                .get(cursor)
                .ok_or_else(|| invalid("short V7 page header"))?;
            cursor += 1;
            match present {
                0 => pages.push(None),
                1 => {
                    pages.push(Some(cursor));
                    cursor += (words - first).min(1024) * 8;
                }
                _ => return Err(invalid("invalid V7 page marker")),
            }
        }
        if cursor != bytes.len() {
            return Err(invalid("V7 visit sidecar size mismatch"));
        }
        Ok(Self { pages })
    }
    /// Two bits per stable *slot offset*, only the first offset of a row is marked.
    fn at(&self, bytes: &[u8], offset: u64) -> u8 {
        let offset = offset as usize;
        match self.pages[offset / (32 * 1024)] {
            None => 0,
            Some(start) => (bytes[start + (offset / 4) % 8192] >> (2 * (offset % 4))) & 3,
        }
    }
}

pub struct Reader {
    index: CompactIndex,
    arena: Mmap,
    sidecar: Mmap,
    flags: VisitFlags,
}
pub struct RowPolicy {
    pub once: bool,
    pub changed: bool,
    pub offset: u64,
    pub regret: [i32; 8],
    /// All zero denotes an empty average: callers must apply their actual fallback.
    pub weights: [f32; 8],
}

fn map_frozen(file: &Path) -> io::Result<Mmap> {
    // The input is a published immutable generation. No writer is opened by the audit.
    unsafe { Mmap::map(&File::open(file)?) }
}
fn preflop_export(counts: &[i32]) -> [f32; 8] {
    // Match snapshot::export_rows -> scale/round -> Store::strategy.
    let mut weights = [0.0; 8];
    let total: i64 = counts.iter().map(|&c| i64::from(c)).sum();
    if total > 0 {
        for (w, &c) in weights.iter_mut().zip(counts) {
            let p = c as f32 / total as f32;
            *w = ((p * EXPORT_SCALE).round() as i32).max(0) as f32;
        }
        let sum: f32 = weights.iter().sum();
        if sum > 0.0 {
            for w in &mut weights[..counts.len()] {
                *w /= sum;
            }
        }
    }
    weights
}
impl Reader {
    pub fn open(root: &Path) -> io::Result<Self> {
        let state: Value = serde_json::from_reader(File::open(root.join("state.json"))?)?;
        let marker = &state["source_marker"];
        if state["format"] != "v7-bounded-frozen-state-v1"
            || marker["seed"] != 11
            || marker["iteration"] != 2_571_670
            || marker["rules"] != "zoom8-mixed-depth-v7"
            || marker["checkpoint_sha256"]
                != "c11e475b3f0f99e0d3cd9437c2028460fff128b857cd80afd8d99609e1666695"
            || marker["snapshot_count"] != 0
            || !marker["snapshot_sha256"].is_null()
            || root.join("snapshots.sum").try_exists()?
            || fs::read(root.join("preflop-fill.bin"))? != *b"Z8FILL1\0\0\0\0\0\0\0\0\0"
        {
            return Err(invalid(
                "requires original seed-11 checkpoint with zero snapshots and empty fill",
            ));
        }
        let index = CompactIndex::open_with_readers(&root.join("index"), 20)?;
        if marker["infosets"].as_u64() != Some(index.rows())
            || marker["slots"].as_u64() != Some(index.slots())
        {
            return Err(invalid("compact index differs from seed-11 marker"));
        }
        let arena = map_frozen(&root.join("arena.i32"))?;
        if arena.len() as u64 != 4 * index.slots() {
            return Err(invalid("wrong arena length"));
        }
        let sidecar = map_frozen(&root.join("v7-street-stats.bin"))?;
        let flags = VisitFlags::parse(&sidecar, 2_571_670, index.rows(), index.slots())?;
        Ok(Self {
            index,
            arena,
            sidecar,
            flags,
        })
    }

    pub fn lookup(
        &self,
        history: u64,
        bucket: u32,
        street: usize,
        n_actions: usize,
    ) -> io::Result<Option<RowPolicy>> {
        let Some(row) = self.index.lookup(infoset_key(history, bucket))? else {
            return Ok(None);
        };
        if street > 3 || row.average != (street == 0) || usize::from(row.actions) != n_actions {
            return Err(invalid(
                "checkpoint row shape disagrees with legal action menu or street",
            ));
        }
        let start = 4 * row.offset as usize;
        let read_counts = |start: usize| {
            let mut result = [0; 8];
            for (result, raw) in result
                .iter_mut()
                .zip(self.arena[start..start + 4 * n_actions].chunks_exact(4))
            {
                *result = i32::from_le_bytes(raw.try_into().unwrap());
            }
            result
        };
        let regret = read_counts(start);
        let weights = if row.average {
            preflop_export(&read_counts(start + 4 * n_actions)[..n_actions])
        } else {
            [0.0; 8]
        };
        let flags = self.flags.at(&self.sidecar, row.offset);
        Ok(Some(RowPolicy {
            once: flags & 1 == 0,
            changed: flags & 2 != 0,
            offset: row.offset,
            regret,
            weights,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;
    use zoom8_mccfr::{snapshot, store::Store};

    #[test]
    fn visit_bits_decode_absent_page_last_word_and_realigned_short_page() {
        let slots = 32768 * 2 + 38;
        let mut data = Vec::from(&b"V7STAT01"[..]);
        for v in [7u64, 0, 0, 4, slots] {
            data.extend(v.to_le_bytes());
        }
        let mut counts = [0u64; 16];
        counts[0] = 4;
        for n in counts {
            data.extend(n.to_le_bytes());
        }
        data.push(1);
        data.resize(data.len() + 8192, 0);
        *data.last_mut().unwrap() = 1 << 6;
        data.push(0);
        data.push(1);
        let pos = data.len();
        data.resize(pos + 16, 0);
        data[pos] = 2;
        data[pos + 9] = 3 << 2;
        let flags = VisitFlags::parse(&data, 7, 4, slots).unwrap();
        assert_eq!(flags.at(&data, 32767), 1);
        assert_eq!(flags.at(&data, 32768), 0);
        assert_eq!(flags.at(&data, 65536), 2);
        assert_eq!(flags.at(&data, 65573), 3);
        assert!(VisitFlags::parse(&data[..data.len() - 1], 7, 4, slots).is_err());
    }

    #[test]
    fn weights_match_independent_formal_export_even_when_current_regrets_disagree() {
        let st = Store::with_packed_index(128, 32);
        let pre = st.infoset(1, 0, 3, 1, true);
        let post = st.infoset(2, 0, 2, 1, false);
        let counts = [7, 13, 91];
        for i in 0..3 {
            for _ in 0..counts[i] {
                st.bump_avg(pre, i);
            }
        }
        st.add_regret(pre, 0, 999.0);
        st.add_regret(post, 1, 999.0);
        snapshot::export_average_in_place(&st, None).unwrap();
        let mut weights = [0.0; 3];
        st.strategy(pre, &mut weights);
        assert_eq!(preflop_export(&counts)[..3], weights);
        assert!(st.regrets(post).iter().all(|x| x.load(Relaxed) == 0));
        assert_eq!(preflop_export(&[0, 0]), [0.0; 8]);
    }
}
