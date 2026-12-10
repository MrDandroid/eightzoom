//! QA-only fingerprints of the logical state, independent of index slot order.
use crate::store::{Cells, Store};
use rayon::prelude::*;
use ring::digest::{digest, Context, SHA256};
use serde_json::{json, Value};
use std::sync::atomic::Ordering::Relaxed;

const BLOCK: usize = 65536;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|x| format!("{x:02x}")).collect()
}

#[derive(Default, Clone, Copy)]
struct Rows {
    sum: [u64; 4],
    count: u64,
    occupied_cells: u64,
}

impl Rows {
    fn add(&mut self, words: [u64; 4]) {
        let mut carry = false;
        for (value, addend) in self.sum.iter_mut().zip(words) {
            let (s, a) = value.overflowing_add(addend);
            let (s, b) = s.overflowing_add(u64::from(carry));
            *value = s;
            carry = a || b;
        }
    }

    fn combine(mut self, rhs: Self) -> Self {
        self.count += rhs.count;
        self.occupied_cells += rhs.occupied_cells;
        self.add(rhs.sum);
        self
    }
}

/// Sum SHA256(key, tagged offset, action count, averaged flag) modulo 2^256. The
/// sum is invariant to shard migration. Verify each tuple can also be found through
/// the independent lookup path with the SAME offset, rejecting duplicate identities
/// at different offsets. Range and overlap checks run again in the production loader.
pub fn index(store: &Store) -> Value {
    let rows = (0..store.table_len().div_ceil(BLOCK)).into_par_iter().map(|block| {
        let mut acc = Rows::default();
        let mut bytes = [0u8; 18];
        for i in block * BLOCK..((block + 1) * BLOCK).min(store.table_len()) {
            let Some((key, slot)) = store.checkpoint_entry(i) else { continue };
            assert_eq!(store.checkpoint_row(key, slot.offset >> 46), Some(slot),
                       "enumerated row not found at its own address");
            bytes[..8].copy_from_slice(&key.to_le_bytes());
            bytes[8..16].copy_from_slice(&slot.offset.to_le_bytes());
            bytes[16] = slot.n_actions;
            bytes[17] = u8::from(slot.with_avg);
            let hash = digest(&SHA256, &bytes);
            acc.add(std::array::from_fn(|w| u64::from_le_bytes(
                hash.as_ref()[w*8..(w+1)*8].try_into().unwrap())));
            acc.count += 1;
            acc.occupied_cells += u64::from(slot.n_actions) * (1 + u64::from(slot.with_avg));
        }
        acc
    }).reduce(Rows::default, Rows::combine);
    assert_eq!(rows.count, store.infosets() as u64);
    assert_eq!(rows.occupied_cells, store.used_slots());
    let mut sum = Vec::with_capacity(32);
    for word in rows.sum { sum.extend_from_slice(&word.to_le_bytes()); }
    json!({"rows":rows.count,"slots":rows.occupied_cells,"sum256_le":hex(&sum),"tagged":store.tagged()})
}

/// SHA256 over ordered SHA256 hashes of 65536 consecutive little-endian i32
/// values, binding length and chunk order. Each pass reads every logical slot.
pub fn arena(store: &Store) -> Value {
    let used: usize = store.used_slots().try_into().unwrap();
    let blocks = used.div_ceil(BLOCK);
    let mut root = Context::new(&SHA256);
    root.update(b"v7-qa-arena-i32le-65536-v1");
    root.update(&(used as u64).to_le_bytes());
    for base in (0..blocks).step_by(8192) {
        let hashes: Vec<_> = (base..(base + 8192).min(blocks)).into_par_iter().map_init(
            || (vec![0i32; 1024], vec![0u8; 4096]), |(ints, bytes), block| {
            let mut hash = Context::new(&SHA256);
            let end = ((block + 1) * BLOCK).min(used);
            for start in (block * BLOCK..end).step_by(ints.len()) {
                let n = ints.len().min(end - start);
                match store.raw(start as u64, n) {
                    Cells::Packed(a, off, _) => a.read_row(off, &mut ints[..n]),
                    other => for (dst, src) in ints.iter_mut().zip(other.iter()) { *dst = src.load(Relaxed); },
                }
                for (slot, value) in bytes[..4*n].chunks_exact_mut(4).zip(&ints[..n]) {
                    slot.copy_from_slice(&value.to_le_bytes());
                }
                hash.update(&bytes[..4*n]);
            }
            hash.finish()
        }).collect();
        for hash in hashes { root.update(hash.as_ref()); }
    }
    json!({"slots":used,"chunked_sha256":hex(root.finish().as_ref())})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn logical_fingerprints_ignore_hash_layout_and_detect_action_changes() {
        let a = Store::with_packed_index(2048, 100);
        let b = Store::with_online_packed_index(2048, 521);
        for table in [&a, &b] {
            for h in 0..51 {
                let slot = table.infoset(h, 5, 3, 12, h % 2 == 0);
                table.add_regret(slot, 0, (h + 1) as f32);
            }
        }
        assert_eq!(index(&a), index(&b));
        assert_eq!(arena(&a), arena(&b));
        b.add_regret(b.lookup_identified(12, 5).unwrap(), 1, 4.);
        assert_ne!(arena(&a), arena(&b));
    }
}
