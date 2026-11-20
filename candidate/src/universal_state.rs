//! Lossy public-state abstraction. Seat order and legal action identities are
//! preserved; exact amounts and private-card recall are deliberately abstracted.
use crate::abstraction::Abstraction;
use crate::engine::Hand;
use rand::{rngs::SmallRng, SeedableRng};

pub const KEY_VERSION: u32 = 3;

fn amount_band(chips: u32, bb: u32) -> u8 {
    if chips == 0 {
        0
    } else {
        1 + (1 + u64::from(chips) * 2 / u64::from(bb)).ilog2() as u8
    }
}

pub fn decision_key(h: &Hand, hist: &[u8], abs: &Abstraction) -> Vec<u8> {
    let bb = h.big_blind();
    let n = h.num_players();
    let actor = h.to_act();
    let mut key = Vec::with_capacity(88 + hist.len());
    key.extend_from_slice(&KEY_VERSION.to_le_bytes());
    key.push(h.raise_rights_mask().rotate_right(h.button() as u32));
    key.extend_from_slice(&[
        h.street() as u8,
        ((actor + n - h.button()) % n) as u8,
        h.n_raises().min(3),
        amount_band(h.pot(), bb),
        amount_band(h.current_bet(), bb),
    ]);
    for off in 0..n {
        let p = (h.button() + off) % n;
        let initial = h.stack(p) + h.hand_commit(p);
        let depth = if h.folded(p) {
            0
        } else if initial < 100 * bb {
            0
        } else if initial < 200 * bb {
            1
        } else {
            2
        };
        key.extend_from_slice(&[
            depth,
            if h.folded(p) {
                0
            } else {
                (u64::from(h.stack(p)) * 4 / u64::from(initial.max(1))) as u8
            },
            amount_band(h.hand_commit(p), bb),
            amount_band(h.street_commit(p), bb),
            u8::from(h.folded(p)) | (u8::from(h.all_in(p)) << 1),
        ]);
    }
    let mut ranks = [0u8; 13];
    let mut suits = [0u8; 4];
    for &c in h.board() {
        ranks[(c / 4) as usize] += 1;
        suits[(c % 4) as usize] += 1;
    }
    key.extend_from_slice(&[
        ranks.iter().filter(|&&v| v >= 2).count() as u8,
        *suits.iter().max().unwrap(),
        h.board().iter().map(|c| c / 4 / 3).max().unwrap_or(0),
    ]);
    // MC inputs, not only its RNG seed, must be suit-canonical across restarts.
    let b = if h.board().is_empty() {
        abs.bucket(h.hole(actor), h.board(), &mut SmallRng::seed_from_u64(0))
    } else {
        let count = h.board().len() + 2;
        let mut packed = crate::abstraction::canonical_cards_key(h.hole(actor), h.board());
        let mut cards = [0u8; 7];
        for i in (0..count).rev() {
            cards[i] = (packed & 63) as u8;
            packed >>= 6;
        }
        abs.bucket(
            [cards[0], cards[1]],
            &cards[2..count],
            &mut SmallRng::seed_from_u64(0),
        )
    };
    key.extend_from_slice(&b.to_le_bytes());
    let actions = abs.abstract_actions(h);
    key.push(actions.len() as u8);
    key.extend(actions.iter().map(|a| a.token()));
    key.extend_from_slice(&(hist.len() as u32).to_le_bytes());
    key.extend_from_slice(hist);
    key
}
