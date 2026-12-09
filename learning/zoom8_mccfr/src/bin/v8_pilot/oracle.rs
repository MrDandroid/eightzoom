//! Conditional action values in a fixed synthetic game. No strategy table,
//! learned value or original hidden card is used. These are not equilibrium EVs.
use sha_cards::Rng;
use zoom8_mccfr::{
    cards::fresh_deck,
    game::{abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, State},
    synthetic::{action_uniform, mix, opponent_index},
};

fn deal_from_deck(deck: [u8; 52]) -> Deal {
    Deal {
        holes: std::array::from_fn(|p| [deck[2 * p], deck[2 * p + 1]]),
        board: deck[16..21].try_into().unwrap(),
        deck,
    }
}

/// A complete deck template made solely from the observing player's cards and
/// the visible board. Every other seat is dealt in, including prior folders.
struct Visible {
    template: [u8; 52],
    free: [usize; 52],
    count: usize,
}

impl Visible {
    fn new(hero: usize, hole: [u8; 2], board: &[u8]) -> Self {
        let mut template = fresh_deck();
        let mut fixed = [false; 52];
        for (slot, card) in [(2 * hero, hole[0]), (2 * hero + 1, hole[1])]
            .into_iter()
            .chain(board.iter().enumerate().map(|(i, &c)| (16 + i, c)))
        {
            let old = template
                .iter()
                .position(|&c| c == card)
                .expect("invalid card");
            assert!(!fixed[old], "duplicate visible card");
            template.swap(slot, old);
            fixed[slot] = true;
        }
        let mut free = [0; 52];
        let mut count = 0;
        for (slot, &known) in fixed.iter().enumerate() {
            if !known {
                free[count] = slot;
                count += 1;
            }
        }
        Self {
            template,
            free,
            count,
        }
    }

    fn draw(&self, rng: &mut Rng) -> Deal {
        // Partial Fisher–Yates: the unused deck tail need not be permuted.
        let mut deck = self.template;
        for i in 0..self.count {
            if self.free[i] >= 21 {
                break;
            }
            let width = (self.count - i) as u64;
            // Rejection removes the tiny rounding bias of multiply-high alone.
            let j = loop {
                let product = u128::from(rng.next_u64()) * u128::from(width);
                let low = product as u64;
                if low >= width || low >= width.wrapping_neg() % width {
                    break i + (product >> 64) as usize;
                }
            };
            deck.swap(self.free[i], self.free[j]);
        }
        deal_from_deck(deck)
    }
}

/// Mean incremental BB for each legal menu slot. Unused slots are zero and
/// must be masked by callers. The seed must be independent of the actual deal.
/// Each world is shared across actions. From the next decision onwards all
/// seats (including hero) use the same frozen continuation mechanism.
pub fn estimate(
    cfg: &GameConfig,
    deal: &Deal,
    path: &[usize],
    sz: &BetSizing,
    seed: u64,
    samples: usize,
) -> [f32; 8] {
    assert!(samples > 0);
    let mut public = State::new(cfg);
    let mut menu = ActionList::new();
    let mut history = Vec::with_capacity(path.len());
    for &slot in path {
        abstract_actions(&public, sz, &mut menu);
        let action = menu.get(slot);
        history.push(action);
        public.apply(action);
    }
    let hero = public.to_act().expect("a live decision is required");
    let committed = public.contributed(hero);
    let n = public.hand().board().len();
    assert!((3..=5).contains(&n), "postflop decisions only");
    let visible = Visible::new(hero, deal.holes[hero], &deal.board[..n]);
    let mut root_actions = ActionList::new();
    abstract_actions(&public, sz, &mut root_actions);
    assert!((1..=8).contains(&root_actions.len()));
    let mut rng = Rng::new(mix(seed ^ 0xe344_a49e_ea9f_b381));
    let mut totals = [0i64; 8];
    for sample in 0..samples {
        let field = sample % 3;
        let world = visible.draw(&mut rng);
        let mut root = State::from_deal(cfg, &world);
        for &action in &history {
            root.apply(action);
        }
        debug_assert_eq!(root.to_act(), Some(hero));
        debug_assert_eq!(root.contributed(hero), committed);
        for (slot, &action) in root_actions.as_slice().iter().enumerate() {
            // A legal in-turn fold has zero future investment and payout.
            if action == Action::Fold {
                continue;
            }
            let mut state = root.clone();
            state.apply(action);
            let mut ordinals = [[0_u64; 8]; 4];
            while let Some(actor) = state.to_act() {
                let street = state.street().idx();
                let ordinal = &mut ordinals[street][actor];
                let u = action_uniform(seed, sample as u64, field, hero, actor, street, *ordinal);
                *ordinal += 1;
                abstract_actions(&state, sz, &mut menu);
                let next = opponent_index(field, &state, menu.as_slice(), u);
                state.apply(menu.get(next));
            }
            totals[slot] += state.payoffs(&world)[hero] + committed;
        }
    }
    let denom = samples as f64 * f64::from(cfg.bb);
    totals.map(|ticks| (ticks as f64 / denom) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Six folds leave seats 1 and 2. Seat 1 pays the difference and seat 2 checks.
    const FLOP: [usize; 8] = [0, 0, 0, 0, 0, 0, 1, 0];

    #[test]
    fn sampled_decks_preserve_only_visible_cards() {
        let mut rng = Rng::new(404);
        let original = Deal::random(&mut rng);
        for hero in 0..8 {
            for n in 3..=5 {
                let board = &original.board[..n];
                let visible = Visible::new(hero, original.holes[hero], board);
                let mut changed = [false; 8];
                for _ in 0..24 {
                    let world = visible.draw(&mut rng);
                    assert_eq!(world.holes[hero], original.holes[hero]);
                    assert_eq!(&world.board[..n], board);
                    let mut sorted = world.deck;
                    sorted.sort_unstable();
                    assert_eq!(sorted, fresh_deck());
                    for (p, flag) in changed.iter_mut().enumerate() {
                        *flag |= world.holes[p] != original.holes[p];
                    }
                }
                assert_eq!(changed, std::array::from_fn(|seat| seat != hero));
            }
        }
    }

    #[test]
    fn hidden_cards_and_future_board_never_change_a_seeded_estimate() {
        let cfg = GameConfig::default();
        let sizing = BetSizing::formal_v5();
        let mut rng = Rng::new(52);
        let deal = Deal::random(&mut rng);
        for n in 3..=5 {
            let mut path = FLOP.to_vec();
            path.extend(vec![0; 2 * (n - 3)]);
            let mut alternate = deal.deck;
            for i in (0..16).filter(|i| !(2..4).contains(i)).chain(16 + n..21) {
                alternate.swap(i, 21 + i);
            }
            let other = deal_from_deck(alternate);
            assert_ne!(other.holes[2], deal.holes[2]);
            if n < 5 {
                assert_ne!(&other.board[n..], &deal.board[n..]);
            }
            let first = estimate(&cfg, &deal, &path, &sizing, 428, 36);
            assert_eq!(first, estimate(&cfg, &other, &path, &sizing, 428, 36));
            assert!(first.iter().all(|x| x.is_finite()));
            assert!(first.iter().any(|&x| x != 0.0));
        }
    }

    #[test]
    fn river_fold_is_zero_and_capped_split_uses_only_future_cost() {
        let mut deck = fresh_deck();
        for (i, card) in [32, 36, 40, 44, 48].into_iter().enumerate() {
            deck.swap(16 + i, card); // A shared royal flush.
        }
        let deal = deal_from_deck(deck);
        let cfg = GameConfig::default();
        let sizing = BetSizing::formal_v5();
        let mut path = FLOP.to_vec();
        path.extend([0, 0, 0, 0, 5]); // Check down, then seat 1 shoves.
        let values = estimate(&cfg, &deal, &path, &sizing, 10, 12);
        // 80,100 ticks incl. the folded small blind, less 1,000, split in two.
        // Seat 2 pays only 39,600 more ticks from here.
        assert_eq!(values[0], 0.0);
        assert_eq!(values[1], (39_550.0 - 39_600.0) / 200.0);
        assert_eq!(&values[2..], &[0.0; 6]);
    }
}
