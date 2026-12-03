//! No-limit Texas Hold'em hand state machine for 2–6 players and eight-seat straddled cash.
//!
//! Correctness-critical invariants (all covered by tests below):
//! - Every hand terminates (the Python predecessor infinite-looped on multi-way all-ins).
//! - Net seat utilities sum to the negative of the hand’s rake.
//! - Side pots: a short stack can only win chips it covered.
//! - Min-raise rules, big-blind option, heads-up blind order.

use crate::cards::Card;
use crate::eval::eval_hole_board;
use rand::rngs::SmallRng;
use rand::Rng;

pub const MAX_PLAYERS: usize = 8;

/// Eight-seat cash, forced UTG straddle of two original big blinds, no ante.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZoomRules {
    pub rake_bps: u32,
    pub cap_bb: u32,
    pub rake_preflop: bool,
}

#[cfg(test)]
mod external_board_tests {
    use super::*;
    use crate::cards::fresh_deck;

    #[test]
    fn external_board_survives_street_reveals_and_relocates_unknown_cards() {
        let mut h = Hand::new(&HandConfig {num_players:2, ..HandConfig::default()},0,fresh_deck());
        let own = h.hole(0);
        h.install_board_prefix(&[2,6,7], &[0]).unwrap();
        assert_eq!(h.hole(0), own);
        assert!(!h.hole(1).iter().any(|c| [2,6,7].contains(c)));
        assert!(h.board().is_empty(), "future board must stay hidden");
        h.apply(PlayerAction::CheckCall);
        h.apply(PlayerAction::CheckCall);
        assert_eq!(h.board(), &[2,6,7]);
        h.install_board_prefix(&[2,6,7,8,9], &[0]).unwrap();
        while !h.is_terminal() {h.apply(PlayerAction::CheckCall);}
        assert_eq!(h.board(), &[2,6,7,8,9]);
        assert_eq!(h.deck.iter().copied().collect::<std::collections::HashSet<_>>().len(),52);
    }

    #[test]
    fn external_board_rejects_conflicts_without_mutating_state() {
        let mut h = Hand::new(&HandConfig {num_players:2, ..HandConfig::default()},0,fresh_deck());
        let before = h.deck;
        for board in [vec![2,2,7],vec![0,6,7],vec![2,6],vec![52,6,7]] {
            assert!(h.install_board_prefix(&board,&[0]).is_err());
            assert_eq!(h.deck,before);
        }
        h.install_board_prefix(&[2,6,7],&[0]).unwrap();
        assert!(h.install_board_prefix(&[3,6,7,8],&[0]).is_err());
        assert!(h.install_board_prefix(&[],&[0]).is_err());
    }
}

impl Default for ZoomRules {
    fn default() -> Self {
        Self { rake_bps: 500, cap_bb: 5, rake_preflop: false }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Street {
    Preflop = 0,
    Flop = 1,
    Turn = 2,
    River = 3,
}

impl Street {
    pub fn next(self) -> Street {
        match self {
            Street::Preflop => Street::Flop,
            Street::Flop => Street::Turn,
            Street::Turn => Street::River,
            Street::River => Street::River,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PlayerAction {
    Fold,
    /// Check when nothing to call, otherwise call (all-in call if short).
    CheckCall,
    /// Raise TO this total street commitment. Clamped into legal bounds.
    RaiseTo(u32),
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct HandConfig {
    pub num_players: usize,
    pub stack: u32,
    pub sb: u32,
    pub bb: u32,
}

impl Default for HandConfig {
    fn default() -> Self {
        HandConfig {
            num_players: 6,
            stack: 10_000,
            sb: 50,
            bb: 100,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Hand {
    n: usize,
    zoom: Option<ZoomRules>,
    button: usize,
    bb: u32,
    holes: [[Card; 2]; MAX_PLAYERS],
    board: [Card; 5],
    board_len: usize,
    supplied_board_len: usize,
    deck: [Card; 52],
    stacks: [u32; MAX_PLAYERS],
    street_commit: [u32; MAX_PLAYERS],
    hand_commit: [u32; MAX_PLAYERS],
    folded: [bool; MAX_PLAYERS],
    allin: [bool; MAX_PLAYERS],
    acted: [bool; MAX_PLAYERS],
    street: Street,
    to_act: usize,
    current_bet: u32,
    min_raise_inc: u32,
    n_raises: u8,
    terminal: bool,
}

impl Hand {
    /// Deal a new hand. Holes: player p gets deck[2p], deck[2p+1].
    /// Board comes from deck[2n..2n+5] as streets are dealt.
    pub fn new(cfg: &HandConfig, button: usize, deck: [Card; 52]) -> Hand {
        let stacks = vec![cfg.stack; cfg.num_players];
        Hand::new_with_stacks(cfg, button, deck, &stacks)
    }

    pub fn new_with_stacks(
        cfg: &HandConfig,
        button: usize,
        deck: [Card; 52],
        stacks: &[u32],
    ) -> Hand {
        assert!((2..=6).contains(&cfg.num_players));
        Self::deal(cfg, button, deck, stacks, None)
    }

    pub fn new_zoom8(
        cfg: &HandConfig,
        button: usize,
        deck: [Card; 52],
        stacks: &[u32],
        rules: &ZoomRules,
    ) -> Hand {
        assert_eq!(cfg.num_players, 8);
        assert!(cfg.sb > 0 && cfg.sb.checked_mul(2) == Some(cfg.bb));
        assert!(rules.rake_bps <= 10_000);
        Self::deal(cfg, button, deck, stacks, Some(*rules))
    }

    fn deal(
        cfg: &HandConfig,
        button: usize,
        deck: [Card; 52],
        stacks: &[u32],
        zoom: Option<ZoomRules>,
    ) -> Hand {
        let n = cfg.num_players;
        assert_eq!(stacks.len(), n);
        assert!(button < n);

        let mut holes = [[0u8; 2]; MAX_PLAYERS];
        for (p, hole) in holes.iter_mut().enumerate().take(n) {
            hole[0] = deck[2 * p];
            hole[1] = deck[2 * p + 1];
        }

        let mut h = Hand {
            n,
            zoom,
            button,
            bb: cfg.bb,
            holes,
            board: [0; 5],
            board_len: 0,
            supplied_board_len: 0,
            deck,
            stacks: [0; MAX_PLAYERS],
            street_commit: [0; MAX_PLAYERS],
            hand_commit: [0; MAX_PLAYERS],
            folded: [false; MAX_PLAYERS],
            allin: [false; MAX_PLAYERS],
            acted: [false; MAX_PLAYERS],
            street: Street::Preflop,
            to_act: 0,
            current_bet: 0,
            min_raise_inc: cfg.bb,
            n_raises: 0,
            terminal: false,
        };
        h.stacks[..n].copy_from_slice(stacks);

        // Blinds. Heads-up: the button posts the small blind.
        let (sb_seat, bb_seat) = if n == 2 {
            (button, (button + 1) % n)
        } else {
            ((button + 1) % n, (button + 2) % n)
        };
        h.commit(sb_seat, cfg.sb.min(h.stacks[sb_seat]));
        h.commit(bb_seat, cfg.bb.min(h.stacks[bb_seat]));
        let last_blind = if zoom.is_some() {
            let seat = (bb_seat + 1) % n;
            let straddle = cfg.bb.checked_mul(2).expect("straddle exceeds chip type");
            h.commit(seat, straddle.min(h.stacks[seat]));
            // House rule: with 1/2/4 blinds, the first full raise is to 8.
            h.min_raise_inc = straddle;
            seat
        } else {
            bb_seat
        };
        h.current_bet = h.street_commit[..n].iter().copied().max().unwrap();

        match h.next_actor(last_blind) {
            Some(p) => h.to_act = p,
            None => h.fast_forward_to_showdown(),
        }
        h
    }

    pub fn apply(&mut self, a: PlayerAction) {
        debug_assert!(!self.terminal, "apply on terminal hand");
        let p = self.to_act;
        debug_assert!(!self.folded[p] && !self.allin[p]);

        match a {
            PlayerAction::Fold => {
                // Folding with nothing to call is treated as a check.
                if self.to_call() == 0 {
                    self.acted[p] = true;
                } else {
                    self.folded[p] = true;
                }
            }
            PlayerAction::CheckCall => {
                let pay = self.to_call().min(self.stacks[p]);
                self.commit(p, pay);
                self.acted[p] = true;
            }
            PlayerAction::RaiseTo(x) => match self.raise_bounds() {
                None => {
                    // Raising impossible: degrade to call.
                    let pay = self.to_call().min(self.stacks[p]);
                    self.commit(p, pay);
                    self.acted[p] = true;
                }
                Some((lo, hi)) => {
                    let x = x.clamp(lo, hi);
                    let inc = x - self.current_bet;
                    let pay = x - self.street_commit[p];
                    self.commit(p, pay);
                    if inc >= self.min_raise_inc {
                        // Full raise reopens action for everyone else.
                        self.min_raise_inc = inc;
                        for q in 0..self.n {
                            if q != p {
                                self.acted[q] = false;
                            }
                        }
                    }
                    self.current_bet = x;
                    self.n_raises = self.n_raises.saturating_add(1);
                    self.acted[p] = true;
                }
            },
        }

        self.advance(p);
    }

    /// Voluntarily relinquish pot eligibility, including out of turn and when
    /// checking is free. Reserved for explicit fast-fold UI actions; the normal
    /// policy action semantics remain unchanged. Committed chips stay in the pot.
    pub fn fold_seat(&mut self, seat: usize) -> Result<(), &'static str> {
        if seat >= self.n || self.terminal || self.folded[seat] || self.allin[seat] {
            return Err("cannot_fold_inactive_seat");
        }
        let pending = self.to_act;
        self.folded[seat] = true;
        self.acted[seat] = true;
        // Starting just before the pending actor preserves that actor when an
        // unrelated seat leaves; advance handles round completion and winners.
        self.advance(if pending == seat { seat } else { (pending+self.n-1)%self.n });
        Ok(())
    }
    pub fn is_zoom8(&self) -> bool {
        self.zoom.is_some()
    }

    pub fn zoom_rules(&self) -> Option<ZoomRules> { self.zoom }

    /// Matched contributions comprise the whole pot except any unmatched
    /// chips of the unique largest contributor (including folded dead money).
    fn matched_pot(&self) -> u64 {
        let mut largest = 0;
        let mut second = 0;
        for &c in &self.hand_commit[..self.n] {
            if c >= largest {
                second = largest;
                largest = c;
            } else {
                second = second.max(c);
            }
        }
        let total: u64 = self.hand_commit[..self.n].iter().map(|&c| u64::from(c)).sum();
        total - u64::from(largest - second)
    }

    fn rake_on(&self, matched: u64) -> u64 {
        let Some(rules) = self.zoom else { return 0 };
        if self.board_len == 0 && !rules.rake_preflop {
            return 0;
        }
        (matched * u64::from(rules.rake_bps) / 10_000)
            .min(u64::from(rules.cap_bb) * u64::from(self.bb))
    }

    /// Floor to chip units and cap once for the whole hand.
    pub fn rake_chips(&self) -> u64 {
        debug_assert!(self.terminal);
        self.rake_on(self.matched_pot())
    }

    /// Net chip result per seat. Only valid when terminal.
    pub fn utilities(&self) -> [i64; MAX_PLAYERS] {
        self.settle(|seat| eval_hole_board(&self.holes[seat], &self.board))
    }

    /// Settle this terminal using hypothetical ranks instead of dealt holes.
    pub(crate) fn utilities_with_ranks(&self, ranks: [u32; MAX_PLAYERS]) -> [i64; MAX_PLAYERS] {
        self.settle(|seat| ranks[seat])
    }

    fn settle(&self, rank: impl Fn(usize) -> u32) -> [i64; MAX_PLAYERS] {
        debug_assert!(self.terminal);
        let mut winnings = [0u64; MAX_PLAYERS];
        let mut contributions = self.hand_commit;
        // A voluntary out-of-turn fold can leave the folder as the unique
        // largest contributor. Their uncalled excess is a refund, not dead
        // matched money, even though their hand is no longer eligible to win.
        // Ordinary live-largest settlement remains unchanged below.
        let mut refund = 0u64;
        for seat in 0..self.n {
            if !self.folded[seat] { continue; }
            let covered = (0..self.n).filter(|&p| p != seat)
                .map(|p| contributions[p]).max().unwrap_or(0);
            if contributions[seat] > covered {
                refund = u64::from(contributions[seat] - covered);
                contributions[seat] = covered;
                winnings[seat] = refund;
                break;
            }
        }
        let matched = if self.zoom.is_some() { self.matched_pot() } else { 0 };
        let rake = self.rake_on(matched);

        // Cash odd chips start with the first tied seat left of the button.
        let start = if self.is_zoom8() { self.button + 1 } else { 0 };
        let live: Vec<usize> = (0..self.n)
            .map(|offset| (start + offset) % self.n)
            .filter(|&p| !self.folded[p])
            .collect();
        if live.len() == 1 {
            winnings[live[0]] += u64::from(self.pot()) - refund - rake;
        } else {
            // Showdown across side-pot layers.
            debug_assert_eq!(self.board_len, 5);
            let mut strength = [0u32; MAX_PLAYERS];
            for &p in &live {
                strength[p] = rank(p);
            }

            // Folded money contributes to each layer below, but a fold
            // does not create its own pot or award an extra odd chip.
            let mut levels: Vec<u32> = (0..self.n)
                .filter(|&p| !self.is_zoom8() || !self.folded[p])
                .map(|p| contributions[p])
                .filter(|&c| c > 0)
                .collect();
            let highest_live = live.iter().map(|&p| contributions[p]).max().unwrap_or(0);
            // If every hand contesting a side-pot layer has voluntarily folded,
            // its matched dead chips join the highest remaining eligible layer.
            // This has no effect on states reached by ordinary in-turn play.
            let dead_tail: u64 = contributions[..self.n].iter()
                .map(|&c| u64::from(c.saturating_sub(highest_live))).sum();
            levels.retain(|&level| level <= highest_live);
            if levels.is_empty() && dead_tail > 0 { levels.push(0); }
            levels.sort_unstable();
            levels.dedup();

            let mut prev = 0u32;
            let mut settled_matched = 0;
            let mut settled_rake = 0;
            for (index, &level) in levels.iter().enumerate() {
                let mut layer: u64 = contributions[..self.n]
                    .iter()
                    .map(|&c| (c.min(level).saturating_sub(prev)) as u64)
                    .sum();
                if index + 1 == levels.len() { layer += dead_tail; }
                // Allocate the single hand fee proportionally. Cumulative
                // rounding charges exactly the fee, never rakes a refund,
                // and does not depend on how many side pots were formed.
                let layer = if rake > 0 {
                    settled_matched = (settled_matched + layer).min(matched);
                    let through = (u128::from(settled_matched) * u128::from(rake)
                        / u128::from(matched)) as u64;
                    let fee = through - settled_rake;
                    settled_rake = through;
                    layer - fee
                } else {
                    layer
                };
                let eligible: Vec<usize> = live
                    .iter()
                    .copied()
                    .filter(|&p| self.hand_commit[p] >= level)
                    .collect();
                debug_assert!(!eligible.is_empty(), "orphaned side-pot layer");
                let best = eligible.iter().map(|&p| strength[p]).max().unwrap();
                let winners: Vec<usize> = eligible
                    .into_iter()
                    .filter(|&p| strength[p] == best)
                    .collect();
                let share = layer / winners.len() as u64;
                let mut rem = layer - share * winners.len() as u64;
                for &w in &winners {
                    winnings[w] += share;
                    if rem > 0 {
                        winnings[w] += 1;
                        rem -= 1;
                    }
                }
                prev = level;
            }
        }

        let mut u = [0i64; MAX_PLAYERS];
        for p in 0..self.n {
            u[p] = winnings[p] as i64 - self.hand_commit[p] as i64;
        }
        u
    }

    /// Re-randomize hidden information from one player's point of view:
    /// all other players' hole cards and the undealt part of the board are
    /// redrawn from the unseen cards. With `keep = None`, every seat's holes
    /// are resampled (used by subgame resolving, where the solver trains all
    /// buckets and the hero's real bucket is queried afterwards).
    pub fn resample_hidden(&mut self, keep: Option<usize>, rng: &mut SmallRng) {
        self.resample_hidden_inner(keep,rng,false);
    }

    pub(crate) fn resample_hidden_profiled(&mut self, keep: Option<usize>, rng: &mut SmallRng) -> [u64;2] {
        self.resample_hidden_inner(keep,rng,true)
    }

    fn resample_hidden_inner(&mut self, keep: Option<usize>, rng: &mut SmallRng, timed: bool) -> [u64;2] {
        let started=timed.then(std::time::Instant::now);
        let mut used = [false; 52];
        for &c in self.board() {
            used[c as usize] = true;
        }
        if let Some(p) = keep {
            used[self.holes[p][0] as usize] = true;
            used[self.holes[p][1] as usize] = true;
        }
        let mut unseen: Vec<Card> = (0..52u8).filter(|&c| !used[c as usize]).collect();
        // Partial Fisher-Yates over however many cards we need.
        let need = 2 * self.n + (5 - self.board_len);
        for k in 0..need.min(unseen.len()) {
            let j = rng.random_range(k..unseen.len());
            unseen.swap(k, j);
        }
        let mut next = 0;
        for p in 0..self.n {
            if Some(p) != keep {
                self.holes[p] = [unseen[next], unseen[next + 1]];
                next += 2;
            }
        }
        let board_started=timed.then(std::time::Instant::now);
        let base = 2 * self.n;
        for i in self.board_len..5 {
            self.deck[base + i] = unseen[next];
            next += 1;
        }
        if let (Some(started),Some(board_started))=(started,board_started) {
            [board_started.duration_since(started).as_nanos() as u64,board_started.elapsed().as_nanos() as u64]
        } else {[0;2]}
    }

    /// Like `resample_hidden`, but seats with `Some(combo)` receive exactly
    /// those hole cards (used by range-weighted subgame sampling); seats with
    /// `None` and the undealt board are drawn uniformly from the rest.
    /// Requested combos must be distinct and off the dealt board.
    pub fn resample_hidden_with(
        &mut self,
        want: &[Option<[Card; 2]>; MAX_PLAYERS],
        rng: &mut SmallRng,
    ) {
        let mut used = [false; 52];
        for &c in self.board() {
            used[c as usize] = true;
        }
        for w in want.iter().take(self.n).flatten() {
            for &c in w {
                debug_assert!(!used[c as usize], "requested card already in use");
                used[c as usize] = true;
            }
        }
        let mut unseen: Vec<Card> = (0..52u8).filter(|&c| !used[c as usize]).collect();
        let free_seats = (0..self.n).filter(|&p| want[p].is_none()).count();
        let need = 2 * free_seats + (5 - self.board_len);
        for k in 0..need.min(unseen.len()) {
            let j = rng.random_range(k..unseen.len());
            unseen.swap(k, j);
        }
        let mut next = 0;
        for (p, w) in want.iter().enumerate().take(self.n) {
            match w {
                Some(w) => self.holes[p] = *w,
                None => {
                    self.holes[p] = [unseen[next], unseen[next + 1]];
                    next += 2;
                }
            }
        }
        let base = 2 * self.n;
        for i in self.board_len..5 {
            self.deck[base + i] = unseen[next];
            next += 1;
        }
    }

    /// Overwrite a dealt board card. For range-vector solvers that enumerate
    /// public chance outcomes; holes and deck are untouched, so the hand
    /// must not be used for engine showdowns afterwards.
    pub fn force_board_card(&mut self, idx: usize, c: Card) {
        debug_assert!(idx < self.board_len);
        self.board[idx] = c;
    }

    /// Install externally observed board cards into a consistent deal, including
    /// future street slots. Only listed seats' holes are authoritative; unknown
    /// placeholder holes may be relocated. Visibility still advances by actions.
    pub fn install_board_prefix(&mut self, cards: &[Card], known_seats: &[usize]) -> Result<(), String> {
        let base = 2 * self.n;
        if ![0,3,4,5].contains(&cards.len()) || cards.len() < self.supplied_board_len
            || cards.len() < self.board_len || known_seats.iter().any(|&p|p>=self.n) {
            return Err("invalid or shrinking external board prefix".into());
        }
        if self.deck[base..base+self.supplied_board_len] != cards[..self.supplied_board_len] {
            return Err("external board changed a previously supplied card".into());
        }
        let mut used = [false;52];
        for &c in cards.iter().chain(known_seats.iter().flat_map(|&p|self.holes[p].iter())) {
            if c >= 52 || used[c as usize] {return Err("duplicate or invalid external card".into());}
            used[c as usize] = true;
        }
        let mut holes = self.holes;
        for p in 0..self.n {
            if known_seats.contains(&p) {continue;}
            for c in &mut holes[p] {
                if *c >= 52 || used[*c as usize] {
                    *c = (0..52u8).find(|&x|!used[x as usize]).ok_or("no unused cards")?;
                }
                used[*c as usize] = true;
            }
        }
        let mut deck = [0;52];
        for p in 0..self.n {deck[2*p..2*p+2].copy_from_slice(&holes[p]);}
        deck[base..base+cards.len()].copy_from_slice(cards);
        let mut remaining=(0..52u8).filter(|&c|!used[c as usize]);
        for c in &mut deck[base+cards.len()..] {*c=remaining.next().ok_or("incomplete external deal")?;}
        self.holes=holes;
        self.deck=deck;
        self.board[..self.board_len].copy_from_slice(&cards[..self.board_len]);
        self.supplied_board_len=cards.len();
        Ok(())
    }

    // --- internals -------------------------------------------------------

    fn commit(&mut self, p: usize, amount: u32) {
        debug_assert!(amount <= self.stacks[p]);
        self.stacks[p] -= amount;
        self.street_commit[p] += amount;
        self.hand_commit[p] += amount;
        if self.stacks[p] == 0 {
            self.allin[p] = true;
        }
    }

    /// Next seat after `from` that still needs to act this street.
    fn next_actor(&self, from: usize) -> Option<usize> {
        for i in 1..=self.n {
            let q = (from + i) % self.n;
            if !self.folded[q]
                && !self.allin[q]
                && (!self.acted[q] || self.street_commit[q] != self.current_bet)
            {
                return Some(q);
            }
        }
        None
    }

    fn street_over(&self) -> bool {
        (0..self.n).all(|p| {
            self.folded[p]
                || self.allin[p]
                || (self.acted[p] && self.street_commit[p] == self.current_bet)
        })
    }

    fn advance(&mut self, just_acted: usize) {
        if self.live_count() == 1 {
            self.terminal = true;
            return;
        }
        if !self.street_over() {
            self.to_act = self
                .next_actor(just_acted)
                .expect("street not over but nobody to act");
            return;
        }
        if self.street == Street::River {
            self.terminal = true;
            return;
        }
        self.begin_street(self.street.next());
    }

    fn begin_street(&mut self, street: Street) {
        self.street = street;
        self.deal_board_for_street();
        self.street_commit = [0; MAX_PLAYERS];
        self.current_bet = 0;
        self.min_raise_inc = self.bb;
        self.n_raises = 0;
        self.acted = [false; MAX_PLAYERS];

        let can_act = (0..self.n)
            .filter(|&p| !self.folded[p] && !self.allin[p])
            .count();
        if can_act <= 1 {
            // No more betting possible: run the board out.
            self.fast_forward_to_showdown();
            return;
        }
        // First to act: left of the button (heads-up this is the non-button).
        self.to_act = self
            .next_actor(self.button)
            .expect("betting street with nobody to act");
    }

    fn deal_board_for_street(&mut self) {
        let base = 2 * self.n;
        let want = match self.street {
            Street::Preflop => 0,
            Street::Flop => 3,
            Street::Turn => 4,
            Street::River => 5,
        };
        while self.board_len < want {
            self.board[self.board_len] = self.deck[base + self.board_len];
            self.board_len += 1;
        }
    }

    fn fast_forward_to_showdown(&mut self) {
        while self.street != Street::River {
            self.street = self.street.next();
        }
        self.deal_board_for_street();
        self.terminal = true;
    }

    // --- accessors -------------------------------------------------------

    pub fn num_players(&self) -> usize {
        self.n
    }
    #[allow(dead_code)]
    pub fn button(&self) -> usize {
        self.button
    }
    pub fn to_act(&self) -> usize {
        self.to_act
    }
    pub fn street(&self) -> Street {
        self.street
    }
    pub fn board(&self) -> &[Card] {
        &self.board[..self.board_len]
    }
    pub fn hole(&self, p: usize) -> [Card; 2] {
        self.holes[p]
    }
    pub fn is_terminal(&self) -> bool {
        self.terminal
    }
    pub fn current_bet(&self) -> u32 {
        self.current_bet
    }
    pub fn street_commit(&self, p: usize) -> u32 {
        self.street_commit[p]
    }
    #[allow(dead_code)]
    pub fn hand_commit(&self, p: usize) -> u32 {
        self.hand_commit[p]
    }
    pub fn stack(&self, p: usize) -> u32 {
        self.stacks[p]
    }
    pub fn folded(&self, p: usize) -> bool {
        self.folded[p]
    }
    #[allow(dead_code)]
    pub fn all_in(&self, p: usize) -> bool {
        self.allin[p]
    }
    pub fn n_raises(&self) -> u8 {
        self.n_raises
    }
    #[allow(dead_code)]
    pub fn big_blind(&self) -> u32 {
        self.bb
    }

    /// Total chips in the pot (all commitments this hand).
    pub fn pot(&self) -> u32 {
        self.hand_commit[..self.n].iter().sum()
    }

    /// Amount the player to act must add to call.
    pub fn to_call(&self) -> u32 {
        self.current_bet - self.street_commit[self.to_act]
    }

    pub fn can_check(&self) -> bool {
        self.to_call() == 0
    }

    pub fn live_count(&self) -> usize {
        (0..self.n).filter(|&p| !self.folded[p]).count()
    }

    /// Legal (min_raise_to, max_raise_to) for the player to act, or None if
    /// raising is impossible (calling would already be all-in or match exactly).
    pub fn raise_bounds(&self) -> Option<(u32, u32)> {
        self.raise_bounds_for(self.to_act)
    }

    pub fn raise_rights_mask(&self)->u8 {
        (0..self.n).fold(0u8,|mask,p|if self.raise_bounds_for(p).is_some(){mask|(1<<p)}else{mask})
    }

    fn raise_bounds_for(&self,p:usize)->Option<(u32,u32)> {
        if self.folded[p] || self.allin[p] {return None;}
        let max_to = self.street_commit[p] + self.stacks[p];
        if max_to <= self.current_bet {
            return None;
        }
        if self.is_zoom8() {
            // Several short all-ins together can reopen action for a seat
            // that previously acted, once it faces a full raise in total.
            if self.acted[p] && self.current_bet-self.street_commit[p] < self.min_raise_inc {
                return None;
            }
            if !(0..self.n).any(|q| q != p && !self.folded[q] && !self.allin[q]) {
                return None;
            }
        }
        let min_to = (self.current_bet + self.min_raise_inc).min(max_to);
        Some((min_to, max_to))
    }
}

// ---------------------------------------------------------------------------
// Tests (written first, TDD)
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{fresh_deck, parse_cards};
    use rand::seq::SliceRandom;
    use rand::{Rng, SeedableRng};
    use PlayerAction::{CheckCall, Fold, RaiseTo};

    /// Deck whose first cards are exactly `front` (parsed), rest arbitrary.
    fn deck_with_front(front: &str) -> [Card; 52] {
        let front = parse_cards(front).unwrap();
        let mut deck = [0u8; 52];
        let mut used = [false; 52];
        for (i, &c) in front.iter().enumerate() {
            deck[i] = c;
            used[c as usize] = true;
        }
        let mut idx = front.len();
        for c in 0..52u8 {
            if !used[c as usize] {
                deck[idx] = c;
                idx += 1;
            }
        }
        deck
    }

    fn cfg(n: usize) -> HandConfig {
        HandConfig {
            num_players: n,
            ..HandConfig::default()
        }
    }

    #[test]
    fn zoom_live_straddle_preserves_option_in_each_button_position() {
        let stacks = [5000, 7500, 10_000, 12_500, 15_000, 20_000, 25_000, 30_000];
        for button in 0..8 {
            let mut hand = Hand::new_zoom8(&cfg(8), button, fresh_deck(), &stacks, &ZoomRules::default());
            let straddler = (button + 3) % 8;
            let first = (button + 4) % 8;
            assert_eq!(hand.to_act(), first);
            assert_eq!(hand.pot(), 350);
            assert_eq!(hand.street_commit(straddler), 200);
            assert_eq!(hand.raise_bounds(), Some((400, stacks[first])));
            for open_to in [400, 500] {
                let mut opened = hand.clone();
                opened.apply(RaiseTo(open_to));
                assert_eq!(opened.current_bet(), open_to);
                assert_eq!(opened.n_raises(), 1);
            }
            for _ in 0..7 {
                hand.apply(CheckCall);
            }
            assert_eq!(hand.pot(), 1600);
            assert_eq!(hand.to_act(), straddler);
            assert!(hand.can_check());
            assert_eq!(hand.raise_bounds(), Some((400, stacks[straddler])));
            hand.apply(CheckCall);
            assert_eq!(hand.street(), Street::Flop);
            assert_eq!(hand.to_act(), (button + 1) % 8);
            assert_eq!(hand.raise_bounds().unwrap().0, 100);
        }
    }

    #[test]
    fn zoom_rake_switch_excludes_the_unmatched_open() {
        for (rake_preflop, fee) in [(false, 0), (true, 27)] {
            let rules = ZoomRules { rake_preflop, ..ZoomRules::default() };
            let mut h = Hand::new_zoom8(&cfg(8), 0, fresh_deck(), &[10_000; 8], &rules);
            h.apply(RaiseTo(3000));
            while !h.is_terminal() {
                h.apply(Fold);
            }
            // 350 in forced bets plus 200 of the open matched by the straddle.
            assert_eq!(h.rake_chips(), fee);
            assert_eq!(h.utilities()[4], 350 - fee as i64);
            assert_eq!(h.utilities().iter().sum::<i64>(), -(fee as i64));
        }
    }

    #[test]
    fn zoom_rake_caps_once_across_allin_main_side_and_uncalled_chips() {
        // Seats 4/5/6 have AA/KK/QQ. Royal-club runout splits each eligible pot.
        let deck = deck_with_front(
            "2d 3d 4d 5d 6d 7d 8d 9d As Ah Ks Kh Qs Qh 2s 3s Tc Jc Qc Kc Ac",
        );
        let stacks = [10_000,10_000,10_000,10_000,5000,10_000,15_000,10_000];
        let mut hand = Hand::new_zoom8(&cfg(8), 0, deck, &stacks, &ZoomRules::default());
        hand.apply(RaiseTo(5000)); // seat 4 all in
        hand.apply(RaiseTo(10_000)); // seat 5 all in
        hand.apply(RaiseTo(15_000)); // seat 6 all in
        while !hand.is_terminal() {
            hand.apply(Fold);
        }
        assert_eq!(hand.board().len(), 5);
        assert_eq!(hand.rake_chips(), 500);
        let u = hand.utilities();
        assert_eq!(u.iter().sum::<i64>(), -500);
        // Deepest player's last 5000 are returned in full. Seats 5 and 6
        // invested the same matched amount and split the same two pots.
        assert!((u[5] - u[6]).abs() <= 2);
    }

    #[test]
    fn zoom_tie_assigns_one_odd_chip_per_pot_left_of_button() {
        let deck = deck_with_front(
            "2d 3d 4d 5d 6d 7d 8d 9d As Ah Ks Kh Qs Qh 2s 3s Tc Jc Qc Kc Ac",
        );
        let mut hand = Hand::new_zoom8(&cfg(8), 1, deck, &[10_000; 8], &ZoomRules::default());
        hand.apply(Fold); // 5
        hand.apply(RaiseTo(401)); // 6
        hand.apply(Fold); // 7
        hand.apply(CheckCall); // 0
        for _ in 0..4 {
            hand.apply(Fold);
        }
        while !hand.is_terminal() {
            hand.apply(CheckCall);
        }
        // Two live players with equal commitments, three folded blinds, one
        // pot. The royal flush on the board splits 1152 - 57 = 1095.
        assert_eq!(hand.rake_chips(), 57);
        assert_eq!(hand.utilities()[0], 146);
        assert_eq!(hand.utilities()[6], 147);
    }

    #[test]
    fn zoom_side_pot_rake_matches_the_eligible_winners() {
        let deck = deck_with_front(
            "2d 3d 4d 5d 6d 7d 8d 9d As Ah Ks Kh Qs Qh 2s 3s 2c 7h 9s Jh 4c",
        );
        let stacks = [10_000, 10_000, 10_000, 10_000, 5000, 10_000, 15_000, 10_000];
        let mut hand = Hand::new_zoom8(&cfg(8), 0, deck, &stacks, &ZoomRules::default());
        hand.apply(RaiseTo(5000));
        hand.apply(RaiseTo(10_000));
        hand.apply(RaiseTo(15_000));
        while !hand.is_terminal() {
            hand.apply(Fold);
        }
        // AA takes 15,350 minus 302 of the 500 fee. KK takes 10,000 less
        // the remaining 198. QQ gets an unraked 5,000 excess back.
        assert_eq!(hand.utilities(), [0, -50, -100, -200, 10_048, -198, -10_000, 0]);
    }

    #[test]
    fn zoom_short_allins_require_a_cumulative_full_raise_to_reopen() {
        let stacks = [12_000, 12_000, 12_000, 12_000, 12_000, 6000, 8000, 12_000];
        let new_hand = || Hand::new_zoom8(&cfg(8), 0, fresh_deck(), &stacks, &ZoomRules::default());
        let mut hand = new_hand();
        hand.apply(RaiseTo(4000)); // full increment = 3800
        hand.apply(RaiseTo(6000)); // 2000 short
        let mut single_short = hand.clone();
        single_short.apply(CheckCall);
        while single_short.to_act() != 4 {
            single_short.apply(Fold);
        }
        assert_eq!(single_short.to_call(), 2000);
        assert_eq!(single_short.raise_bounds(), None);

        hand.apply(RaiseTo(8000)); // cumulative 4000 > 3800
        let mut no_opponent_can_respond = hand.clone();
        while no_opponent_can_respond.to_act() != 4 {
            no_opponent_can_respond.apply(Fold);
        }
        assert_eq!(no_opponent_can_respond.raise_bounds(), None);
        hand.apply(CheckCall); // seat 7 still has chips
        while hand.to_act() != 4 {
            hand.apply(Fold);
        }
        assert_eq!(hand.raise_bounds(), Some((11_800, 12_000)));
    }

    #[test]
    fn blinds_posted_and_utg_first() {
        let h = Hand::new(&cfg(6), 0, fresh_deck());
        assert_eq!(h.to_act(), 3); // UTG
        assert_eq!(h.pot(), 150);
        assert_eq!(h.current_bet(), 100);
        assert_eq!(h.stack(1), 9_950);
        assert_eq!(h.stack(2), 9_900);
        assert_eq!(h.street(), Street::Preflop);
        assert_eq!(h.to_call(), 100);
        assert!(!h.is_terminal());
    }

    #[test]
    fn fold_around_bb_wins_blinds() {
        let mut h = Hand::new(&cfg(6), 0, fresh_deck());
        for _ in 0..5 {
            h.apply(Fold); // 3, 4, 5, 0, SB
        }
        assert!(h.is_terminal());
        let u = h.utilities();
        assert_eq!(u[2], 50); // BB wins SB's 50
        assert_eq!(u[1], -50);
        assert_eq!(u.iter().sum::<i64>(), 0);
    }

    #[test]
    fn bb_gets_option_then_flop_order() {
        let mut h = Hand::new(&cfg(6), 0, fresh_deck());
        for _ in 0..4 {
            h.apply(Fold); // 3, 4, 5, 0
        }
        h.apply(CheckCall); // SB completes
        assert!(!h.is_terminal(), "BB must get the option");
        assert_eq!(h.to_act(), 2);
        assert!(h.can_check());
        h.apply(CheckCall); // BB checks
        assert_eq!(h.street(), Street::Flop);
        assert_eq!(h.board().len(), 3);
        assert_eq!(h.to_act(), 1); // SB first postflop
        assert_eq!(h.current_bet(), 0);
    }

    #[test]
    fn heads_up_blind_order() {
        let mut h = Hand::new(&cfg(2), 0, fresh_deck());
        // Button posts SB and acts first preflop.
        assert_eq!(h.to_act(), 0);
        assert_eq!(h.to_call(), 50);
        h.apply(CheckCall);
        assert_eq!(h.to_act(), 1); // BB option
        h.apply(CheckCall);
        assert_eq!(h.street(), Street::Flop);
        assert_eq!(h.to_act(), 1); // non-button first postflop
    }

    #[test]
    fn min_raise_rules_and_clamping() {
        let mut h = Hand::new(&cfg(6), 0, fresh_deck());
        assert_eq!(h.raise_bounds(), Some((200, 10_000)));
        h.apply(RaiseTo(300)); // open to 300, increment 200
        assert_eq!(h.current_bet(), 300);
        assert_eq!(h.raise_bounds(), Some((500, 10_000)));
        h.apply(RaiseTo(400)); // below min: clamped up to 500
        assert_eq!(h.current_bet(), 500);
        // A raise beyond stack clamps to all-in.
        h.apply(RaiseTo(50_000));
        assert_eq!(h.current_bet(), 10_000);
        assert!(h.all_in(5));
    }

    #[test]
    fn check_down_to_showdown_best_hand_wins() {
        // p0 has AA and flops top set; everyone calls preflop and checks down.
        let deck = deck_with_front(
            "As Ah 2c 7d 2d 7h 2h 7s 3c 8d 3d 8h \
             Ac Kc Qd Js 9h",
        );
        let mut h = Hand::new(&cfg(6), 0, deck);
        for _ in 0..5 {
            h.apply(CheckCall); // 3,4,5,0 call; SB completes
        }
        h.apply(CheckCall); // BB checks
        for _ in 0..3 {
            assert!(!h.is_terminal());
            for _ in 0..6 {
                h.apply(CheckCall); // check around
            }
        }
        assert!(h.is_terminal());
        let u = h.utilities();
        assert_eq!(u[0], 500);
        for &x in &u[1..6] {
            assert_eq!(x, -100);
        }
    }

    /// Regression for the Python bug: multi-way all-in preflop must terminate
    /// immediately with a full runout, not loop forever.
    #[test]
    fn multiway_allin_fast_forwards_to_showdown() {
        let mut h = Hand::new(&cfg(6), 0, fresh_deck());
        h.apply(RaiseTo(10_000)); // UTG shoves
        for _ in 0..5 {
            assert!(!h.is_terminal());
            assert_eq!(h.raise_bounds(), None); // equal stacks: only call/fold
            h.apply(CheckCall);
        }
        assert!(h.is_terminal());
        assert_eq!(h.board().len(), 5);
        let u = h.utilities();
        assert_eq!(u.iter().sum::<i64>(), 0);
        for &x in &u[..6] {
            assert!(x >= -10_000);
        }
    }

    #[test]
    fn side_pot_short_stack_only_wins_main_pot() {
        // p0 short with the best hand, p1 second best, p2 worst.
        let deck = deck_with_front("As Ah Ks Kh 2c 7d 3c 9d Jh 4s 8c");
        let mut h = Hand::new_with_stacks(&cfg(3), 0, deck, &[1_000, 5_000, 5_000]);
        assert_eq!(h.to_act(), 0);
        h.apply(RaiseTo(1_000)); // short stack all-in
        h.apply(RaiseTo(5_000)); // SB shoves over
        h.apply(CheckCall); // BB calls all-in
        assert!(h.is_terminal());
        let u = h.utilities();
        // Main pot 3000 to p0 (AA); side pot 8000 to p1 (KK > 72o).
        assert_eq!(u[0], 2_000);
        assert_eq!(u[1], 3_000);
        assert_eq!(u[2], -5_000);
        assert_eq!(u.iter().sum::<i64>(), 0);
    }

    #[test]
    fn uncalled_bet_is_returned() {
        let mut h = Hand::new(&cfg(6), 0, fresh_deck());
        h.apply(RaiseTo(1_000));
        for _ in 0..5 {
            h.apply(Fold);
        }
        assert!(h.is_terminal());
        let u = h.utilities();
        assert_eq!(u[3], 150); // wins only the blinds; own 1000 returned
        assert_eq!(u[1], -50);
        assert_eq!(u[2], -100);
        assert_eq!(u.iter().sum::<i64>(), 0);
    }

    /// A short all-in raise still forces the earlier bettor to respond
    /// (the exact situation that never resolved in the Python engine).
    #[test]
    fn short_allin_raise_must_be_called() {
        let deck = deck_with_front("2c 7d 2d 7h As Ah 3c 9d Jh 4s 8c");
        let mut h = Hand::new_with_stacks(&cfg(3), 0, deck, &[5_000, 5_000, 250]);
        h.apply(RaiseTo(200)); // p0 min-raises
        h.apply(Fold); // SB folds
        assert_eq!(h.raise_bounds(), Some((250, 250))); // BB can only shove short
        h.apply(RaiseTo(250)); // short all-in raise
        assert!(!h.is_terminal(), "p0 must get to call the extra 50");
        assert_eq!(h.to_act(), 0);
        assert_eq!(h.to_call(), 50);
        h.apply(CheckCall);
        assert!(h.is_terminal()); // runout: p2's aces win
        let u = h.utilities();
        assert_eq!(u[2], 300); // pot 550 (250+250+50) minus own 250
        assert_eq!(u[0], -250);
        assert_eq!(u[1], -50);
    }

    #[test]
    fn resample_hidden_keeps_hero_and_board_no_duplicates() {
        let mut rng = rand::rngs::SmallRng::seed_from_u64(5);
        let mut deck = fresh_deck();
        deck.shuffle(&mut rng);
        let mut h = Hand::new(&cfg(6), 0, deck);
        // Get to the flop: everyone calls, BB checks.
        for _ in 0..6 {
            h.apply(CheckCall);
        }
        assert_eq!(h.street(), Street::Flop);
        let hero_hole = h.hole(2);
        let board_before: Vec<Card> = h.board().to_vec();

        for _ in 0..50 {
            h.resample_hidden(Some(2), &mut rng);
            assert_eq!(h.hole(2), hero_hole);
            assert_eq!(h.board(), &board_before[..]);
            // All dealt cards distinct, and future board draws distinct too.
            let mut seen = std::collections::HashSet::new();
            for p in 0..6 {
                for c in h.hole(p) {
                    assert!(seen.insert(c), "duplicate card after resample");
                }
            }
            for &c in h.board() {
                assert!(seen.insert(c));
            }
            // Run a clone to the river: full board must stay collision-free.
            let mut probe = h.clone();
            while !probe.is_terminal() {
                probe.apply(CheckCall);
            }
            for &c in &probe.board()[3..] {
                assert!(seen.insert(c), "future board card collides");
            }
        }
    }

    #[test]
    fn resample_hidden_with_places_requested_holes() {
        let mut rng = rand::rngs::SmallRng::seed_from_u64(6);
        let mut deck = fresh_deck();
        deck.shuffle(&mut rng);
        let mut h = Hand::new(&cfg(6), 0, deck);
        for _ in 0..6 {
            h.apply(CheckCall);
        }
        assert_eq!(h.street(), Street::Flop);
        let board_before: Vec<Card> = h.board().to_vec();

        // Pick two combos that don't collide with the board.
        let free: Vec<Card> = (0..52u8)
            .filter(|c| !board_before.contains(c))
            .collect();
        let (w1, w2) = ([free[0], free[1]], [free[2], free[3]]);

        for _ in 0..50 {
            let mut want: [Option<[Card; 2]>; MAX_PLAYERS] = [None; MAX_PLAYERS];
            want[1] = Some(w1);
            want[4] = Some(w2);
            h.resample_hidden_with(&want, &mut rng);
            assert_eq!(h.hole(1), w1);
            assert_eq!(h.hole(4), w2);
            assert_eq!(h.board(), &board_before[..]);
            let mut seen = std::collections::HashSet::new();
            for p in 0..6 {
                for c in h.hole(p) {
                    assert!(seen.insert(c), "duplicate card after targeted resample");
                }
            }
            for &c in h.board() {
                assert!(seen.insert(c));
            }
            let mut probe = h.clone();
            while !probe.is_terminal() {
                probe.apply(CheckCall);
            }
            for &c in &probe.board()[3..] {
                assert!(seen.insert(c), "future board card collides");
            }
        }
    }

    /// Fuzz: random legal action sequences always terminate quickly,
    /// utilities are zero-sum, and nobody loses more than their stack.
    #[test]
    fn fuzz_random_playouts_terminate_zero_sum() {
        let mut rng = rand::rngs::SmallRng::seed_from_u64(7);
        for n in 2..=6usize {
            for _ in 0..2_000 {
                let mut deck = fresh_deck();
                deck.shuffle(&mut rng);
                let stacks: Vec<u32> =
                    (0..n).map(|_| rng.random_range(200..20_000)).collect();
                let button = rng.random_range(0..n);
                let mut h = Hand::new_with_stacks(&cfg(n), button, deck, &stacks);
                let mut steps = 0;
                while !h.is_terminal() {
                    steps += 1;
                    assert!(steps < 500, "hand did not terminate");
                    let r = rng.random_range(0..100);
                    let a = if r < 50 {
                        CheckCall
                    } else if r < 75 && h.to_call() > 0 {
                        Fold
                    } else if let Some((lo, hi)) = h.raise_bounds() {
                        RaiseTo(rng.random_range(lo..=hi))
                    } else {
                        CheckCall
                    };
                    h.apply(a);
                }
                let u = h.utilities();
                assert_eq!(u[..n].iter().sum::<i64>(), 0, "not zero-sum");
                for p in 0..n {
                    assert!(u[p] >= -(stacks[p] as i64), "lost more than stack");
                }
            }
        }
    }
}

#[cfg(test)]
mod voluntary_fold_tests {
    use super::*;
    #[test]
    fn voluntary_fold_preserves_pending_actor_and_paid_blind() {
        let cfg=HandConfig{num_players:8,stack:20000,sb:100,bb:200};
        let mut h=Hand::new_zoom8(&cfg,7,crate::cards::fresh_deck(),&[20000;8],&ZoomRules::default());
        assert_eq!(h.hand_commit(0),100);
        let actor=h.to_act();
        h.fold_seat(0).unwrap();
        assert!(h.folded(0)); assert_eq!(h.to_act(),actor);
        while !h.is_terminal(){h.apply(PlayerAction::CheckCall);}
        assert_eq!(h.utilities()[0],-100);
        assert_eq!(h.utilities().iter().sum::<i64>(),-(h.rake_chips() as i64));
        assert!(h.fold_seat(1).is_err());
    }
    #[test]
    fn voluntary_fold_allin_rejected_and_free_check_relinquishes_eligibility() {
        let cfg=HandConfig{num_players:8,stack:20000,sb:100,bb:200};
        let mut h=Hand::new_zoom8(&cfg,0,crate::cards::fresh_deck(),&[20000;8],&ZoomRules::default());
        while h.street()==Street::Preflop {h.apply(PlayerAction::CheckCall);}
        assert!(h.can_check()); let seat=h.to_act(); h.fold_seat(seat).unwrap(); assert!(h.folded(seat));
        let mut h=Hand::new_zoom8(&cfg,0,crate::cards::fresh_deck(),&[100;8],&ZoomRules::default());
        assert!(h.all_in(1)); let before=h.clone(); assert!(h.fold_seat(1).is_err()); assert_eq!(h.to_act(),before.to_act()); assert_eq!(h.folded(1),before.folded(1));
    }
}

#[cfg(test)]
mod voluntary_fold_settlement_tests {
    use super::*;
    fn raised(stacks: [u32;8]) -> Hand {
        let cfg=HandConfig{num_players:8,stack:20000,sb:100,bb:200};
        let mut h=Hand::new_zoom8(&cfg,4,crate::cards::fresh_deck(),&stacks,&ZoomRules::default());
        assert_eq!(h.to_act(),0);
        h.apply(PlayerAction::RaiseTo(19000)); h
    }
    #[test]
    fn voluntary_fold_refunds_unique_unmatched_excess_at_showdown() {
        let mut h=raised([20000,10000,10000,10000,10000,10000,10000,10000]);
        h.fold_seat(0).unwrap();
        while !h.is_terminal(){h.apply(PlayerAction::CheckCall);}
        assert_eq!(h.pot(),89000); assert_eq!(h.rake_chips(),1000);
        assert_eq!(h.utilities().iter().sum::<i64>(),-1000);
        assert_eq!(h.utilities()[0],-10000,"uncalled 9000 must return even after fold");
    }
    #[test]
    fn voluntary_fold_refunds_unique_excess_with_one_survivor() {
        let mut h=raised([20000,10000,10000,10000,10000,10000,10000,10000]);
        h.fold_seat(0).unwrap();
        while !h.is_terminal(){h.apply(PlayerAction::Fold);}
        assert_eq!(h.live_count(),1); assert_eq!(h.rake_chips(),0);
        assert_eq!(h.utilities().iter().sum::<i64>(),0);
        assert_eq!(h.utilities()[0],-400,"only 400 of folded raise was covered");
        assert_eq!(h.utilities()[7],700);
    }
    #[test]
    fn voluntary_fold_matched_dead_money_above_all_live_levels_is_awarded() {
        let mut h=raised([30000,30000,10000,10000,10000,10000,10000,10000]);
        h.apply(PlayerAction::CheckCall); // second deep seat matches 19000
        h.fold_seat(0).unwrap(); h.fold_seat(1).unwrap();
        while !h.is_terminal(){h.apply(PlayerAction::CheckCall);}
        assert_eq!(h.pot(),98000); assert_eq!(h.rake_chips(),1000);
        let u=h.utilities();
        assert_eq!(u.iter().sum::<i64>(),-1000);
        assert_eq!(u[0],-19000); assert_eq!(u[1],-19000);
    }
    #[test]
    fn voluntary_fold_refund_and_matched_dead_tail_can_coexist() {
        let cfg=HandConfig{num_players:8,stack:50000,sb:100,bb:200};
        let mut h=Hand::new_zoom8(&cfg,4,crate::cards::fresh_deck(),&[50000,40000,40000,10000,10000,10000,10000,10000],&ZoomRules::default());
        h.apply(PlayerAction::RaiseTo(15000));
        h.apply(PlayerAction::CheckCall);
        h.apply(PlayerAction::RaiseTo(30000));
        while h.to_act()!=0 { h.apply(PlayerAction::CheckCall); }
        h.apply(PlayerAction::RaiseTo(45000));
        h.fold_seat(0).expect("seat0"); h.fold_seat(1).expect("seat1"); h.fold_seat(2).expect("seat2");
        assert!(h.is_terminal()); assert_eq!(h.rake_chips(),1000);
        let u=h.utilities();
        assert_eq!(u.iter().sum::<i64>(),-1000);
        assert_eq!(u[0],-30000); assert_eq!(u[1],-15000); assert_eq!(u[2],-30000);
    }
    #[test]
    fn voluntary_fold_fuzz_preserves_every_tick_across_side_pots() {
        use rand::SeedableRng;
        use rand::seq::SliceRandom;
        let mut rng=SmallRng::seed_from_u64(903771);
        let cfg=HandConfig{num_players:8,stack:20000,sb:100,bb:200};
        for case in 0..1000 {
            let stacks=std::array::from_fn::<_,8,_>(|_|rng.random_range(1000..60000));
            let mut deck=crate::cards::fresh_deck(); deck.shuffle(&mut rng);
            let rules=ZoomRules{rake_preflop:case%2==0,..ZoomRules::default()};
            let mut h=Hand::new_zoom8(&cfg,rng.random_range(0..8),deck,&stacks,&rules);
            let mut moves=0;
            while !h.is_terminal() {
                if rng.random_range(0..5)==0 {
                    let _=h.fold_seat(rng.random_range(0..8));
                } else {
                    let a=match rng.random_range(0..4) {
                        0=>PlayerAction::Fold,
                        1=>h.raise_bounds().map(|b|PlayerAction::RaiseTo(b.0)).unwrap_or(PlayerAction::CheckCall),
                        2=>h.raise_bounds().map(|b|PlayerAction::RaiseTo(b.1)).unwrap_or(PlayerAction::CheckCall),
                        _=>PlayerAction::CheckCall,
                    };
                    h.apply(a);
                }
                moves+=1; assert!(moves<2000,"case {case} failed to terminate");
            }
            let u=h.utilities();
            assert_eq!(u.iter().sum::<i64>(),-(h.rake_chips() as i64),"case {case}: {h:?}");
            for seat in 0..8 { assert!(u[seat]>=-i64::from(stacks[seat])); }
        }
    }
}
