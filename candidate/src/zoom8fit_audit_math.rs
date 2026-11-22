//! Independent exact poker mechanics for the Teacher audit.

use crate::cards::{fresh_deck, parse_cards, Card};
use crate::engine::{Hand, PlayerAction, Street};
use crate::eval::eval7;
use crate::zoom8mix::{deal, Fees};
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use serde_json::{json, Value};
use std::cmp::Ordering;
use std::collections::BTreeMap;

const SEATS: usize = 8;
const BB: u32 = 200;
const ALL: [usize; SEATS] = [0, 1, 2, 3, 4, 5, 6, 7];
use PlayerAction::{CheckCall, Fold, RaiseTo};

#[derive(Default)]
struct Audit {
    coverage: BTreeMap<&'static str, u64>,
    mismatches: BTreeMap<&'static str, u64>,
    examples: Vec<Value>,
}

impl Audit {
    fn count(&mut self, name: &'static str) {
        *self.coverage.entry(name).or_default() += 1;
    }

    fn check<T: PartialEq + std::fmt::Debug>(
        &mut self,
        category: &'static str,
        id: &str,
        expected: T,
        observed: T,
    ) {
        if expected != observed {
            *self.mismatches.entry(category).or_default() += 1;
            if self.examples.len() < 24 {
                self.examples.push(json!({
                    "category": category, "case": id,
                    "reference": format!("{expected:?}"), "engine": format!("{observed:?}")
                }));
            }
        }
    }
}

// Lexicographic key of category and significant ranks, with ace valued at 14.
// Every seven-card score explicitly enumerates all 21 five-card subsets.
type Rank = [u8; 6];

fn rank5(cards: [Card; 5]) -> Rank {
    let mut ranks = cards.map(|c| 2 + c / 4);
    ranks.sort_unstable_by(|a, b| b.cmp(a));
    let flush = cards.iter().all(|c| c % 4 == cards[0] % 4);
    let straight = if ranks == [14, 5, 4, 3, 2] {
        5
    } else if ranks.windows(2).all(|r| r[0] == r[1] + 1) {
        ranks[0]
    } else {
        0
    };
    if flush || straight != 0 {
        return match (flush, straight) {
            (true, 0) => [5, ranks[0], ranks[1], ranks[2], ranks[3], ranks[4]],
            (true, _) => [8, straight, 0, 0, 0, 0],
            (false, _) => [4, straight, 0, 0, 0, 0],
        };
    }

    let mut counts = [0u8; 15];
    for rank in ranks {
        counts[rank as usize] += 1;
    }
    let mut groups = [(0, 0); 5];
    let mut group_count = 0;
    for rank in 2..15u8 {
        let count = counts[rank as usize];
        if count != 0 {
            groups[group_count] = (count, rank);
            group_count += 1;
        }
    }
    groups.sort_unstable_by(|a, b| b.cmp(a));
    let category = match (groups[0].0, groups[1].0) {
        (4, _) => 7,
        (3, 2) => 6,
        (3, _) => 3,
        (2, 2) => 2,
        (2, _) => 1,
        _ => 0,
    };
    [
        category,
        groups[0].1,
        groups[1].1,
        groups[2].1,
        groups[3].1,
        groups[4].1,
    ]
}

fn rank7(cards: [Card; 7]) -> Rank {
    let mut best = [0; 6];
    for omit_a in 0..6 {
        for omit_b in omit_a + 1..7 {
            let mut subset = [0; 5];
            let mut j = 0;
            for (i, card) in cards.into_iter().enumerate() {
                if i != omit_a && i != omit_b {
                    subset[j] = card;
                    j += 1;
                }
            }
            best = best.max(rank5(subset));
        }
    }
    best
}

fn seven(hole: [Card; 2], board: [Card; 5]) -> [Card; 7] {
    [
        hole[0], hole[1], board[0], board[1], board[2], board[3], board[4],
    ]
}

fn check_rank(audit: &mut Audit, id: &str, cards: [Card; 7]) -> Rank {
    let score = rank7(cards);
    let engine = eval7(&cards);
    let category = (engine >> 20) as usize;
    let lengths = [5, 4, 3, 3, 1, 5, 2, 2, 1];
    let mut decoded = [0; 6];
    decoded[0] = category as u8;
    for i in 0..lengths.get(category).copied().unwrap_or(0) {
        decoded[i + 1] = 2 + ((engine >> (16 - 4 * i)) & 15) as u8;
    }
    audit.check("hand_ranking", id, score, decoded);
    audit.count("rank_comparisons");
    score
}

#[derive(Debug)]
struct Settlement {
    net: [i64; SEATS],
    rake: u64,
    refund: [u64; SEATS],
    pots: Vec<(u8, u64)>,
    tied_pots: u32,
}

// Divide the money by contribution depth, returning singly owned chips first.
// Adjacent depths with identical eligibility are the same pot. In particular,
// an intervening folded commitment cannot create an extra split or odd chip.
fn settle(
    paid: [u32; SEATS],
    folded: [bool; SEATS],
    strength: [Rank; SEATS],
    button: usize,
    saw_flop: bool,
    fees: &Fees,
) -> Result<Settlement, String> {
    let depths: std::collections::BTreeSet<_> = paid.into_iter().filter(|&v| v > 0).collect();
    let mut pots: Vec<(u8, u64)> = Vec::new();
    let mut refund = [0; SEATS];
    let mut before = 0;
    for depth in depths {
        let participants: Vec<_> = ALL.into_iter().filter(|&p| paid[p] >= depth).collect();
        let layer = u64::from(depth - before);
        before = depth;
        if participants.len() == 1 {
            refund[participants[0]] += layer;
            continue;
        }
        let eligible = participants
            .iter()
            .filter(|&&p| !folded[p])
            .fold(0u8, |m, p| m | (1 << p));
        if eligible == 0 {
            return Err(format!(
                "matched chips without an eligible seat: paid={paid:?}, folded={folded:?}"
            ));
        }
        let total = layer * participants.len() as u64;
        match pots.last_mut() {
            Some((last, amount)) if *last == eligible => *amount += total,
            _ => pots.push((eligible, total)),
        }
    }
    let match_total: u64 = pots.iter().map(|&(_, amount)| amount).sum();
    let rake = if saw_flop || fees.rake_preflop {
        (match_total * u64::from(fees.rake_bps) / 10_000)
            .min(u64::from(BB) * u64::from(fees.cap_bb))
    } else {
        0
    };
    let mut net = ALL.map(|p| refund[p] as i64 - i64::from(paid[p]));
    let mut previous_fee = 0;
    let mut depth_amount = 0;
    let mut tied_pots = 0;
    for &(eligible, amount) in &pots {
        depth_amount += amount;
        let cumulative_fee = depth_amount * rake / match_total;
        let award = amount - (cumulative_fee - previous_fee);
        previous_fee = cumulative_fee;
        let mut contenders: Vec<_> = (1..=SEATS)
            .map(|offset| (button + offset) % SEATS)
            .filter(|&p| eligible & (1 << p) != 0)
            .collect();
        let max = contenders.iter().map(|&p| strength[p]).max().unwrap();
        contenders.retain(|&p| strength[p] == max);
        let count = contenders.len() as u64;
        tied_pots += u32::from(count > 1);
        for (i, p) in contenders.into_iter().enumerate() {
            net[p] += (award / count + u64::from((i as u64) < award % count)) as i64;
        }
    }
    Ok(Settlement {
        net,
        rake,
        refund,
        pots,
        tied_pots,
    })
}

fn terminal(audit: &mut Audit, id: &str, hand: &Hand, fees: &Fees) -> Result<Settlement, String> {
    let paid = ALL.map(|p| hand.hand_commit(p));
    let folded = ALL.map(|p| hand.folded(p));
    let mut strength = [[0; 6]; SEATS];
    if let Ok(board) = <[Card; 5]>::try_from(hand.board()) {
        for p in ALL.into_iter().filter(|&p| !folded[p]) {
            strength[p] = check_rank(audit, id, seven(hand.hole(p), board));
        }
    }
    let result = settle(
        paid,
        folded,
        strength,
        hand.button(),
        !hand.board().is_empty(),
        fees,
    )?;
    audit.check("rake", id, result.rake, hand.rake_chips());
    audit.check("payout", id, result.net, hand.utilities());
    audit.check(
        "chip_conservation",
        id,
        -(result.rake as i64),
        hand.utilities().iter().sum(),
    );
    audit.count("terminal_settlements");
    if hand.live_count() > 1 {
        audit.count("showdowns");
    }
    if hand.live_count() > 2 {
        audit.count("multiway_showdowns");
    }
    if result.pots.len() > 1 {
        audit.count("side_pots");
    }
    if result.refund.iter().any(|&chips| chips > 0) {
        audit.count("unmatched_refunds");
    }
    if result.tied_pots > 0 {
        audit.count("tied_pots");
    }
    if result.rake == u64::from(fees.cap_bb) * u64::from(BB) && result.rake > 0 {
        audit.count("capped_rake");
    }
    Ok(result)
}

// Quotes are derived from the previous voluntarily accepted price for each
// seat. An untouched seat has no previous price, including a posted straddle.
struct Ledger {
    price: u32,
    full_increment: u32,
    answered: [Option<u32>; SEATS],
}

impl Ledger {
    fn opening() -> Self {
        Self {
            price: 2 * BB,
            full_increment: 2 * BB,
            answered: [None; SEATS],
        }
    }

    fn next_street(&mut self) {
        *self = Self {
            price: 0,
            full_increment: BB,
            answered: [None; SEATS],
        };
    }

    fn quote(&self, hand: &Hand, seat: usize) -> Option<(u32, u32)> {
        let limit = hand.stack(seat) + hand.street_commit(seat);
        let may_reopen =
            self.answered[seat].map_or(true, |paid| self.price - paid >= self.full_increment);
        let can_answer = ALL
            .into_iter()
            .any(|p| p != seat && !hand.folded(p) && hand.stack(p) > 0);
        (!hand.folded(seat)
            && hand.stack(seat) > 0
            && limit > self.price
            && may_reopen
            && can_answer)
            .then(|| ((self.price + self.full_increment).min(limit), limit))
    }

    fn check(&self, audit: &mut Audit, id: &str, hand: &Hand) -> Option<(u32, u32)> {
        let actor = hand.to_act();
        let call = self.price.saturating_sub(hand.street_commit(actor));
        let quote = self.quote(hand, actor);
        let rights = ALL.into_iter().fold(0u8, |m, p| {
            m | (u8::from(self.quote(hand, p).is_some()) << p)
        });
        audit.check("call_price", id, call, hand.to_call());
        audit.check("bet_to_match", id, self.price, hand.current_bet());
        audit.check("legal_check", id, call == 0, hand.can_check());
        audit.check("legal_raise_bounds", id, quote, hand.raise_bounds());
        audit.check("legal_raise_rights", id, rights, hand.raise_rights_mask());
        audit.count("decision_quote_checks");
        audit.count(match hand.street() {
            Street::Preflop => "decisions_preflop",
            Street::Flop => "decisions_flop",
            Street::Turn => "decisions_turn",
            Street::River => "decisions_river",
        });
        quote
    }

    fn play(&mut self, audit: &mut Audit, id: &str, hand: &mut Hand, action: PlayerAction) {
        let actor = hand.to_act();
        let street = hand.street();
        let before = hand.stack(actor);
        let invested = hand.hand_commit(actor);
        let street_invested = hand.street_commit(actor);
        let cost = match action {
            Fold => 0,
            CheckCall => (self.price - street_invested).min(before),
            RaiseTo(target) => {
                let increment = target - self.price;
                if increment >= self.full_increment {
                    self.full_increment = increment;
                    audit.count("full_raises");
                } else {
                    audit.count("short_all_in_raises");
                }
                self.price = target;
                target - street_invested
            }
        };
        self.answered[actor] = Some(self.price);
        hand.apply(action);
        audit.check(
            "call_or_raise_payment",
            id,
            cost,
            before - hand.stack(actor),
        );
        audit.check(
            "chip_commitment",
            id,
            invested + cost,
            hand.hand_commit(actor),
        );
        if !hand.is_terminal() {
            let first = if hand.street() == street {
                actor
            } else {
                self.next_street();
                hand.button()
            };
            let next = (1..=SEATS).map(|i| (first + i) % SEATS).find(|&p| {
                !hand.folded(p) && hand.stack(p) > 0 && self.answered[p] != Some(self.price)
            });
            audit.check("action_order", id, next, Some(hand.to_act()));
        }
    }
}

fn fixed<const N: usize>(cards: &str) -> [Card; N] {
    parse_cards(cards).unwrap().try_into().unwrap()
}

fn fixed_deck(cards: impl IntoIterator<Item = (usize, Card)>) -> [Card; 52] {
    let mut deck = [u8::MAX; 52];
    let mut taken = [false; 52];
    for (i, card) in cards {
        assert!(!taken[card as usize] && deck[i] == u8::MAX);
        taken[card as usize] = true;
        deck[i] = card;
    }
    let mut unused = (0..52u8).filter(|&card| !taken[card as usize]);
    for card in deck.iter_mut().filter(|c| **c == u8::MAX) {
        *card = unused.next().unwrap();
    }
    deck
}

fn opening(audit: &mut Audit, id: &str, hand: &Hand) {
    let button = hand.button();
    let mut posted = [0; SEATS];
    for (i, value) in [BB / 2, BB, 2 * BB].into_iter().enumerate() {
        posted[(button + i + 1) % SEATS] = value;
    }
    audit.check(
        "blind_and_straddle_posts",
        id,
        posted,
        ALL.map(|p| hand.hand_commit(p)),
    );
    audit.check("opening_actor", id, (button + 4) % SEATS, hand.to_act());
    audit.check("opening_pot", id, 7 * BB / 2, hand.pot());
    audit.check("cash_chip_units", id, BB, hand.big_blind());
}

fn script(
    audit: &mut Audit,
    id: &str,
    hand: &mut Hand,
    ledger: &mut Ledger,
    actions: &[PlayerAction],
) -> Result<(), String> {
    for &action in actions {
        if hand.is_terminal() {
            return Err(format!("{id}: terminal before the fixture's final step"));
        }
        let quote = ledger.check(audit, id, hand);
        if let RaiseTo(to) = action {
            if !quote.is_some_and(|(lo, hi)| (lo..=hi).contains(&to)) {
                return Err(format!(
                    "{id}: fixture has an invalid raise to {to}, from {quote:?}"
                ));
            }
        }
        ledger.play(audit, id, hand, action);
    }
    Ok(())
}

fn random_hands(audit: &mut Audit, seed: u64, cases: u32, fees: &Fees) -> Result<(), String> {
    let mut rng = SmallRng::seed_from_u64(seed);
    for i in 0..cases {
        let id = format!("random_{i}");
        let mut deck = fresh_deck();
        deck.shuffle(&mut rng);
        let stacks = ALL.map(|_| rng.random_range(50 * BB..=300 * BB));
        let mut hand = deal(deck, &stacks, fees, i as usize % SEATS);
        opening(audit, &id, &hand);
        let mut ledger = Ledger::opening();
        let mut actor_count = 0;
        while !hand.is_terminal() {
            actor_count += 1;
            if actor_count > 512 {
                return Err(format!("{id}: hand did not terminate after 512 actions"));
            }
            let quote = ledger.check(audit, &id, &hand);
            let draw: u32 = rng.random_range(0..100);
            let action = match quote {
                Some((lo, hi)) if draw < 26 => RaiseTo(match rng.random_range(0..5) {
                    0 => hi,
                    1 | 2 => lo,
                    _ => rng.random_range(lo..=hi),
                }),
                _ if draw >= 70 && hand.street_commit(hand.to_act()) < ledger.price => Fold,
                _ => CheckCall,
            };
            ledger.play(audit, &id, &mut hand, action);
        }
        terminal(audit, &id, &hand, fees)?;
        audit.count("random_hands");
    }
    Ok(())
}

fn fixtures(audit: &mut Audit, fees: &Fees) -> Result<(), String> {
    for button in ALL {
        let mut hand = deal(fresh_deck(), &[100 * BB; SEATS], fees, button);
        let mut ledger = Ledger::opening();
        let id = format!("live_straddle_button_{button}");
        opening(audit, &id, &hand);
        script(audit, &id, &mut hand, &mut ledger, &[CheckCall; 7])?;
        let straddler = (button + 3) % SEATS;
        audit.check("live_straddle_option", &id, straddler, hand.to_act());
        audit.check(
            "live_straddle_minimum_raise",
            &id,
            Some((4 * BB, 100 * BB)),
            hand.raise_bounds(),
        );
        script(audit, &id, &mut hand, &mut ledger, &[CheckCall; 25])?;
        terminal(audit, &id, &hand, fees)?;
        audit.count("button_positions");
    }
    for enabled in [false, true] {
        let local = Fees {
            rake_preflop: enabled,
            ..fees.clone()
        };
        let id = if enabled {
            "raked_preflop"
        } else {
            "no_flop_no_drop"
        };
        let mut hand = deal(fresh_deck(), &[100 * BB; SEATS], &local, 0);
        script(
            audit,
            id,
            &mut hand,
            &mut Ledger::opening(),
            &[RaiseTo(6000), Fold, Fold, Fold, Fold, Fold, Fold, Fold],
        )?;
        let result = terminal(audit, id, &hand, &local)?;
        audit.check(
            "preflop_rake_switch",
            id,
            if enabled { 55 } else { 0 },
            result.rake,
        );
        audit.check("unmatched_refund", id, 5600, result.refund[4]);
        audit.count("preflop_rake_switch_cases");
    }

    for (id, board) in [
        ("capped_main_side_refund", fixed::<5>("2c 7h 9s Jh 4c")),
        ("royal_board_splits_main_side", fixed::<5>("Tc Jc Qc Kc Ac")),
    ] {
        let front = fixed::<16>("2d 3d 4d 5d 6d 7d 8d 9d As Ah Ks Kh Qs Qh 2s 3s");
        let deck = fixed_deck(front.into_iter().chain(board).enumerate());
        let stacks = [
            20_000, 20_000, 20_000, 20_000, 10_000, 20_000, 30_000, 20_000,
        ];
        let mut hand = deal(deck, &stacks, fees, 0);
        script(
            audit,
            id,
            &mut hand,
            &mut Ledger::opening(),
            &[
                RaiseTo(10_000),
                RaiseTo(20_000),
                RaiseTo(30_000),
                Fold,
                Fold,
                Fold,
                Fold,
                Fold,
            ],
        )?;
        let result = terminal(audit, id, &hand, fees)?;
        audit.check("capped_rake", id, 1000, result.rake);
        audit.check("unmatched_refund", id, 10_000, result.refund[6]);
        audit.check("side_pot_structure", id, 2, result.pots.len());
        if id == "capped_main_side_refund" {
            audit.check(
                "known_main_side_awards",
                id,
                [0, -100, -200, -400, 20_095, -395, -20_000, 0],
                result.net,
            );
        }
        audit.count("crafted_side_pot_cases");
    }

    let id = "one_odd_chip_goes_clockwise_from_button";
    let deck = fixed_deck(
        fixed::<5>("Tc Jc Qc Kc Ac")
            .into_iter()
            .enumerate()
            .map(|(i, c)| (16 + i, c)),
    );
    let mut hand = deal(deck, &[100 * BB; SEATS], fees, 1);
    let mut ledger = Ledger::opening();
    script(
        audit,
        id,
        &mut hand,
        &mut ledger,
        &[Fold, RaiseTo(802), Fold, CheckCall, Fold, Fold, Fold, Fold],
    )?;
    script(audit, id, &mut hand, &mut ledger, &[CheckCall; 6])?;
    let result = terminal(audit, id, &hand, fees)?;
    audit.check("odd_chip", id, 1, result.net[6] - result.net[0]);
    audit.count("odd_chip_cases");

    for (id, third, seventh, expected) in [
        ("single_short_does_not_reopen", CheckCall, CheckCall, None),
        (
            "cumulative_short_reopens",
            RaiseTo(16_000),
            CheckCall,
            Some((23_600, 24_000)),
        ),
        ("no_opponent_can_answer", RaiseTo(16_000), Fold, None),
    ] {
        let stacks = [
            24_000, 24_000, 24_000, 24_000, 24_000, 12_000, 16_000, 24_000,
        ];
        let mut hand = deal(fresh_deck(), &stacks, fees, 0);
        let mut ledger = Ledger::opening();
        script(
            audit,
            id,
            &mut hand,
            &mut ledger,
            &[
                RaiseTo(8000),
                RaiseTo(12_000),
                third,
                seventh,
                Fold,
                Fold,
                Fold,
                Fold,
            ],
        )?;
        audit.check("short_all_in_reopening", id, expected, hand.raise_bounds());
        while !hand.is_terminal() {
            script(audit, id, &mut hand, &mut ledger, &[CheckCall])?;
        }
        terminal(audit, id, &hand, fees)?;
        audit.count("crafted_short_all_in_cases");
    }
    Ok(())
}

fn rank_fixtures(audit: &mut Audit) {
    let fixtures = [
        ("high_card", "As Jd 9c 7s 5d 4h 2h", [0, 14, 11, 9, 7, 5]),
        ("pair_kickers", "As Ac Jd 9c 7s 4h 2h", [1, 14, 11, 9, 7, 0]),
        ("three_pairs", "As Ac Jd Jh 9c 9h 7s", [2, 14, 11, 9, 0, 0]),
        (
            "trips_kickers",
            "As Ac Ah Jd 9c 7s 2h",
            [3, 14, 11, 9, 0, 0],
        ),
        ("wheel", "As 2c 3h 4d 5s 8c 9h", [4, 5, 0, 0, 0, 0]),
        (
            "six_high_beats_wheel",
            "As 2c 3h 4d 5s 6c 9h",
            [4, 6, 0, 0, 0, 0],
        ),
        (
            "six_card_flush",
            "Ac Jc 9c 7c 5c 3c Ad",
            [5, 14, 11, 9, 7, 5],
        ),
        ("double_trips", "As Ac Ah Jd Jc Js 2h", [6, 14, 11, 0, 0, 0]),
        (
            "quad_board_kicker",
            "9c 9d 9s 9h 4h Kd Ah",
            [7, 9, 14, 0, 0, 0],
        ),
        (
            "wheel_straight_flush",
            "Ac 2c 3c 4c 5c Kd Qh",
            [8, 5, 0, 0, 0, 0],
        ),
        ("royal_flush", "Tc Jc Qc Kc Ac 2c As", [8, 14, 0, 0, 0, 0]),
    ];
    let mut categories = [false; 9];
    for (id, cards, expected) in fixtures {
        let score = check_rank(audit, id, fixed::<7>(cards));
        audit.check("known_rank_fixture", id, expected, score);
        categories[score[0] as usize] = true;
    }
    audit.coverage.insert(
        "ranking_categories",
        categories.into_iter().filter(|c| *c).count() as u64,
    );
}

fn holdings(exclude: &[Card]) -> impl Iterator<Item = [Card; 2]> + '_ {
    (0..51u8)
        .filter(|a| !exclude.contains(a))
        .flat_map(move |a| {
            (a + 1..52)
                .filter(move |b| !exclude.contains(b))
                .map(move |b| [a, b])
        })
}

fn exact_equity(
    audit: &mut Audit,
    seed: u64,
    id: &str,
    hero: [Card; 2],
    visible: &[Card],
) -> Value {
    let excluded: Vec<Card> = hero.into_iter().chain(visible.iter().copied()).collect();
    let mut table = [0; 5];
    table[..visible.len()].copy_from_slice(visible);
    let mut counts = [0u64; 3]; // wins, ties, losses
    let mut trial = |villain: [Card; 2], board| {
        let hero_seven = seven(hero, board);
        let villain_seven = seven(villain, board);
        let outcome = rank7(hero_seven).cmp(&rank7(villain_seven));
        let engine = eval7(&hero_seven).cmp(&eval7(&villain_seven));
        audit.check("equity_outcome", id, outcome, engine);
        counts[match outcome {
            Ordering::Greater => 0,
            Ordering::Equal => 1,
            Ordering::Less => 2,
        }] += 1;
    };
    for villain in holdings(&excluded) {
        if visible.len() == 5 {
            trial(villain, table);
        } else {
            for river in (0..52).filter(|c| !excluded.contains(c) && !villain.contains(c)) {
                table[4] = river;
                trial(villain, table);
            }
        }
    }
    let outcomes = counts.iter().sum::<u64>();
    let numerator = 2 * counts[0] + counts[1];
    let equity = numerator as f64 / (2 * outcomes) as f64;
    let sample_count = 8192;
    let estimate = crate::zoom8policy::sample_equity(hero, visible, seed, sample_count);
    json!({
        "id": id, "hero": crate::cards::cards_str(&hero), "board": crate::cards::cards_str(visible),
        "outcomes": outcomes, "wins": counts[0], "ties": counts[1], "losses": counts[2],
        "exact_share": equity, "share_fraction": [numerator, 2 * outcomes],
        "uniform_heads_up_feature_estimate": estimate, "feature_samples": sample_count,
        "feature_seed": seed, "feature_error": estimate - equity
    })
}

fn locked_river(
    audit: &mut Audit,
    fees: &Fees,
    id: &str,
    hero: [Card; 2],
    board: [Card; 5],
    short_call: bool,
) -> Result<Value, String> {
    let stacks = [
        10_000, 15_000, 18_000, 20_000, 20_000, 25_000, 40_000, 60_000,
    ];
    let excluded: Vec<Card> = hero.into_iter().chain(board).collect();
    let open = 800;
    let (bet, cost, refund) = if short_call {
        (19_200, 9200, 10_000)
    } else {
        (1000, 1000, 0)
    };
    let mut exact_delta = 0;
    let mut engine_delta = 0;
    let mut outcomes = 0;
    let mut wins = 0;
    let mut ties = 0;
    for villain in holdings(&excluded) {
        let front = hero
            .into_iter()
            .enumerate()
            .chain(villain.into_iter().enumerate().map(|(i, c)| (8 + i, c)))
            .chain(board.into_iter().enumerate().map(|(i, c)| (16 + i, c)));
        let mut hand = deal(fixed_deck(front), &stacks, fees, 0);
        for action in [RaiseTo(open), Fold, Fold, Fold, CheckCall, Fold, Fold, Fold] {
            hand.apply(action);
        }
        for _ in 0..4 {
            hand.apply(CheckCall);
        }
        hand.apply(RaiseTo(bet));
        if hand.is_terminal() || hand.street() != Street::River || hand.to_act() != 0 {
            return Err(format!(
                "{id}: fixture did not reach the final river decision"
            ));
        }
        audit.check(
            "locked_call_cost",
            id,
            cost,
            hand.to_call().min(hand.stack(0)),
        );
        let mut fold = hand.clone();
        fold.apply(Fold);
        hand.apply(CheckCall);
        if !hand.is_terminal() || !fold.is_terminal() {
            return Err(format!("{id}: river call and fold must both close action"));
        }
        // Derive the contestable total, rake and award directly from the fixture.
        let paid_each = open + cost;
        let matched = 2 * paid_each + 700;
        let fee = (u64::from(matched) * u64::from(fees.rake_bps) / 10_000)
            .min(u64::from(fees.cap_bb) * u64::from(BB)) as i64;
        let award = i64::from(matched) - fee;
        let outcome = rank7(seven(hero, board)).cmp(&rank7(seven(villain, board)));
        let hero_award = match outcome {
            Ordering::Less => 0,
            Ordering::Equal => {
                ties += 1;
                award / 2 // Seat 4 is first clockwise from button 0.
            }
            Ordering::Greater => {
                wins += 1;
                award
            }
        };
        let expected = hero_award - i64::from(cost);
        let observed = hand.utilities()[0] - fold.utilities()[0];
        audit.check("locked_call_delta", id, expected, observed);
        audit.check("locked_call_rake", id, fee as u64, hand.rake_chips());
        let result = terminal(audit, id, &hand, fees)?;
        audit.check("locked_call_uncalled_refund", id, refund, result.refund[4]);
        exact_delta += expected;
        engine_delta += observed;
        outcomes += 1;
    }
    Ok(json!({
        "id": id, "hero": crate::cards::cards_str(&hero), "board": crate::cards::cards_str(&board),
        "outcomes": outcomes, "wins": wins, "ties": ties, "losses": outcomes - wins - ties,
        "call_cost_chips": cost, "unmatched_refund_chips": refund, "exact_call_vs_fold_sum_chips": exact_delta,
        "exact_call_vs_fold_ev_bb": exact_delta as f64 / (f64::from(BB) * outcomes as f64),
        "engine_call_vs_fold_ev_bb": engine_delta as f64 / (f64::from(BB) * outcomes as f64),
        "reference_action_under_uniform_holdings": if exact_delta > 0 { "call" } else if exact_delta < 0 { "fold" } else { "indifferent" }
    }))
}

pub(super) fn run(seed: u64, cases: u32) -> Result<Value, String> {
    let fees = Fees::default();
    let mut audit = Audit::default();
    audit.coverage.insert("random_hands", 0);
    rank_fixtures(&mut audit);
    fixtures(&mut audit, &fees)?;
    random_hands(&mut audit, seed, cases, &fees)?;
    let hero = fixed("As Jd");
    let river = fixed("Ah 9c 5h 3d Qh");
    let equity = [
        exact_equity(&mut audit, seed, "river_top_pair", hero, &river),
        exact_equity(&mut audit, seed, "turn_top_pair", hero, &river[..4]),
    ];
    let calls = [
        locked_river(&mut audit, &fees, "heads_up_full_call", hero, river, false)?,
        locked_river(
            &mut audit,
            &fees,
            "heads_up_short_all_in_call",
            fixed("7s 6d"),
            river,
            true,
        )?,
    ];
    let mismatches = audit.mismatches.values().sum::<u64>();
    Ok(json!({
        "version": "zoom8-independent-math-v1", "status": if mismatches == 0 { "PASS" } else { "FAIL" },
        "seed": seed, "random_cases": cases,
        "cash_rules": {"seats": SEATS, "sb_ticks": BB / 2, "bb_ticks": BB, "straddle_ticks": 2 * BB,
            "ante_ticks": 0, "min_stack_bb": 50, "max_stack_bb": 300, "rake_bps": fees.rake_bps,
            "rake_cap_bb": fees.cap_bb, "rake_preflop": fees.rake_preflop},
        "reference": {
            "ranking": "Best of the 21 five-card subsets, ordered by category and rank kickers",
            "settlement": "Contribution-depth intervals grouped by eligible seats, with singly owned chips refunded before rake",
            "legality": "Per-street action price ledger records each seat's last voluntary decision and the last full increment",
            "equity": "Exact uniform heads-up holdings, also enumerating all turn-to-river runouts; feature sampling is approximate",
            "locked_call": "Exact conditional river call minus fold with fixed public history and uniformly assigned opponent holdings",
            "scope": "Math and rules against the cash engine and equity evaluator; conditional range quality and Teacher decisions are outside this result"
        },
        "coverage": audit.coverage, "mismatch_count": mismatches, "mismatches_by_category": audit.mismatches,
        "mismatch_examples": audit.examples, "equity": equity, "locked_river_calls": calls
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_reference_checks_hand_rules_and_locked_call() {
        let report = run(909, 32).unwrap();
        assert_eq!(report["status"], "PASS", "{}", report["mismatch_examples"]);
        assert_eq!(report["mismatch_count"], 0);
        assert_eq!(report["coverage"]["random_hands"], 32);
        assert_eq!(report["coverage"]["button_positions"], 8);
        assert_eq!(report["coverage"]["ranking_categories"], 9);
        assert_eq!(report["equity"][0]["outcomes"], 990);
        assert_eq!(report["equity"][1]["outcomes"], 45_540);
        assert_eq!(report["locked_river_calls"][0]["outcomes"], 990);
        assert_eq!(report["locked_river_calls"][0]["call_cost_chips"], 1000);
        assert_eq!(report["locked_river_calls"][1]["call_cost_chips"], 9200);
        assert_eq!(
            report["locked_river_calls"][1]["unmatched_refund_chips"],
            10000
        );
    }
}
