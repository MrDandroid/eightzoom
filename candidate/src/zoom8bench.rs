//! Frozen duplicate-deal benchmark for the portable eight-handed strategy.
//! Each independent deck contributes a single observation: the mean over all
//! eight hero positions. No hand is used to update either policy.
use crate::cards::{fresh_deck, rank, suit};
use crate::engine::{Hand, PlayerAction, Street};
use crate::eval::eval7;
use crate::zoom8mix::{deal, read_model, Fees};
use crate::zoom8policy::{Coverage, StackPolicy};
use clap::Args;
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use std::path::PathBuf;

const BB: u32 = 200;
const N_POOLS: usize = 3;
const SEED: u64 = 0xb34d_0319_54ff_2997;
const STREET_NAMES: [&str; 4] = ["preflop", "flop", "turn", "river"];
const POOL_NAMES: [&str; N_POOLS] = ["tight-aggressive", "loose-passive", "mixed"];
// Units in this table are half a BB. Training only uses integer BB.
const HALF_BB_STACKS: [[u32; 8]; 6] = [
    [103, 100, 110, 120, 135, 140, 150, 165],
    [147, 201, 110, 250, 130, 180, 210, 160],
    [199, 200, 198, 202, 201, 199, 200, 200],
    [299, 320, 401, 240, 480, 196, 362, 284],
    [499, 600, 100, 560, 120, 400, 200, 300],
    [599, 522, 594, 510, 552, 580, 496, 600],
];

#[derive(Args)]
pub struct BenchArgs {
    #[arg(long)]
    model: PathBuf,
    /// Independent shuffled decks per stack-profile/opponent cell.
    #[arg(long, default_value_t = 500, value_parser = clap::value_parser!(u32).range(2..=1000000))]
    deals: u32,
    /// Separate diagnostic: replace the TAG reference hero with the untrained policy.
    #[arg(long)]
    untrained_control: bool,
    #[command(flatten)]
    fees: Fees,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Style {
    Tight,
    Loose,
    Aggro,
}

fn opponent(pool: usize, seat: usize) -> Style {
    match pool {
        0 => Style::Tight,
        1 => Style::Loose,
        3 => Style::Aggro,
        _ => [
            Style::Aggro,
            Style::Loose,
            Style::Tight,
            Style::Aggro,
            Style::Loose,
            Style::Tight,
            Style::Loose,
            Style::Aggro,
        ][seat],
    }
}

fn scramble(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

// Paired trials take the same random stream at matching seat/street/decision ordinal.
fn seat_rng(seed: u64, street: usize, seat: usize, ordinal: u16) -> SmallRng {
    SmallRng::seed_from_u64(scramble(
        seed ^ ((seat as u64) << 48) ^ ((street as u64) << 40) ^ u64::from(ordinal),
    ))
}

fn pocket_score(h: [u8; 2]) -> f64 {
    let a = rank(h[0]).max(rank(h[1])) as f64 + 2.0;
    let b = rank(h[0]).min(rank(h[1])) as f64 + 2.0;
    if a == b {
        return 0.57 + 0.034 * (a - 2.0);
    }
    0.048 * a + 0.024 * b - 0.16
        + if suit(h[0]) == suit(h[1]) { 0.07 } else { 0.0 }
        + if a - b <= 2.0 { 0.04 } else { 0.0 }
}

// Opponent scripts estimate showdown strength against uniform unknown hands;
// all unexposed cards (including the actual future board) remain unknown.
fn opponent_equity(hand: &Hand, rng: &mut SmallRng) -> f64 {
    let hole = hand.hole(hand.to_act());
    let board = hand.board();
    let mut known = [false; 52];
    for &c in hole.iter().chain(board) {
        known[c as usize] = true;
    }
    let mut available = [0u8; 52];
    let mut n = 0;
    for c in 0..52u8 {
        if !known[c as usize] {
            available[n] = c;
            n += 1;
        }
    }
    let players = hand.live_count() - 1;
    let mut strength = 0.0;
    let mut cards = [0u8; 7];
    cards[2..2 + board.len()].copy_from_slice(board);
    let missing = 5 - board.len();
    let needed = missing + players * 2;
    for _ in 0..12 {
        for i in 0..needed {
            let j = rng.random_range(i..n);
            available.swap(i, j);
        }
        cards[2 + board.len()..].copy_from_slice(&available[..missing]);
        cards[..2].copy_from_slice(&hole);
        let hero_value = eval7(&cards);
        let mut winners = 1u32;
        for opponent_cards in available[missing..needed].chunks_exact(2) {
            cards[..2].copy_from_slice(opponent_cards);
            match eval7(&cards).cmp(&hero_value) {
                std::cmp::Ordering::Greater => {
                    winners = 0;
                    break;
                }
                std::cmp::Ordering::Equal => winners += 1,
                _ => {}
            }
        }
        if winners > 0 {
            strength += 1.0 / f64::from(winners);
        }
    }
    strength / 12.0
}

fn script(hand: &Hand, style: Style, rng: &mut SmallRng) -> PlayerAction {
    let parameters = match style {
        Style::Tight => (0.66, 0.76, 0.035, 0.67),
        Style::Loose => (0.45, 0.89, 0.012, 0.50),
        Style::Aggro => (0.58, 0.68, 0.13, 0.85),
    };
    scripted_action(hand, parameters, style == Style::Loose, rng)
}

fn scripted_action(
    hand: &Hand,
    (call, raise, bluff, fraction): (f64, f64, f64, f64),
    wide_open: bool,
    rng: &mut SmallRng,
) -> PlayerAction {
    let pre = hand.street() == Street::Preflop;
    let seat = hand.to_act();
    let score = if pre {
        pocket_score(hand.hole(seat))
    } else {
        opponent_equity(hand, rng)
    };
    let cost = hand.to_call().min(hand.stack(seat));
    let odds = cost as f64 / (hand.pot() + cost) as f64;
    let raises = hand.n_raises();
    let current_bb = hand.current_bet() as f64 / BB as f64;
    let (continue_at, raise_at) = if pre {
        let late = usize::from(seat == hand.button() || (seat + 1) % 8 == hand.button()) as f64;
        let pressure = (current_bb.max(2.0) / 2.0).log2();
        (
            call - 0.065 * late + 0.082 * pressure,
            raise - 0.055 * late + 0.084 * pressure,
        )
    } else {
        (
            odds + call - 0.44,
            (raise - 0.08) + 0.025 * f64::from(raises),
        )
    };
    let try_bluff = raises == 0 && !pre && rng.random::<f64>() < bluff / hand.live_count() as f64;
    if raises < 3 && (score > raise_at || try_bluff) {
        if let Some((lo, hi)) = hand.raise_bounds() {
            let target = if pre && raises == 0 {
                (if wide_open { 5 } else { 4 }) * BB
            } else if pre {
                hand.current_bet().saturating_mul(3)
            } else {
                hand.current_bet() + (fraction * f64::from(hand.pot() + cost)).round() as u32
            };
            return PlayerAction::RaiseTo(target.clamp(lo, hi));
        }
    }
    if hand.can_check() || score >= continue_at {
        PlayerAction::CheckCall
    } else {
        PlayerAction::Fold
    }
}

/// Independent evaluation populations with stable seat-level variation.
pub(crate) fn distill_opponent(hand: &Hand, pool: usize, identity_seed: u64, key: u64, mixed: &[usize;8]) -> PlayerAction {
    let seat = hand.to_act();
    let mut traits = SmallRng::seed_from_u64(scramble(identity_seed ^ seat as u64));
    let kind = if pool == 4 { mixed[seat] } else { pool };
    let (call, raise, bluff, size) = match kind {
        0 => (0.66, 0.76, 0.035, 0.67),
        1 => (0.52, 0.66, 0.14, 0.82),
        2 => (0.46, 0.90, 0.012, 0.50),
        3 => (0.70, 0.88, 0.02, 0.61),
        _ => (0.57, 0.69, 0.15, 0.95),
    };
    let parameters = (
        call + traits.random_range(-0.026..0.026),
        raise + traits.random_range(-0.027..0.027),
        bluff + traits.random_range(0.0..0.024),
        size + traits.random_range(-0.14..0.14),
    );
    scripted_action(hand, parameters, kind == 2, &mut SmallRng::seed_from_u64(key))
}

/// Frozen synthetic opponents shared by independent evaluation harnesses.
pub(crate) fn frozen_action(hand:&Hand,pool:usize,seat:usize,rng:&mut SmallRng)->PlayerAction {
    script(hand,opponent(pool,seat),rng)
}

#[derive(Clone, Copy, Default)]
struct Counts([[u64; 3]; 4]);
impl Counts {
    fn add(&mut self, street: usize, src: Coverage) {
        let idx = match src {
            Coverage::Specific => 0,
            Coverage::Pooled => 1,
            Coverage::Fallback => 2,
        };
        self.0[street][idx] += 1;
    }
}

fn play<F: FnMut(&Hand) -> (PlayerAction, Coverage)>(
    hand: &mut Hand,
    seat: usize,
    pool: usize,
    seed: u64,
    candidate: &mut Option<F>,
    counts: &mut Counts,
) -> f64 {
    let mut ordinals = [[0u16; 8]; 4];
    while !hand.is_terminal() {
        let actor = hand.to_act();
        let street = hand.street() as usize;
        let mut rng = seat_rng(seed, street, actor, ordinals[street][actor]);
        ordinals[street][actor] += 1;
        let action = if actor == seat {
            if let Some(policy) = candidate {
                let (action, src) = policy(hand);
                counts.add(street, src);
                action
            } else {
                script(hand, Style::Tight, &mut rng)
            }
        } else {
            script(hand, opponent(pool, actor), &mut rng)
        };
        hand.apply(action);
    }
    hand.utilities()[seat] as f64 / BB as f64
}

#[derive(Default, Clone, Copy, Debug)]
struct Moment {
    n: u64,
    mean: f64,
    m2: f64,
}
impl Moment {
    fn add(&mut self, x: f64) {
        self.n += 1;
        let change = x - self.mean;
        self.mean += change / self.n as f64;
        self.m2 += change * (x - self.mean);
    }
    fn var_mean(&self) -> f64 {
        self.m2 / ((self.n - 1) as f64 * self.n as f64)
    }
}
#[derive(Default, Copy, Clone)]
struct Cell {
    candidate: Moment,
    reference: Moment,
    paired: Moment,
}

// Equal cell weights, independent decks across cells, paired seat-rotated deck means within.
fn aggregate(cells: &[Cell], label: &str) -> (f64, f64) {
    let mut observed = [(0.0, 0.0); 3];
    for cell in cells {
        for (out, m) in observed
            .iter_mut()
            .zip([cell.candidate, cell.reference, cell.paired])
        {
            out.0 += m.mean;
            out.1 += m.var_mean();
        }
    }
    for (mean, se) in &mut observed {
        *mean *= 100.0 / cells.len() as f64;
        *se = 1.96 * 100.0 * se.sqrt() / cells.len() as f64;
    }
    let [(c, ce), (r, re), (d, de)] = observed;
    println!("{label}: candidate {c:.3} [{:.3},{:.3}], reference {r:.3} [{:.3},{:.3}], paired {d:.3} [{:.3},{:.3}] BB/100",
        c-ce,c+ce,r-re,r+re,d-de,d+de);
    (d - de, d + de)
}

pub fn run(args: BenchArgs) -> Result<(), String> {
    let policy = read_model(&args.model, &args.fees)?;
    let untrained = StackPolicy::default();
    let reference_name = if args.untrained_control {
        "untrained fallback"
    } else {
        "TAG"
    };
    println!("zoom8-mix-bench-v1; decks per cell {}; 6 reserved profiles x 3 pools x 8 seats x 2 policies; net of actual rake; paired deck-cluster normal 95% intervals; {reference_name} control", args.deals);
    let mut counts = Counts::default();
    let mut cells = Vec::new();
    for (profile, row) in HALF_BB_STACKS.iter().enumerate() {
        let stacks = row.map(|s| s * (BB / 2));
        for (pool, name) in POOL_NAMES.iter().enumerate() {
            let mut cell = Cell::default();
            for d in 0..args.deals {
                let seed = scramble(
                    SEED ^ ((profile as u64) << 56) ^ ((pool as u64) << 48) ^ u64::from(d),
                );
                let mut deck = fresh_deck();
                deck.shuffle(&mut SmallRng::seed_from_u64(seed));
                let initial = deal(deck, &stacks, &args.fees, 0);
                let mut candidate_bb = 0.0;
                let mut reference_bb = 0.0;
                for seat in 0..8 {
                    candidate_bb += play(
                        &mut initial.clone(),
                        seat,
                        pool,
                        seed,
                        &mut Some(|h: &Hand| policy.decide(h)),
                        &mut counts,
                    );
                    reference_bb += if args.untrained_control {
                        play(
                            &mut initial.clone(),
                            seat,
                            pool,
                            seed,
                            &mut Some(|h: &Hand| untrained.decide(h)),
                            &mut Counts::default(),
                        )
                    } else {
                        play(
                            &mut initial.clone(),
                            seat,
                            pool,
                            seed,
                            &mut None::<fn(&Hand) -> (PlayerAction, Coverage)>,
                            &mut Counts::default(),
                        )
                    };
                }
                cell.candidate.add(candidate_bb / 8.0);
                cell.reference.add(reference_bb / 8.0);
                cell.paired.add((candidate_bb - reference_bb) / 8.0);
            }
            aggregate(&[cell], &format!("profile {} {name}", profile + 1));
            cells.push(cell);
        }
    }
    let mut pool_ok = true;
    for (pool, name) in POOL_NAMES.iter().enumerate() {
        let subset = cells
            .iter()
            .copied()
            .skip(pool)
            .step_by(N_POOLS)
            .collect::<Vec<_>>();
        pool_ok &= aggregate(&subset, &format!("pool {name}")).0 > -5.0;
    }
    let (lower, _) = aggregate(&cells, "overall");
    let mut cover_ok = true;
    for (&street, [specific, pooled, fallback]) in STREET_NAMES.iter().zip(counts.0) {
        let n = specific + pooled + fallback;
        let frac = (specific + pooled) as f64 / n.max(1) as f64;
        println!("hero {street}: specific={specific} pooled={pooled} fallback={fallback} total={n} learned={:.2}%", 100.0*frac);
        cover_ok &= n > 0 && frac >= 0.90;
    }
    if args.untrained_control {
        println!("untrained-control diagnostic only; no promotion gate");
        return Ok(());
    }
    println!("frozen synthetic gate: deals>=200 {}, each street learned>=90% {}, pooled paired L95>0 {}, all three pool paired L95>-5 BB/100 {}; pass={}",
        args.deals>=200,cover_ok,lower>0.0,pool_ok,args.deals>=200 && cover_ok && lower>0.0 && pool_ok);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reserved_profiles_are_in_range_with_fractional_seats() {
        assert!(HALF_BB_STACKS
            .iter()
            .all(|r| r.iter().all(|x| (100..=600).contains(x)) && r.iter().any(|x| x % 2 == 1)));
    }
    #[test]
    fn moment_clusters_cards_once_and_measures_mean_uncertainty() {
        let mut m = Moment::default();
        for x in [2.0, 4.0, 6.0] {
            m.add(x);
        }
        assert_eq!(m.mean, 4.0);
        assert!((m.var_mean() - 4.0 / 3.0).abs() < 1e-12);
    }
    #[test]
    fn hidden_deal_cannot_change_script_choice() {
        let stacks = [20_000; 8];
        let initial = deal(fresh_deck(), &stacks, &Fees::default(), 0);
        let mut h = initial;
        // Move through a complete preflop betting round to test the equity script.
        while h.street() == Street::Preflop {
            h.apply(PlayerAction::CheckCall);
        }
        let actor = h.to_act();
        let mut other = h.clone();
        other.resample_hidden(Some(actor), &mut SmallRng::seed_from_u64(100));
        assert_eq!(other.board(), h.board());
        assert_eq!(other.hole(actor), h.hole(actor));
        for style in [Style::Tight, Style::Loose, Style::Aggro] {
            let mut arng = SmallRng::seed_from_u64(912);
            let mut brng = SmallRng::seed_from_u64(912);
            assert_eq!(
                script(&h, style, &mut arng),
                script(&other, style, &mut brng)
            );
        }
    }
    #[test]
    fn duplicated_identical_hero_agrees_and_conserves_table_net() {
        let stacks = HALF_BB_STACKS[0].map(|x| x * 100);
        let hand = deal(fresh_deck(), &stacks, &Fees::default(), 0);
        let mut actual = 0.0;
        for seat in 0..8 {
            let mut a = hand.clone();
            let mut b = hand.clone();
            let baseline = |h: &mut Hand| {
                play(
                    h,
                    seat,
                    0,
                    9123,
                    &mut None::<fn(&Hand) -> (PlayerAction, Coverage)>,
                    &mut Counts::default(),
                )
            };
            let av = baseline(&mut a);
            assert_eq!(av, baseline(&mut b));
            actual += av;
            if seat == 7 {
                assert!((actual + a.rake_chips() as f64 / BB as f64).abs() < 1e-8);
            }
        }
    }
}
