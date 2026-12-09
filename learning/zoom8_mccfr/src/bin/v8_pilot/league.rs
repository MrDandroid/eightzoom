//! Full-hand, paired evaluation. The shuffled deal and synthetic opponents are
//! held fixed across arms. Only hero's postflop policy can be substituted.
use super::{Context, Model};
use rayon::prelude::*;
use sha_cards::Rng;
use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::{BufWriter, Write as _};
use std::path::Path;
use std::time::Instant;
use zoom8_mccfr::game::{abstract_actions, Action, ActionList, Deal, GameConfig, HistKey, State};
use zoom8_mccfr::mixed;
use zoom8_mccfr::synthetic::{action_uniform, mix, opponent_index, sample};

#[derive(Debug, PartialEq, Eq)]
enum Route {
    Native,
    Uniform,
    Network,
}

fn route(arm: usize, street: usize, known: bool, split: u8) -> Route {
    assert!(arm < 5);
    if street == 0 {
        return Route::Native;
    }
    match (arm, known, split) {
        (1, true, 2) => Route::Uniform,
        (2 | 3, true, 2) | (3 | 4, false, _) => Route::Network,
        _ => Route::Native,
    }
}

// Neither the lookup nor the network receives the simulator's hidden cards.
// Fill unseen positions deterministically, then replay only public actions.
fn visible_deal(hero: usize, hole: [u8; 2], board: &[u8]) -> Deal {
    let mut deck = [u8::MAX; 52];
    deck[hero * 2..hero * 2 + 2].copy_from_slice(&hole);
    deck[16..16 + board.len()].copy_from_slice(board);
    let mut used = [false; 52];
    for &card in hole.iter().chain(board) {
        assert!(!used[card as usize]);
        used[card as usize] = true;
    }
    let mut rest = (0u8..52).filter(|&c| !used[c as usize]);
    for card in &mut deck {
        if *card == u8::MAX {
            *card = rest.next().unwrap();
        }
    }
    Deal {
        deck,
        holes: std::array::from_fn(|p| [deck[2 * p], deck[2 * p + 1]]),
        board: deck[16..21].try_into().unwrap(),
    }
}

#[derive(Default)]
struct Counts {
    post: usize,
    known: usize,
    masked: usize,
    miss: usize,
    net: usize,
    elapsed_ns: u128,
}

struct PairedDeal<'a> {
    ctx: &'a Context,
    model: &'a Model,
    game: GameConfig,
    deal: Deal,
    seed: u64,
    cluster: u64,
}

impl PairedDeal<'_> {
    fn play(&self, field: usize, hero: usize, arm: usize) -> (i64, Counts) {
        let mut state = State::from_deal(&self.game, &self.deal);
        let mut hist = HistKey::new();
        let mut path = Vec::with_capacity(24);
        let mut actions = Vec::with_capacity(24);
        let mut ordinals = [[0u64; 4]; 8];
        let mut counts = Counts::default();
        while !state.is_terminal() {
            assert!(path.len() < 4096, "nonterminating hand");
            let actor = state.to_act().unwrap();
            let street = state.street().idx();
            let ord = &mut ordinals[actor][street];
            let u = action_uniform(self.seed, self.cluster, field, hero, actor, street, *ord);
            *ord += 1;
            let mut menu = ActionList::new();
            abstract_actions(&state, &self.ctx.sz, &mut menu);
            let n = menu.len();
            assert!((1..=8).contains(&n), "invalid menu length");
            let i = if actor != hero {
                opponent_index(field, &state, menu.as_slice(), u)
            } else {
                let started = Instant::now();
                let d = visible_deal(hero, state.hand().hole(hero), state.hand().board());
                let mut public = State::from_deal(&self.game, &d);
                for &a in &actions {
                    public.apply(a);
                }
                assert_eq!(public.to_act(), Some(hero));
                assert_eq!(public.hand().board(), state.hand().board());
                let decision = self.ctx.lookup(&public, &d, hist, &menu);
                if street > 0 {
                    counts.post += 1;
                    counts.known += usize::from(decision.known);
                    counts.miss += usize::from(!decision.known);
                    // Eligible masked hits, also counted in the unmodified control.
                    counts.masked += usize::from(decision.known && decision.split == 2);
                }
                let p = match route(arm, street, decision.known, decision.split) {
                    Route::Native => decision.p,
                    Route::Uniform => {
                        let mut p = [0.; 8];
                        p[..n].fill(1. / n as f32);
                        p
                    }
                    Route::Network => {
                        counts.net += 1;
                        self.model
                            .predict(&public, &d, &menu, &path, &self.game, decision.bucket)
                            .0
                    }
                };
                assert!(
                    p.iter().all(|x| x.is_finite() && *x >= 0.)
                        && p[n..].iter().all(|&x| x == 0.)
                        && (p[..n].iter().sum::<f32>() - 1.).abs() < 1e-5,
                    "illegal distribution for key {} arm {arm}: {p:?}",
                    decision.key
                );
                let selected = sample(&p[..n], u);
                counts.elapsed_ns += started.elapsed().as_nanos();
                selected
            };
            assert!(i < n, "out-of-bounds action");
            let action = menu.get(i);
            assert!(
                match action {
                    Action::Fold => !state.hand().can_check(),
                    Action::CheckCall => true,
                    Action::RaiseTo(to) => state
                        .hand()
                        .raise_bounds()
                        .is_some_and(|(lo, hi)| (lo..=hi).contains(&to)),
                },
                "illegal action"
            );
            hist = mixed::advance_menu_history(mixed::FORMAT_V7, &state, hist, &menu, i);
            path.push(i);
            actions.push(action);
            state.apply(action);
        }
        let pay = state.payoffs(&self.deal);
        assert_eq!(
            pay,
            state.hand().utilities(),
            "rank evaluators disagree on settlement"
        );
        assert_eq!(
            pay.iter().sum::<i64>(),
            -(state.hand().rake_chips() as i64),
            "settlement conservation failed"
        );
        (pay[hero], counts)
    }
}

/// The unit of independent sampling is the deal, shared across fields and seats.
/// Keep memory bounded and preserve deal order regardless of Rayon scheduling.
pub fn run(ctx: &Context, model: &Model, out: &Path, seed: u64, clusters: usize) {
    assert!(clusters > 0);
    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(out.join("hands.csv"))
        .expect("cannot create new league results");
    let mut writer = BufWriter::new(file);
    writeln!(
        writer,
        "cluster,field,seat,arm,bb,post,known,masked,miss,net,elapsed_ns"
    )
    .unwrap();
    for start in (0..clusters).step_by(128) {
        let rows: Vec<_> = (start..clusters.min(start + 128))
            .into_par_iter()
            .map(|cluster| {
                let cluster = cluster as u64;
                let paired = PairedDeal {
                    ctx,
                    model,
                    seed,
                    cluster,
                    deal: Deal::random(&mut Rng::new(mix(seed ^ mix(cluster)))),
                    game: GameConfig {
                        stacks: mixed::sample_stacks(seed ^ 0x5354_414b_4553, cluster),
                        ..ctx.game.clone()
                    },
                };
                let mut rows = String::with_capacity(5760);
                for field in 0..3 {
                    for seat in 0..8 {
                        for arm in 0..5 {
                            let (ticks, c) = paired.play(field, seat, arm);
                            let bb = ticks as f64 / f64::from(paired.game.bb);
                            writeln!(
                                rows,
                                "{cluster},{field},{seat},{arm},{bb:.3},{},{},{},{},{},{}",
                                c.post, c.known, c.masked, c.miss, c.net, c.elapsed_ns
                            )
                            .unwrap();
                        }
                    }
                }
                rows
            })
            .collect();
        for row in rows {
            writer.write_all(row.as_bytes()).unwrap();
        }
        writer.flush().unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserve_preflop_and_nonheldout_hits_in_every_arm() {
        for arm in 0..5 {
            for split in 0..3 {
                for known in [false, true] {
                    assert_eq!(route(arm, 0, known, split), Route::Native);
                }
                if split != 2 {
                    for street in 1..4 {
                        assert_eq!(route(arm, street, true, split), Route::Native);
                    }
                }
            }
        }
    }

    #[test]
    fn arms_three_and_four_treat_misses_but_four_preserves_all_hits() {
        use Route::*;
        for street in 1..4 {
            for split in 0..3 {
                assert_eq!(
                    [0, 1, 2, 3, 4].map(|a| route(a, street, false, split)),
                    [Native, Native, Native, Network, Network]
                );
            }
            assert_eq!(
                [0, 1, 2, 3, 4].map(|a| route(a, street, true, 2)),
                [Native, Uniform, Network, Network, Native]
            );
        }
    }

    #[test]
    fn visible_deck_does_not_depend_on_hidden_cards() {
        let deal = Deal::random(&mut Rng::new(482));
        for hero in 0..8 {
            for n in [0, 3, 4, 5] {
                let d = visible_deal(hero, deal.holes[hero], &deal.board[..n]);
                assert_eq!(d.holes[hero], deal.holes[hero]);
                assert_eq!(&d.board[..n], &deal.board[..n]);
                let mut deck = d.deck;
                deck.sort_unstable();
                assert_eq!(deck, zoom8_mccfr::cards::fresh_deck());
                assert_eq!(
                    d.deck,
                    visible_deal(hero, d.holes[hero], &d.board[..n]).deck
                );
            }
        }
    }
}
