//! Paired pure-blueprint games against two frozen, foreign-seed V6 policies.
use abstraction::tables::BucketTables;
use zoom8_mccfr::store::Store;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use sha_cards::Rng;
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use zoom8_mccfr::checkpoint_io;
use zoom8_mccfr::game::{
    abstract_actions, Action, ActionList, BetSizing, Deal, GameConfig, HistKey, State, MAX_ACTIONS,
};
use zoom8_mccfr::mixed;
use zoom8_mccfr::public_state::{history_key, InformationMode};
use zoom8_mccfr::synthetic::{action_uniform, mix, sample};

include!("support/formal_config.rs");

#[cfg(test)]
#[path = "../../tests/support/v7_control_states.rs"]
mod fixture_routes;
#[cfg(test)]
mod checks {
    use super::*;

    #[test]
    fn opponent_orientation_rotates_with_hero() {
        for hero in 0..8 {
            for layout in 0..2 {
                for arm in 0..2 {
                    assert_eq!(seat_model(hero, hero, layout, arm), arm);
                    for distance in 1..8 {
                        assert_eq!(
                            seat_model((hero + distance) % 8, hero, layout, arm),
                            2 + (distance - 1 + layout) % 2
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "sets HISTORY_MATCH_FIXTURE to the validated zero-iteration V7 fixture"]
    fn distinguishes_two_trainer_rows_while_v6_reuses_one() {
        use fixture_routes::FlopLine;
        let dir = PathBuf::from(std::env::var_os("HISTORY_MATCH_FIXTURE").unwrap());
        let raw: Value =
            serde_json::from_reader(File::open(dir.join("config.json")).unwrap()).unwrap();
        let v7: Config = serde_json::from_value(raw.clone()).unwrap();
        let mut legacy = raw.clone();
        legacy["format"] = json!(mixed::FORMAT_V6);
        let v6: Config = serde_json::from_value(legacy).unwrap();
        let train: Value =
            serde_json::from_reader(File::open(dir.join("zero-step-training.json")).unwrap())
                .unwrap();
        let tables = BucketTables::load(Path::new(raw["buckets"].as_str().unwrap())).unwrap();
        let store = checkpoint_io::load_policy(&dir.join("test-only-policy.bin"), &v7.format).unwrap();
        let policy = Policy { config: v7, store };
        for (line, wanted) in [(FlopLine::FirstBets, 0usize), (FlopLine::SecondBets, 1)] {
            let tracked = std::cell::RefCell::new(PublicHistory::new());
            let (s, _) =
                fixture_routes::turn_decision(&policy.config.sizing, line, |s, h, m, i| {
                    tracked.borrow_mut().observe(s, m, i);
                    h.pushed(i)
                });
            let h = tracked.into_inner();
            let bucket = tables.bucket(s.hand().hole(s.to_act().unwrap()), s.hand().board());
            let menu = fixture_routes::menu(&s, &policy.config.sizing);
            assert_eq!(Some(h.key(&v6, &s)), train["v6_keys"][0].as_u64());
            assert_eq!(
                Some(h.key(&policy.config, &s)),
                train["v7_keys"][wanted].as_u64()
            );
            assert_eq!(
                policy.decide(h.key(&policy.config, &s), bucket, menu.len(), s.street().idx(), 0.95),
                (wanted, 0)
            );
        }
    }
}
type MatchResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
struct Identity {
    path: PathBuf,
    config: PathBuf,
    sha256: String,
    config_sha256: String,
    seed: u64,
    iteration: u64,
    format: String,
}
#[derive(Deserialize)]
struct Input {
    hero_seed: u64,
    buckets: PathBuf,
    models: Vec<Identity>, // hero V6, hero V7, two foreign-seed frozen V6
}
struct Policy {
    config: Config,
    store: Store,
}
impl Policy {
    fn load(id: &Identity, buckets: &Path) -> MatchResult<Self> {
        verify_model_hash(&id.config, &id.config_sha256)?;
        verify_model_hash(&id.path, &id.sha256)?;
        let raw: Value = serde_json::from_reader(File::open(&id.config)?)?;
        let config: Config = serde_json::from_value(raw.clone())?;
        config.check_inputs(buckets)?;
        config.check_export(&id.path, &id.sha256)?;
        let meta: Value =
            serde_json::from_reader(File::open(format!("{}.export.json", id.path.display()))?)?;
        if config.format != id.format
            || raw["seed"] != id.seed
            || meta["seed"] != id.seed
            || meta["iteration"] != id.iteration
            || id.iteration == 0
            || meta["config_sha256"] != id.config_sha256
            || meta["mixed_depth"] != raw["mixed_depth"]
            || meta["diagnostic_only"] == true
        {
            return Err("policy/config/seed/iteration identity mismatch".into());
        }
        let store = checkpoint_io::load_policy(&id.path, &id.format)?;
        Ok(Self { config, store })
    }

    fn decide(&self, key: u64, bucket: u32, actions: usize, street: usize, u: f64) -> (usize, usize) {
        let row = if self.config.format == mixed::FORMAT_V7 {
            self.store.lookup_shaped(key, bucket, actions, street == 0)
        } else {
            self.store.lookup(key, bucket)
        };
        let Some(slot) = row else {
            assert!(self.config.format != mixed::FORMAT_V7 || self.store.lookup_identified(key, bucket).is_none(), "incompatible V7 export row");
            return ((u * actions as f64) as usize, 2);
        };
        assert_eq!(usize::from(slot.n_actions), actions, "legal menu shape");
        let mut weights = [0.0; MAX_ACTIONS];
        let mut total = 0.0;
        for (w, cell) in weights[..actions].iter_mut().zip(self.store.regrets(slot)) {
            let raw = cell.load(Relaxed);
            assert!(raw >= 0, "expected average-export weights");
            *w = raw as f32;
            total += *w;
        }
        let source = if total > 0. {
            for w in &mut weights[..actions] {
                *w /= total;
            }
            0
        } else {
            weights[..actions].fill(1. / actions as f32);
            1
        };
        (sample(&weights[..actions], u), source)
    }
}

struct PublicHistory {
    coarse: HistKey,
    ordered: HistKey,
}
impl PublicHistory {
    fn new() -> Self {
        Self {
            coarse: HistKey::new(),
            ordered: HistKey::new(),
        }
    }
    fn key(&self, cfg: &Config, state: &State) -> u64 {
        let history = match cfg.format.as_str() {
            mixed::FORMAT_V6 => &self.coarse,
            mixed::FORMAT_V7 => &self.ordered,
            _ => unreachable!("unsupported model version"),
        };
        cfg.key(state, history)
    }
    fn observe(&mut self, s: &State, menu: &ActionList, i: usize) {
        self.coarse = self.coarse.pushed(i);
        self.ordered = mixed::advance_menu_history(mixed::FORMAT_V7, s, self.ordered, menu, i);
    }
}
#[derive(Default)]
struct Stats {
    // [hero arm V6/V7][actor hero/foreign][street][positive/empty/missing]
    queries: [[[[u64; 3]; 4]; 2]; 2],
}
impl Stats {
    fn add(&mut self, rhs: &Self) {
        for a in 0..2 {
            for actor in 0..2 {
                for street in 0..4 {
                    for source in 0..3 {
                        self.queries[a][actor][street][source] +=
                            rhs.queries[a][actor][street][source];
                    }
                }
            }
        }
    }
}
fn seat_model(actor: usize, hero: usize, layout: usize, arm: usize) -> usize {
    if actor == hero {
        return arm;
    }
    2 + ((actor + 8 - hero - 1 + layout) % 2)
}
struct PairedDeck<'a> {
    deck_seed: u64,
    cluster: u64,
    game: GameConfig,
    deal: Deal,
    policies: &'a [Policy],
    tables: &'a BucketTables,
    buckets: [[Option<u32>; 4]; 8],
}
impl PairedDeck<'_> {
    fn run(&mut self, hero: usize, layout: usize, arm: usize, stats: &mut Stats) -> [i32; 2] {
        let mut state = State::from_deal(&self.game, &self.deal);
        let mut history = PublicHistory::new();
        let mut ord = [[0; 4]; 8];
        let mut decisions = 0;
        while let Some(actor) = state.to_act() {
            let policy = &self.policies[seat_model(actor, hero, layout, arm)];
            let street = state.street().idx();
            let hand = state.hand();
            let bucket = *self.buckets[actor][street]
                .get_or_insert_with(|| self.tables.bucket(hand.hole(actor), hand.board()));
            let u = action_uniform(
                self.deck_seed,
                self.cluster,
                0,
                hero,
                actor,
                street,
                ord[actor][street],
            );
            ord[actor][street] += 1;
            let mut menu = ActionList::new();
            abstract_actions(&state, &policy.config.sizing, &mut menu);
            let (index, source) =
                policy.decide(history.key(&policy.config, &state), bucket, menu.len(), street, u);
            stats.queries[arm][usize::from(actor != hero)][street][source] += 1;
            let action = menu.get(index);
            match action {
                Action::Fold => assert!(!hand.can_check()),
                Action::RaiseTo(to) => {
                    let (min, max) = hand.raise_bounds().unwrap();
                    assert!((min..=max).contains(&to));
                }
                Action::CheckCall => {}
            }
            history.observe(&state, &menu, index);
            state.apply(action);
            decisions += 1;
            assert!(decisions <= 4096);
        }
        let payments = state.payoffs(&self.deal);
        let rake = i64::try_from(state.hand().rake_chips()).unwrap();
        assert_eq!(payments.iter().sum::<i64>(), -rake);
        assert!((0..=1000).contains(&rake));
        for (seat, &pay) in payments.iter().enumerate() {
            assert!(pay >= -i64::from(self.game.stacks[seat]));
        }
        [
            i32::try_from(payments[hero]).unwrap(),
            i32::try_from(rake).unwrap(),
        ]
    }
}

fn main() -> MatchResult<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 5 {
        return Err("history_match INPUT CLUSTERS DECK OUTPUT_DIR THREADS".into());
    }
    let input: Value = serde_json::from_reader(File::open(&args[0])?)?;
    let spec: Input = serde_json::from_value(input.clone())?;
    let n = args[1].to_str().unwrap().parse::<u64>()?;
    let deck_seed = args[2].to_str().unwrap().parse::<u64>()?;
    let output = Path::new(&args[3]);
    let threads = args[4].to_str().unwrap().parse()?;
    assert!(n > 0 && threads > 0);
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    assert_eq!(spec.models.len(), 4);
    let mut foreign = [11, 22, 33].into_iter().filter(|&s| s != spec.hero_seed);
    for (i, id) in spec.models.iter().enumerate() {
        assert_eq!(
            id.format,
            if i == 1 {
                mixed::FORMAT_V7
            } else {
                mixed::FORMAT_V6
            }
        );
        assert_eq!(
            id.seed,
            if i < 2 {
                spec.hero_seed
            } else {
                foreign.next().unwrap()
            }
        );
        if i >= 2 {
            assert_eq!(id.iteration, 150_000_000);
        }
    }
    assert!(foreign.next().is_none());
    let policies: Vec<_> = spec
        .models
        .iter()
        .map(|id| Policy::load(id, &spec.buckets))
        .collect::<MatchResult<_>>()?;
    for p in &policies[1..] {
        assert_eq!(p.config.game, policies[0].config.game);
        assert_eq!(p.config.sizing, policies[0].config.sizing);
        assert_eq!(p.config.bucket_hashes, policies[0].config.bucket_hashes);
    }
    let tables = BucketTables::load(&spec.buckets)?;
    let path = output.join("ledger.bin");
    let mut ledger = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)?,
    );
    let mut total = Stats::default();
    for first in (0..n).step_by(256) {
        let rows: Vec<_> = (first..n.min(first + 256))
            .into_par_iter()
            .map(|cluster| {
                let mut deck = PairedDeck {
                    deck_seed,
                    cluster,
                    game: policies[0].config.game_for_cluster(deck_seed, cluster),
                    deal: Deal::random(&mut Rng::new(mix(deck_seed ^ mix(cluster)))),
                    policies: &policies,
                    tables: &tables,
                    buckets: [[None; 4]; 8],
                };
                let mut b = Vec::with_capacity(256);
                let mut counts = Stats::default();
                for layout in 0..2 {
                    for hero in 0..8 {
                        for arm in 0..2 {
                            for v in deck.run(hero, layout, arm, &mut counts) {
                                b.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                }
                (b, counts)
            })
            .collect();
        for (b, c) in rows {
            ledger.write_all(&b)?;
            total.add(&c);
        }
    }
    ledger.flush()?;
    ledger.get_ref().sync_all()?;
    drop(ledger);
    assert_eq!(std::fs::metadata(&path)?.len(), n * 256);
    for id in &spec.models {
        verify_model_hash(&id.path, &id.sha256)?;
    }
    let receipt = json!({"input":input,"clusters":n,"deck_seed":deck_seed,"hands":n*32,"bb_ticks":200,
        "ledger_sha256":file_hash(&path)?,"layout":"<i4 [deal, orientation, hero_seat, V6/V7, {net_ticks,rake_ticks}]",
        "queries":total.queries,"illegal_actions":0,"settlement_errors":0});
    serde_json::to_writer_pretty(File::create_new(output.join("run.json"))?, &receipt)?;
    Ok(())
}
