//! Evaluation-only replay of an explicitly supplied deal and its legal public actions.
use super::*;
use crate::{blueprint::Profile, neural_multiway};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, BufWriter};

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: PathBuf,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
enum Action {
    Fold,
    Call,
    Raise { to: u32 },
}
impl Action {
    fn concrete(&self) -> PlayerAction {
        match self {
            Self::Fold => PlayerAction::Fold,
            Self::Call => PlayerAction::CheckCall,
            Self::Raise { to } => PlayerAction::RaiseTo(*to),
        }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: Value,
    deck: Vec<u8>,
    button: usize,
    #[serde(default = "default_stacks")]
    stacks: [u32; 8],
    actions: Vec<Action>,
    #[serde(default)]
    seed: u64,
}
fn default_stacks() -> [u32; 8] {
    [100 * BB; 8]
}

struct Replay {
    hand: Hand,
    trace: Vec<neural_multiway::Event>,
    public: league::PublicHistory,
    ordinals: Ordinals,
}
fn replay(r: &Request, fees: &Fees) -> Result<Replay, String> {
    let deck: [u8; 52] = r
        .deck
        .as_slice()
        .try_into()
        .map_err(|_| "expected 52 cards")?;
    let mut ordered = deck;
    ordered.sort_unstable();
    if ordered != std::array::from_fn(|i| i as u8) {
        return Err("deck must be a permutation of card IDs 0..51".into());
    }
    if r.button >= 8
        || r.stacks.contains(&0)
        || r.stacks.iter().map(|&x| u64::from(x)).sum::<u64>() > u64::from(u32::MAX) / 2
    {
        return Err("invalid button or starting stacks".into());
    }
    let mut hand = deal(deck, &r.stacks, fees, r.button);
    let mut trace = Vec::new();
    let mut public = league::PublicHistory::default();
    let mut ordinals = Ordinals::default();
    for (i, request) in r.actions.iter().enumerate() {
        let action = request.concrete();
        if hand.is_terminal() || !adaptive::legal(&hand, action) {
            return Err(format!("illegal action {i} ({action:?})"));
        }
        neural_multiway::record(&mut trace, &hand, action)?;
        public.record(&hand, action);
        decision_seed(&hand, &mut ordinals, r.seed);
        hand.apply(action);
    }
    Ok(Replay {
        hand,
        trace,
        public,
        ordinals,
    })
}
fn action_json(action: PlayerAction, menu: &[(usize, PlayerAction)]) -> Value {
    let mut v = match action {
        PlayerAction::Fold => json!({"kind":"fold"}),
        PlayerAction::CheckCall => json!({"kind":"call"}),
        PlayerAction::RaiseTo(to) => json!({"kind":"raise","to":to}),
    };
    let id = menu.iter().find(|x| x.1 == action).map(|x| x.0);
    v["id"] = json!(id);
    v["on_menu"] = json!(id.is_some());
    v
}

fn snapshot(r: &Request, teacher: &Teacher<'_>, student: &model::Model) -> Result<Value, String> {
    let Replay {
        hand: h,
        public,
        trace,
        mut ordinals,
    } = replay(r, teacher.fees)?;
    let terminal = h.is_terminal();
    let mut row = json!({
        "id":r.id,"button":h.button(),"terminal":terminal,"street":h.street() as usize,
        "board":h.board(),"initial_stacks":r.stacks,"public_actions":r.actions,"seed":r.seed,
        "baseline_profile":"cold_start_empty_counts",
        "stacks":(0..8).map(|s| h.stack(s)).collect::<Vec<_>>(),
        "contributions":(0..8).map(|s| h.hand_commit(s)).collect::<Vec<_>>(),
        "street_contributions":(0..8).map(|s| h.street_commit(s)).collect::<Vec<_>>(),
        "folded":(0..8).map(|s| h.folded(s)).collect::<Vec<_>>(),
        "allin":(0..8).map(|s| h.all_in(s)).collect::<Vec<_>>(),
        "pot":h.pot(),"current_bet":h.current_bet(),"n_raises":h.n_raises(),
        "evaluation_only":{"holes":(0..8).map(|s| h.hole(s)).collect::<Vec<_>>()},
    });
    if terminal {
        row["actor"] = Value::Null;
        row["legal_actions"] = json!([]);
        row["engine_utilities"] = json!(h.utilities());
        row["engine_rake"] = json!(h.rake_chips());
        return Ok(row);
    }
    let profile = Profile::default();
    let menu = neural_multiway::menu(&profile, &h);
    row["actor"] = json!(h.to_act());
    row["raise_bounds"] = json!(h.raise_bounds());
    row["raise_rights_mask"] = json!(h.raise_rights_mask());
    row["to_call"] = json!(h.to_call());
    row["observation"] = json!(neural_multiway::observe(&profile, &h, &trace));
    row["legal_actions"] = json!(menu
        .iter()
        .map(|&(_, a)| action_json(a, &menu))
        .collect::<Vec<_>>());
    let key = decision_seed(&h, &mut ordinals, r.seed);
    let prior = opponents::Profile {
        own: Default::default(),
        population: Default::default(),
    };
    for (name, policy) in [
        ("teacher_action", adaptive::Policy::Teacher),
        ("student_action", adaptive::Policy::Student),
    ] {
        let decision = adaptive::decide(
            policy,
            teacher,
            student,
            &adaptive::Config::default(),
            0,
            &h,
            &public,
            &[],
            &prior,
            key,
        );
        if !adaptive::legal(&h, decision.action) {
            return Err(format!("{name} emitted an illegal action"));
        }
        row[name] = action_json(decision.action, &menu);
    }
    Ok(row)
}

pub(super) fn run(teacher: &Teacher<'_>, args: Args) -> Result<(), String> {
    if *teacher.fees != Fees::default() {
        return Err("oracle snapshots require frozen 5% capped 5BB no-flop-no-drop rules".into());
    }
    let (student, _) = model::Model::load(teacher, Path::new("models/zoom8-fast-v1-r3.nrf"))?;
    let input = BufReader::new(fs::File::open(args.input).map_err(|e| e.to_string())?);
    let output = fs::File::create_new(&args.output).map_err(|e| e.to_string())?;
    let mut writer = BufWriter::new(output);
    let result = (|| {
        for (i, line) in input.lines().enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            let request: Request =
                serde_json::from_str(&line).map_err(|e| format!("line {}: {e}", i + 1))?;
            let row = snapshot(&request, teacher, &student)
                .map_err(|e| format!("line {}, id {}: {e}", i + 1, request.id))?;
            serde_json::to_writer(&mut writer, &row).map_err(|e| e.to_string())?;
            writer.write_all(b"\n").map_err(|e| e.to_string())?;
        }
        writer.flush().map_err(|e| e.to_string())
    })();
    if result.is_err() {
        drop(writer);
        fs::remove_file(&args.output)
            .map_err(|e| format!("failed to clean up incomplete output: {e}"))?;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(actions: Vec<Action>) -> Request {
        Request {
            id: json!("unit"),
            deck: (0..52).collect(),
            stacks: default_stacks(),
            button: 0,
            actions,
            seed: 0,
        }
    }

    #[test]
    fn actor_visible_cards_and_history_survive_replay() {
        let mut r = request(vec![Action::Raise { to: 900 }]);
        let before = replay(&r, &Fees::default()).unwrap();
        assert_eq!(before.hand.to_act(), 5);
        let observe = |r: &Replay| neural_multiway::observe(&Profile::default(), &r.hand, &r.trace);
        let o = observe(&before);
        assert_eq!(o.history.len(), 1);
        assert_eq!(o.cards[10..12], [1., 1.]);
        assert_eq!(o.cards.iter().sum::<f32>(), 2.);
        r.deck.swap(0, 8);
        assert_eq!(o, observe(&replay(&r, &Fees::default()).unwrap()));
    }

    #[test]
    fn uncontested_terminal_returns_blinds_and_zero_rake() {
        let mut r = request((0..7).map(|_| Action::Fold).collect());
        let h = replay(&r, &Fees::default()).unwrap().hand;
        assert!(h.is_terminal());
        assert_eq!(h.utilities(), [0, -100, -200, 300, 0, 0, 0, 0]);
        assert_eq!(h.rake_chips(), 0);
        r.actions.push(Action::Call);
        assert!(replay(&r, &Fees::default()).is_err());
    }

    #[test]
    fn reject_illegal_raise_and_free_fold_in_normal_history() {
        let r = request(vec![Action::Raise { to: 799 }]);
        assert!(replay(&r, &Fees::default()).is_err());
        let mut r = request((0..7).map(|_| Action::Call).collect());
        assert!(replay(&r, &Fees::default()).unwrap().hand.can_check());
        r.actions.push(Action::Fold);
        assert!(replay(&r, &Fees::default()).is_err());
    }
}
