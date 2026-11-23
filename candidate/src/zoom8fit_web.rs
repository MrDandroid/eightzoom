#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn web_stale_invalid_and_privacy_are_transactional() {
        let mut game = Game::new(71, "mixed", "100", &Fees::default());
        while game.hand.to_act() != 0 {
            game.apply(PlayerAction::CheckCall);
        }
        let before = game.snapshot(None);
        assert_eq!(before["board"].as_array().unwrap().len(), 0);
        assert_eq!(
            before["seats"]
                .as_array()
                .unwrap()
                .iter()
                .filter(|s| s.get("cards").is_some())
                .count(),
            1
        );
        assert!(game.validate(0, game.revision).is_err());
        assert_eq!(game.snapshot(None), before);
        assert!(game.hero_action("raise_to", Some(u32::MAX)).is_err());
        assert_eq!(game.snapshot(None), before);
    }
    #[test]
    fn web_settlement_is_once_and_charges_blinds() {
        let mut game = Game::new(93, "mixed", "100", &Fees::default());
        while !game.hand.is_terminal() {
            game.apply(PlayerAction::CheckCall);
        }
        game.settle();
        game.settle();
        assert_eq!(game.hands, 1);
        assert_eq!(game.records.len(), 1);
        let net = game.hand.utilities();
        assert_eq!(game.net, net[0]);
        assert_eq!(net.iter().sum::<i64>(), -(game.hand.rake_chips() as i64));
        for seat in game.snapshot(None)["seats"].as_array().unwrap() {
            assert!(seat.get("cards").is_some());
        }
    }
    #[test]
    fn web_fast_fold_never_wins_and_preserves_paid_blinds() {
        let fees = Fees::default();
        for seed in 0..64 {
            let mut game = Game::new(seed, "mixed", "100", &fees);
            let paid = game.hand.hand_commit(0);
            game.fast_fold().unwrap();
            while !game.hand.is_terminal() {
                game.apply(PlayerAction::CheckCall);
            }
            game.settle();
            game.settle();
            assert_eq!(game.net, -i64::from(paid));
            assert_eq!(game.hands, 1);
            let snap = game.snapshot(None);
            assert_eq!(snap["seats"][0]["status"], "folded");
            for seat in 1..8 {
                if game.hand.folded(seat) {
                    assert!(snap["seats"][seat].get("cards").is_none());
                }
            }
            let old_id = game.hand_id;
            let old_revision = game.revision;
            game.redeal(&fees);
            assert!(game.validate(old_id, old_revision).is_err());
            assert_eq!(game.hand.stack(0) + game.hand.hand_commit(0), 100 * BB);
            assert_eq!(game.net, -i64::from(paid));
        }
    }
    #[test]
    fn web_pool_and_history_are_bounded() {
        assert!(pool_index("arbitrary").is_none());
        let fees = Fees::default();
        let mut game = Game::new(4, "mixed", "100", &fees);
        for _ in 0..205 {
            game.fast_fold().unwrap();
            while !game.hand.is_terminal() {
                game.apply(PlayerAction::CheckCall);
            }
            game.settle();
            game.redeal(&fees);
        }
        assert_eq!(game.records.len(), 200);
        assert_eq!(game.hands, 205);
        assert_eq!(game.records[0]["hand_id"], 6);
    }
    #[test]
    fn web_api_stale_double_click_and_reset_cannot_apply_old_actions() {
        let anchor = StackPolicy::default();
        let fees = Fees::default();
        let mut server = Server {
            game: Game::new(42, "mixed", "100", &fees),
            planner: planning::Planner {
                anchor: &anchor,
                rounds: &[],
                samples: 32,
            },
            profile: opponents::Profile {
                own: Default::default(),
                population: Default::default(),
            },
            fees: &fees,
            suggestion: None,
            quality_engine: None,
            quality_config: quality::Config::default(),
        };
        let id = server.game.hand_id;
        let rev = server.game.revision;
        let body = json!({"hand_id":id,"revision":rev,"action":"fast_fold"});
        server.mutate("/api/action", body.clone()).unwrap();
        let after = server.game.snapshot(server.suggestion.clone());
        assert_eq!(after["stats"]["hands"], 1);
        assert!(server
            .mutate("/api/action", body.clone())
            .unwrap_err()
            .starts_with("stale_state"));
        assert_eq!(after, server.game.snapshot(server.suggestion.clone()));
        assert!(server
            .mutate("/api/session", json!({"pool":"oops","stack_mode":"100"}))
            .is_err());
        assert_eq!(after, server.game.snapshot(server.suggestion.clone()));
        server
            .mutate(
                "/api/session",
                json!({"pool":"tight","stack_mode":"mixed","seed":42}),
            )
            .unwrap();
        assert_eq!(server.game.hands, 0);
        assert!(server.mutate("/api/action", body).is_err());
        assert!(server.game.hand_id > id);
        server
            .mutate(
                "/api/session",
                json!({"pool":"loose","stack_mode":"100","seed":521}),
            )
            .unwrap();
        while server.game.hand.to_act() != 0 {
            server.opponent();
        }
        let folded=server.mutate("/api/action",json!({"hand_id":server.game.hand_id,"revision":server.game.revision,"action":"fold"})).unwrap();
        assert!(!folded["hand_over"].as_bool().unwrap());
        let changed=server.mutate("/api/action",json!({"hand_id":server.game.hand_id,"revision":server.game.revision,"action":"fast_fold"})).unwrap();
        assert_eq!(changed["stats"]["hands"], 1);
        assert_eq!(changed["stats"]["fast_folds"], 1);
        assert_eq!(changed["history"].as_array().unwrap().len(), 1);
        let explicit = server
            .mutate(
                "/api/session",
                json!({"pool":"loose","stack_mode":"100","seed":521}),
            )
            .unwrap();
        let cards = explicit["seats"][0]["cards"].clone();
        server.game.redeal(&fees);
        let second = server.game.hand.hole(0);
        server
            .mutate(
                "/api/session",
                json!({"pool":"loose","stack_mode":"100","seed":521}),
            )
            .unwrap();
        assert_eq!(server.game.snapshot(None)["seats"][0]["cards"], cards);
        server.game.redeal(&fees);
        assert_eq!(
            server.game.hand.hole(0),
            second,
            "explicit seed reproduces session sequence despite global IDs"
        );
        let key = server.game.decision_key();
        server.game.hand_id += 100;
        server.game.revision += 200;
        assert_eq!(
            server.game.decision_key(),
            key,
            "request identities must not change seeded decisions"
        );
        let previous_seed = server.game.seed;
        server
            .mutate("/api/session", json!({"pool":"mixed","stack_mode":"mixed"}))
            .unwrap();
        assert_ne!(
            server.game.seed, previous_seed,
            "default reset must choose fresh entropy"
        );
    }
    #[test]
    fn web_http_rejects_cross_origin_host_and_unbounded_inputs() {
        fn parse(headers: &str, body: &str) -> Result<Request, String> {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let mut client = TcpStream::connect(addr).unwrap();
            let (mut socket, _) = listener.accept().unwrap();
            let data = format!(
                "POST /api/action HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n{headers}\r\n{body}",
                addr.port()
            );
            client.write_all(data.as_bytes()).unwrap();
            request(&mut socket, addr.port())
        }
        assert!(parse(
            "Content-Type: application/json\r\nContent-Length: 2\r\n",
            "{}"
        )
        .is_ok());
        assert!(parse("Content-Type: text/plain\r\nContent-Length: 2\r\n", "{}").is_err());
        assert!(parse(
            "Origin: https://evil.example\r\nContent-Type: application/json\r\n",
            "{}"
        )
        .is_err());
        assert!(parse(
            "Sec-Fetch-Site: cross-site\r\nContent-Type: application/json\r\n",
            "{}"
        )
        .is_err());
        assert!(parse(
            "Content-Type: application/json\r\nContent-Length: 9000\r\n",
            ""
        )
        .is_err());
        assert!(parse(
            "Content-Type: application/json\r\nTransfer-Encoding: chunked\r\n",
            ""
        )
        .is_err());
        assert!(parse(
            "Host: evil.example\r\nContent-Type: application/json\r\n",
            ""
        )
        .is_err());
    }
}
// Authoritative, loopback-only practice server. Money and private cards stay here.
use super::*;
use serde_json::{json, Value};
use std::io::Read;
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
#[path = "zoom8fit_web_accounting.rs"]
mod accounting;
#[path = "zoom8fit_web_journal.rs"]
mod journal;
use super::fast::quality;
fn timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
fn default_store() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("eightzoom")
        .join("practice-quality-v1")
}

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long, default_value_t = 8766, value_parser = clap::value_parser!(u16).range(1..))]
    port: u16,
    #[arg(long, default_value = "web/dist")]
    assets: PathBuf,
    #[arg(long, default_value = "models/zoom8-fit-v1.nrf")]
    champion: PathBuf,
    #[arg(long)]
    open: bool,
    #[arg(long, default_value_os_t=default_store())]
    store: PathBuf,
    /// Import old public snapshots once; these cannot be replayed.
    #[arg(long)]
    import_legacy: Option<PathBuf>,
    #[arg(long)]
    quality_config: Option<PathBuf>,
}

fn cards(cs: &[u8]) -> Vec<String> {
    cs.iter().map(|&c| crate::cards::card_str(c)).collect()
}
fn pool_index(pool: &str) -> Option<usize> {
    ["tight", "loose", "mixed", "pressure", "self-play"]
        .iter()
        .position(|p| *p == pool)
}

struct Game {
    hand: Hand,
    seed: u64,
    hand_id: u64,
    deal_index: u64,
    revision: u64,
    pool: String,
    stack_mode: String,
    events: Vec<Value>,
    records: Vec<Value>,
    hands: u64,
    wins: u64,
    fast_folds: u64,
    net: i64,
    settled: bool,
    public: league::PublicHistory,
    pending: opponents::Counts,
    session_id: String,
    trace: Vec<Value>,
    frames: Vec<Value>,
    outbox: Vec<Value>,
    replay_outbox: Vec<Value>,
    private_outbox: Vec<Value>,
    policy: String,
    path: Vec<(Hand, PlayerAction)>,
    range_profiles: quality::Profiles,
    diagnostics: Option<Value>,
    policy_output: Option<Value>,
}
impl Game {
    fn new(seed: u64, pool: &str, stack_mode: &str, fees: &Fees) -> Self {
        let mut g = Self {
            hand: deal(fresh_deck(), &[100 * BB; 8], fees, 0),
            seed,
            hand_id: 0,
            deal_index: 0,
            revision: 0,
            pool: pool.into(),
            stack_mode: stack_mode.into(),
            events: vec![],
            records: vec![],
            hands: 0,
            wins: 0,
            fast_folds: 0,
            net: 0,
            settled: false,
            public: Default::default(),
            pending: Default::default(),
            session_id: format!("session-{}-{:016x}", timestamp_ms(), rand::random::<u64>()),
            trace: vec![],
            frames: vec![],
            outbox: vec![],
            replay_outbox: vec![],
            private_outbox: vec![],
            policy: "teacher".into(),
            path: vec![],
            range_profiles: Default::default(),
            diagnostics: None,
            policy_output: None,
        };
        g.redeal(fees);
        g
    }
    fn redeal(&mut self, fees: &Fees) {
        self.hand_id += 1;
        self.deal_index += 1;
        self.revision += 1;
        // Session-local sequence preserves explicit-seed reproducibility while
        // globally monotonic hand IDs continue to reject stale browser actions.
        let mut rng = SmallRng::seed_from_u64(scramble(self.seed ^ self.deal_index));
        let mut deck = fresh_deck();
        deck.shuffle(&mut rng);
        let mut stacks = if self.stack_mode == "100" {
            [100 * BB; 8]
        } else {
            random_stacks(&mut rng)
        };
        stacks[0] = 100 * BB;
        self.hand = deal(deck, &stacks, fees, rng.random_range(0..8));
        self.events.clear();
        self.trace.clear();
        self.path.clear();
        self.diagnostics = None;
        self.policy_output = None;
        self.frames.clear();
        self.settled = false;
        self.public = Default::default();
        self.pending = Default::default();
        for seat in 0..8 {
            let amount = self.hand.street_commit(seat);
            if amount > 0 {
                self.event(seat, "preflop", "post", amount);
            }
        }
    }
    fn decision_key(&self) -> u64 {
        let ordinal = self
            .events
            .last()
            .and_then(|v| v["id"].as_u64())
            .unwrap_or(0);
        scramble(self.seed ^ self.deal_index.rotate_left(21) ^ ordinal.rotate_left(42))
    }
    fn validate(&self, id: u64, revision: u64) -> Result<(), String> {
        if id != self.hand_id || revision != self.revision {
            Err("stale_state: hand or revision changed; refresh the current state".into())
        } else {
            Ok(())
        }
    }
    fn hero_action(&self, action: &str, amount: Option<u32>) -> Result<PlayerAction, String> {
        if self.hand.is_terminal() {
            return Err("hand_over: choose next to deal".into());
        }
        if self.hand.to_act() != 0 {
            return Err("opponent_turn: wait for the next opponent action".into());
        }
        match action {
            "fold" if !self.hand.can_check() => Ok(PlayerAction::Fold),
            "fold" => Err("cannot_fold: check is available".into()),
            "check_call" => Ok(PlayerAction::CheckCall),
            "raise_to" => match (amount, self.hand.raise_bounds()) {
                (Some(x), Some((lo, hi))) if x >= lo && x <= hi => Ok(PlayerAction::RaiseTo(x)),
                _ => Err("illegal_raise: amount must lie within current raise bounds".into()),
            },
            _ => Err("invalid_action: unsupported action".into()),
        }
    }
    fn apply(&mut self, action: PlayerAction) {
        let mut chosen = match action {
            PlayerAction::Fold => json!({"action":"fold"}),
            PlayerAction::CheckCall => json!({"action":"check_call"}),
            PlayerAction::RaiseTo(x) => json!({"action":"raise_to","amount_ticks":x}),
        };
        chosen["event_sequence"] = json!(self.trace.len() + 1);
        self.capture(chosen.clone());
        self.range_profiles
            .observe(self.player_ids()[self.hand.to_act()], &self.hand, action);
        self.path.push((self.hand.clone(), action));
        self.trace.push(chosen);
        let seat = self.hand.to_act();
        let street = STREET_NAMES[self.hand.street() as usize];
        let before = self.hand.hand_commit(seat);
        self.public.record(&self.hand, action);
        if seat != 0 {
            self.pending.record(&self.hand, action);
        }
        self.hand.apply(action);
        let amount = self.hand.hand_commit(seat) - before;
        let action = match action {
            PlayerAction::Fold => "fold",
            PlayerAction::CheckCall if amount == 0 => "check",
            PlayerAction::CheckCall => "call",
            PlayerAction::RaiseTo(_) => "raise",
        };
        self.event(seat, street, action, amount);
    }
    fn event(&mut self, seat: usize, street: &str, action: &str, amount: u32) {
        // The engine has a finite chip budget; keep the public log bounded too.
        if self.events.len() == 512 {
            self.events.remove(0);
        }
        let id = self
            .events
            .last()
            .and_then(|v| v["id"].as_u64())
            .unwrap_or(0)
            + 1;
        self.events.push(json!({"id":id,"event_id":format!("{}:{}:{id}",self.session_id,self.hand_id),"event_sequence":id,"timestamp_ms":timestamp_ms(),"afterHeroFold":self.hand.folded(0),"hero_participating":!self.hand.folded(0),"hero_in_hand":!self.hand.folded(0),"player_id":if seat==0 {"hero".into()}else{format!("player-{}",self.player_ids()[seat])},"seat":seat,"street":street,"action":action,"amount_ticks":amount,"text":format!("{} {action}{}",if seat==0 {"Hero".into()} else {format!("Seat {seat}")},if amount>0 {format!(" {amount} ticks")} else {String::new()})}));
    }
    fn fast_fold(&mut self) -> Result<(), String> {
        let street = STREET_NAMES[self.hand.street() as usize];
        self.capture_for_actor(json!({"action":"fast_fold"}), 0);
        self.hand.fold_seat(0).map_err(str::to_string)?;
        self.trace
            .push(json!({"action":"fast_fold","event_sequence":self.trace.len()+1}));
        self.event(0, street, "fast_fold", 0);
        Ok(())
    }
    fn settle(&mut self) {
        if !self.hand.is_terminal() || self.settled {
            return;
        }
        self.settled = true;
        let result = self.hand.utilities();
        self.hands += 1;
        self.net += result[0];
        self.wins += u64::from(result[0] > 0);
        self.capture(json!({"action":"settlement"}));
        self.records.push(json!({"session_id":self.session_id,"hand_number":self.deal_index,"timestamp_ms":timestamp_ms(),"policy_version":self.policy_version(),"opponent_version":quality::NPC_VERSION,"replayable":true,"accounting":accounting::accounting(&self.hand),"shown_cards":self.snapshot_internal(None,false)["seats"].as_array().unwrap().iter().filter(|s|s.get("cards").is_some()).cloned().collect::<Vec<_>>(),"final_stacks":(0..8).map(|i|i64::from(self.hand.stack(i))+i64::from(self.hand.hand_commit(i))+result[i]).collect::<Vec<_>>(),"players":self.players(),"initial_stacks_ticks":(0..8).map(|i|self.hand.stack(i)+self.hand.hand_commit(i)).collect::<Vec<_>>(),"rules":{"sb_ticks":BB/2,"bb_ticks":BB,"straddle_ticks":2*BB,"rake_bps":500,"rake_cap_ticks":5*BB,"rake_preflop":false},"hand_id":self.hand_id,"table_id":self.hand_id,"hero_cards":cards(&self.hand.hole(0)),"board":cards(self.hand.board()),"hero_net_ticks":result[0],"rake_ticks":self.hand.rake_chips(),"events":self.events}));
        let record = self.records.last_mut().unwrap();
        for name in ["refunds_ticks", "pots"] {
            record[name] = record["accounting"][name].clone();
        }
        self.replay_outbox.push(self.replay_descriptor());
        if self.records.len() > 200 {
            self.records.remove(0);
        }
    }
    fn replay_descriptor(&self) -> Value {
        json!({"session_id":self.session_id,"hand_id":self.hand_id,"seed":self.seed,"deal_index":self.deal_index,"pool":self.pool,"stack_mode":self.stack_mode,"trace":self.trace,"terminal":self.hand.is_terminal(),"net_ticks":if self.hand.is_terminal(){Some(self.hand.utilities())}else{None},"board":cards(self.hand.board()),"to_act":self.hand.to_act(),"contributions_ticks":(0..8).map(|i|self.hand.hand_commit(i)).collect::<Vec<_>>()})
    }
    fn abandoned_record(&self) -> Value {
        let accounting = accounting::accounting(&self.hand);
        json!({"session_id":self.session_id,"hand_id":self.hand_id,"hand_number":self.deal_index,"table_id":self.hand_id,"timestamp_ms":timestamp_ms(),"policy_version":self.policy_version(),"opponent_version":quality::NPC_VERSION,"hero_cards":cards(&self.hand.hole(0)),"board":cards(self.hand.board()),"events":self.events,"hero_net_ticks":null,"rake_ticks":null,"accounting":accounting,"pots":accounting["pots"],"refunds_ticks":accounting["refunds_ticks"],"replayable":true,"incomplete":true,"completion_status":"abandoned_on_session_reset","completeness_reason":"Recorded prefix is replayable; hand was not settled and no final result is asserted","snapshot":self.snapshot_internal(None,false)})
    }
    fn player_ids(&self) -> [u64; 8] {
        let mut pool: Vec<u64> = (1..=128).collect();
        let mut rng =
            SmallRng::seed_from_u64(scramble(self.seed ^ self.deal_index.rotate_left(24)));
        pool.shuffle(&mut rng);
        std::array::from_fn(|seat| if seat == 0 { 0 } else { pool[seat - 1] })
    }
    fn continuation_players(&self) -> [quality::PlayerParameters; 8] {
        let ids = self.player_ids();
        std::array::from_fn(|i| quality::PlayerParameters::generate(0, ids[i], "mixed"))
    }
    fn players(&self) -> [quality::PlayerParameters; 8] {
        let ids = self.player_ids();
        let style = match self.pool.as_str() {
            "tight" => "tight_aggressive",
            "loose" => "loose_passive",
            "pressure" => "loose_aggressive",
            _ => "mixed",
        };
        std::array::from_fn(|i| quality::PlayerParameters::generate(self.seed, ids[i], style))
    }
    fn policy_version(&self) -> &str {
        if self.policy == "candidate" {
            "practice-quality-v1"
        } else {
            "teacher-v1"
        }
    }
    fn capture(&mut self, chosen: Value) {
        self.capture_for_actor(chosen, self.hand.to_act());
    }
    fn capture_for_actor(&mut self, chosen: Value, actor: usize) {
        let forced = actor != self.hand.to_act();
        let diagnostics = if forced {
            Some(json!({"source":"human_fast_fold","elapsed_us":null,"policy_version":"human"}))
        } else {
            self.diagnostics.clone()
        };
        let mut frame = self.snapshot_internal(None, false);
        frame.as_object_mut().unwrap().remove("history");
        frame["frame_sequence"] = json!(self.frames.len() + 1);
        frame["timestamp_ms"] = json!(timestamp_ms());
        frame["decision_id"] = json!(format!(
            "{}:{}:{}",
            self.session_id,
            self.hand_id,
            self.frames.len() + 1
        ));
        if !self.hand.is_terminal() {
            let mut visible = frame.clone();
            for (seat, v) in visible["seats"]
                .as_array_mut()
                .unwrap()
                .iter_mut()
                .enumerate()
            {
                v.as_object_mut().unwrap().remove("cards");
                if seat == actor {
                    v["cards"] = json!(cards(&self.hand.hole(actor)));
                }
            }
            visible["viewer_seat"] = json!(actor);
            visible["legal"] = if forced {
                json!({"can_fast_fold":true})
            } else {
                json!({"menu":quality::menu(&self.hand),"can_check":self.hand.can_check(),"to_call_ticks":self.hand.to_call().min(self.hand.stack(actor)),"raise_bounds":self.hand.raise_bounds()})
            };
            self.private_outbox.push(json!({"session_id":self.session_id,"hand_id":self.hand_id,"decision_id":frame["decision_id"],"event_sequence":self.trace.len()+1,"timestamp_ms":frame["timestamp_ms"],"actor":actor,"visible_state":visible,"player_id":self.player_ids()[actor],"actor_cards":cards(&self.hand.hole(actor)),"board":cards(self.hand.board()),"pot_ticks":self.hand.pot(),"to_call_ticks":self.hand.current_bet().saturating_sub(self.hand.street_commit(actor)).min(self.hand.stack(actor)),"raise_bounds":if forced{None}else{self.hand.raise_bounds()},"chosen":chosen,"diagnostics":diagnostics,"scope":"actor-own-and-current-public; private journal only"}));
        }
        frame["actor"] = json!(actor);
        frame["is_out_of_turn_hero_fold"] = json!(forced);
        frame["legal"]["can_fast_fold"] =
            json!(actor == 0 && !self.hand.folded(0) && !self.hand.all_in(0));
        frame["policy_output"] = if !self.hand.is_terminal() && actor == 0 {
            json!(self.policy_output)
        } else {
            chosen.clone()
        };
        frame["latency_us"] = diagnostics
            .as_ref()
            .and_then(|d| d.get("elapsed_us"))
            .cloned()
            .unwrap_or(Value::Null);
        frame["profile_observations"] = json!(self.pending.observations());

        frame["effective_stacks_ticks"] = json!((0..8)
            .map(|i| self.hand.stack(i).min(self.hand.stack(actor)))
            .collect::<Vec<_>>());
        frame["chosen"] = chosen;
        if actor == 0 && !self.hand.is_terminal() {
            frame["diagnostics"] = json!(diagnostics);
        } else {
            frame["diagnostics"] = json!({"policy_version":quality::NPC_VERSION,"elapsed_us":diagnostics.as_ref().and_then(|d|d.get("elapsed_us")),"fallback":null,"prediction_confidence":null,"input_scope":"actor own cards and current public state; own-card diagnostics omitted from public view"});
        }
        frame["afterHeroFold"] = json!(self.hand.folded(0));
        frame["hero_in_hand"] = json!(!self.hand.folded(0));
        frame["contributions_ticks"] =
            json!((0..8).map(|i| self.hand.hand_commit(i)).collect::<Vec<_>>());
        self.outbox.push(frame.clone());
        self.frames.push(frame);
    }
    fn checkpoint(&self, profile: &opponents::Profile) -> Value {
        json!({"seed":self.seed,"hand_id":self.hand_id,"deal_index":self.deal_index,"revision":self.revision,"pool":self.pool,"stack_mode":self.stack_mode,"session_id":self.session_id,"policy":self.policy,"trace":self.trace,"events":self.events,"records":[],"hands":self.hands,"wins":self.wins,"fast_folds":self.fast_folds,"net":self.net,"settled":self.settled,"profile":profile,"range_profiles":self.range_profiles,"diagnostics":self.diagnostics,"policy_output":self.policy_output})
    }
    fn recover(v: &Value, fees: &Fees) -> Result<(Self, opponents::Profile), String> {
        let mut g = Self::new(
            v["seed"].as_u64().ok_or("missing seed")?,
            v["pool"].as_str().ok_or("missing pool")?,
            v["stack_mode"].as_str().ok_or("missing stack mode")?,
            fees,
        );
        g.deal_index = v["deal_index"].as_u64().ok_or("missing deal index")? - 1;
        g.hand_id = v["hand_id"].as_u64().ok_or("missing hand id")? - 1;
        g.session_id = v["session_id"].as_str().ok_or("missing session id")?.into();
        g.policy = v["policy"].as_str().unwrap_or("teacher").into();
        g.redeal(fees);
        for a in v["trace"].as_array().ok_or("missing trace")? {
            match a["action"].as_str().unwrap_or("") {
                "fast_fold" => g.fast_fold()?,
                "fold" => g.apply(PlayerAction::Fold),
                "check_call" => g.apply(PlayerAction::CheckCall),
                "raise_to" => g.apply(PlayerAction::RaiseTo(
                    a["amount_ticks"].as_u64().ok_or("missing amount")? as u32,
                )),
                _ => return Err("invalid recovery action".into()),
            }
        }
        g.events = v["events"].as_array().ok_or("missing events")?.clone();
        g.records = v["records"].as_array().ok_or("missing records")?.clone();
        g.revision = v["revision"].as_u64().ok_or("missing revision")?;
        g.hands = v["hands"].as_u64().unwrap_or(0);
        g.wins = v["wins"].as_u64().unwrap_or(0);
        g.fast_folds = v["fast_folds"].as_u64().unwrap_or(0);
        g.net = v["net"].as_i64().unwrap_or(0);
        g.settled = v["settled"].as_bool().unwrap_or(false);
        g.policy_output = v.get("policy_output").filter(|v| !v.is_null()).cloned();
        g.diagnostics = v.get("diagnostics").filter(|v| !v.is_null()).cloned();
        g.range_profiles = serde_json::from_value(v["range_profiles"].clone()).unwrap_or_default();
        let profile = serde_json::from_value(v["profile"].clone())
            .map_err(|e| format!("profile recovery: {e}"))?;
        Ok((g, profile))
    }
    fn snapshot(&self, suggestion: Option<Value>) -> Value {
        self.snapshot_internal(suggestion, true)
    }
    fn snapshot_internal(&self, suggestion: Option<Value>, include_history: bool) -> Value {
        let h = &self.hand;
        let terminal = h.is_terminal();
        let hero_turn = !terminal && h.to_act() == 0;
        let bounds = if hero_turn {
            h.raise_bounds().and_then(|(lo, hi)| {
                quality::effective_raise_to(h)
                    .filter(|cap| *cap >= lo)
                    .map(|cap| (lo, hi.min(cap)))
            })
        } else {
            None
        };
        let net = if terminal { Some(h.utilities()) } else { None };
        let seats:Vec<Value>=(0..8).map(|seat| {
            let mut v=json!({"seat":seat,"id":if seat==0 {"hero".into()} else {format!("player-{}",self.player_ids()[seat])},"name":if seat==0 {"Hero".into()} else {format!("Player {:03}",self.player_ids()[seat])},"position":(["BTN","SB","BB","UTG","UTG+1","LJ","HJ","CO"][(seat+8-h.button())%8]),"stack_ticks": if let Some(n)=net { (i64::from(h.stack(seat))+i64::from(h.hand_commit(seat))+n[seat]) as u64 } else {u64::from(h.stack(seat))},"bet_ticks":h.street_commit(seat),"status":if h.folded(seat) {"folded"} else if h.all_in(seat) {"all_in"} else {"active"}});
            if seat==0 || (terminal && h.live_count()>1 && !h.folded(seat)) { v["cards"]=json!(cards(&h.hole(seat))); } v
        }).collect();
        let mut v = json!({"session_id":self.session_id,"policy_version":self.policy_version(),"opponent_version":quality::NPC_VERSION,"hand_number":self.deal_index,"hand_id":self.hand_id,"revision":self.revision,"table_id":self.hand_id,"hero_seat":0,"button":h.button(),"street":STREET_NAMES[h.street() as usize],"board":cards(h.board()),"pot_ticks":h.pot(),"to_act":if terminal {None} else {Some(h.to_act())},"hand_over":terminal,"seats":seats,"legal":{"can_fold":hero_turn&&!h.can_check(),"can_check":hero_turn&&h.can_check(),"to_call_ticks":if hero_turn {h.to_call().min(h.stack(0))} else {0},"min_raise_to_ticks":bounds.map(|b| b.0),"max_raise_to_ticks":bounds.map(|b| b.1)},"events":self.events,"stats":{"hands":self.hands,"net_ticks":self.net,"wins":self.wins,"fast_folds":self.fast_folds},"config":{"pool":self.pool,"stack_mode":self.stack_mode,"policy":self.policy},"history":if include_history {self.records.clone()}else{vec![]}});
        v["accounting"] = accounting::accounting(h);
        for key in ["refunds_ticks", "pots"] {
            v[key] = v["accounting"][key].clone();
        }
        if hero_turn {
            v["diagnostics"] = json!(self.diagnostics);
        }
        v["legal"]["menu"] = json!(if hero_turn {
            quality::menu(h).into_iter().filter_map(|a| {
                let PlayerAction::RaiseTo(x) = a else { return None; };
                let label = if x == h.stack(0) + h.street_commit(0) { "全下".into() }
                    else if Some(x) == quality::effective_raise_to(h) { "有效上限".into() }
                    else if Some(x) == bounds.map(|b| b.0) { "最小".into() }
                    else { format!("{} BB", x as f64 / BB as f64) };
                Some(json!({"action":"raise_to","label":label,"amount_ticks":x}))
            }).collect::<Vec<_>>()
        } else {
            vec![]
        });
        v["legal"]["effective_raise_to_ticks"] = json!(if hero_turn {
            quality::effective_raise_to(h)
        } else {
            None
        });
        if let Some(s) = suggestion {
            v["suggestion"] = s;
        }
        if let Some(n) = net {
            v["result"] = json!({"hero_net_ticks":n[0],"net_ticks":n,"rake_ticks":h.rake_chips(),"refunds_ticks":v["refunds_ticks"],"pots":v["pots"]});
        }
        v
    }
}

struct Server<'a> {
    game: Game,
    planner: planning::Planner<'a>,
    profile: opponents::Profile,
    fees: &'a Fees,
    suggestion: Option<Value>,
    quality_engine: Option<quality::Engine>,
    quality_config: quality::Config,
}
impl Server<'_> {
    fn recommend(&self) -> PlayerAction {
        let h = &self.game.hand;
        let key = self.game.decision_key();
        let base = self.planner.base(h);
        let action = self
            .profile
            .action(&self.planner, h, &self.game.public, key, base);
        match (action, h.raise_bounds(), quality::effective_raise_to(h)) {
            (PlayerAction::RaiseTo(x), Some((lo, _)), Some(cap)) if cap >= lo => {
                PlayerAction::RaiseTo(x.min(cap))
            }
            (PlayerAction::RaiseTo(_), _, _) => PlayerAction::CheckCall,
            _ => action,
        }
    }
    fn refresh(&mut self) {
        self.suggestion = if !self.game.hand.is_terminal() && self.game.hand.to_act() == 0 {
            let started = std::time::Instant::now();
            let a = if self.game.policy == "candidate" {
                if let Some(engine) = &self.quality_engine {
                    let baseline = self.recommend();
                    let mut budget = self.quality_config.clone();
                    let spent = started.elapsed().as_millis() as u64;
                    budget.max_ms = budget
                        .max_ms
                        .saturating_sub(spent)
                        .min(3000u64.saturating_sub(spent + 25));
                    let mut decision = engine.decide_with_baseline(
                        &self.game.hand,
                        &self.game.path,
                        &self.game.range_profiles,
                        &self.game.player_ids(),
                        &self.game.continuation_players(),
                        self.game.decision_key(),
                        &budget,
                        baseline,
                    );
                    decision.diagnostics["engine_elapsed_us"] =
                        decision.diagnostics["elapsed_us"].clone();
                    decision.diagnostics["elapsed_us"] =
                        json!(started.elapsed().as_micros() as u64);
                    decision.diagnostics["baseline_elapsed_ms"] = json!(spent);
                    decision.diagnostics["outer_deadline_exceeded"] =
                        json!(started.elapsed().as_millis() > 3000);
                    self.game.diagnostics = Some(decision.diagnostics);
                    decision.action
                } else {
                    self.recommend()
                }
            } else {
                let a = self.recommend();
                self.game.diagnostics = Some(
                    json!({"policy_version":"teacher-v1","elapsed_us":started.elapsed().as_micros() as u64,"fallback":null,"range_state":"public history profile conditioning","prediction_confidence":null}),
                );
                a
            };
            Some(match a {
                PlayerAction::Fold => json!({"action":"fold","label":"Fold"}),
                PlayerAction::CheckCall => {
                    json!({"action":"check_call","label":if self.game.hand.can_check(){"Check"}else{"Call"}})
                }
                PlayerAction::RaiseTo(x) => {
                    json!({"action":"raise_to","amount_ticks":x,"label":"Raise"})
                }
            })
        } else {
            None
        };
        self.game.policy_output = self.suggestion.clone();
    }
    fn opponent(&mut self) {
        let g = &self.game;
        let started = std::time::Instant::now();
        let a = quality::npc(&g.hand, &g.players()[g.hand.to_act()], g.decision_key());
        self.game.diagnostics = Some(
            json!({"policy_version":quality::NPC_VERSION,"elapsed_us":started.elapsed().as_micros() as u64,"prediction_confidence":null,"fallback":null,"action_probabilities":quality::probabilities(&g.hand,&g.players()[g.hand.to_act()])}),
        );
        self.game.apply(a);
    }

    fn settle(&mut self) {
        if self.game.hand.is_terminal() && !self.game.settled {
            self.profile.own.merge(&self.game.pending);
            self.game.settle();
        }
    }
    fn mutate(&mut self, path: &str, value: Value) -> Result<Value, String> {
        if path == "/api/session" {
            let pool = value["pool"]
                .as_str()
                .ok_or("invalid_pool: choose an opponent pool")?;
            let mode = value["stack_mode"].as_str().ok_or("invalid_stack_mode")?;
            if pool_index(pool).is_none() || !["100", "mixed"].contains(&mode) {
                return Err("invalid_config: unsupported pool or stack mode".into());
            }
            let policy = value["policy"].as_str().unwrap_or("teacher");
            if !["teacher", "candidate"].contains(&policy) {
                return Err("invalid_policy".into());
            }
            let seed = match value.get("seed") {
                None => rand::random::<u64>(),
                Some(v) => v
                    .as_u64()
                    .ok_or("invalid_seed: expected unsigned integer")?,
            };
            let id = self.game.hand_id;
            let rev = self.game.revision;
            let mut next = Game::new(seed, pool, mode, self.fees);
            // IDs remain monotonic across reset, protecting requests in other tabs.
            next.policy = policy.into();
            next.hand_id = id + 1;
            next.revision = rev + 1;
            self.game = next;
            self.profile.own = Default::default();
            self.refresh();
            return Ok(self.game.snapshot(self.suggestion.clone()));
        }
        let id = value["hand_id"].as_u64().ok_or("missing_hand_id")?;
        let rev = value["revision"].as_u64().ok_or("missing_revision")?;
        self.game.validate(id, rev)?;
        match path {
            "/api/step" => {
                if self.game.hand.is_terminal() {
                    return Err("hand_over: choose next".into());
                }
                if self.game.hand.to_act() == 0 {
                    return Err("hero_turn: choose your action".into());
                }
                self.opponent();
                self.settle();
            }
            "/api/action" => {
                let action = value["action"].as_str().ok_or("missing_action")?;
                match action {
                    "next" => {
                        if !self.game.hand.is_terminal() {
                            return Err("hand_active: finish the current hand first".into());
                        }
                        self.game.redeal(self.fees);
                    }
                    "fast_fold" => {
                        if self.game.hand.is_terminal() || self.game.hand.all_in(0) {
                            return Err(
                                "cannot_fast_fold: Hero must be active and not all-in".into()
                            );
                        }
                        if !self.game.hand.folded(0) {
                            self.game.fast_fold()?;
                        }
                        while !self.game.hand.is_terminal() {
                            self.opponent();
                        }
                        self.game.fast_folds += 1;
                        self.settle();
                        self.game.redeal(self.fees);
                    }
                    _ => {
                        let amount = match value.get("amount_ticks") {
                            None => None,
                            Some(v) => Some(
                                v.as_u64()
                                    .and_then(|n| u32::try_from(n).ok())
                                    .ok_or("invalid_amount: expected integer ticks")?,
                            ),
                        };
                        let a = self.game.hero_action(action, amount)?;
                        self.game.apply(a);
                        self.settle();
                    }
                }
            }
            _ => return Err("unknown_endpoint".into()),
        }
        self.game.revision += 1;
        self.refresh();
        Ok(self.game.snapshot(self.suggestion.clone()))
    }
}

fn durable_state(server: &Server<'_>, j: &journal::Journal) -> Value {
    let mut v = server.game.snapshot(server.suggestion.clone());
    v["persistence"] = json!({"session_id":server.game.session_id,"durable":true,"recovered":j.recovered,"history_total":j.records_count(),"sequence":j.sequence()});
    v
}
fn durable_mutate(
    server: &mut Server<'_>,
    j: &mut journal::Journal,
    path: &str,
    value: Value,
) -> Result<Value, String> {
    let request_id = value["request_id"].as_str().map(str::to_string);
    if let Some(id) = &request_id {
        if let Some(c) = j.duplicate(id) {
            if c["path"] != path || c["request"] != value {
                return Err("idempotency_conflict: request_id reused with another payload".into());
            }
            let mut state = c["state"].clone();
            state["history"] = json!(j.recent_records(
                state["session_id"].as_str().unwrap_or(""),
                c["sequence"].as_u64().unwrap_or(0) as usize,
                200
            ));
            return Ok(state);
        }
    }
    let abandoned = if path == "/api/session" && !server.game.hand.is_terminal() {
        Some((
            server.game.abandoned_record(),
            server.game.replay_descriptor(),
            server.game.snapshot_internal(None, false),
            server.game.frames.len() + 1,
        ))
    } else {
        None
    };
    let previous = server.game.checkpoint(&server.profile);
    let previous_suggestion = server.suggestion.clone();
    let previous_records = server.game.records.clone();
    server.game.outbox.clear();
    server.game.replay_outbox.clear();
    server.game.private_outbox.clear();
    let _state = server.mutate(path, value.clone())?;
    let mut closed: Vec<_> = server
        .game
        .records
        .iter()
        .filter(|r| !j.has_record(&journal::record_key(r)))
        .cloned()
        .collect();
    let mut frames = std::mem::take(&mut server.game.outbox);
    if let Some((record, replay, mut frame, seq)) = abandoned {
        frame["frame_sequence"] = json!(seq);
        frame["timestamp_ms"] = json!(timestamp_ms());
        frame["chosen"] = json!({"action":"session_abandoned"});
        closed.push(record);
        server.game.replay_outbox.push(replay);
        frames.push(frame);
    }

    let mut current = server.game.snapshot(server.suggestion.clone());
    current.as_object_mut().unwrap().remove("history");
    current["frame_sequence"] = json!(server.game.frames.len() + 1);
    current["timestamp_ms"] = json!(timestamp_ms());
    frames.push(current);
    let mut state = durable_state(server, j);
    state["persistence"]["sequence"] = json!(j.sequence() + 1);
    state["persistence"]["history_total"] = json!(j.records_count() + closed.len());
    let mut stored_state = state.clone();
    stored_state["history"] = json!([]);
    let commit = json!({"timestamp_ms":timestamp_ms(),"request_id":request_id,"path":path,"request":value,"quality_config":server.quality_config,"checkpoint":server.game.checkpoint(&server.profile),"closed_records":closed,"frames":frames,"replays":server.game.replay_outbox,"private_decisions":server.game.private_outbox,"state":stored_state});
    if let Err(e) = j.append(commit) {
        let (g, p) = Game::recover(&previous, server.fees)?;
        server.game = g;
        server.game.records = previous_records;
        server.profile = p;
        server.suggestion = previous_suggestion;
        return Err(e);
    }
    Ok(state)
}
fn verify_replay(j: &journal::Journal, session: &str, hand: u64, fees: &Fees) -> bool {
    let saved = j.replay(&format!("{session}:{hand}"));
    let Some(r) = saved else {
        return false;
    };
    let mut g = Game::new(
        r["seed"].as_u64().unwrap_or(0),
        r["pool"].as_str().unwrap_or("mixed"),
        r["stack_mode"].as_str().unwrap_or("100"),
        fees,
    );
    g.deal_index = r["deal_index"].as_u64().unwrap_or(1).saturating_sub(1);
    g.redeal(fees);
    let mut ordered = std::collections::BTreeMap::new();
    for a in r["trace"].as_array().into_iter().flatten() {
        let seq = a["event_sequence"].as_u64().unwrap_or(0);
        if let Some(old) = ordered.insert(seq, a) {
            if old != a {
                return false;
            }
        }
    }
    for (index, (seq, a)) in ordered.into_iter().enumerate() {
        if seq != index as u64 + 1 || g.hand.is_terminal() {
            return false;
        }
        match a["action"].as_str().unwrap_or("") {
            "fast_fold" => {
                if g.fast_fold().is_err() {
                    return false;
                }
            }
            "fold" => g.apply(PlayerAction::Fold),
            "check_call" => g.apply(PlayerAction::CheckCall),
            "raise_to" => g.apply(PlayerAction::RaiseTo(
                a["amount_ticks"].as_u64().unwrap_or(0) as u32,
            )),
            _ => return false,
        }
    }
    g.hand.is_terminal() == r["terminal"].as_bool().unwrap_or(true)
        && (!g.hand.is_terminal() || json!(g.hand.utilities()) == r["net_ticks"])
        && json!(cards(g.hand.board())) == r["board"]
        && json!((0..8).map(|i| g.hand.hand_commit(i)).collect::<Vec<_>>())
            == r["contributions_ticks"]
}
fn query(path: &str, key: &str) -> Option<String> {
    path.split_once('?')?.1.split('&').find_map(|p| {
        let (k, v) = p.split_once('=')?;
        (k == key).then(|| v.to_string())
    })
}
fn read_api(server: &Server<'_>, j: &journal::Journal, path: &str) -> (u16, Value) {
    let route = path.split('?').next().unwrap_or(path);
    match route {
        "/api/history" => {
            if !path.contains('?') {
                return (200, json!(j.all_records()));
            }
            let offset = query(path, "offset")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(0);
            let limit = query(path, "limit")
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(50)
                .min(500);
            (
                200,
                json!({"total":j.records_count(),"offset":offset,"limit":limit,"records":j.page_records(offset,limit)}),
            )
        }
        "/api/export" => (
            200,
            json!({"schema_version":1,"records":j.all_records().iter().map(|r|{let mut r=r.clone();r["frames"]=json!(j.frames(r["session_id"].as_str().unwrap_or("legacy"),r["hand_id"].as_u64().unwrap_or(0)));r}).collect::<Vec<_>>(),"privacy":"Hero own cards and public shown cards only"}),
        ),
        "/api/replay" | "/api/record" | "/api/explain" => {
            let hand = query(path, "hand_id")
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(server.game.hand_id);
            let session =
                query(path, "session_id").unwrap_or_else(|| server.game.session_id.clone());
            let key = format!("{session}:{hand}");
            if let Some(r) = j.record(&key) {
                let frames = j.frames(&session, hand);
                // Public snapshots are captured at the original time. No final board or shown cards are overlaid.
                (
                    200,
                    json!({"record":r,"frames":frames,"verified":r["replayable"]==true && verify_replay(j,&session,hand,server.fees),"replayable":r["replayable"],"verification":"checksummed transaction frames plus seed/deal/action replay and all-seat final utility, board and contribution equality"}),
                )
            } else if session == server.game.session_id && hand == server.game.hand_id {
                (
                    200,
                    json!({"frames":j.frames(&session,hand),"verified":false,"active":true}),
                )
            } else {
                (404, json!({"error":"record_not_found"}))
            }
        }
        _ => (404, json!({"error":"not_found"})),
    }
}

// Strict HTTP/1 parser: one request per connection, no chunking, bounded headers/body.
struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}
fn request(stream: &mut TcpStream, port: u16) -> Result<Request, String> {
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .map_err(|e| e.to_string())?;
    let mut bytes = Vec::new();
    let end;
    loop {
        if bytes.len() >= 16384 {
            return Err("headers_too_large".into());
        }
        let mut part = [0; 1024];
        let n = stream.read(&mut part).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("incomplete_request".into());
        }
        bytes.extend_from_slice(&part[..n]);
        if let Some(i) = bytes.windows(4).position(|p| p == b"\r\n\r\n") {
            end = i + 4;
            break;
        }
    }
    let head = std::str::from_utf8(&bytes[..end]).map_err(|_| "invalid_headers")?;
    let mut lines = head.split("\r\n");
    let first: Vec<_> = lines.next().unwrap_or("").split_whitespace().collect();
    if first.len() != 3 || first[2] != "HTTP/1.1" {
        return Err("invalid_request_line".into());
    }
    let method = first[0].to_string();
    let path = first[1].to_string();
    let mut headers = std::collections::HashMap::new();
    for line in lines.filter(|l| !l.is_empty()) {
        let (k, v) = line.split_once(':').ok_or("invalid_header")?;
        if headers
            .insert(k.to_ascii_lowercase(), v.trim().to_string())
            .is_some()
        {
            return Err("duplicate_header".into());
        }
    }
    let len = headers
        .get("content-length")
        .map(|v| v.parse::<usize>())
        .transpose()
        .map_err(|_| "invalid_content_length")?
        .unwrap_or(0);
    if len > 8192 {
        return Err("body_too_large".into());
    }
    while bytes.len() < end + len {
        let mut part = [0; 1024];
        let remaining = (end + len - bytes.len()).min(part.len());
        let n = stream
            .read(&mut part[..remaining])
            .map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("incomplete_body".into());
        }
        bytes.extend_from_slice(&part[..n]);
    }
    let host = headers.get("host").ok_or("missing_host")?;
    if host != &format!("127.0.0.1:{port}") && host != &format!("localhost:{port}") {
        return Err("invalid_host".into());
    }
    if headers.contains_key("transfer-encoding") {
        return Err("transfer_encoding_unsupported".into());
    }
    if let Some(origin) = headers.get("origin") {
        if origin != &format!("http://{host}") {
            return Err("cross_origin_request".into());
        }
    }
    if let Some(site) = headers.get("sec-fetch-site") {
        if !["same-origin", "none"].contains(&site.as_str()) {
            return Err("cross_origin_request".into());
        }
    }
    if method == "POST"
        && headers
            .get("content-type")
            .is_none_or(|v| v.split(';').next().unwrap_or("").trim() != "application/json")
    {
        return Err("json_content_type_required".into());
    }
    Ok(Request {
        method,
        path,
        body: bytes[end..end + len].to_vec(),
    })
}
fn respond(stream: &mut TcpStream, status: u16, mime: &str, body: &[u8]) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        409 => "Conflict",
        _ => "Error",
    };
    let _=write!(stream,"HTTP/1.1 {status} {reason}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nContent-Security-Policy: default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'\r\n\r\n",body.len());
    let _ = stream.write_all(body);
}
fn static_asset(root: &Path, path: &str) -> Option<(Vec<u8>, &'static str)> {
    let path = path.split('?').next()?;
    let path = if path == "/" {
        "index.html"
    } else {
        path.strip_prefix('/')?
    };
    if path.contains('\\')
        || path.contains('%')
        || path
            .split('/')
            .any(|s| s == ".." || s == "." || s.is_empty())
    {
        return None;
    }
    let mime = match Path::new(path).extension()?.to_str()? {
        "html" if path == "index.html" => "text/html; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "png" => "image/png",
        "svg" => "image/svg+xml",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        _ => return None,
    };
    let file = root.join(path).canonicalize().ok()?;
    let base = root.canonicalize().ok()?;
    if !file.starts_with(base) || fs::metadata(&file).ok()?.len() > 20_000_000 {
        return None;
    }
    Some((fs::read(file).ok()?, mime))
}
pub(super) fn run(
    args: Args,
    anchor: &StackPolicy,
    anchor_hash: [u8; 32],
    fees: &Fees,
) -> Result<(), String> {
    let (champion, hash) = read(&args.champion, anchor_hash, fees)?;
    if hex(&hash) != league::CHAMPION_SHA256 || *fees != Fees::default() {
        return Err("web requires validated v1 champion and default fees".into());
    }
    if !args.assets.join("index.html").is_file() {
        return Err(format!(
            "frontend missing at {}; build web assets first",
            args.assets.display()
        ));
    }
    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, args.port))
        .map_err(|e| format!("cannot listen on localhost:{}: {e}", args.port))?;
    println!("Preparing validated practice policy…");
    let profile = opponents::Profile {
        own: Default::default(),
        population: practice::common_population(anchor, &champion.rounds, fees),
    };
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64;
    let quality_config: quality::Config = if let Some(path) = &args.quality_config {
        serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?
    } else {
        quality::Config::default()
    };
    if quality_config.max_ms == 0
        || quality_config.max_ms > 3000
        || quality_config.min_samples == 0
        || quality_config.max_samples < quality_config.min_samples
        || quality_config.batch_samples == 0
        || !quality_config.confidence_z.is_finite()
        || quality_config.confidence_z < 0.
    {
        return Err("invalid quality config: require 1..3000ms, positive min/batch, max>=min and finite nonnegative confidence_z".into());
    }
    let mut server = Server {
        game: Game::new(seed, "mixed", "mixed", fees),
        planner: planning::Planner {
            anchor,
            rounds: &champion.rounds,
            samples: opponents::PORTFOLIO_SAMPLES,
        },
        profile,
        fees,
        suggestion: None,
        quality_engine: Some(quality::Engine::new(fees)),
        quality_config: quality_config.clone(),
    };
    let mut journal = journal::Journal::open(&args.store)?;
    if let Some(last) = journal.commits.last() {
        let (game, profile) = Game::recover(&last["checkpoint"], fees)?;
        server.game = game;
        server.profile = profile;
        server.game.records =
            journal.recent_records(&server.game.session_id, journal.sequence(), 200);
        if let Some(config) = last.get("quality_config") {
            server.quality_config =
                serde_json::from_value(config.clone()).map_err(|e| e.to_string())?;
        }
        server.game.outbox.clear();
        server.suggestion = last["state"].get("suggestion").cloned();
    }
    if !journal.recovered {
        server.refresh();
    }
    if journal.commits.is_empty() {
        let mut legacy = vec![];
        if let Some(path) = &args.import_legacy {
            let parsed: Value = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
            let source = parsed
                .as_array()
                .ok_or("legacy history must be a JSON array")?;
            for old in source {
                let mut r = old.clone();
                r["session_id"] = json!("legacy-import");
                r["replayable"] = json!(false);
                r["incomplete"] = json!(true);
                r["completeness_reason"]=json!("legacy public snapshot; no original decision events, rules or deterministic recovery seed");
                legacy.push(r);
            }
        }
        journal.append(json!({"kind":"initial","timestamp_ms":timestamp_ms(),"quality_config":server.quality_config,"checkpoint":server.game.checkpoint(&server.profile),"closed_records":legacy,"frames":[],"state":server.game.snapshot(server.suggestion.clone())}))?;
    }
    let url = format!("http://127.0.0.1:{}/", args.port);
    println!("eightzoom practice ready: {url}");
    if args.open {
        #[cfg(windows)]
        {
            let _ = std::process::Command::new("rundll32.exe")
                .args(["url.dll,FileProtocolHandler", &url])
                .spawn();
        }
        #[cfg(not(windows))]
        {
            let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
        }
    }
    for connection in listener.incoming() {
        let Ok(mut stream) = connection else {
            continue;
        };
        let r = match request(&mut stream, args.port) {
            Ok(r) => r,
            Err(e) => {
                respond(
                    &mut stream,
                    400,
                    "application/json",
                    json!({"error":e}).to_string().as_bytes(),
                );
                continue;
            }
        };
        let (status, mime, body) = if r.method == "GET" && r.path == "/api/state" {
            (
                200,
                "application/json",
                durable_state(&server, &journal).to_string().into_bytes(),
            )
        } else if r.method == "GET" && r.path.starts_with("/api/") {
            let (code, v) = read_api(&server, &journal, &r.path);
            (code, "application/json", v.to_string().into_bytes())
        } else if r.method == "POST"
            && ["/api/session", "/api/action", "/api/step"].contains(&r.path.as_str())
        {
            match serde_json::from_slice::<Value>(&r.body) {
                Err(_) => (
                    400,
                    "application/json",
                    json!({"error":"invalid_json"}).to_string().into_bytes(),
                ),
                Ok(v) => match durable_mutate(&mut server, &mut journal, &r.path, v) {
                    Ok(v) => (200, "application/json", v.to_string().into_bytes()),
                    Err(e) => (
                        409,
                        "application/json",
                        json!({"error":e}).to_string().into_bytes(),
                    ),
                },
            }
        } else if r.method == "GET" {
            match static_asset(&args.assets, &r.path) {
                Some((b, m)) => (200, m, b),
                None => (
                    404,
                    "application/json",
                    b"{\"error\":\"not_found\"}".to_vec(),
                ),
            }
        } else {
            (
                404,
                "application/json",
                b"{\"error\":\"not_found\"}".to_vec(),
            )
        };
        respond(&mut stream, status, mime, &body);
    }
    Ok(())
}
