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

#[derive(clap::Args)]
pub(super) struct Args {
    #[arg(long, default_value_t = 8765, value_parser = clap::value_parser!(u16).range(1..))]
    port: u16,
    #[arg(long, default_value = "web/dist")]
    assets: PathBuf,
    #[arg(long, default_value = "models/zoom8-fit-v1.nrf")]
    champion: PathBuf,
    #[arg(long)]
    open: bool,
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
        self.settled = false;
        self.public = Default::default();
        self.pending = Default::default();
        for seat in 0..8 {
            let amount = self.hand.street_commit(seat);
            if amount > 0 {
                self.events.push(json!({"id":self.events.len()+1,"seat":seat,"street":"preflop","action":"post","amount_ticks":amount,"text":format!("Seat {seat} posts {amount} ticks")}));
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
        self.events.push(json!({"id":id,"seat":seat,"street":street,"action":action,"amount_ticks":amount,"text":format!("{} {action}{}",if seat==0 {"Hero".into()} else {format!("Seat {seat}")},if amount>0 {format!(" {amount} ticks")} else {String::new()})}));
    }
    fn fast_fold(&mut self) -> Result<(), String> {
        let street = STREET_NAMES[self.hand.street() as usize];
        self.hand.fold_seat(0).map_err(str::to_string)?;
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
        self.records.push(json!({"hand_id":self.hand_id,"table_id":self.hand_id,"hero_cards":cards(&self.hand.hole(0)),"board":cards(self.hand.board()),"hero_net_ticks":result[0],"rake_ticks":self.hand.rake_chips(),"events":self.events}));
        if self.records.len() > 200 {
            self.records.remove(0);
        }
    }
    fn snapshot(&self, suggestion: Option<Value>) -> Value {
        let h = &self.hand;
        let terminal = h.is_terminal();
        let hero_turn = !terminal && h.to_act() == 0;
        let bounds = if hero_turn { h.raise_bounds() } else { None };
        let net = if terminal { Some(h.utilities()) } else { None };
        let seats:Vec<Value>=(0..8).map(|seat| {
            let mut v=json!({"seat":seat,"id":if seat==0 {"hero".into()} else {format!("table-{}-seat-{seat}",self.hand_id)},"name":if seat==0 {"Hero".into()} else {format!("Player {:03}",(scramble(self.seed^self.hand_id^(seat as u64))%999)+1)},"position":(["BTN","SB","BB","UTG","UTG+1","LJ","HJ","CO"][(seat+8-h.button())%8]),"stack_ticks": if let Some(n)=net { (i64::from(h.stack(seat))+i64::from(h.hand_commit(seat))+n[seat]) as u64 } else {u64::from(h.stack(seat))},"bet_ticks":h.street_commit(seat),"status":if h.folded(seat) {"folded"} else if h.all_in(seat) {"all_in"} else {"active"}});
            if seat==0 || (terminal && h.live_count()>1 && !h.folded(seat)) { v["cards"]=json!(cards(&h.hole(seat))); } v
        }).collect();
        let mut v = json!({"hand_id":self.hand_id,"revision":self.revision,"table_id":self.hand_id,"hero_seat":0,"button":h.button(),"street":STREET_NAMES[h.street() as usize],"board":cards(h.board()),"pot_ticks":h.pot(),"to_act":if terminal {None} else {Some(h.to_act())},"hand_over":terminal,"seats":seats,"legal":{"can_fold":hero_turn&&!h.can_check(),"can_check":hero_turn&&h.can_check(),"to_call_ticks":if hero_turn {h.to_call().min(h.stack(0))} else {0},"min_raise_to_ticks":bounds.map(|b| b.0),"max_raise_to_ticks":bounds.map(|b| b.1)},"events":self.events,"stats":{"hands":self.hands,"net_ticks":self.net,"wins":self.wins,"fast_folds":self.fast_folds},"config":{"pool":self.pool,"stack_mode":self.stack_mode},"history":self.records});
        if let Some(s) = suggestion {
            v["suggestion"] = s;
        }
        if let Some(n) = net {
            v["result"] = json!({"hero_net_ticks":n[0],"net_ticks":n,"rake_ticks":h.rake_chips()});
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
}
impl Server<'_> {
    fn recommend(&self) -> PlayerAction {
        let h = &self.game.hand;
        let key = self.game.decision_key();
        let base = self.planner.base(h);
        self.profile
            .action(&self.planner, h, &self.game.public, key, base)
    }
    fn refresh(&mut self) {
        self.suggestion = if !self.game.hand.is_terminal() && self.game.hand.to_act() == 0 {
            let a = self.recommend();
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
    }
    fn opponent(&mut self) {
        let g = &self.game;
        let a = league::pool_action(
            &g.hand,
            pool_index(&g.pool).unwrap(),
            g.decision_key(),
            self.planner.anchor,
            self.planner.rounds,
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
    };
    server.refresh();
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
                server
                    .game
                    .snapshot(server.suggestion.clone())
                    .to_string()
                    .into_bytes(),
            )
        } else if r.method == "GET" && r.path == "/api/history" {
            (
                200,
                "application/json",
                json!(server.game.records).to_string().into_bytes(),
            )
        } else if r.method == "POST"
            && ["/api/session", "/api/action", "/api/step"].contains(&r.path.as_str())
        {
            match serde_json::from_slice::<Value>(&r.body) {
                Err(_) => (
                    400,
                    "application/json",
                    json!({"error":"invalid_json"}).to_string().into_bytes(),
                ),
                Ok(v) => match server.mutate(&r.path, v) {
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
