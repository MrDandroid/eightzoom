//! Checksummed, fsync-before-ACK transactions. Historical data is read by offset,
//! never retained as an ever-growing array of duplicated snapshots/checkpoints.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
const MAX_FRAME: u64 = 128 * 1024 * 1024;
pub(super) struct Journal {
    file: File,
    pub commits: Vec<Value>, // only the latest recovery checkpoint
    pub recovered: bool,
    offsets: Vec<u64>,
    requests: BTreeMap<String, u64>,
    records: BTreeMap<String, u64>,
    frame_offsets: BTreeMap<String, Vec<u64>>,
    replay_offsets: BTreeMap<String, u64>,
}
impl Journal {
    pub fn open(dir: &Path) -> Result<Self, String> {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(0);
        }
        let file = options
            .open(dir.join("practice.wal"))
            .map_err(|e| format!("practice store unavailable (already open?): {e}"))?;
        let size = file.metadata().map_err(|e| e.to_string())?.len();
        let mut j = Self {
            file,
            commits: vec![],
            recovered: false,
            offsets: vec![],
            requests: BTreeMap::new(),
            records: BTreeMap::new(),
            frame_offsets: BTreeMap::new(),
            replay_offsets: BTreeMap::new(),
        };
        let mut end = 0;
        while end < size {
            j.file
                .seek(SeekFrom::Start(end))
                .map_err(|e| e.to_string())?;
            let mut header = [0u8; 40];
            if j.file.read_exact(&mut header).is_err() {
                break;
            }
            let n = u64::from_le_bytes(header[..8].try_into().unwrap());
            if n > MAX_FRAME {
                return Err(format!("invalid WAL frame length at {end}"));
            }
            if size - end < 40 + n {
                break;
            }
            let mut payload = vec![0; n as usize];
            j.file.read_exact(&mut payload).map_err(|e| e.to_string())?;
            if digest(&SHA256, &payload).as_ref() != &header[8..] {
                if end + 40 + n == size {
                    break;
                }
                return Err(format!("WAL checksum corruption at {end}; store preserved"));
            }
            let c: Value = serde_json::from_slice(&payload)
                .map_err(|e| format!("invalid committed WAL JSON: {e}"))?;
            if c["sequence"].as_u64() != Some(j.offsets.len() as u64 + 1) {
                return Err("WAL sequence gap".into());
            }
            j.index(end, c);
            end += 40 + n;
        }
        if end != size {
            j.file.set_len(end).map_err(|e| e.to_string())?;
            j.file.sync_all().map_err(|e| e.to_string())?;
        }
        j.file.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
        j.recovered = !j.offsets.is_empty();
        Ok(j)
    }
    fn index(&mut self, offset: u64, c: Value) {
        self.offsets.push(offset);
        if let Some(id) = c["request_id"].as_str() {
            self.requests.insert(id.into(), offset);
        }
        for r in c["closed_records"].as_array().into_iter().flatten() {
            self.records.insert(record_key(r), offset);
        }
        for r in c["replays"].as_array().into_iter().flatten() {
            self.replay_offsets.insert(record_key(r), offset);
        }
        let keys: BTreeSet<_> = c["frames"]
            .as_array()
            .into_iter()
            .flatten()
            .map(record_key)
            .collect();
        for key in keys {
            self.frame_offsets.entry(key).or_default().push(offset);
        }
        self.commits.clear();
        self.commits.push(c);
    }
    fn read_at(&self, offset: u64) -> Option<Value> {
        let mut f = self.file.try_clone().ok()?;
        f.seek(SeekFrom::Start(offset)).ok()?;
        let mut header = [0u8; 40];
        f.read_exact(&mut header).ok()?;
        let n = u64::from_le_bytes(header[..8].try_into().ok()?);
        if n > MAX_FRAME {
            return None;
        }
        let mut payload = vec![0; n as usize];
        f.read_exact(&mut payload).ok()?;
        if digest(&SHA256, &payload).as_ref() != &header[8..] {
            return None;
        }
        serde_json::from_slice(&payload).ok()
    }
    pub fn sequence(&self) -> usize {
        self.offsets.len()
    }
    pub fn records_count(&self) -> usize {
        self.records.len()
    }
    pub fn has_record(&self, key: &str) -> bool {
        self.records.contains_key(key)
    }
    pub fn record(&self, key: &str) -> Option<Value> {
        let c = self.read_at(*self.records.get(key)?)?;
        c["closed_records"]
            .as_array()?
            .iter()
            .find(|r| record_key(r) == key)
            .cloned()
    }
    pub fn recent_records(&self, session: &str, sequence: usize, limit: usize) -> Vec<Value> {
        let through = self
            .offsets
            .get(sequence.saturating_sub(1))
            .copied()
            .unwrap_or(0);
        let prefix = format!("{session}:");
        let mut keys: Vec<_> = self
            .records
            .iter()
            .filter(|(k, o)| k.starts_with(&prefix) && **o <= through)
            .collect();
        keys.sort_by_key(|(k, o)| {
            (
                **o,
                k.rsplit(':')
                    .next()
                    .and_then(|x| x.parse::<u64>().ok())
                    .unwrap_or(0),
            )
        });
        keys.into_iter()
            .rev()
            .take(limit)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .filter_map(|(k, _)| self.record(k))
            .collect()
    }
    pub fn page_records(&self, offset: usize, limit: usize) -> Vec<Value> {
        let mut keys: Vec<_> = self.records.iter().collect();
        keys.sort_by_key(|(k, o)| {
            (
                **o,
                k.rsplit(':')
                    .next()
                    .and_then(|x| x.parse::<u64>().ok())
                    .unwrap_or(0),
            )
        });
        keys.into_iter()
            .skip(offset)
            .take(limit)
            .filter_map(|(k, _)| self.record(k))
            .collect()
    }
    pub fn all_records(&self) -> Vec<Value> {
        self.page_records(0, usize::MAX)
    }
    pub fn replay(&self, key: &str) -> Option<Value> {
        let c = self.read_at(*self.replay_offsets.get(key)?)?;
        c["replays"]
            .as_array()?
            .iter()
            .find(|r| record_key(r) == key)
            .cloned()
    }
    pub fn append(&mut self, mut c: Value) -> Result<(), String> {
        c["sequence"] = json!(self.sequence() + 1);
        let payload = serde_json::to_vec(&c).map_err(|e| e.to_string())?;
        if payload.len() as u64 > MAX_FRAME {
            return Err("transaction too large".into());
        }
        let start = self
            .file
            .seek(SeekFrom::End(0))
            .map_err(|e| e.to_string())?;
        let write = (|| -> std::io::Result<()> {
            self.file.write_all(&(payload.len() as u64).to_le_bytes())?;
            self.file.write_all(digest(&SHA256, &payload).as_ref())?;
            self.file.write_all(&payload)?;
            self.file.sync_all()
        })();
        if let Err(e) = write {
            let _ = self.file.set_len(start);
            let _ = self.file.sync_all();
            return Err(format!("durable write failed: {e}"));
        }
        self.index(start, c);
        Ok(())
    }
    pub fn duplicate(&self, id: &str) -> Option<Value> {
        self.read_at(*self.requests.get(id)?)
    }
    pub fn frames(&self, session: &str, hand: u64) -> Vec<Value> {
        let key = format!("{session}:{hand}");
        let mut frames = BTreeMap::new();
        for offset in self.frame_offsets.get(&key).into_iter().flatten() {
            if let Some(c) = self.read_at(*offset) {
                for f in c["frames"].as_array().into_iter().flatten() {
                    if record_key(f) == key {
                        frames.insert(f["frame_sequence"].as_u64().unwrap_or(0), f.clone());
                    }
                }
            }
        }
        frames.into_values().collect()
    }
}
pub(super) fn record_key(v: &Value) -> String {
    format!(
        "{}:{}",
        v["session_id"].as_str().unwrap_or("legacy"),
        v["hand_id"]
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    fn dir() -> PathBuf {
        std::env::temp_dir().join(format!("eightzoom-wal-test-{:016x}", rand::random::<u64>()))
    }
    #[test]
    fn journal_torn_tail_recovers_and_appends_without_losing_commits() {
        let d = dir();
        let mut j = Journal::open(&d).unwrap();
        j.append(json!({"checkpoint":{"marker":1}})).unwrap();
        j.append(json!({"checkpoint":{"marker":2}})).unwrap();
        drop(j);
        let p = d.join("practice.wal");
        let valid = fs::metadata(&p).unwrap().len();
        let mut f = OpenOptions::new().append(true).open(&p).unwrap();
        f.write_all(&80u64.to_le_bytes()).unwrap();
        f.write_all(&[7; 19]).unwrap();
        f.sync_all().unwrap();
        drop(f);
        let mut j = Journal::open(&d).unwrap();
        assert_eq!(j.sequence(), 2);
        assert_eq!(j.commits[0]["checkpoint"]["marker"], 2);
        assert_eq!(fs::metadata(&p).unwrap().len(), valid);
        j.append(json!({"checkpoint":{"marker":3}})).unwrap();
        assert_eq!(j.sequence(), 3);
        assert_eq!(j.commits.len(), 1);
        drop(j);
        assert_eq!(Journal::open(&d).unwrap().sequence(), 3);
    }
    #[test]
    fn journal_interior_corruption_is_never_silently_discarded() {
        let d = dir();
        let mut j = Journal::open(&d).unwrap();
        j.append(json!({"marker":1})).unwrap();
        j.append(json!({"marker":2})).unwrap();
        drop(j);
        let p = d.join("practice.wal");
        let size = fs::metadata(&p).unwrap().len();
        let mut f = OpenOptions::new().write(true).open(&p).unwrap();
        f.seek(SeekFrom::Start(41)).unwrap();
        f.write_all(&[0]).unwrap();
        drop(f);
        assert!(Journal::open(&d).is_err());
        assert_eq!(fs::metadata(p).unwrap().len(), size);
    }
    #[test]
    fn journal_restart_rebuilds_active_hand_public_history_pending_and_profile() {
        let fees = Fees::default();
        let mut g = Game::new(923, "mixed", "mixed", &fees);
        for _ in 0..9 {
            if g.hand.is_terminal() {
                break;
            }
            g.apply(PlayerAction::CheckCall);
        }
        let profile = opponents::Profile {
            own: Default::default(),
            population: Default::default(),
        };
        let checkpoint = g.checkpoint(&profile);
        let (restored, p) = Game::recover(&checkpoint, &fees).unwrap();
        assert_eq!(restored.snapshot(None), g.snapshot(None));
        assert_eq!(restored.pending.observations(), g.pending.observations());
        assert_eq!(restored.checkpoint(&p), checkpoint);
        for street in 0..4 {
            for seat in 0..8 {
                let a = &g.public.moves[street][seat];
                let b = &restored.public.moves[street][seat];
                assert_eq!(
                    a.map(|x| (x.price, x.facing, x.raises, x.action)),
                    b.map(|x| (x.price, x.facing, x.raises, x.action))
                );
            }
        }
    }
    #[test]
    fn journal_idempotency_replay_reordering_and_original_time_privacy() {
        let fees = Fees::default();
        let anchor = StackPolicy::default();
        let d = dir();
        let mut j = Journal::open(&d).unwrap();
        let mut server = Server {
            game: Game::new(28, "mixed", "100", &fees),
            planner: planning::Planner {
                anchor: &anchor,
                rounds: &[],
                samples: 1,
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
        let session = server.game.session_id.clone();
        let hand = server.game.hand_id;
        let request = json!({"request_id":"durable-1","hand_id":hand,"revision":server.game.revision,"action":"fast_fold"});
        let ack = durable_mutate(&mut server, &mut j, "/api/action", request.clone()).unwrap();
        assert_eq!(
            durable_mutate(&mut server, &mut j, "/api/action", request.clone()).unwrap(),
            ack
        );
        assert_eq!(j.sequence(), 1);
        assert!(verify_replay(&j, &session, hand, &fees));
        let frames = j.frames(&session, hand);
        assert!(!frames.is_empty());
        let mut board_len = 0;
        for f in &frames {
            let len = f["board"].as_array().unwrap().len();
            assert!(len >= board_len);
            board_len = len;
            if f["hand_over"] == false {
                for seat in 1..8 {
                    assert!(f["seats"][seat].get("cards").is_none());
                }
            }
            assert!(f.get("seed").is_none());
            assert!(f.get("checkpoint").is_none());
        }
        assert!(frames.iter().any(|f| f["afterHeroFold"] == true));
        let mut replay = j.replay(&format!("{session}:{hand}")).unwrap();
        let trace = replay["trace"].as_array_mut().unwrap();
        trace.reverse();
        trace.push(trace[0].clone());
        j.append(json!({"replays":[replay]})).unwrap();
        assert!(verify_replay(&j, &session, hand, &fees));
        drop(j);
        let j = Journal::open(&d).unwrap();
        let mut j = j;
        assert_eq!(
            durable_mutate(&mut server, &mut j, "/api/action", request.clone()).unwrap(),
            ack
        );
        assert_eq!(j.frames(&session, hand), frames);
        assert!(verify_replay(&j, &session, hand, &fees));
        let conflict = json!({"request_id":"durable-1","action":"next"});
        let mut j = j;
        assert!(durable_mutate(&mut server, &mut j, "/api/action", conflict)
            .unwrap_err()
            .starts_with("idempotency_conflict"));
    }
    #[test]
    fn journal_storage_is_indexed_and_checkpoints_do_not_repeat_closed_history() {
        let fees = Fees::default();
        let anchor = StackPolicy::default();
        let d = dir();
        let mut j = Journal::open(&d).unwrap();
        let mut server = Server {
            game: Game::new(383, "mixed", "100", &fees),
            planner: planning::Planner {
                anchor: &anchor,
                rounds: &[],
                samples: 1,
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
        for n in 0..24 {
            let request = json!({"request_id":format!("storage-{n}"),"hand_id":server.game.hand_id,"revision":server.game.revision,"action":"fast_fold"});
            durable_mutate(&mut server, &mut j, "/api/action", request).unwrap();
            assert_eq!(j.commits.len(), 1);
            assert_eq!(j.commits[0]["state"]["history"], json!([]));
            assert_eq!(j.commits[0]["checkpoint"]["records"], json!([]));
        }
        assert_eq!(j.records_count(), 24);
        assert_eq!(j.page_records(7, 4).len(), 4);
        let bytes = fs::metadata(d.join("practice.wal")).unwrap().len();
        eprintln!("WAL measurement: 24 full fast-fold continuations, {bytes} bytes total, {} bytes/hand; only latest commit resident plus offset indexes",bytes/24);
        assert!(bytes < 24 * 2_000_000);
    }
    #[test]
    fn journal_session_reset_preserves_replayable_unsettled_prefix_and_fast_fold_actor() {
        let fees = Fees::default();
        let anchor = StackPolicy::default();
        let d = dir();
        let mut j = Journal::open(&d).unwrap();
        let mut server = Server {
            game: Game::new(28, "mixed", "100", &fees),
            planner: planning::Planner {
                anchor: &anchor,
                rounds: &[],
                samples: 1,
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
        if server.game.hand.to_act() == 0 {
            server.game.apply(PlayerAction::CheckCall);
        }
        assert_ne!(server.game.hand.to_act(), 0);
        server.game.fast_fold().unwrap();
        let private = server.game.private_outbox.last().unwrap();
        assert_eq!(private["actor"], 0);
        assert_eq!(
            private["actor_cards"],
            json!(cards(&server.game.hand.hole(0)))
        );
        let old_session = server.game.session_id.clone();
        let old_id = server.game.hand_id;
        durable_mutate(
            &mut server,
            &mut j,
            "/api/session",
            json!({"request_id":"reset-active","pool":"mixed","stack_mode":"100","seed":17}),
        )
        .unwrap();
        let key = format!("{old_session}:{old_id}");
        let r = j.record(&key).unwrap();
        assert_eq!(r["incomplete"], true);
        assert!(r["hero_net_ticks"].is_null());
        assert!(verify_replay(&j, &old_session, old_id, &fees));
        assert_eq!(server.game.hands, 0);
        assert_eq!(j.records_count(), 1);
        assert!(!j.frames(&old_session, old_id).is_empty());
    }
}
