use crate::{
    hash::HashWriter,
    walk::{pass, Counts},
    FrozenPolicy, Limits, PassReport, Profile,
};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, OpenOptions},
    io::{self, BufWriter, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};
use zoom8_mccfr::{
    game::{abstract_actions, Action, ActionList, HistKey, State, Street},
    sha_cards::preflop_class,
    store::infoset_key,
};

const FORMAT: &str = "zoom8-own-reach-preflop-overlay-v2-witnessed";
#[derive(Debug, Serialize)]
pub struct CycleReport {
    pub boundary: u64,
    pub snapshot: String,
    pub mode: &'static str,
    pub committed: bool,
    pub passes: Vec<PassReport>,
    pub committed_updates: u64,
    pub committed_rows: usize,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Data {
    format: String,
    profile: Profile,
    snapshots: Vec<(u64, String)>,
    #[serde(deserialize_with = "unique_rows")]
    counts: Counts,
}
fn unique_rows<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Counts, D::Error> {
    struct Rows;
    impl<'de> serde::de::Visitor<'de> for Rows {
        type Value = Counts;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a map of unique infoset keys")
        }
        fn visit_map<M: serde::de::MapAccess<'de>>(self, mut map: M) -> Result<Counts, M::Error> {
            let mut rows = Counts::new();
            while let Some((k, r)) = map.next_entry()? {
                if rows.insert(k, r).is_some() {
                    return Err(serde::de::Error::custom("duplicate overlay key"));
                }
            }
            Ok(rows)
        }
    }
    d.deserialize_map(Rows)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Envelope {
    sha256: String,
    payload: Data,
}
pub struct Overlay {
    data: Data,
}

fn collect(
    source: &FrozenPolicy,
    limits: Limits,
    legacy: bool,
    mut progress: impl FnMut(&PassReport),
) -> Result<(CycleReport, Counts), String> {
    Limits::new(limits.max_nodes, limits.seconds)?;
    let mut counts = Counts::new();
    let mut passes = Vec::with_capacity(8);
    let mut censored = false;
    for seat in 0..8 {
        let report = pass(source, seat, legacy, limits, &mut counts)?;
        censored |= report.status != "complete";
        if censored {
            counts.clear();
        }
        progress(&report);
        passes.push(report);
    }
    let report = CycleReport {
        boundary: source.boundary,
        snapshot: source.fingerprint.clone(),
        mode: if legacy {
            "legacy-support-missing-stop-attribution-only"
        } else {
            "full-own-reach-v2"
        },
        committed: false,
        passes,
        committed_updates: 0,
        committed_rows: 0,
    };
    Ok((report, counts))
}

pub fn legacy_comparison(source: &FrozenPolicy, limits: Limits) -> Result<CycleReport, String> {
    legacy_comparison_with_progress(source, limits, |_| {})
}
pub fn legacy_comparison_with_progress(
    source: &FrozenPolicy,
    limits: Limits,
    progress: impl FnMut(&PassReport),
) -> Result<CycleReport, String> {
    Ok(collect(source, limits, true, progress)?.0)
}

fn menu_at(
    profile: &Profile,
    history: impl IntoIterator<Item = usize>,
) -> Result<(HistKey, ActionList), String> {
    let mut st = State::new(&profile.game);
    let mut hist = HistKey::new();
    let mut list = ActionList::new();
    for index in history {
        if st.is_terminal() || st.street() != Street::Preflop {
            return Err("history leaves preflop".into());
        }
        abstract_actions(&st, &profile.sizing, &mut list);
        if index >= list.len() {
            return Err("illegal public history".into());
        }
        st.apply(list.get(index));
        hist = hist.pushed(index);
    }
    if st.is_terminal() || st.street() != Street::Preflop {
        return Err("preflop query required".into());
    }
    abstract_actions(&st, &profile.sizing, &mut list);

    Ok((hist, list))
}

fn payload_hash(data: &Data) -> io::Result<String> {
    let mut hash = HashWriter::new();
    hash.json(data)?;
    Ok(hash.finish())
}
impl Overlay {
    pub fn new(profile: Profile) -> Result<Self, String> {
        profile.validate()?;
        Ok(Self {
            data: Data {
                format: FORMAT.into(),
                profile,
                snapshots: Vec::new(),
                counts: Counts::new(),
            },
        })
    }
    pub(crate) fn witnessed_counts(&self) -> &Counts {
        &self.data.counts
    }
    pub fn row_count(&self) -> usize {
        self.data.counts.len()
    }
    pub fn profile(&self) -> &Profile {
        &self.data.profile
    }
    pub fn cycle(&mut self, source: &FrozenPolicy, limits: Limits) -> Result<CycleReport, String> {
        self.cycle_with_progress(source, limits, |_| {})
    }
    pub fn cycle_with_progress(
        &mut self,
        source: &FrozenPolicy,
        limits: Limits,
        progress: impl FnMut(&PassReport),
    ) -> Result<CycleReport, String> {
        let boundary = match self.data.snapshots.last() {
            Some((t, _)) => t
                .checked_add(self.data.profile.interval)
                .ok_or("boundary overflow")?,
            None => self.data.profile.first_boundary,
        };
        if source.profile != self.data.profile || source.boundary != boundary {
            return Err("snapshot profile, parent or boundary mismatch".into());
        }
        let (mut report, delta) = collect(source, limits, false, progress)?;
        if report.passes.iter().any(|p| p.status != "complete") {
            return Ok(report);
        }
        let total = report
            .passes
            .iter()
            .try_fold(0u64, |v, p| v.checked_add(p.hero_updates))
            .ok_or("cycle count overflow")?;
        self.merge(delta)?;
        self.data
            .snapshots
            .push((boundary, source.fingerprint.clone()));
        report.committed = true;
        report.committed_updates = total;
        report.committed_rows = self.data.counts.len();
        Ok(report)
    }
    fn merge(&mut self, delta: Counts) -> Result<(), String> {
        for (key, row) in &delta {
            if let Some(old) = self.data.counts.get(key) {
                if old.history != row.history || old.bucket != row.bucket {
                    return Err("overlay infoset key collision".into());
                }
                if old.counts.len() != row.counts.len() {
                    return Err("overlay action shape mismatch".into());
                }
                if old
                    .counts
                    .iter()
                    .zip(&row.counts)
                    .any(|(a, b)| a.checked_add(*b).is_none())
                {
                    return Err("overlay count overflow".into());
                }
            }
        }
        for (key, row) in delta {
            self.data
                .counts
                .entry(key)
                .and_modify(|old| {
                    for (x, y) in old.counts.iter_mut().zip(&row.counts) {
                        *x += y;
                    }
                })
                .or_insert(row);
        }
        Ok(())
    }
    /// Ordered legal actions in the public history and their corrected probabilities.
    pub fn query(&self, history: &[usize], hole: [u8; 2]) -> Result<Vec<(Action, f64)>, String> {
        if hole[0] >= 52 || hole[1] >= 52 || hole[0] == hole[1] {
            return Err("invalid own hole".into());
        }
        let (hist, list) = menu_at(&self.data.profile, history.iter().copied())?;
        let bucket = preflop_class(hole[0], hole[1]) as u8;
        let key = infoset_key(hist.key(), u32::from(bucket));
        let row = self.data.counts.get(&key);
        if row.is_some_and(|r| {
            r.counts.len() != list.len()
                || r.bucket != bucket
                || !r
                    .history
                    .iter()
                    .copied()
                    .map(usize::from)
                    .eq(history.iter().copied())
        }) {
            return Err("query action shape mismatch".into());
        }
        let total: u128 = row.map_or(0, |r| r.counts.iter().map(|&x| u128::from(x)).sum());
        Ok(list
            .as_slice()
            .iter()
            .enumerate()
            .map(|(i, &action)| {
                let prob = if total == 0 {
                    1.0 / list.len() as f64
                } else {
                    row.unwrap().counts[i] as f64 / total as f64
                };
                (action, prob)
            })
            .collect())
    }
    #[cfg(test)]
    pub(crate) fn bytes(&self) -> Result<Vec<u8>, String> {
        let mut bytes = Vec::new();
        self.write_to(&mut bytes).map_err(|e| e.to_string())?;
        Ok(bytes)
    }
    fn write_to(&self, writer: impl Write) -> io::Result<()> {
        #[derive(Serialize)]
        struct Borrowed<'a> {
            sha256: String,
            payload: &'a Data,
        }
        serde_json::to_writer(
            writer,
            &Borrowed {
                sha256: payload_hash(&self.data)?,
                payload: &self.data,
            },
        )?;
        Ok(())
    }
    /// Publish immutable checkpoints. A hard link publishes the completed sibling file
    /// atomically and fails if the destination already exists.
    pub fn save_new(&self, path: &Path) -> Result<(), String> {
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let tmp = path.with_file_name(format!(
            ".zoom8-v2-{}-{}.part",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| e.to_string())?;
        let result = {
            let mut buffer = BufWriter::new(&mut f);
            self.write_to(&mut buffer).and_then(|_| buffer.flush())
        }
        .and_then(|_| f.sync_all());
        drop(f);
        let published = result.and_then(|_| fs::hard_link(&tmp, path));
        let _ = fs::remove_file(&tmp);
        published.map_err(|e| e.to_string())
    }
    /// Supply the last committed source snapshot to verify continuation lineage.
    pub fn load(
        path: &Path,
        expected: &Profile,
        last: Option<&FrozenPolicy>,
    ) -> Result<Self, String> {
        let env: Envelope = serde_json::from_reader(std::io::BufReader::new(
            fs::File::open(path).map_err(|e| e.to_string())?,
        ))
        .map_err(|e| e.to_string())?;
        let data = env.payload;
        expected.validate()?;
        if env.sha256 != payload_hash(&data).map_err(|e| e.to_string())?
            || &data.profile != expected
            || data.format != FORMAT
        {
            return Err("overlay checksum, format or source profile mismatch".into());
        }
        for (idx, (boundary, hash)) in data.snapshots.iter().enumerate() {
            if (idx as u64)
                .checked_mul(expected.interval)
                .and_then(|v| v.checked_add(expected.first_boundary))
                != Some(*boundary)
                || hash.len() != 64
                || !hash.bytes().all(|v| v.is_ascii_hexdigit())
            {
                return Err("invalid snapshot lineage".into());
            }
        }
        if last.is_some_and(|s| &s.profile != expected)
            || data.snapshots.last().map(|(t, h)| (*t, h.as_str()))
                != last.map(|s| (s.boundary, s.fingerprint.as_str()))
            || (data.snapshots.is_empty() && !data.counts.is_empty())
        {
            return Err("invalid counts or last snapshot mismatch".into());
        }
        for (&key, row) in &data.counts {
            let (hist, menu) = menu_at(expected, row.history.iter().copied().map(usize::from))?;
            if row.bucket >= 169
                || infoset_key(hist.key(), u32::from(row.bucket)) != key
                || menu.len() != row.counts.len()
            {
                return Err(
                    "persisted row does not match its preflop history, class and legal menu".into(),
                );
            }
        }
        Ok(Self { data })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use zoom8_mccfr::game::{BetSizing, GameConfig};
    #[test]
    fn recovery_rejects_checksummed_wrong_root_menu() {
        let profile = Profile::initial(
            GameConfig::default(),
            BetSizing {
                max_raises: [0; 4],
                ..Default::default()
            },
            11,
        )
        .unwrap();
        let frozen = FrozenPolicy::initial(&profile).unwrap();
        let mut overlay = Overlay::new(profile.clone()).unwrap();
        let report = overlay
            .cycle(&frozen, Limits::new(5000, 5).unwrap())
            .unwrap();
        assert!(report.committed);
        let root = infoset_key(HistKey::new().key(), report.passes[3].preflop_class as u32);
        let path =
            std::env::temp_dir().join(format!("zoom8-invalid-witness-{}.json", std::process::id()));
        let nested = *overlay
            .data
            .counts
            .iter()
            .find(|(_, r)| r.history.len() >= 2)
            .unwrap()
            .0;
        let good_bytes = overlay.bytes().unwrap();
        for (issue, key) in [
            ("wrong-root-length", root),
            ("wrong-nested-length", nested),
            ("illegal-history", nested),
            ("legal-history-wrong-key", nested),
            ("wrong-class", root),
            ("invalid-class", root),
        ] {
            let original = overlay.data.counts[&key].clone();
            let row = overlay.data.counts.get_mut(&key).unwrap();
            match issue {
                "wrong-root-length" | "wrong-nested-length" => row.counts.push(0),
                "illegal-history" => row.history[0] = 200,
                "legal-history-wrong-key" => row.history.clear(),
                "wrong-class" => row.bucket = (row.bucket + 1) % 169,
                "invalid-class" => row.bucket = 169,
                _ => unreachable!(),
            }
            // save_new recomputes the canonical checksum on this deliberately malformed row.
            overlay.save_new(&path).unwrap();
            let result = Overlay::load(&path, &profile, Some(&frozen));
            fs::remove_file(&path).unwrap();
            assert!(result.is_err(), "{issue} loaded");
            overlay.data.counts.insert(key, original);
        }
        // A checksum-correct vector-only row from the former format lacks a witness.
        let mut old = serde_json::to_value(&overlay.data).unwrap();
        old["counts"][root.to_string()] = serde_json::json!([1, 2]);
        let digest =
            ring::digest::digest(&ring::digest::SHA256, &serde_json::to_vec(&old).unwrap());
        let sha256: String = digest.as_ref().iter().map(|b| format!("{b:02x}")).collect();
        fs::write(
            &path,
            serde_json::to_vec(&serde_json::json!({"payload":old,"sha256":sha256})).unwrap(),
        )
        .unwrap();
        assert!(Overlay::load(&path, &profile, Some(&frozen)).is_err());
        fs::remove_file(&path).unwrap();
        overlay.save_new(&path).unwrap();
        assert_eq!(fs::read(&path).unwrap(), good_bytes);
        let restored = Overlay::load(&path, &profile, Some(&frozen)).unwrap();
        assert_eq!(restored.bytes().unwrap(), good_bytes);
        fs::remove_file(path).unwrap();
    }
    #[test]
    fn checked_commit_overflow_and_shape_errors_preserve_all_counts() {
        let p = Profile::initial(
            GameConfig {
                stacks: [800; 8],
                ..Default::default()
            },
            BetSizing {
                max_raises: [0; 4],
                ..Default::default()
            },
            22,
        )
        .unwrap();
        let f = FrozenPolicy::initial(&p).unwrap();
        let limits = Limits::new(5000, 5).unwrap();
        let (_, delta) = collect(&f, limits, false, |_| {}).unwrap();
        // Fail on the last touched row to expose partial application of earlier rows.
        let (key, r) = delta.last_key_value().unwrap();
        let mut overflow = vec![0; r.counts.len()];
        overflow[r.counts.iter().position(|&n| n > 0).unwrap()] = u64::MAX;
        let mut overflow_row = r.clone();
        overflow_row.counts = overflow;
        let mut wrong_length = r.clone();
        wrong_length.counts.push(0);
        let mut wrong_witness = r.clone();
        wrong_witness.bucket = (r.bucket + 1) % 169;
        for row in [overflow_row, wrong_length, wrong_witness] {
            let mut overlay = Overlay::new(p.clone()).unwrap();
            overlay.data.counts.insert(*key, row);
            let before = overlay.bytes().unwrap();
            assert!(overlay.cycle(&f, limits).is_err());
            assert_eq!(before, overlay.bytes().unwrap());
        }
        let mut overlay = Overlay::new(p).unwrap();
        let before = overlay.bytes().unwrap();
        let (all, _) = collect(&f, limits, false, |_| {}).unwrap();
        let min = all.passes.iter().map(|p| p.nodes).min().unwrap();
        let partial = overlay.cycle(&f, Limits::new(min, 5).unwrap()).unwrap();
        assert!(partial
            .passes
            .iter()
            .any(|p| p.status == "complete" && p.hero_updates > 0));
        assert!(partial.passes.iter().any(|p| p.status == "node-limit"));
        assert!(!partial.committed);
        assert_eq!(partial.committed_updates, 0);
        assert_eq!(overlay.bytes().unwrap(), before);
    }
}
