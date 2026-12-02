use serde::{Deserialize, Serialize};
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::io::{BufWriter,Write};
use std::sync::atomic::Ordering::Relaxed;
use zoom8_mccfr::{
    game::{BetSizing, GameConfig, Street, MAX_ACTIONS},
    sha_cards::preflop_class,
    store::REGRET_FLOOR,
    trainer::{Bucketer, Trainer},
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub game: GameConfig,
    pub sizing: BetSizing,
    pub seed: u64,
    pub source_parent: String,
    pub source_kind: String,
    pub bucket: String,
    pub tick_units_per_chip: u32,
    pub original_bb_ticks: u32,
    pub first_boundary: u64,
    pub interval: u64,
    pub timing: String,
}

impl Profile {
    pub fn initial(game: GameConfig, sizing: BetSizing, seed: u64) -> Result<Self, String> {
        let p = Self {
            game,
            sizing,
            seed,
            source_parent: "empty-store".into(),
            source_kind: "initial-zero-regrets".into(),
            bucket: "sha_cards::preflop_class/169".into(),
            tick_units_per_chip: 100,
            original_bb_ticks: 200,
            first_boundary: 0,
            interval: 1,
            timing: "completed-iteration-frozen-all-eight-v2".into(),
        };
        p.validate()?;
        Ok(p)
    }

    /// Parent identifies the immutable training origin (including postflop abstraction).
    /// Native schedule and configuration are also bound into the profile.
    pub fn training<B: Bucketer>(
        t: &Trainer<B>,
        parent: &str,
        first: u64,
        interval: u64,
    ) -> Result<Self, String> {
        if parent.trim().is_empty() || first == 0 {
            return Err("missing training origin or first boundary".into());
        }
        let mut p = Self::initial(t.game.clone(), t.sizing.clone(), t.seed)?;
        p.source_kind = "trainer-current-regrets".into();
        p.source_parent = Self::trainer_parent(t, parent);
        p.first_boundary = first;
        p.interval = interval;
        p.validate()?;
        Ok(p)
    }
    fn trainer_parent<B: Bucketer>(t: &Trainer<B>, parent: &str) -> String {
        format!(
            "{parent}|schedule={:?}|extra={:?}|postflop-bucket-counts={:?}",
            t.sched,
            t.extra_average_interval,
            Street::ALL.map(|s| t.bucketer.n_buckets(s))
        )
    }
    pub(crate) fn validate(&self) -> Result<(), String> {
        self.game.validate()?;
        if self.bucket != "sha_cards::preflop_class/169"
            || self.timing != "completed-iteration-frozen-all-eight-v2"
            || self.tick_units_per_chip != 100
            || self.original_bb_ticks != 200
            || self.interval == 0
            || self.sizing.fractions.iter().any(|f| f[1] == 0)
            || self.source_parent.trim().is_empty()
        {
            return Err("invalid averaging profile".into());
        }
        match self.source_kind.as_str() {
            "initial-zero-regrets"
                if self.source_parent == "empty-store"
                    && self.first_boundary == 0
                    && self.interval == 1 =>
            {
                Ok(())
            }
            "trainer-current-regrets" if self.first_boundary > 0 => Ok(()),
            _ => Err("invalid source kind or boundary".into()),
        }
    }
}

pub struct FrozenPolicy {
    pub(crate) profile: Profile,
    pub(crate) boundary: u64,
    pub(crate) rows: BTreeMap<u64, Vec<i32>>,
    pub(crate) fingerprint: String,
}
impl FrozenPolicy {
    pub fn initial(profile: &Profile) -> Result<Self, String> {
        if profile.source_kind != "initial-zero-regrets" {
            return Err("expected initial zero-regret profile".into());
        }
        Self::from_rows(profile, 0, BTreeMap::new())
    }
    /// Call only within Trainer::run's between-batch callback on a quiescent store.
    pub fn capture<B: Bucketer>(
        t: &Trainer<B>,
        boundary: u64,
        parent: &str,
        profile: &Profile,
    ) -> Result<Self, String> {
        Self::capture_resumed(t, boundary, parent, profile, 0)
    }
    /// At restore, pass the absolute completed boundary from the native checkpoint's
    /// verified lineage. A newly constructed native trainer counts iterations locally.
    /// Capture immediately on restore (before new work) or in a quiescent callback.
    pub fn capture_resumed<B: Bucketer>(
        t: &Trainer<B>,
        boundary: u64,
        parent: &str,
        profile: &Profile,
        run_start: u64,
    ) -> Result<Self, String> {
        Self::validate_capture(t,boundary,parent,profile,run_start)?;
        // Trainer::run has joined all updating tasks before this call. Each
        // worker only reads immutable keys/slots and copies atomic regrets.
        // Sort before bulk-building the canonical map, preserving fingerprint
        // order and every record exactly; never sample or omit a source row.
        let mut entries:Vec<_>=(0..t.store.table_len()).into_par_iter()
            .with_min_len(1<<16)
            .filter_map(|i| {
                let (key,s)=t.store.entry_at(i)?;
                if !s.with_avg {return None;}
                Some(if !(1..=MAX_ACTIONS).contains(&(s.n_actions as usize))
                    || s.offset.checked_add(s.len()).is_none_or(|end|end>t.store.used_slots()) {
                    Err("invalid source slot".to_string())
                } else {
                    Ok((key,t.store.regrets(s).iter().map(|r|r.load(Relaxed)).collect::<Vec<_>>()))
                })
            }).collect::<Result<Vec<_>,String>>()?;
        entries.par_sort_unstable_by_key(|row|row.0);
        if entries.windows(2).any(|rows|rows[0].0==rows[1].0) {
            return Err("duplicate source key".into());
        }
        Self::from_rows(profile,boundary,entries.into_iter().collect())
    }

    pub(crate) fn validate_capture<B:Bucketer>(t:&Trainer<B>,boundary:u64,parent:&str,
                                   profile:&Profile,run_start:u64)->Result<(),String> {
        if &Profile::training(t, parent, profile.first_boundary, profile.interval)? != profile
            || t.resource_halt.load(Relaxed)
            || t.store.is_full()
            || t.store.collisions() != 0
            || t.bucketer.n_buckets(Street::Preflop) != 169
            || run_start.checked_add(t.iterations.load(Relaxed)) != Some(boundary)
        {
            return Err("incompatible trainer, store or completed boundary".into());
        }
        for a in 0..52 {
            for b in a + 1..52 {
                if [[a, b], [b, a]].iter().any(|&hole| {
                    t.bucketer.bucket(Street::Preflop, hole, &[]) != preflop_class(a, b) as u32
                }) {
                    return Err("source uses a different preflop abstraction".into());
                }
            }
        }
        Ok(())
    }

    /// Read-only comparator containing the original serial collection loop.
    /// Excluded from normal training/inference builds.
    #[cfg(any(test,feature="capture-audit"))]
    pub fn capture_resumed_serial_reference<B:Bucketer>(t:&Trainer<B>,boundary:u64,parent:&str,
                                   profile:&Profile,run_start:u64)->Result<Self,String> {
        Self::validate_capture(t,boundary,parent,profile,run_start)?;
        let mut rows = BTreeMap::new();
        for i in 0..t.store.table_len() {
            if let Some((key, s)) = t.store.entry_at(i) {
                if s.with_avg {
                    if !(1..=MAX_ACTIONS).contains(&(s.n_actions as usize))
                        || s.offset
                            .checked_add(s.len())
                            .is_none_or(|end| end > t.store.used_slots())
                    {
                        return Err("invalid source slot".into());
                    }
                    if rows
                        .insert(
                            key,
                            t.store.regrets(s).iter().map(|r| r.load(Relaxed)).collect(),
                        )
                        .is_some()
                    {
                        return Err("duplicate source key".into());
                    }
                }
            }
        }
        Self::from_rows(profile, boundary, rows)
    }
    pub(crate) fn from_rows(
        profile: &Profile,
        boundary: u64,
        rows: BTreeMap<u64, Vec<i32>>,
    ) -> Result<Self, String> {
        profile.validate()?;
        let mut hash = crate::hash::HashWriter::new();
        hash.json(profile).map_err(|e| e.to_string())?;
        let mut buffer=BufWriter::with_capacity(64*1024,&mut hash);
        buffer.write_all(&boundary.to_le_bytes()).map_err(|e|e.to_string())?;
        for (key, regrets) in &rows {
            if !(1..=MAX_ACTIONS).contains(&regrets.len())
                || regrets.iter().any(|&r| r < REGRET_FLOOR)
            {
                return Err("invalid source regrets".into());
            }
            buffer.write_all(&key.to_le_bytes()).map_err(|e|e.to_string())?;
            buffer.write_all(&[regrets.len() as u8]).map_err(|e|e.to_string())?;
            for r in regrets {
                buffer.write_all(&r.to_le_bytes()).map_err(|e|e.to_string())?;
            }
        }
        buffer.flush().map_err(|e|e.to_string())?;drop(buffer);
        let fingerprint = hash.finish();
        Ok(Self {
            profile: profile.clone(),
            boundary,
            rows,
            fingerprint,
        })
    }
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
}
