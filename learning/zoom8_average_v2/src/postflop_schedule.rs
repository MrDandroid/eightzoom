//! Postflop folds are independent of preflop capture and durable checkpoint frequency.
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "format")]
pub enum PostflopSchedule {
    #[serde(rename = "legacy-10000")]
    Legacy,
    #[serde(rename = "sharingan-scaled-v1")]
    Sharingan { horizon: u64, origin_boundary: u64, origin_count: u64 },
}

impl PostflopSchedule {
    pub fn from_manifest(manifest: &Value, requested: Option<u64>) -> Result<Self, String> {
        let boundary = manifest["completed_boundary"].as_u64().ok_or("missing boundary")?;
        if requested == Some(0) { return Err("postflop horizon must be positive".into()); }
        let schedule = if let Some(stored) = manifest.get("postflop_schedule") {
            let saved: Self = serde_json::from_value(stored.clone()).map_err(|e| e.to_string())?;
            let Self::Sharingan { horizon, origin_boundary, origin_count } = saved else {
                return Err("unexpected explicit legacy postflop schedule".into());
            };
            if horizon == 0 || requested.is_some_and(|n| n != horizon) {
                return Err("postflop horizon differs from saved schedule".into());
            }
            if origin_boundary > boundary || origin_boundary % 1000 != 0 || origin_count != origin_boundary / 10_000 {
                return Err("invalid postflop migration origin".into());
            }
            saved
        } else if let Some(horizon) = requested {
            Self::Sharingan { horizon, origin_boundary: boundary, origin_count: boundary / 10_000 }
        } else {
            Self::Legacy
        };
        Ok(schedule)
    }

    fn timing(self) -> (u64, u64) {
        match self {
            Self::Legacy => (10_000, 10_000),
            Self::Sharingan { horizon, .. } => {
                let per_min = (horizon / 11_520).max(1);
                (800 * per_min, 200 * per_min)
            }
        }
    }

    pub fn next_after(self, boundary: u64) -> Option<u64> {
        let (first, interval) = self.timing();
        if boundary < first { return Some(first); }
        boundary.checked_add(interval - boundary % interval)
    }

    pub fn count_at(self, boundary: u64) -> u64 {
        let (first, interval) = self.timing();
        let count = |t| if t < first { 0 } else { 1 + (t - first) / interval };
        match self {
            Self::Legacy => count(boundary),
            Self::Sharingan { origin_boundary, origin_count, .. } => {
                origin_count + (count(boundary) - count(origin_boundary))
            }
        }
    }
}

pub fn expected_count(manifest: &Value) -> Result<u64, String> {
    let schedule = PostflopSchedule::from_manifest(manifest, None)?;
    Ok(schedule.count_at(manifest["completed_boundary"].as_u64().ok_or("missing boundary")?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn full_run_and_short_run_use_exact_upstream_boundaries() {
        let fresh = json!({"completed_boundary":0});
        let full = PostflopSchedule::from_manifest(&fresh, Some(183_000_000_000)).unwrap();
        assert_eq!(full.next_after(0), Some(12_708_332_800));
        assert_eq!(full.count_at(183_000_000_000), 54);
        let short = PostflopSchedule::from_manifest(&fresh, Some(20_000)).unwrap();
        assert_eq!(short.next_after(0), Some(800));
        assert_eq!(short.next_after(800), Some(1000));
        assert_eq!(short.count_at(1000), 2);
        assert_eq!(short.count_at(20_000), 97);
        assert_eq!(short.next_after(u64::MAX), None);
    }

    #[test]
    fn migration_and_resume_preserve_all_old_folds_and_schedule() {
        let mut manifest = json!({"completed_boundary":2_041_000});
        let plan = PostflopSchedule::from_manifest(&manifest, Some(183_000_000_000)).unwrap();
        assert_eq!(plan.count_at(2_041_000), 204);
        manifest["postflop_schedule"] = json!(plan);
        manifest["completed_boundary"] = json!(13_000_000_000u64);
        assert_eq!(expected_count(&manifest).unwrap(), 205);
        assert_eq!(PostflopSchedule::from_manifest(&manifest, None).unwrap(), plan);
        assert!(PostflopSchedule::from_manifest(&manifest, Some(1000)).is_err());
    }
}
