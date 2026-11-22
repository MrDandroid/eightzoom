//! Offline paired-value correction over an engine-legal expanded sizing menu.
use super::*;
use model::{Choice, Route};

pub(super) const SIZES: usize = ACTIONS + 4;
const LAYOUT: &[usize] = &[data::FEATURES + 2 * SIZES, 64, 40, 4 * SIZES];
const MIN_SUPPORT: u32 = 48;

pub(super) fn eligible(hand: &Hand) -> bool {
    menu_wide(hand).into_iter().flatten().count() > 1
        && crate::exact_river::dominant_action(hand).is_none()
}

#[derive(Serialize, Deserialize)]
pub(super) struct Policy {
    pub(super) parent_sha256: [u8; 32],
    pub(super) sample_sha256: [u8; 32],
    pub(super) margin: f32,
    pub(super) exposure_cost: f32,
    pub(super) seed: u64,
    pub(super) epochs: u32,
    pub(super) samples_per_reference: u32,
    pub(super) states: usize,
    pub(super) support: Vec<[u32; SIZES]>,
    pub(super) heads: [Mlp; 4],
}

pub(super) fn menu_wide(hand: &Hand) -> [Option<PlayerAction>; SIZES] {
    let mut actions = [None; SIZES];
    actions[..ACTIONS].copy_from_slice(&menu(hand));
    if let Some((low, high)) = hand.raise_bounds() {
        let pot = data::eligible_chips(hand);
        let wager = hand.current_bet();
        for (index, amount) in [
            low,
            (wager + pot / 3).clamp(low, high),
            (wager + pot * 3 / 4).clamp(low, high),
            high,
        ]
        .into_iter()
        .enumerate()
        {
            let action = Some(PlayerAction::RaiseTo(amount));
            if !actions[..ACTIONS + index].contains(&action) {
                actions[ACTIONS + index] = action;
            }
        }
    }
    actions
}

pub(super) fn features_wide(
    hand: &Hand,
    history: &league::PublicHistory,
    profile: &opponents::Profile,
    v1: PlayerAction,
    fallback: PlayerAction,
    actions: [Option<PlayerAction>; SIZES],
) -> Vec<f32> {
    let mut x = data::inputs(hand, history, profile, v1);
    let pot = data::eligible_chips(hand) as f32;
    let invested = hand.street_commit(hand.to_act());
    x.extend(actions.map(|a| match a {
        Some(PlayerAction::RaiseTo(amount)) => ((amount - invested) as f32 / pot).ln_1p(),
        Some(_) => 0.,
        None => -1.,
    }));
    x.extend(actions.map(|act| f32::from(act == Some(fallback))));
    x
}

pub(super) fn incremental_exposure(
    hand: &Hand,
    actions: [Option<PlayerAction>; SIZES],
    fallback: PlayerAction,
) -> [f32; SIZES] {
    let paid = |a| match a {
        PlayerAction::RaiseTo(to) => to - hand.street_commit(hand.to_act()),
        PlayerAction::CheckCall => hand.to_call().min(hand.stack(hand.to_act())),
        PlayerAction::Fold => 0,
    };
    let previous = paid(fallback);
    actions.map(|action| {
        action.map_or(0., |a| {
            paid(a).saturating_sub(previous) as f32 / data::eligible_chips(hand) as f32
        })
    })
}

impl Policy {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.support.len() != data::STRATA
            || self.heads.iter().any(|net| !valid_network(net, LAYOUT))
            || !(0.05..=2.).contains(&self.margin)
            || !(0.0..=1.).contains(&self.exposure_cost)
            || self.epochs == 0
            || self.states < 128
            || self.samples_per_reference < 64
        {
            return Err("invalid wide sizing artifact".into());
        }
        Ok(())
    }

    pub(super) fn choose(
        &self,
        hand: &Hand,
        history: &league::PublicHistory,
        profile: &opponents::Profile,
        v1: PlayerAction,
        fallback: Choice,
    ) -> Choice {
        let actions = menu_wide(hand);
        let Some(base) = actions.iter().position(|a| *a == Some(fallback.action)) else {
            return fallback;
        };
        let support = self.support[data::stratum(hand)];
        let raw = self.heads[hand.street() as usize].forward(&features_wide(
            hand,
            history,
            profile,
            v1,
            fallback.action,
            actions,
        ));
        let (slot, advantage) = picked(
            &raw,
            actions.map(|a| a.is_some()),
            support,
            base,
            self.margin,
            incremental_exposure(hand, actions, fallback.action)
                .map(|risk| risk * self.exposure_cost),
        );
        if slot == base {
            return fallback;
        }
        Choice {
            action: actions[slot].unwrap(),
            route: Route::Student,
            confidence: Some(advantage),
            nearest_scope_samples: support[slot],
        }
    }

    pub(super) fn explain(
        &self,
        hand: &Hand,
        history: &league::PublicHistory,
        profile: &opponents::Profile,
        base: PlayerAction,
        fallback: PlayerAction,
        choice: &Choice,
    ) -> serde_json::Value {
        let actions = menu_wide(hand);
        let raw = self.heads[hand.street() as usize].forward(&features_wide(
            hand, history, profile, base, fallback, actions,
        ));
        let scale = f64::from(data::eligible_chips(hand)) / f64::from(BB);
        let b = actions.iter().position(|a| *a == Some(fallback));
        let values:Vec<_>=actions.into_iter().enumerate().filter_map(|(i,a)|a.map(|a|{
            let delta=|offset:usize,model:usize|b.map(|b|f64::from(raw[(offset+model)*SIZES+i]-raw[(offset+model)*SIZES+b])*scale);
            serde_json::json!({"action":data::Action::from(a),"delta_to_original_student_bb":[delta(0,0),delta(0,1)],
                "guarded_delta_to_original_student_bb":[delta(2,0),delta(2,1)]})
        })).collect();
        serde_json::json!({"student":"student-b-sizing","action":data::Action::from(choice.action),
            "original_student_action":data::Action::from(fallback),"raised_to_min_max":hand.raise_bounds(),
            "street":hand.street() as usize,"coverage":choice.nearest_scope_samples,
            "route":Route::LABELS[choice.route as usize],"fell_back_to_original_student":choice.action==fallback,
            "confidence_score":choice.confidence,"values":values})
    }
}

fn picked(
    raw: &[f32],
    available: [bool; SIZES],
    support: [u32; SIZES],
    base: usize,
    margin: f32,
    extra_risk_margin: [f32; SIZES],
) -> (usize, f32) {
    let relative = |head, slot| raw[head * SIZES + slot] - raw[head * SIZES + base];
    let mut choice = (base, 0.);
    for slot in 0..SIZES {
        if !available[slot] || support[slot] < MIN_SUPPORT || slot == base {
            continue;
        }
        let weak = relative(2, slot).min(relative(3, slot)) - extra_risk_margin[slot];
        if weak >= margin && weak > choice.1 && relative(0, slot) > 0. && relative(1, slot) > 0. {
            choice = (slot, weak);
        }
    }
    choice
}

#[derive(Serialize)]
pub(super) struct Sample {
    pub(super) input: Vec<f32>,
    pub(super) stratum: usize,
    pub(super) base: usize,
    pub(super) session: u64,
    pub(super) hand: u64,
    pub(super) decision: usize,
    pub(super) validation: bool,
    pub(super) pair: [[Option<planning::RolloutEstimate>; 2]; SIZES],
    pub(super) scale: f64,
    pub(super) incremental_exposure: [f32; SIZES],
}

fn example(sample: &Sample) -> Example {
    let mut target = vec![0.; 4 * SIZES];
    let mut weights = vec![0.; 4 * SIZES];
    for (i, pair) in sample.pair.iter().enumerate() {
        for (m, entry) in pair.iter().copied().enumerate() {
            let Some(entry) = entry else {
                continue;
            };
            let variation = entry.variance_bb2.sqrt() / sample.scale;
            let normalized = entry.mean_bb / sample.scale;
            let uncertainty = variation / (entry.effective_samples - 1.).max(1.).sqrt();
            target[m * SIZES + i] = normalized.clamp(-7., 7.) as f32;
            target[(m + 2) * SIZES + i] = (normalized - 1.25 * uncertainty).clamp(-7., 7.) as f32;
            let weight = 1. / (1. + 0.15 * variation);
            weights[m * SIZES + i] = weight as f32;
            weights[(m + 2) * SIZES + i] = weight as f32;
        }
    }
    (sample.input.clone(), target, weights)
}

pub(super) fn fit(
    rows: Vec<Sample>,
    parent_sha: [u8; 32],
    samples: u32,
    seed: u64,
    epochs: u32,
    margin: f32,
    exposure_cost: f32,
) -> Result<(Policy, serde_json::Value), String> {
    let mut support = vec![[0u32; SIZES]; data::STRATA];
    let mut groups = BTreeMap::new();
    let mut unique = BTreeMap::new();
    for row in &rows {
        if groups
            .insert(row.session, row.validation)
            .is_some_and(|v| v != row.validation)
            || unique
                .insert((row.hand, row.decision), row.session)
                .is_some()
        {
            return Err("overlapping sizing state partition".into());
        }
        if !row.validation {
            for (count, q) in support[row.stratum].iter_mut().zip(row.pair) {
                *count += u32::from(q[0].is_some());
            }
        }
    }
    let bytes = bincode::serialize(&rows).map_err(|e| e.to_string())?;
    let sample_sha256 = hash(&bytes);
    drop(bytes);
    let mut heads = Vec::new();
    let mut diagnostics = Vec::new();
    for street in 0..4 {
        let examples: Vec<_> = rows
            .iter()
            .filter(|r| !r.validation && r.stratum / 18 == street)
            .map(example)
            .collect();
        let validation: Vec<_> = rows
            .iter()
            .filter(|r| r.validation && r.stratum / 18 == street)
            .collect();
        if examples.len() < 64 || validation.is_empty() {
            return Err(format!("sizing coverage insufficient on street {street}"));
        }
        let key = scramble(seed ^ street as u64);
        let mut net = Mlp::new(LAYOUT, key);
        let mut optim = Adam::new(&net, 0.001);
        let mut rng = SmallRng::seed_from_u64(scramble(key));
        let mut loss = 0.;
        for _ in 0..epochs {
            loss = train_epoch(&mut net, &mut optim, &examples, 128, &mut rng);
        }
        let mut changed = 0usize;
        let mut heldout_positive = 0usize;
        let mut sum = 0.;
        for r in &validation {
            let raw = net.forward(&r.input);
            let slot = picked(
                &raw,
                r.pair.map(|s| s[0].is_some()),
                support[r.stratum],
                r.base,
                margin,
                r.incremental_exposure.map(|risk| risk * exposure_cost),
            )
            .0;
            if slot != r.base {
                changed += 1;
                let estimate = r.pair[slot].map(|p| p.unwrap().mean_bb);
                heldout_positive += usize::from(estimate.iter().all(|&e| e > 0.));
                sum += (estimate[0] + estimate[1]) / 2.;
            }
        }
        diagnostics.push(serde_json::json!({"street":STREET_NAMES[street],"training":examples.len(),"validation":validation.len(),
            "loss":loss,"overrides":changed,"positive_in_both":heldout_positive,"paired_net_bb_sum":sum}));
        heads.push(net);
    }
    let policy = Policy {
        parent_sha256: parent_sha,
        sample_sha256,
        margin,
        exposure_cost,
        seed,
        epochs,
        samples_per_reference: samples,
        states: rows.len(),
        support,
        heads: heads.try_into().ok().unwrap(),
    };
    Ok((
        policy,
        serde_json::json!({"format":"zoom8-expanded-sizing-training-v1","parent_model_sha256":hex(&parent_sha),
        "training_sample_sha256":hex(&sample_sha256),"seed":seed,"epochs":epochs,"samples_per_reference":samples,
        "margin":margin,"exposure_cost_per_extra_commitment":exposure_cost,"layout":LAYOUT,"states":rows.len(),"sessions":groups.len(),"min_support":MIN_SUPPORT,
        "labeled_session_ids":groups.keys().copied().collect::<Vec<_>>(),
        "training":diagnostics}),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widened_sizes_preserve_legality_and_deduplicate_clamped_actions() {
        for seed in 0..32 {
            let mut hand = initial(seed, [50 * BB; 8], &Fees::default());
            while !hand.is_terminal() {
                let values = menu_wide(&hand);
                for (i, action) in values.iter().enumerate() {
                    if let Some(PlayerAction::RaiseTo(amount)) = action {
                        assert!(hand
                            .raise_bounds()
                            .is_some_and(|(lo, hi)| (lo..=hi).contains(amount)));
                        assert!(!values[..i].contains(action));
                    }
                }
                let action = values[1].unwrap_or(PlayerAction::CheckCall);
                hand.apply(action);
            }
        }
    }

    #[test]
    fn sizing_selector_requires_both_models_and_legal_support() {
        let mut scores = [0.; SIZES * 4];
        let mut legal = [false; SIZES];
        legal[1] = true;
        legal[5] = true;
        for head in 0..4 {
            scores[head * SIZES + 5] = 0.4;
            scores[head * SIZES + 6] = 1.;
        }
        assert_eq!(
            picked(&scores, legal, [60; SIZES], 1, 0.22, [0.; SIZES]).0,
            5
        );
        let mut risk = [0.; SIZES];
        risk[5] = 0.2;
        assert_eq!(picked(&scores, legal, [60; SIZES], 1, 0.22, risk).0, 1);
        scores[3 * SIZES + 5] = -0.2;
        assert_eq!(
            picked(&scores, legal, [60; SIZES], 1, 0.22, [0.; SIZES]).0,
            1
        );
        scores[3 * SIZES + 5] = 0.4;
        assert_eq!(
            picked(&scores, legal, [20; SIZES], 1, 0.22, [0.; SIZES]).0,
            1
        );
    }
}
