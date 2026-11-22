//! Two comparable students trained on identical whole-session splits.
use super::*;
use data::{eligible_chips, inputs, mask, stratum, Driver};

pub(super) const MAGIC: &[u8; 8] = b"NR8FSM01";
const A_LAYOUT: &[usize] = &[data::FEATURES, 64, 40, 2 * ACTIONS];
const B_LAYOUT: &[usize] = &[data::FEATURES, 64, 40, 6 * ACTIONS];
const MIN_SCOPE: u32 = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum, Serialize)]
pub(super) enum Student {
    A,
    B,
}

impl Student {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::A => "student-a",
            Self::B => "student-b",
        }
    }
    fn layout(self) -> &'static [usize] {
        match self {
            Self::A => A_LAYOUT,
            Self::B => B_LAYOUT,
        }
    }
    pub(super) fn from_driver(driver: Driver) -> Self {
        if driver == Driver::StudentB {
            Self::B
        } else {
            Self::A
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[repr(usize)]
pub(super) enum Route {
    InactiveProfile,
    Ineligible,
    UnseenScope,
    LowConfidence,
    Retained,
    Student,
}
impl Route {
    pub(super) const LABELS: [&str; 6] = [
        "profile-fallback",
        "eligibility-fallback",
        "support-fallback",
        "confidence-fallback",
        "student-kept-v1",
        "student-override",
    ];
    pub(super) fn fallback(self) -> bool {
        (self as usize) < Self::Retained as usize
    }
}

pub(super) struct Choice {
    pub(super) action: PlayerAction,
    pub(super) route: Route,
    pub(super) confidence: Option<f32>,
    pub(super) nearest_scope_samples: u32,
}

#[derive(Serialize, Deserialize)]
struct StreetNetworks {
    a: Mlp,
    b: Mlp,
}

#[derive(Serialize, Deserialize)]
pub(super) struct Model {
    pub(super) anchor: [u8; 32],
    pub(super) teacher: [u8; 32],
    pub(super) fees: Fees,
    pub(super) dataset: [u8; 32],
    pub(super) campaign_seeds: Vec<u64>,
    pub(super) seed: u64,
    pub(super) epochs: u32,
    pub(super) a_margin: f32,
    pub(super) b_margin: f32,
    support: Vec<[u32; 32]>,
    nets: [StreetNetworks; 4],
}

impl Model {
    pub(super) fn load(teacher: &Teacher<'_>, path: &Path) -> Result<(Self, [u8; 32]), String> {
        let (m, digest): (Self, _) = read_envelope(path, MAGIC)?;
        if m.anchor != teacher.anchor_hash
            || m.teacher != teacher.champion_hash
            || m.fees != *teacher.fees
            || m.support.len() != data::STRATA
            || m.nets
                .iter()
                .any(|s| !valid_network(&s.a, A_LAYOUT) || !valid_network(&s.b, B_LAYOUT))
            || m.epochs == 0
            || !m.a_margin.is_finite()
            || !m.b_margin.is_finite()
        {
            return Err("invalid fast model layout, identity, or fees".into());
        }
        Ok((m, digest))
    }

    fn head(&self, student: Student, street: usize) -> &Mlp {
        match student {
            Student::A => &self.nets[street].a,
            Student::B => &self.nets[street].b,
        }
    }

    pub(super) fn choose(
        &self,
        student: Student,
        teacher: &Teacher<'_>,
        hand: &Hand,
        history: &league::PublicHistory,
        profile: &opponents::Profile,
        base: PlayerAction,
    ) -> Choice {
        let stopped = |route| Choice {
            action: base,
            route,
            confidence: None,
            nearest_scope_samples: 0,
        };
        if !profile.prefer_lookahead(hand) {
            return stopped(Route::InactiveProfile);
        }
        let moves = menu(hand);
        let Some(base_slot) = data::slot(moves, base) else {
            return stopped(Route::Ineligible);
        };
        if !teacher.planner.accepts(hand, base) {
            return stopped(Route::Ineligible);
        }
        let bits = mask(moves);
        let n = self.support[stratum(hand)][bits as usize];
        if n < MIN_SCOPE {
            return Choice {
                nearest_scope_samples: n,
                ..stopped(Route::UnseenScope)
            };
        }
        let result = self
            .head(student, hand.street() as usize)
            .forward(&inputs(hand, history, profile, base));
        let (slot, route, confidence) = select(
            student,
            &result,
            bits,
            base_slot,
            self.a_margin,
            self.b_margin,
        );
        Choice {
            action: moves[slot].unwrap(),
            route,
            confidence: Some(confidence),
            nearest_scope_samples: n,
        }
    }

    pub(super) fn explain(
        &self,
        student: Student,
        hand: &Hand,
        history: &league::PublicHistory,
        profile: &opponents::Profile,
        base: PlayerAction,
        choice: &Choice,
    ) -> serde_json::Value {
        let moves = menu(hand);
        let result = self
            .head(student, hand.street() as usize)
            .forward(&inputs(hand, history, profile, base));
        let factor = f64::from(eligible_chips(hand)) / f64::from(BB);
        let sunk = f64::from(hand.hand_commit(hand.to_act())) / f64::from(BB);
        let actions: Vec<_> = moves.iter().enumerate().filter_map(|(i,&a)| a.map(|a| {
            let estimates = if student == Student::A {
                vec![f64::from(result[ACTIONS+i]) * factor - sunk]
            } else {
                vec![f64::from(result[i]) * factor - sunk, f64::from(result[ACTIONS+i]) * factor - sunk]
            };
            let deltas = if let Some(b) = data::slot(moves,base) {
                if student==Student::A { vec![f64::from(result[ACTIONS+i] - result[ACTIONS+b])*factor] }
                else { vec![f64::from(result[2*ACTIONS+i]-result[2*ACTIONS+b])*factor,
                            f64::from(result[3*ACTIONS+i]-result[3*ACTIONS+b])*factor] }
            } else { Vec::new() };
            serde_json::json!({"action": data::Action::from(a), "q_bb": estimates, "delta_to_v1_bb": deltas})
        })).collect();
        serde_json::json!({"student": student.name(),"action":data::Action::from(choice.action),
            "raised_to_min_max":hand.raise_bounds(),"street": hand.street() as usize,
            "coverage":choice.nearest_scope_samples, "route":Route::LABELS[choice.route as usize],
            "fell_back":choice.route.fallback(),"confidence_score":choice.confidence,
            "confidence_note":"decision margin, not a calibrated probability",
            "values":actions, "value_units":"net original BB at terminal, conditional on teacher continuations"})
    }
}

fn select(
    student: Student,
    raw: &[f32],
    legal: u8,
    base: usize,
    a_margin: f32,
    b_margin: f32,
) -> (usize, Route, f32) {
    let score = |i: usize| match student {
        Student::A => raw[i],
        Student::B => (raw[4 * ACTIONS + i] - raw[4 * ACTIONS + base])
            .min(raw[5 * ACTIONS + i] - raw[5 * ACTIONS + base]),
    };
    let mut best = base;
    for i in 0..ACTIONS {
        if legal & (1 << i) != 0 && score(i).is_finite() && score(i) > score(best) {
            best = i;
        }
    }
    let advantage = score(best) - score(base);
    if best == base {
        return (base, Route::Retained, 0.);
    }
    let supported = match student {
        Student::A => score(best) >= 0.27 && advantage >= a_margin,
        Student::B => {
            advantage >= b_margin
                && (raw[2 * ACTIONS + best] - raw[2 * ACTIONS + base])
                    .min(raw[3 * ACTIONS + best] - raw[3 * ACTIONS + base])
                    > 0.
        }
    };
    if supported {
        (best, Route::Student, advantage)
    } else {
        (base, Route::LowConfidence, advantage)
    }
}

fn label(student: Student, row: &data::Row) -> Example {
    let mut target = vec![0.; *student.layout().last().unwrap()];
    let mut weight = target.clone();
    let scale = row.unit_bb;
    let inherited = if !row.eligible {
        0.10
    } else if row.eligible_change() {
        1.40
    } else {
        1.0
    };
    for (i, label) in row.labels.iter().enumerate() {
        let Some(label) = label else { continue };
        let q = label
            .q_bb
            .map(|x| x.map(|v| ((v.mean_bb + row.committed_bb) / scale).clamp(-8., 8.) as f32));
        match student {
            Student::A => {
                target[i] = f32::from(i == row.teacher);
                weight[i] = inherited;
                if let [Some(a), Some(b)] = q {
                    target[ACTIONS + i] = (a + b) * 0.5;
                    weight[ACTIONS + i] = 0.12 * inherited;
                }
            }
            Student::B => {
                for m in 0..2 {
                    if let Some(value) = q[m] {
                        let spot = m * ACTIONS + i;
                        target[spot] = value;
                        weight[spot] = 0.24 * inherited;
                    }
                    if let Some(v) = label.delta_bb[m] {
                        let spot = (m + 2) * ACTIONS + i;
                        target[spot] = (v.mean_bb / scale).clamp(-8., 8.) as f32;
                        let variation = (v.variance_bb2 / scale.powi(2)).sqrt();
                        weight[spot] = (inherited as f64 / (1. + 0.30 * variation)) as f32;
                    }
                    if let Some(guard) = label.guarded_delta_pots[m] {
                        let spot = (m + 4) * ACTIONS + i;
                        target[spot] = guard.clamp(-8., 8.) as f32;
                        weight[spot] = inherited;
                    }
                }
            }
        }
    }
    (row.x.clone(), target, weight)
}

fn train_head(student: Student, examples: &[Example], key: u64, epochs: u32) -> (Mlp, f32, f32) {
    let mut net = Mlp::new(student.layout(), key);
    let mut optimizer = Adam::new(&net, 0.0015);
    let mut rng = SmallRng::seed_from_u64(scramble(key));
    let mut first = 0.;
    let mut last = 0.;
    for i in 0..epochs {
        last = train_epoch(&mut net, &mut optimizer, examples, 128, &mut rng);
        if i == 0 {
            first = last;
        }
    }
    (net, first, last)
}

pub(super) fn refine_preflop(
    mut parent: Model,
    parent_sha: [u8; 32],
    dataset: data::Dataset,
    data_sha: [u8; 32],
    seed: u64,
    epochs: u32,
    b_margin: f32,
) -> Result<(Model, serde_json::Value), String> {
    if b_margin != parent.b_margin {
        return Err("preflop refinement retains the parent model's decision margin".into());
    }
    let rows = dataset.preflop_appendix(parent.dataset)?;
    let training: Vec<_> = rows.iter().filter(|r| !r.validation()).collect();
    let validation: Vec<_> = rows.iter().filter(|r| r.validation()).collect();
    if training.len() < 16 || validation.is_empty() {
        return Err("insufficient training or validation coverage in preflop refinement".into());
    }
    let examples: Vec<_> = training.iter().map(|r| label(Student::B, r)).collect();
    let key = scramble(seed ^ Student::B as u64);
    let (net, first, last) = train_head(Student::B, &examples, key, epochs);
    // Both students share this mask. Keep the parent support to ensure that the
    // control and all postflop behavior are byte-identical to the parent bundle.
    let validation_report = |head: &Mlp| {
        let mut counts = [0; 3];
        let mut mean_q_error = 0.;
        let mut q_count = 0u64;
        for row in &validation {
            let predictions = head.forward(&row.x);
            let (action, _, _) = select(Student::B, &predictions, row.legal_mask(), row.base,
                parent.a_margin, parent.b_margin);
            let supported = parent.support[row.stratum][row.legal_mask() as usize] >= MIN_SCOPE;
            let action = if supported { action } else { row.base };
            counts[0] += u32::from(action == row.teacher);
            counts[1] += u32::from(action != row.base);
            counts[2] += u32::from(action == row.teacher && row.eligible_change());
            for (slot, estimates) in row.labels.iter().enumerate().filter_map(|(i, l)| l.map(|l| (i, l.q_bb))) {
                for (h, q) in estimates.into_iter().enumerate() {
                    if let Some(q) = q {
                        let predicted = f64::from(predictions[h * ACTIONS + slot]) * row.unit_bb - row.committed_bb;
                        mean_q_error += (predicted - q.mean_bb).abs();
                        q_count += 1;
                    }
                }
            }
        }
        serde_json::json!({"matched_teacher":counts[0],"overrides":counts[1],
            "matched_teacher_overrides":counts[2],"q_mae_bb":mean_q_error / q_count.max(1) as f64})
    };
    let report = serde_json::json!({
        "format":"zoom8-fast-preflop-refit-v1", "parent_model_sha256":hex(&parent_sha),
        "dataset_sha256":hex(&data_sha), "rollouts_per_action_and_continuation":rows[0].rollout_samples(),
        "seed":seed,"epochs":epochs,"b_margin":b_margin,"training_states":training.len(),
        "first_weighted_mse":first,"last_weighted_mse":last,"validation_states":validation.len(),
        "validation_teacher_overrides":validation.iter().filter(|r| r.eligible_change()).count(),
        "parent_validation":validation_report(&parent.nets[0].b), "refit_validation":validation_report(&net),
        "data":data::summary(&dataset)
    });
    parent.nets[0].b = net;
    parent.dataset = data_sha;
    parent.campaign_seeds = dataset.seeds;
    parent.seed = seed;
    parent.epochs = epochs;
    Ok((parent, report))
}

pub(super) fn fit(
    teacher: &Teacher<'_>,
    dataset: data::Dataset,
    data_sha: [u8; 32],
    seed: u64,
    epochs: u32,
    a_margin: f32,
    b_margin: f32,
) -> Result<(Model, serde_json::Value), String> {
    let counts = data::summary(&dataset);
    let mut support = vec![[0u32; 32]; data::STRATA];
    for row in dataset
        .rows
        .iter()
        .filter(|r| !r.validation() && r.eligible)
    {
        support[row.stratum][row.legal_mask() as usize] += 1;
    }
    let mut training_losses = Vec::new();
    let mut nets = Vec::new();
    for street in 0..4 {
        let training: Vec<_> = dataset
            .rows
            .iter()
            .filter(|r| !r.validation() && r.stratum / 18 == street)
            .collect();
        if training.len() < 16 {
            return Err(format!("too few training states on street {street}"));
        }
        let mut next = Vec::new();
        for student in [Student::A, Student::B] {
            let data: Vec<_> = training.iter().map(|r| label(student, r)).collect();
            let key = scramble(seed ^ ((street as u64) << 12) ^ (student as u64));
            let (net, first, last) = train_head(student, &data, key, epochs);
            eprintln!(
                "{} {} train={} weighted MSE {:.4} to {:.4}",
                STREET_NAMES[street],
                student.name(),
                training.len(),
                first,
                last
            );
            training_losses.push(serde_json::json!({"street":STREET_NAMES[street],"student":student.name(),"n":training.len(),"first_mse":first,"last_mse":last}));
            next.push(net);
        }
        let b = next.pop().unwrap();
        let a = next.pop().unwrap();
        nets.push(StreetNetworks { a, b });
    }
    let model = Model {
        anchor: teacher.anchor_hash,
        teacher: teacher.champion_hash,
        fees: teacher.fees.clone(),
        dataset: data_sha,
        campaign_seeds: dataset.seeds,
        seed,
        epochs,
        a_margin,
        b_margin,
        support,
        nets: nets.try_into().ok().unwrap(),
    };
    let validation:Vec<_>=[Student::A,Student::B].into_iter().map(|student| {
        let mut totals=[[0u64;8];4];
        let mut error=[0.;4];
        let mut count=[0u64;4];
        for row in dataset.rows.iter().filter(|r| r.validation()) {
            let street=row.stratum/18;
            let r=&mut totals[street];
            r[0]+=1;
            r[1]+=u64::from(row.eligible);
            r[2]+=u64::from(row.eligible_change());
            if !row.eligible { r[3]+=1; continue; }
            let pred=model.head(student,street).forward(&row.x);
            let (chosen,_,_)=select(student,&pred,row.legal_mask(),row.base,a_margin,b_margin);
            let has_support=model.support[row.stratum][row.legal_mask() as usize]>=MIN_SCOPE;
            let action=if has_support {chosen} else {row.base};
            r[3]+=u64::from(action==row.teacher);
            r[4]+=u64::from(action!=row.base);
            r[5]+=u64::from(action==row.teacher && row.eligible_change());
            r[6]+=u64::from(!has_support);
            for (i,value) in row.labels.iter().enumerate() {
                let Some(v)=value else {continue;};
                for h in 0..2 {
                    if let Some(q)=v.q_bb[h] {
                        let guessed=if student==Student::A { pred[ACTIONS+i] } else { pred[h*ACTIONS+i] };
                        error[street]+=(f64::from(guessed)*row.unit_bb-row.committed_bb-q.mean_bb).abs();
                        count[street]+=1;
                    }
                }
            }
        }
        serde_json::json!({"student":student.name(),"fields":["states","eligible","teacher_changes","matched_teacher","overrides","matched_teacher_changes","unsupported","reserved"],"streets":totals,
            "q_mae_bb":std::array::from_fn::<_,4,_>(|i| error[i]/count[i].max(1) as f64)})
    }).collect();
    let report = serde_json::json!({"data":counts,"training":training_losses,"validation":validation,"seed":seed,
        "epochs":epochs,"student_a_schema":A_LAYOUT,"student_b_schema":B_LAYOUT,"a_margin":a_margin,"b_margin":b_margin,
        "dataset_sha256":hex(&data_sha)});
    Ok((model, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn masked_or_uncertain_preference_keeps_v1() {
        let mut a = [0f32; 2 * ACTIONS];
        a[1] = 0.45;
        a[2] = 0.99;
        assert_eq!(select(Student::A, &a, 3, 1, 0.12, 0.10).0, 1);
        assert_eq!(select(Student::A, &a, 7, 1, 0.12, 0.10).0, 2);
        let mut b = [0f32; 6 * ACTIONS];
        b[4 * ACTIONS + 2] = 1.;
        assert_eq!(select(Student::B, &b, 7, 1, 0.12, 0.10).0, 1);
    }
}
