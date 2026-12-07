#[derive(Copy, Clone, Debug)]
enum Mode { Early, Late, LateOnCommon, EarlyOnCommon, PreflopRescue, EarlyOnPostflopCommon }
impl Mode {
    const ALL: [Self; 6] = [Self::Early, Self::Late, Self::LateOnCommon, Self::EarlyOnCommon,
                            Self::PreflopRescue, Self::EarlyOnPostflopCommon];
    fn label(self) -> &'static str {
        match self {
            Self::Early => "EE", Self::Late => "LL", Self::LateOnCommon => "LE",
            Self::EarlyOnCommon => "EL", Self::PreflopRescue => "PR", Self::EarlyOnPostflopCommon => "LC",
        }
    }
    fn use_late(self, street: Street, support: Support) -> bool {
        match self {
            Self::Early => false,
            Self::Late => true,
            Self::LateOnCommon => support == Support::Both,
            Self::EarlyOnCommon => support != Support::Both,
            Self::PreflopRescue => street == Street::Preflop && support == Support::LateOnly,
            Self::EarlyOnPostflopCommon => street == Street::Preflop || support != Support::Both,
        }
    }
}
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[repr(usize)]
enum Support { Both, EarlyOnly, LateOnly, Neither }
impl Support {
    fn classify(early: Source, late: Source) -> Result<Self,String> {
        fn usable(s: Source) -> Result<bool,String> {
            match s {
                Source::Matched => Ok(true),
                Source::Missing | Source::Empty => Ok(false),
                other => Err(format!("invalid V6 model lookup {other:?}")),
            }
        }
        Ok(match (usable(early)?, usable(late)?) {
            (true, true) => Self::Both, (true, false) => Self::EarlyOnly,
            (false, true) => Self::LateOnly, (false, false) => Self::Neither,
        })
    }
}
struct Arm<'a> { mode: Mode, early: &'a Store, late: &'a Store }
fn hero_action(arm: &Arm, state: &State, hist: &HistKey, tables: &BucketTables, menu: &[Action],
               u: f64, d: &mut Diagnostics, config: &Config) -> Result<Choice,String> {
    let now = Instant::now();
    let street = state.street();
    let s = street.idx();
    let f = d.current_field;
    let actor = state.to_act().unwrap();
    let bucket = tables.bucket(state.hand().hole(actor), state.hand().board());
    let key = config.key(state, hist);
    let early = model_choice(arm.early, key, bucket, menu, u, UnknownPolicy::Uniform);
    let late = model_choice(arm.late, key, bucket, menu, u, UnknownPolicy::Uniform);
    let support = Support::classify(early.source, late.source)?;
    d.support_by_field_street[f][s][support as usize] += 1;
    if support == Support::Both {
        d.common_different[f][s] += u64::from(early.index != late.index);
        let a = early.weights.as_ref().unwrap();
        let b = late.weights.as_ref().unwrap();
        d.common_l1_sum[f][s] += a.iter().zip(b).map(|(x,y)|(f64::from(*x)-f64::from(*y)).abs()).sum::<f64>();
    }
    let use_late = arm.mode.use_late(street,support);
    if use_late { d.late_used_by_field_street[f][s][support as usize] += 1; }
    let selected = if use_late {late} else {early};
    d.decisions[s] += 1;
    match selected.source {
        Source::Matched => d.matched[s] += 1,
        Source::Missing => d.missing[s] += 1,
        Source::Empty => { d.matched[s] += 1; d.empty_weights[s] += 1; }
        _ => unreachable!(),
    }
    d.latency(now.elapsed().as_nanos().min(u64::MAX as u128) as u64);
    Ok(selected)
}

