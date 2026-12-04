const PRESSURE: usize = 2;
const AUDIT_CLUSTERS: usize = 32;

/// Chips are ticks. Both actions face this same pre-action pot, price and raise
/// count. Paid is the increment from the actor's remaining stack. A passive
/// stack-off is call_allin; an aggressive stack-off is allin. For other
/// aggression, bet opens a street with no current bet and raise increases one.
#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
struct Decision {
    step: usize,
    street: usize,
    early_action: &'static str,
    late_action: &'static str,
    early_paid: u32,
    late_paid: u32,
    pot: u32,
    to_call: u32,
    raises_this_street: u8,
}

fn describe(state: &State, action: Action) -> (&'static str, u32) {
    let hand = state.hand();
    let actor = hand.to_act();
    let stack = hand.stack(actor);
    match action {
        Action::Fold => ("fold", 0),
        Action::CheckCall => {
            let paid = hand.to_call().min(stack);
            let name = if paid == 0 {
                "check"
            } else if paid == stack {
                "call_allin"
            } else {
                "call"
            };
            (name, paid)
        }
        Action::RaiseTo(target) => {
            let paid = target - hand.street_commit(actor);
            let name = if paid == stack {
                "allin"
            } else if hand.current_bet() == 0 {
                "bet"
            } else {
                "raise"
            };
            (name, paid)
        }
    }
}

impl Decision {
    fn new(s: &State, step: usize, early: Action, late: Action) -> Self {
        let (early_action, early_paid) = describe(s, early);
        let (late_action, late_paid) = describe(s, late);
        Self {
            step,
            street: s.street().idx(),
            early_action,
            late_action,
            early_paid,
            late_paid,
            pot: s.hand().pot(),
            to_call: s.hand().to_call(),
            raises_this_street: s.hand().n_raises(),
        }
    }
}

#[derive(Serialize)]
struct Switch {
    #[serde(flatten)]
    decision: Decision,
    delta_ticks: i64,
}

#[derive(Serialize)]
struct Attribution {
    #[serde(flatten)]
    endpoints: Pair,
    mask_ticks: [i64; 16],
    first: Option<Decision>,
    late_path_switches: Vec<Switch>,
    early_path_switches: Vec<Switch>,
}

struct Trail {
    end: End,
    differences: Vec<Decision>,
}

impl Trail {
    /// Flipping any subset of the other street bits preserves the entire
    /// realized action prefix by induction. Seat/street/ordinal tickets are fixed.
    fn fill_equivalent(&self, values: &mut [Option<i64>; 16], mask: usize) -> Result<()> {
        let binding = self
            .differences
            .iter()
            .fold(0, |bits, d| bits | 1 << d.street);
        for (other, value) in values.iter_mut().enumerate() {
            if (other ^ mask) & binding == 0 {
                if value.is_some_and(|v| v != self.end.ticks) {
                    return Err("inconsistent equivalent street masks".into());
                }
                *value = Some(self.end.ticks);
            }
        }
        Ok(())
    }
}

impl Table<'_> {
    fn trail(
        &self,
        policies: [&Policy; 2],
        mask: usize,
        common: Option<&[usize]>,
    ) -> Result<Trail> {
        let mut differences = Vec::new();
        let end = self.play_with(common, |s, step, key, bucket, menu, ticket| {
            let e = policies[0].choose(key, bucket, menu.len(), ticket)?;
            let l = policies[1].choose(key, bucket, menu.len(), ticket)?;
            if e.0 != l.0 {
                differences.push(Decision::new(s, step, menu[e.0], menu[l.0]));
            }
            Ok(if mask & (1 << s.street().idx()) == 0 {
                e
            } else {
                l
            })
        })?;
        Ok(Trail { end, differences })
    }

    /// Endpoints and intermediate prefix interventions use identical deal,
    /// opponent and tickets. A decision where both exports sample the same
    /// legal action leaves both adjacent prefix-policy outcomes identical.
    fn switches(
        &self,
        policies: [&Policy; 2],
        anchor: &Trail,
        other_ticks: i64,
        anchor_late: bool,
    ) -> Result<Vec<Switch>> {
        let mut previous = other_ticks;
        let mut switches = Vec::with_capacity(anchor.differences.len());
        for (i, decision) in anchor.differences.iter().enumerate() {
            let value = if i + 1 == anchor.differences.len() {
                anchor.end.ticks
            } else {
                self.play_with(
                    Some(&anchor.end.path),
                    |_, step, key, bucket, menu, ticket| {
                        let use_late = (step <= decision.step) == anchor_late;
                        policies[usize::from(use_late)].choose(key, bucket, menu.len(), ticket)
                    },
                )?
                .ticks
            };
            let delta_ticks = if anchor_late {
                value - previous
            } else {
                previous - value
            };
            switches.push(Switch {
                decision: *decision,
                delta_ticks,
            });
            previous = value;
        }
        if previous != anchor.end.ticks {
            return Err("prefix interventions did not reach the anchor payoff".into());
        }
        Ok(switches)
    }

    fn attribution(&self, seed: u64, policies: [&Policy; 2]) -> Result<Attribution> {
        let early = self.trail(policies, 0, None)?;
        let late = self.trail(policies, 15, Some(&early.end.path))?;
        let first = early.differences.first().copied();
        let path_difference = early
            .end
            .path
            .iter()
            .zip(&late.end.path)
            .position(|(a, b)| a != b);
        if first != late.differences.first().copied()
            || first.map(|d| d.step) != path_difference
            || (first.is_none() && early.end.path != late.end.path)
        {
            return Err("first changed hero decision does not match common prefix".into());
        }

        let mut values = [None; 16];
        early.fill_equivalent(&mut values, 0)?;
        late.fill_equivalent(&mut values, 15)?;
        for mask in 1..15 {
            if values[mask].is_none() {
                let trail = self.trail(policies, mask, Some(&early.end.path))?;
                trail.fill_equivalent(&mut values, mask)?;
            }
        }
        let late_path_switches = self.switches(policies, &late, early.end.ticks, true)?;
        let early_path_switches = self.switches(policies, &early, late.end.ticks, false)?;
        let endpoints = self.endpoints(seed, early.end, late.end)?;
        Ok(Attribution {
            endpoints,
            first,
            mask_ticks: values.map(Option::unwrap),
            late_path_switches,
            early_path_switches,
        })
    }
}

struct Grid {
    game: GameConfig,
    sizing: BetSizing,
    tables: BucketTables,
    stacks: Vec<[u32; 8]>,
    deck_seed: u64,
    early: Policy,
    late: Policy,
}

impl Grid {
    fn cluster(&self, cluster: usize, seed: u64) -> Result<Vec<Attribution>> {
        let mut game = self.game.clone();
        game.stacks = self.stacks[cluster];
        let deal = Deal::random(&mut Rng::new(mix(self.deck_seed ^ mix(cluster as u64))));
        (0..8)
            .map(|hero| {
                let table = Table {
                    deal: &deal,
                    game: &game,
                    sizing: &self.sizing,
                    tables: &self.tables,
                    deck_seed: self.deck_seed,
                    cluster,
                    field: PRESSURE,
                    hero,
                    audit: cluster < AUDIT_CLUSTERS,
                };
                table.attribution(seed, [&self.early, &self.late])
            })
            .collect()
    }

    fn run(
        &self,
        pool: &rayon::ThreadPool,
        dir: &Path,
        count: usize,
        seed: u64,
        schedule_sha: &str,
    ) -> Result<()> {
        let mut hands = output(&dir.join("hands.jsonl"))?;
        let mut rows = 0;
        let mut changes = 0;
        let mut endpoints = [0i64; 2];
        for start in (0..count).step_by(256) {
            let end = (start + 256).min(count);
            let blocks: Vec<_> = pool.install(|| {
                (start..end)
                    .into_par_iter()
                    .map(|c| self.cluster(c, seed))
                    .collect()
            });
            for block in blocks {
                for hand in block? {
                    serde_json::to_writer(&mut hands, &hand)?;
                    hands.write_all(b"\n")?;
                    rows += 1;
                    changes += usize::from(hand.first.is_some());
                    endpoints[0] += hand.endpoints.early_ticks;
                    endpoints[1] += hand.endpoints.late_ticks;
                }
            }
        }
        hands.flush()?;
        if rows != count * 8 {
            return Err("incomplete pressure seat rotations".into());
        }
        let summary = json!({
            "seed": seed, "source": opponents::SOURCES[PRESSURE], "field": PRESSURE, "clusters": count,
            "hands": rows, "street_policy_masks": 16, "audit_clusters": AUDIT_CLUSTERS.min(count),
            "divergent_hands": changes, "early_net_ticks": endpoints[0], "late_net_ticks": endpoints[1],
            "illegal": 0, "settlement_errors": 0, "schedule_sha256": schedule_sha,
            "early_model_spec_sha256": self.early.spec_hash, "late_model_spec_sha256": self.late.spec_hash,
            "early_model_sha256": self.early.spec["sha256"], "late_model_sha256": self.late.spec["sha256"],
            "executable_sha256": sha(&std::env::current_exe()?)?
        });
        let mut receipt = output(&dir.join("summary.json"))?;
        serde_json::to_writer(&mut receipt, &summary)?;
        receipt.write_all(b"\n")?;
        receipt.flush()?;
        Ok(())
    }
}
