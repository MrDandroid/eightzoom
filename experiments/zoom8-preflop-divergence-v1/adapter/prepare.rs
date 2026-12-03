    fn missing(&self, c: &Checkpoint, clusters: u64, seed: u64,
               fork: Option<&Cache>, selected: Option<&str>) -> Result<HashSet<Query>> {
        (0..clusters).into_par_iter().try_fold(HashSet::new, |mut missing, cluster| {
            let deal = Deal::random(&mut Rng::new(mix(seed ^ mix(cluster))));
            for field in 0..3 {
                for hero in 0..8 {
                    let mut state = State::from_deal(&c.game, &deal);
                    let mut ord = [0; 8];
                    let mut path = Vec::new();
                    let mut previous = super::Voluntary::default();
                    let mut different = false;
                    while !state.is_terminal() && state.street() == Street::Preflop {
                        let actor = state.to_act().ok_or("missing preflop actor")?;
                        let u = action_uniform(seed, cluster, field, hero, actor, 0, ord[actor]);
                        ord[actor] += 1;
                        let mut menu = ActionList::new();
                        abstract_actions(&state, &c.sizing, &mut menu);
                        let pick = if actor == hero {
                            let bucket = c.tables.bucket(state.hand().hole(hero), state.hand().board()) as u8;
                            let key = (path.clone(), hero, bucket);
                            let Some(q) = self.resolved.get(&key) else { missing.insert(key); break; };
                            let late_action = sample(&q.for_sample, u);
                            if let Some(early) = fork.filter(|_| !different) {
                                // Until the first fork this prefix also lies on the pure early trajectory.
                                let early_action = sample(&early.get(&path, hero, bucket)?.for_sample, u);
                                different = early_action != late_action;
                                if different && selected.is_none_or(|s| s == previous.group()) {
                                    early_action
                                } else { late_action }
                            } else { late_action }
                        } else { opponent_index(field, &state, menu.as_slice(), u) };
                        let action = menu.get(pick);
                        previous.observe(action, state.hand().to_call());
                        state.apply(action);
                        path.push(pick);
                    }
                }
            }
            Ok(missing)
        }).try_reduce(HashSet::new, |mut a, b| { a.extend(b); Ok(a) })
    }

    pub fn prepare(&mut self, c: &Checkpoint, clusters: u64, seed: u64,
                   fork: Option<&Cache>, selected: Option<&str>) -> Result<()> {
        loop {
            let wanted = self.missing(c, clusters, seed, fork, selected)?;
            if wanted.is_empty() { return Ok(()); }
            // ORIGINAL_BATCH_RESOLVE
            self.resolved.extend(answers);
        }
    }
}
