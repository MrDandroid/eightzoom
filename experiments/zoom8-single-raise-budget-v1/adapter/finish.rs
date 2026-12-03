    fn finish(mut self, id: &HandId, model: &Policy, deal: &Deal, trace: bool) -> Res<((i64, u64), Value)> {
        // The fork action itself has just been applied on both traced lanes.
        let mut preflop = Vec::new();
        let mut last_action_street = 0;
        while !self.state.is_terminal() {
            let turn = self.turn(id, model)?;
            let chosen = self.late_choice(id, model, &turn)?;
            last_action_street = self.state.street().idx();
            if trace && last_action_street == 0 {
                let action = turn.menu.get(chosen);
                let price = self.state.hand().to_call();
                preflop.push(json!({"seat":turn.actor,"index":chosen,"action":action_name(action,price),
                    "to_call_ticks":price,"paid_ticks":paid(action,&self.state,turn.actor)}));
            }
            self.advance(&turn, chosen)?;
        }
        let payoffs = self.state.payoffs(deal);
        let rake = self.state.hand().rake_chips();
        if payoffs.iter().sum::<i64>() != -(rake as i64) {
            return Err("settlement conservation failure".into());
        }
        let lane = if trace {
            json!({"preflop_after_fork":preflop, "hero_folded":self.state.is_folded(id.hero),
                "terminal_live":self.state.hand().live_count(), "hero_committed_ticks":self.state.contributed(id.hero),
                "last_action_street":last_action_street})
        } else { Value::Null };
        Ok(((payoffs[id.hero], rake), lane))
    }
