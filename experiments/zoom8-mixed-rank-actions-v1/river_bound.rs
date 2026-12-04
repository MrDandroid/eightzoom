// Called after the original action has already been selected. This function never changes it.
fn terminal_hu_oracle(s:&State, hist:&HistKey, deal:&Deal, policy:&Policy, menu:&[Action],
                      action:Action, hero:usize)->ResultBox<Option<Value>>{
    let h=s.hand();
    if s.to_act()!=Some(hero) || s.street().idx()!=3 || h.live_count()!=2 || h.to_call()==0 ||
        h.raise_bounds().is_some() || menu != [Action::Fold,Action::CheckCall] {return Ok(None);}
    let opp=(0..8).find(|&p|p!=hero && !h.folded(p)).ok_or("no other pot eligible player")?;
    if !h.all_in(opp){return Ok(None);}
    let mut children=Vec::new();
    for act in [Action::Fold,Action::CheckCall]{
        let mut next=s.clone();next.apply(act);
        if !next.is_terminal(){return Ok(None);}
        let u=next.payoffs(deal);
        if u!=next.hand().utilities() || u.iter().sum::<i64>()+next.hand().rake_chips() as i64!=0{return Err("child settlement".into());}
        children.push(u[hero]);
    }
    let call=action==Action::CheckCall;
    let selected=children[usize::from(call)];
    let cost=h.to_call().min(h.stack(hero));
    let pot=h.pot();
    let key=(policy.public_key)(s,hist,&policy.sizing);
    let bucket=policy.tables.bucket(h.hole(hero),h.board());
    Ok(Some(json!({"hero":hero,"call":call,"actual":selected,"fold_net":children[0],
      "call_net":children[1],"gain":children.iter().max().unwrap()-selected,
      "cost":cost,"pot":pot,"high":3*u64::from(cost)>u64::from(pot)+u64::from(cost),
      "key":key,"bucket":bucket,"board":h.board(),"hero_cards":deal.holes[hero],
      "offline_opp_cards":deal.holes[opp],"opp":opp})))
}
