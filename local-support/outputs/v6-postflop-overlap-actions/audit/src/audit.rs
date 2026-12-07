use super::*;

#[derive(Default)]
pub struct Audit {
    pub changed_nodes: u64,
    pub settlements: u64,
    pub checks_with_sidepot: u64,
    pub checks_with_refund: u64,
    pub checks_with_allin: u64,
    pub checks_with_split: u64,
    pub keys: std::collections::HashMap<(u64,u32), Witness>,
}
pub struct Witness {
    role: [u16; 16],
    first_live: usize, first_spr: u32, first_price: u32, first_position: usize,
    flags: u8,
}

impl Audit {
    pub fn report(&self) -> Value {
        let flag_count = |bit|self.keys.values().filter(|w|w.flags & (1u8<<bit) != 0u8).count();
        json!({"changed_postflop_both_decisions":self.changed_nodes,"keys":self.keys.len(),
               "keys_varying_live_player_count":flag_count(0),"keys_varying_spr_percent":flag_count(1),
               "keys_varying_call_price_percent":flag_count(2),"keys_varying_actor_seat":flag_count(3),
               "independent_settlements":self.settlements,"with_sidepot":self.checks_with_sidepot,
               "with_refund":self.checks_with_refund,"with_allin":self.checks_with_allin,"with_tied_layer":self.checks_with_split})
    }
}

// Independently reconstruct all published pot fractions, ordering, clipping, pricing and action semantics.
pub fn check_node(audit:&mut Audit,state:&State,menu:&[Action],models:[(&Store,&Choice);2],key:u64,bucket:u32,u:f64){
    let h=state.hand(); let actor=h.to_act();
    let max_commit=(0..8).map(|p|h.street_commit(p)).max().unwrap();
    assert_eq!(max_commit,h.current_bet());
    let due=max_commit-h.street_commit(actor); let call=due.min(h.stack(actor));
    let pot=(0..8).map(|p|h.hand_commit(p)).sum::<u32>();
    assert_eq!(pot,h.pot()); assert_eq!(due,h.to_call()); assert_eq!(due==0,h.can_check());
    let mut actions=Vec::new(); let mut roles=[0u16;16];
    if due>0 {roles[actions.len()]=1;actions.push(Action::Fold);}
    roles[actions.len()]=if due==0 {2} else if call==h.stack(actor){5}else{3};
    actions.push(Action::CheckCall);
    if let Some((min,max))=h.raise_bounds(){
        assert_eq!(max,h.street_commit(actor)+h.stack(actor));
        assert!(min<=max && max>max_commit);
        let percents:&[u32]=if h.n_raises()==0{&[33,50,75,120]}else{&[50,100]};
        let mut proposed=std::collections::BTreeMap::new();
        for (index,p) in percents.iter().enumerate(){
            let raw=u64::from(max_commit)+(u64::from(pot+call)*u64::from(*p)+50)/100;
            let amount=(raw as u32).clamp(min,max);
            *proposed.entry(amount).or_insert(0u16) |= 32u16 << index;
        }
        proposed.entry(max).or_insert(0);
        for (amount,origin) in proposed{
            roles[actions.len()]=4 | (u16::from(amount==min)<<3) | (u16::from(amount==max)<<4) | origin;
            actions.push(Action::RaiseTo(amount));
        }
    }
    assert_eq!(menu,actions);
    for (model,choice) in models {
        let slot=model.lookup(key,bucket).unwrap(); assert_eq!(usize::from(slot.n_actions),menu.len());
        let raw:Vec<_>=model.regrets(slot).iter().map(|w|w.load(Relaxed)).collect();
        assert!(raw.iter().all(|&w|w>=0)); let mass:i64=raw.iter().map(|&w|i64::from(w)).sum();
        assert!(mass>0);
        let probabilities=choice.weights.as_ref().unwrap(); assert_eq!(probabilities.len(),raw.len());
        for (&count,&p) in raw.iter().zip(probabilities) { assert!((p as f64-count as f64/mass as f64).abs()<2e-7); }
        let mut cum=0f64; let mut expected=raw.len()-1;
        for (idx,w) in raw.iter().enumerate(){cum+=f64::from(*w)/mass as f64;if u<cum{expected=idx;break;}}
        if choice.index!=expected {
            let boundary: f64=raw.iter().take(choice.index.min(expected)+1).map(|w|f64::from(*w)/mass as f64).sum();
            assert!((u-boundary).abs()<1e-6,"selected different slot away from rounding boundary");
        }
    }
    let ceiling=h.hand_commit(actor)+call;
    let eligible=(0..8).map(|p|ceiling.min(h.hand_commit(p))).sum::<u32>()+call;
    let price=if call==0{0}else{100*call/eligible};
    let opp=(0..8).filter(|&p|p!=actor && !h.folded(p)).map(|p|h.stack(p)).max().unwrap();
    let spr=100*h.stack(actor).min(opp)/pot.max(1);
    let w=audit.keys.entry((key,bucket)).or_insert(Witness{
        role:roles,first_live:h.live_count(),first_spr:spr,first_price:price,first_position:actor,flags:0});
    assert_eq!(w.role,roles,"identical formal key and bucket has different physical slot meanings");
    w.flags |= u8::from(w.first_live!=h.live_count())|u8::from(w.first_spr!=spr)<<1|u8::from(w.first_price!=price)<<2|u8::from(w.first_position!=actor)<<3;
    audit.changed_nodes+=1;
}

// Compute payments mathematically, independent of engine settlement and Sharingan hand evaluator.
// Folded money enters each eligible layer. Uncalled top excess is extracted before the split.
pub fn settlement(audit:&mut Audit,state:&State,deal:&Deal,pay:[i64;8],fee:u64){
    let h=state.hand();
    let committed:[u32;8]=std::array::from_fn(|p|h.hand_commit(p)); let mut c=committed;
    let mut ranks=c;ranks.sort_unstable();
    let refund=ranks[7]-ranks[6];
    let mut gross=[0i64;8];
    if refund>0 {let owner=c.iter().position(|x|*x==ranks[7]).unwrap();c[owner]-=refund;gross[owner]=refund as i64;}
    let matched=c.iter().sum::<u32>();
    let expected_fee=if h.board().is_empty(){0}else{(matched/20).min(1000)};
    assert_eq!(fee,u64::from(expected_fee));
    let live:Vec<usize>=(1..=8).map(|n|(h.button()+n)%8).filter(|&p|!h.folded(p)).collect();
    let mut split=false;
    if live.len()==1{gross[live[0]]+=i64::from(matched-expected_fee);}
    else{
        let strengths:[u32;8]=std::array::from_fn(|p| if h.folded(p){0}else{zoom8_mccfr::eval::eval_hole_board(&deal.holes[p],&deal.board)});
        let mut cutoffs:Vec<_>=live.iter().map(|&p|c[p]).filter(|&x|x>0).collect();cutoffs.sort();cutoffs.dedup();
        let mut prior=0;let mut previous_net=0i64;
        for (i, &end) in cutoffs.iter().enumerate(){
            let contributors:u32=if i+1==cutoffs.len(){matched}else{c.iter().map(|&x|x.min(end)).sum()};
            let collected=if matched==0{0}else{u64::from(expected_fee)*u64::from(contributors)/u64::from(matched)};
            let net=i64::from(contributors)-collected as i64;
            let chips=net-previous_net; previous_net=net;
            let best=live.iter().filter(|&&p|c[p]>=end).map(|&p|strengths[p]).max().unwrap();
            let winners:Vec<_>=live.iter().filter(|&&p|c[p]>=end && strengths[p]==best).copied().collect();
            split|= winners.len()>1;
            for (j,p) in winners.iter().enumerate(){let n=winners.len() as i64;gross[*p]+=chips/n+i64::from((j as i64)<chips%n);}
            prior=end;
        }
        let _=prior;
        assert_eq!(previous_net,i64::from(matched-expected_fee));
    }
    assert_eq!(std::array::from_fn::<_,8,_>(|p|gross[p]-i64::from(committed[p])),pay);
    audit.settlements+=1; audit.checks_with_refund+=u64::from(refund>0);audit.checks_with_split+=u64::from(split);
    audit.checks_with_allin+=u64::from((0..8).any(|p|h.all_in(p)));
    audit.checks_with_sidepot+=u64::from(live.len()>1 && live.iter().any(|&p|c[p]<*live.iter().map(|i|&c[*i]).max().unwrap()));
}
