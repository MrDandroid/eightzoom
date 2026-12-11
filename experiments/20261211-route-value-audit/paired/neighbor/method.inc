
fn neighbors(&self,g:&Group,base:&GameConfig,original:&State,k:u64,b:u32,w:Weights)->io::Result<BTreeMap<u64,Weights>>{
 let mut table=BTreeMap::from([(k,w)]);let mut tested=std::collections::HashSet::from([k]);
 let hero=original.hand().to_act();let bb=base.bb;
 let mut probe=|stacks:[u32;8]|->io::Result<()>{
  if stacks==base.stacks{return Ok(())}
  let mut cfg=base.clone();cfg.stacks=stacks;let mut st=State::new(&cfg);let mut hist=HistKey::new();
  for &t in &g.history{
   if st.is_terminal(){return Ok(())}
   let mut menu=ActionList::new();abstract_actions(&st,&self.config.sizing,&mut menu);let i=((t>>16)&255)as usize;
   if i>=menu.as_slice().len()||token(&st,&menu,i)!=t{return Ok(())}
   hist=mixed::advance_menu_history(&self.config.format,&st,hist,&menu,i);st.apply(menu.as_slice()[i]);
  }
  if st.is_terminal() || st.hand().to_act()!=hero || st.street()!=original.street(){return Ok(())}
  let key=self.config.key(&st,&hist);if tested.contains(&key){return Ok(())}
  let mut menu=ActionList::new();abstract_actions(&st,&self.config.sizing,&mut menu);
  if Group::of(&g.history,&st,&menu,b)!=*g{return Ok(())}
  tested.insert(key);let(q,weights)=self.model.query(key,b,st.street().idx(),menu.as_slice().len())?;
  if q==2{table.insert(key,weights);}Ok(())
 };
 for actor in 0..8{
  let h=original.hand();let mut values=vec![50,75,99,100,125,150,180,199,200,225,260,300].into_iter().map(|v|v*bb).collect::<Vec<_>>();
  for x in [h.pot(),4*h.pot(),h.to_call().min(h.stack(hero))]{
   let t=x+h.hand_commit(actor);for y in [t.saturating_sub(1),t,t+1]{values.push(y.clamp(50*bb,300*bb))}
  }
  values.sort_unstable();values.dedup();for v in values{let mut a=base.stacks;a[actor]=v;probe(a)?}
 }
 for v in [50,75,100,150,200,300]{let mut a=[v*bb;8];a[hero]=base.stacks[hero];probe(a)?}
 Ok(table)
}

