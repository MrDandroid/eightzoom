struct SimpleFactory(usize);
struct SimplePlayer(usize);
impl PolicyFactory for SimpleFactory{fn name(&self)->String{if self.0==0{"fold-check".into()}else{format!("independent-source-{}",self.0)}}fn new_player(&self,_:usize,_:&GameConfig,_:u64)->Box<dyn Player>{Box::new(SimplePlayer(self.0))}}
impl Player for SimplePlayer{
 fn dist(&mut self,v:&View,h:[u8;2])->Dist{
  let l=v.state.legal();let passive=if l.can_check{Action::Check}else{Action::Call};
  if self.0==0{return Dist::pure(if l.can_check{Action::Check}else{Action::Fold});}
  let pair=h[0]/4==h[1]/4;let hi=(h[0]/4).max(h[1]/4);let lo=(h[0]/4).min(h[1]/4);
  let cat=if v.board.len()>=3{cards::category(cards::evaluate(cards::mask_of(&h)|cards::mask_of(v.board))) as u8}else{0};
  let pot=v.state.pot()as f64;let price=l.call_amount as f64/(pot+l.call_amount as f64).max(1.);
  let raise=|fraction:f64|Action::RaiseTo((v.state.cur_bet()+((pot+l.call_amount as f64)*fraction).round()as i32).clamp(l.min_raise_to,l.max_raise_to));
  if self.0==1{
   // Rank/price decision tree; no percentile enumeration or blueprint dependencies.
   let strength=if v.board.is_empty(){(hi as f64+lo as f64)/28.+if pair{0.35}else{0.}+if h[0]%4==h[1]%4{0.05}else{0.}}else{0.08+cat as f64*0.15+hi as f64/150.};
   if l.can_raise&&strength>0.78{return Dist::pure(raise(0.67));}
   return Dist::pure(if !l.can_check&&price>strength*0.38{Action::Fold}else{passive});
  }
  // Categorical spend-budget mechanism, independent of the rank/price tree and native builtins.
  let budget=if v.board.is_empty(){if pair{2200}else if hi>=10&&lo>=7{900}else if h[0]%4==h[1]%4{350}else{100}}else{match cat{0=>100,1=>1000,2=>2600,_=>10000}};
  if !l.can_check&&v.state.contributed(v.seat)+l.call_amount>budget{return Dist::pure(Action::Fold);}
  let mut d=Dist::new();d.push(passive,1.0);if l.can_raise&&((v.board.is_empty()&&pair)||cat>=2){d.push(raise(0.45),2.0);}d
 }
}
