//! Recycle structural metadata and row allocations, never stale policy values.
use crate::{FrozenPolicy,Profile};
use rayon::prelude::*;
use std::{collections::BTreeMap,sync::{Arc,Weak,atomic::Ordering::Relaxed}};
use zoom8_mccfr::{store::{Slot,Store},trainer::{Bucketer,Trainer},game::MAX_ACTIONS,
                  capture_updates::CaptureUpdates};

pub struct CaptureCache {
    store:Weak<Store>,updates:Arc<CaptureUpdates>,
    slots:Vec<(u64,Slot)>,rows:Option<BTreeMap<u64,Vec<i32>>>,
    pending:Option<(u64,Profile,String)>,
}
fn valid(slot:Slot,store:&Store)->bool {
    slot.with_avg && (1..=MAX_ACTIONS).contains(&(slot.n_actions as usize))
        && slot.offset.checked_add(slot.len()).is_some_and(|end|end<=store.used_slots())
}
impl CaptureCache {
    /// The initial full scan is paid once per restore, outside training updates.
    pub fn new<B:Bucketer>(t:&Trainer<B>)->Result<Self,String>{
        let mut slots:Vec<_>=(0..t.store.table_len()).into_par_iter().with_min_len(1<<16)
            .filter_map(|i|t.store.entry_at(i).filter(|(_,s)|s.with_avg)).collect();
        slots.par_sort_unstable_by_key(|r|r.0);
        if slots.windows(2).any(|r|r[0].0==r[1].0)||slots.iter().any(|(_,s)|!valid(*s,&t.store)){
            return Err("invalid cached source slots".into());
        }
        let rows=slots.iter().map(|(key,s)|(*key,vec![0;s.n_actions as usize])).collect();
        t.capture_updates.start(t.store.used_slots())?;
        Ok(Self{store:Arc::downgrade(&t.store),updates:t.capture_updates.clone(),slots,rows:Some(rows),pending:None})
    }
    pub fn capture<B:Bucketer>(&mut self,t:&Trainer<B>,boundary:u64,parent:&str,
                               profile:&Profile,run_start:u64)->Result<FrozenPolicy,String>{
        if !self.store.ptr_eq(&Arc::downgrade(&t.store)) || !Arc::ptr_eq(&self.updates,&t.capture_updates){
            return Err("capture cache belongs to another trainer/store".into());
        }
        FrozenPolicy::validate_capture(t,boundary,parent,profile,run_start)?;
        let mut rows=self.rows.take().ok_or("previous capture has not been recycled")?;
        let mut added=self.updates.drain()?;
        added.par_sort_unstable_by_key(|r|r.0);
        if added.windows(2).any(|r|r[0].0==r[1].0&&r[0].1!=r[1].1)
            ||added.iter().any(|(_,s)|!valid(*s,&t.store)) {return Err("invalid new capture slots".into());}
        added.dedup_by_key(|r|r.0);
        if !added.is_empty(){
            for (key,s) in &added {
                if rows.insert(*key,vec![0;s.n_actions as usize]).is_some(){return Err("duplicate cached source key".into());}
            }
            // Merge sorted keys rather than sorting/scanning the full Store again.
            let mut merged=Vec::with_capacity(self.slots.len()+added.len());
            let(mut a,mut b)=(self.slots.iter().peekable(),added.iter().peekable());
            while let (Some(x),Some(y))=(a.peek(),b.peek()){
                merged.push(if x.0<y.0{*a.next().unwrap()}else{*b.next().unwrap()});
            }
            merged.extend(a.copied());merged.extend(b.copied());self.slots=merged;
        }
        if rows.len()!=self.slots.len(){return Err("capture cache coverage mismatch".into());}
        {
            let mut values:Vec<_>=rows.values_mut().collect();
            values.par_iter_mut().zip(self.slots.par_iter()).try_for_each(|(out,(_,slot))|{
                if !valid(*slot,&t.store)||out.len()!=slot.n_actions as usize{return Err("cached row shape mismatch".to_string());}
                for (dst,src) in out.iter_mut().zip(t.store.regrets(*slot)){*dst=src.load(Relaxed);}
                Ok(())
            })?;
        }
        self.updates.advance(t.store.used_slots());
        let source=FrozenPolicy::from_rows(profile,boundary,rows)?;
        self.pending=Some((boundary,profile.clone(),source.fingerprint().to_owned()));
        Ok(source)
    }
    pub fn recycle(&mut self,source:FrozenPolicy)->Result<(),String>{
        let expected=self.pending.as_ref().ok_or("no outstanding cached capture")?;
        if self.rows.is_some()||source.boundary!=expected.0||source.profile!=expected.1
            ||source.fingerprint()!=expected.2||source.rows.len()!=self.slots.len(){return Err("wrong cached capture returned".into());}
        self.rows=Some(source.rows);self.pending=None;Ok(())
    }
}
impl Drop for CaptureCache {fn drop(&mut self){self.updates.disable();}}
