//! Pilot-only, bounded working table. The immutable base is never opened for writing.
use memmap2::Mmap;
use ring::digest::{Context, SHA256};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::{OnceLock, RwLock};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering::Relaxed};
use zoom8_mccfr::{game::{ActionList, BetSizing, HistKey, State}, mixed, store::{infoset_key, REGRET_FLOOR}};

const BASE: &str = "c11e475b3f0f99e0d3cd9437c2028460fff128b857cd80afd8d99609e1666695";
const ROWS: usize = 492_402_419;
const SLOTS: usize = 1_988_824_579;
const PER_PAGE: usize = 1024;
const SIGNATURES: usize = 24_960;
const LANES: usize = 200 * 3 * 2 * 2;
const MAX_EXTRA: usize = 8192;
type Signature = [u64;8];
type Cells = [AtomicI32;8];
type Values = [i32;8];
fn invalid(s: &'static str)->io::Error {io::Error::new(io::ErrorKind::InvalidData,s)}
fn mm(p:&Path)->io::Result<Mmap> {unsafe {Mmap::map(&File::open(p)?)}}
fn u64at(b:&[u8],p:usize)->u64 {u64::from_le_bytes(b[p..p+8].try_into().unwrap())}
fn counts(v:&Cells,n:usize)->Values {std::array::from_fn(|i| if i<n {v[i].load(Relaxed)} else {0})}

struct Frozen {directory:Mmap,index:Mmap,arena:Mmap}
impl Frozen {
    fn open(root:&Path)->io::Result<Self> {
        let m:Value=serde_json::from_reader(File::open(root.join("state.json"))?)?;
        let c=&m["source_marker"];
        if m["format"]!="v7-bounded-frozen-state-v1" || c["checkpoint_sha256"]!=BASE || c["iteration"]!=2571670
            || c["snapshot_count"]!=0 || c["seed"]!=11 || c["infosets"]!=ROWS || c["slots"]!=SLOTS
            || m["arena_sha256"]!="56c2ee16d4b1465c311d9f6f52d7ff172c0912253460806d1c7fa805e4528f11"
            || m["index_sha256"]["records.bin"]!="2ecf13dc7d9212433ea441f9fcb698bf68d9419bc70a195c51761bec1f8ee19d"
            || m["index_sha256"]["directory.bin"]!="6d1d397111ec4cc217282a8cbcc5611a3f1dc3dd3c4b5741153c3b068c4d4ac0"
        {return Err(invalid("unexpected base identity"))}
        let d=root.join("index"); let mkr=fs::read(d.join("complete.bin"))?;
        if mkr.len()!=24 || &mkr[..8]!=b"V7CIDX01" || u64at(&mkr,8)!=ROWS as u64 || u64at(&mkr,16)!=SLOTS as u64 {return Err(invalid("bad index dimensions"))}
        let f=Self{directory:mm(&d.join("directory.bin"))?,index:mm(&d.join("records.bin"))?,arena:mm(&root.join("arena.i32"))?};
        if f.directory.len()!=8*((1<<20)+1)|| f.index.len()!=10*ROWS || f.arena.len()!=4*SLOTS {return Err(invalid("bad source length"))}
        Ok(f)
    }
    // Frozen V7 compact index: prefix directory (20 bits), odd-key suffix (43),
    // counter offset and menu descriptor. The source is validated by SHA-256 externally.
    fn find(&self,k:u64,n:usize,s:usize)->io::Result<Option<usize>>{
        let bin=(k>>44) as usize; let q=(k>>1)&((1u64<<43)-1);
        let mut lo=u64at(&self.directory,bin*8) as usize;
        let mut hi=u64at(&self.directory,(bin+1)*8) as usize;
        if lo>hi || hi>ROWS {return Err(invalid("invalid bin bounds"))}
        while lo<hi {let i=lo+(hi-lo)/2; let p=i*10; let w=u64at(&self.index,p);
            match (w & ((1u64<<43)-1)).cmp(&q) {
                std::cmp::Ordering::Less=>lo=i+1,
                std::cmp::Ordering::Greater=>hi=i,
                std::cmp::Ordering::Equal=>{
                    let d=w>>43 | (u16::from_le_bytes(self.index[p+8..p+10].try_into().unwrap()) as u64)<<21;
                    let off=(d>>4) as usize; let a=((d>>1)&7) as usize+1; let avg=d&1!=0;
                    if a!=n || avg!=(s==0) || off+n*(1+avg as usize)>SLOTS {return Err(invalid("base slot shape mismatch"))}
                    return Ok(Some(off))
                }
            }
        }
        Ok(None)
    }
    fn cell(&self,i:usize)->i32 {i32::from_le_bytes(self.arena[4*i..4*i+4].try_into().unwrap())}
}

#[derive(Clone,Copy,PartialEq,Eq,Debug)]
pub enum Arm {Reject, Shared}
#[derive(Clone,Copy,Debug)]
pub enum RowId {Base(usize),Exact(usize),Shared(usize,usize)}
pub struct Lookup {pub regrets:Values,pub id:Option<RowId>,pub class:u8}
struct Page {cells:Box<[AtomicI32]>,changed:[AtomicU64;16]}
struct Bank { cells:Vec<Cells>, seen:[AtomicU64; LANES.div_ceil(64)] }
pub struct Store {
    frozen:Frozen,pages:Vec<OnceLock<Box<Page>>>,arm:Arm,sizing:BetSizing,
    exact:RwLock<HashMap<u64,(usize,usize,usize)>>,new_cells:Vec<Cells>,
    shapes:RwLock<HashMap<Signature,usize>>,shared:Vec<OnceLock<Box<Bank>>>,
    queries:[AtomicU64;4],writes:[AtomicU64;3],
}

impl Store {
    pub fn open(root:&Path,arm:Arm,extra_exact:usize)->io::Result<Self>{
        if extra_exact>MAX_EXTRA {return Err(invalid("exact cap exceeds pilot budget"))}
        Ok(Self {frozen:Frozen::open(root)?,arm,sizing:BetSizing::formal_v5(),
            pages:(0..SLOTS.div_ceil(PER_PAGE)).map(|_|OnceLock::new()).collect(),
            exact:Default::default(),new_cells:(0..extra_exact).map(|_|Cells::default()).collect(),
            shapes:Default::default(),shared:(0..SIGNATURES).map(|_|OnceLock::new()).collect(),
            queries:Default::default(),writes:Default::default()})
    }
    pub fn set_arm(&mut self,arm:Arm){self.arm=arm}

    /// Each input is restored against the same validated immutable base. The additional
    /// exact entries must also match down to their record id, width and street.
    #[allow(dead_code)]
    pub fn check_crossover_pair(&self, shared: &Self) -> io::Result<()> {
        if self.arm != Arm::Reject || shared.arm != Arm::Shared {
            return Err(invalid("incorrect arm labels for crossover"));
        }
        let reject_rows = self.exact.read().unwrap();
        let shared_rows = shared.exact.read().unwrap();
        if reject_rows.len() != MAX_EXTRA || self.new_cells.len() != MAX_EXTRA
            || shared.new_cells.len() != MAX_EXTRA || *reject_rows != *shared_rows
        {
            return Err(invalid("crossover exact directories differ or are not full"));
        }
        Ok(())
    }
    fn signature(s:&State,menu:&ActionList)->Signature {
        // Each token is produced by the native V7 encoder. Its permutation of the
        // (street,relative seat,slot,role) tuple is bijective for a fixed start.
        std::array::from_fn(|i| if i<menu.len() {mixed::advance_menu_history(mixed::FORMAT_V7,s,HistKey::new(),menu,i).key()} else {0})
    }
    fn lane(s:&State,bucket:u32)->io::Result<usize>{
        if bucket>=200{return Err(invalid("unexpected private bucket"))}
        let h=s.hand();let a=h.to_act();let cost=h.to_call().min(h.stack(a));let limit=u64::from(h.hand_commit(a))+u64::from(cost);
        let eligible:u64=(0..8).map(|p|u64::from(h.hand_commit(p)).min(limit)).sum();
        let price=if cost==0 {0} else if 4*u64::from(cost)<=eligible+u64::from(cost){1}else{2};
        let first=(h.button()+if s.street().idx()==0 {4} else {1})%8;
        let order=|p:usize|(p+8-first)%8;
        let behind=(0..8).any(|p|order(p)>order(a)&&!h.folded(p)&&!h.all_in(p));
        Ok((((bucket as usize)*3+price)*2+usize::from(behind))*2+usize::from(h.live_count()>2))
    }
    pub fn lookup(&self,s:&State,h:&HistKey,menu:&ActionList,bucket:u32,train:bool)->io::Result<Lookup>{
        let k=infoset_key(mixed::history_key_v7(s,h,&self.sizing),bucket);
        let n=menu.len(); let street=s.street().idx(); let mut result=Lookup{regrets:[0;8],id:None,class:3};
        if let Some(off)=self.frozen.find(k,n,street)? {
            result=Lookup{regrets:std::array::from_fn(|i|if i<n {self.base(off+i)}else{0}),id:Some(RowId::Base(off)),class:0};
        }else{
            let (found,space)={let map=self.exact.read().unwrap();(map.get(&k).copied(),map.len()<self.new_cells.len())};
            let found=if train && found.is_none() && space {
                let mut map=self.exact.write().unwrap(); let next=map.len();
                if next<self.new_cells.len(){Some(*map.entry(k).or_insert((next,n,street)))}else{map.get(&k).copied()}
            }else{found};
            if let Some((idx,width,st))=found {
                if width!=n || st!=street{return Err(invalid("admitted row shape mismatch"))}
                result=Lookup{regrets:counts(&self.new_cells[idx],n),id:Some(RowId::Exact(idx)),class:1};
            }else if self.arm==Arm::Shared{
                let sig=Self::signature(s,menu);let lane=Self::lane(s,bucket)?;
                let hit=self.shapes.read().unwrap().get(&sig).copied();
                let idx=if hit.is_none() && train {
                    let mut m=self.shapes.write().unwrap();let j=m.len();
                    if j>=SIGNATURES && !m.contains_key(&sig){return Err(invalid("signature bound exceeded"))}
                    Some(*m.entry(sig).or_insert_with(||{self.init_bank(j);j}))
                }else{hit};
                result.class=2;
                if let Some(i)=idx{let bank=self.shared[i].get().unwrap();if train {bank.seen[lane/64].fetch_or(1<<(lane%64),Relaxed);} result.regrets=counts(&bank.cells[lane],n);result.id=Some(RowId::Shared(i,lane))}
            }
        }
        if train { self.queries[result.class as usize].fetch_add(1,Relaxed); }
        Ok(result)
    }
    fn init_bank(&self,i:usize) {self.shared[i].get_or_init(|| Box::new(Bank {cells:(0..LANES).map(|_|Cells::default()).collect(),seen:std::array::from_fn(|_| AtomicU64::new(0))}));}
    fn base(&self,i:usize)->i32 {self.pages[i/PER_PAGE].get().map_or_else(||self.frozen.cell(i),|p|p.cells[i%PER_PAGE].load(Relaxed))}
    fn page(&self,p:usize)->&Page {
        self.pages[p].get_or_init(||{let first=p*PER_PAGE;Box::new(Page{
            cells:(first..(first+PER_PAGE).min(SLOTS)).map(|i|AtomicI32::new(self.frozen.cell(i))).collect(),
            changed:Default::default()})})
    }
    pub fn update(&self,id:RowId,deltas:&[f32]){
        for (i,&delta) in deltas.iter().enumerate() {
            let d=delta.round() as i64;if d==0{continue}
            let (cell,change)=match id{
                RowId::Base(off)=>{let at=off+i;let p=self.page(at/PER_PAGE);
                    (&p.cells[at%PER_PAGE],Some((&p.changed[at%PER_PAGE/64],at%64)))},
                RowId::Exact(j)=>(&self.new_cells[j][i],None),
                RowId::Shared(j,l)=>(&self.shared[j].get().unwrap().cells[l][i],None)};
            let f=|v:i32|i64::from(v).saturating_add(d).clamp(i64::from(REGRET_FLOOR),i64::from(i32::MAX)) as i32;
            let old=cell.try_update(Relaxed,Relaxed,|v|Some(f(v))).unwrap();
            if old!=f(old) {if let Some((bits,shift))=change {bits.fetch_or(1<<shift,Relaxed);}}
        }
        self.writes[match id{RowId::Base(_)=>0,RowId::Exact(_)=>1,RowId::Shared(_,_)=>2}].fetch_add(1,Relaxed);
    }
    pub fn stats(&self)->Value {
        let allocated=self.pages.iter().filter(|p|p.get().is_some()).count();let banks=self.shapes.read().unwrap().len();
        json!({"base_rows":ROWS,"base_slots":SLOTS,"new_exact_rows":self.exact.read().unwrap().len(),"exact_capacity":self.new_cells.len(),
            "shared_signatures":banks,"max_shared_signatures":SIGNATURES,"shared_bytes_allocated":banks*LANES*32,
            "shared_rows_addressable":SIGNATURES*LANES,"shared_rows_visited":self.shared.iter().filter_map(OnceLock::get).flat_map(|b|b.seen.iter()).map(|v|v.load(Relaxed).count_ones() as u64).sum::<u64>(), "max_shared_counter_bytes":SIGNATURES*LANES*32,"dirty_base_pages":allocated,"queries":self.queries.each_ref().map(|x|x.load(Relaxed)),
            "updates":self.writes.each_ref().map(|x|x.load(Relaxed))})
    }
}


// Only quiescent saves are supported (the caller joins all workers first).
// The immutable arena already contains the original average counters. No native
// average update falls in this frozen experiment interval. Embedded SHA binds
// the base and every mutable counter and its routing address.
struct Signed<W:Write> { inner:W, hash:Context }
impl<W:Write> Write for Signed<W> {
    fn write(&mut self,bytes:&[u8])->io::Result<usize>{let n=self.inner.write(bytes)?;self.hash.update(&bytes[..n]);Ok(n)}
    fn flush(&mut self)->io::Result<()>{self.inner.flush()}
}
fn put(w:&mut impl Write,x:u64)->io::Result<()>{w.write_all(&x.to_le_bytes())}
fn get(r:&mut impl Read)->io::Result<u64>{let mut b=[0;8];r.read_exact(&mut b)?;Ok(u64::from_le_bytes(b))}
fn read_i32(r:&mut impl Read)->io::Result<i32>{let mut b=[0;4];r.read_exact(&mut b)?;Ok(i32::from_le_bytes(b))}
impl Store {
    pub fn save(&self,path:&Path)->io::Result<()> {
        if path.exists(){return Err(io::Error::new(io::ErrorKind::AlreadyExists,"output exists"))}
        let tmp=path.with_extension("partial");
        let mut w=Signed{inner:BufWriter::new(File::create_new(&tmp)?),hash:Context::new(&SHA256)};
        w.write_all(b"EZCAP003")?;w.write_all(BASE.as_bytes())?;
        put(&mut w,if self.arm==Arm::Shared{1}else{0})?;
        put(&mut w,self.new_cells.len() as u64)?;
        for counter in self.queries.iter().chain(self.writes.iter()) {put(&mut w,counter.load(Relaxed))?}
        let mut admitted:Vec<_>=self.exact.read().unwrap().iter().map(|(&k,&(id,n,s))|(id,k,n,s)).collect();
        admitted.sort_unstable();put(&mut w,admitted.len() as u64)?;
        for (id,k,n,s) in admitted{
            put(&mut w,k)?;w.write_all(&[n as u8,s as u8])?;
            for c in &self.new_cells[id]{w.write_all(&c.load(Relaxed).to_le_bytes())?}
        }
        let mut sigs:Vec<_>=self.shapes.read().unwrap().iter().map(|(&s,&i)|(i,s)).collect();sigs.sort_unstable();
        put(&mut w,sigs.len() as u64)?;
        for (i,s) in sigs{
            for k in s {put(&mut w,k)?}
            let bank=self.shared[i].get().unwrap();
            for mask in &bank.seen{put(&mut w,mask.load(Relaxed))?}
            for lane in 0..LANES{
                if bank.seen[lane/64].load(Relaxed)&(1u64<<(lane%64))==0{continue}
                for c in &bank.cells[lane]{w.write_all(&c.load(Relaxed).to_le_bytes())?}
            }
        }
        for (p,page) in self.pages.iter().enumerate().filter_map(|(p,v)| v.get().map(|g|(p,g))){
            put(&mut w,p as u64)?;
            for (chunk,bits) in page.changed.iter().enumerate(){
                let mut mask=bits.load(Relaxed);put(&mut w,mask)?;
                while mask!=0 { let bit=mask.trailing_zeros() as usize;mask&=mask-1;
                    w.write_all(&page.cells[chunk*64+bit].load(Relaxed).to_le_bytes())?;
                }
            }
        }
        put(&mut w,u64::MAX)?;
        let mut plain=w.inner;plain.write_all(w.hash.finish().as_ref())?;plain.flush()?;plain.get_ref().sync_all()?;drop(plain);
        fs::rename(tmp,path)
    }
    pub fn restore(root:&Path,path:&Path)->io::Result<Self>{
        let f=File::open(path)?;let len=f.metadata()?.len();if len<128 {return Err(invalid("short checkpoint"))}
        let mut buffered=BufReader::new(f);let mut signed=(&mut buffered).take(len-32);let mut hash=Context::new(&SHA256);
        let mut block=vec![0u8;1<<16];loop{let n=signed.read(&mut block)?;if n==0{break}hash.update(&block[..n]);}
        let mut digest=[0;32];buffered.read_exact(&mut digest)?;if hash.finish().as_ref()!=digest{return Err(invalid("delta digest mismatch"))}
        let mut r=BufReader::new(File::open(path)?).take(len-32);
        let mut header=[0;8];r.read_exact(&mut header)?;let mut base=[0;64];r.read_exact(&mut base)?;
        if &header!=b"EZCAP003" || base!=BASE.as_bytes(){return Err(invalid("foreign base or format"))}
        let arm=match get(&mut r)?{0=>Arm::Reject,1=>Arm::Shared,_=>return Err(invalid("bad arm"))};
        let mut st=Self::open(root,arm,usize::try_from(get(&mut r)?).map_err(|_|invalid("invalid cap"))?)?;
        for v in st.queries.iter().chain(st.writes.iter()){v.store(get(&mut r)?,Relaxed)}
        let n=get(&mut r)? as usize;if n>st.new_cells.len(){return Err(invalid("too many admitted rows"))}
        for i in 0..n{let k=get(&mut r)?;let mut shape=[0;2];r.read_exact(&mut shape)?;
            if !(1..=8).contains(&shape[0]) || shape[1]>3 || k&1==0 || st.exact.get_mut().unwrap().insert(k,(i,shape[0] as usize,shape[1] as usize)).is_some(){return Err(invalid("bad admission"))}
            for c in &st.new_cells[i]{c.store(read_i32(&mut r)?,Relaxed)}
        }
        let n=get(&mut r)? as usize;if n>SIGNATURES{return Err(invalid("too many banks"))}
        for i in 0..n{
            let mut sig=Signature::default();for x in &mut sig{*x=get(&mut r)?}
            if st.shapes.get_mut().unwrap().insert(sig,i).is_some(){return Err(invalid("duplicate bank"))}
            st.init_bank(i);let bank=st.shared[i].get().unwrap();for mask in &bank.seen{mask.store(get(&mut r)?,Relaxed)}
            for lane in 0..LANES{if bank.seen[lane/64].load(Relaxed)&(1u64<<(lane%64))!=0{
                for c in &bank.cells[lane]{c.store(read_i32(&mut r)?,Relaxed)}
            }}
        }
        let mut prior=None;loop{let raw=get(&mut r)?;if raw==u64::MAX{break}
            let p=raw as usize;if p>=st.pages.len() || prior.is_some_and(|old|p<=old){return Err(invalid("bad page index"))}
            prior=Some(p);let page=st.page(p);
            for (chunk,bits) in page.changed.iter().enumerate(){
                let mut mask=get(&mut r)?;bits.store(mask,Relaxed);while mask!=0 {
                    let bit=mask.trailing_zeros() as usize;mask&=mask-1;
                    let c=page.cells.get(chunk*64+bit).ok_or_else(||invalid("offset beyond arena"))?;
                    c.store(read_i32(&mut r)?,Relaxed);
                }
            }
        }
        if r.limit()!=0{return Err(invalid("trailing payload"))}
        Ok(st)
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Seek, SeekFrom};
    // Native PLBP4 (18-byte training record, independent original file) is
    // sampled across its full range to check compact decoding AND counter values.
    #[test]
    fn compare_native_original_and_frozen_offsets_and_counters(){
        let root=Path::new("E:/eightzoom/outputs/v7-bounded-storage-seed11-2571670-v1/state");
        let mut file=File::open("E:/eightzoom/outputs/v7-disk-live-seed11/run/checkpoint-2571670/blueprint.bin").unwrap();
        let mut head=[0;24];file.read_exact(&mut head).unwrap();
        assert_eq!(&head[..8],b"PLBP4\0\0\0");
        assert_eq!(u64at(&head,8),ROWS as u64);
        assert_eq!(u64at(&head,16),SLOTS as u64);
        let f=Frozen::open(root).unwrap();let mut rng=20261207u64;let mut tested=0usize;
        for _ in 0..384 {
            rng=rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let i=(rng>>2)%(ROWS as u64);let mut rec=[0;18];
            file.seek(SeekFrom::Start(24+18*i)).unwrap();file.read_exact(&mut rec).unwrap();
            let (k,off,n,avg)=(u64at(&rec,0),u64at(&rec,8) as usize,rec[16] as usize,usize::from(rec[17]));
            assert_eq!(f.find(k,n,usize::from(avg==0)).unwrap(),Some(off));
            file.seek(SeekFrom::Start(24+18*ROWS as u64+4*off as u64)).unwrap();
            for j in 0..n*(1+avg) {
                assert_eq!(read_i32(&mut file).unwrap(),f.cell(off+j));tested+=1;
            }
        }
        assert!(tested>384);
    }
}
