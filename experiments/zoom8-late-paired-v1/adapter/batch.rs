// Transpose only the requested policy rows. All training frames retain their original weight.
use blueprint::windows_compat::Mmap;
use rayon::prelude::*;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use zoom8_average_v2::checkpoint_reader::Checkpoint;
use zoom8_mccfr::{
    game::{abstract_actions, ActionList, Deal, HistKey, State, Street},
    sha_cards::Rng, store::infoset_key, synthetic::{action_uniform, mix, opponent_index, sample},
};

type Result<T> = std::result::Result<T, String>;
type Key = (u64, usize);
type Query = (Vec<usize>, usize, u8);

#[derive(Default)]
struct Column {
    // Empty probabilities encode the native uniform policy without informed support.
    changes: Vec<(usize, Vec<f32>)>,
}
impl Column {
    fn change(&mut self, frame: usize, sigma: &[f32]) {
        let old = self.changes.last().map_or(&[][..], |(_, v)| v.as_slice());
        if old != sigma {
            self.changes.push((frame, sigma.to_vec()));
        }
    }
}

fn u64_at(b: &[u8], pos: usize) -> usize {
    u64::from_le_bytes(b[pos..pos+8].try_into().unwrap()) as usize
}
fn u32_at(b: &[u8], pos: usize) -> usize {
    u32::from_le_bytes(b[pos..pos+4].try_into().unwrap()) as usize
}

struct Segment<'a> {
    bytes: &'a [u8],
    first: usize,
    frames: usize,
    keys: usize,
    key_offset: usize,
    events_offset: usize,
    mixed_offset: usize,
    payload_offset: usize,
}
impl<'a> Segment<'a> {
    fn parse(bytes:&'a [u8], first:usize) -> Result<Self> {
        if bytes.len()<44 || &bytes[..8]!=b"Z8TMP001" {return Err("unexpected archive header".into());}
        let key_offset=12+u32_at(bytes,8);
        let h:Value=serde_json::from_slice(bytes.get(12..key_offset).ok_or("bad header length")?)
            .map_err(|e|e.to_string())?;
        let num=|s:&str| h[s].as_u64().map(|v|v as usize).ok_or("invalid archive size");
        let frames=h["frames"].as_array().ok_or("no frame list")?.len();
        let keys=num("keys")?;
        let events_offset=key_offset+keys*24;
        let mixed_offset=events_offset+num("events")?*8;
        let payload_offset=mixed_offset+num("mixed")?*16;
        if payload_offset+num("payload_bytes")?+32 != bytes.len() ||
            h["first_frame"].as_u64().unwrap_or(0) as usize !=first {
            return Err("invalid archive sections or frame offset".into());
        }
        Ok(Self{bytes,first,frames,keys,key_offset,events_offset,mixed_offset,payload_offset})
    }
    fn append(&self, (key,n):Key, col:&mut Column) -> Result<()> {
        let b=self.bytes;
        let mut lo=0;
        let mut hi=self.keys;
        while lo<hi {
            let mid=lo+(hi-lo)/2;
            if (u64_at(b,self.key_offset+24*mid) as u64)<key {lo=mid+1;}else{hi=mid;}
        }
        let pos=self.key_offset+24*lo;
        if lo==self.keys || u64_at(b,pos) as u64!=key {
            col.change(self.first,&[]); return Ok(());
        }
        let start=self.events_offset+8*u64_at(b,pos+8);
        let len=u32_at(b,pos+16);
        if len==0 || start+8*len>self.mixed_offset {return Err("invalid event range".into());}
        if u32_at(b,start)>0 {col.change(self.first,&[]);}
        let mut tmp=[0f32;zoom8_mccfr::game::MAX_ACTIONS];
        for j in 0..len {
            let p=start+8*j;
            let frame=u32_at(b,p);
            let code=u32_at(b,p+4);
            if frame>=self.frames {return Err("event outside local frame range".into());}
            if code==0 {col.change(self.first+frame,&[]);continue;}
            let mixed=code>>31!=0;
            let mut payload=0;
            let meta=if mixed {
                let record=self.mixed_offset+16*(code&0x7fffffff);
                if record+16>self.payload_offset {return Err("missing mixed policy".into());}
                payload=self.payload_offset+u64_at(b,record);
                if u32_at(b,record+8)!=4*(n+1) || payload+4*(n+1)>b.len()-32 {
                    return Err("invalid mixed payload length".into());
                }
                u32_at(b,payload)
            }else{code};
            if meta&255!=n || (meta>>10)&1 !=1 || meta>>19!=0 {
                return Err("incompatible action menu".into());
            }
            if mixed {
                if (meta>>8)&3!=2 {return Err("invalid mixed mode".into());}
                for (a,t) in tmp[..n].iter_mut().enumerate() {
                    *t=f32::from_bits(u32_at(b,payload+4*(a+1)) as u32);
                }
            }else{
                let action=(meta>>11)&255;
                if (meta>>8)&3!=1 || action>=n {return Err("invalid pure selection".into());}
                tmp[..n].fill(0.);tmp[action]=1.;
            }
            col.change(self.first+frame,&tmp[..n]);
        }
        Ok(())
    }
}

struct Plan {
    own: Vec<(Key,usize)>,
    current: Key,
}
impl Plan {
    fn from_query(c:&Checkpoint,(path,hero,bucket):&Query) -> Result<Self> {
        let mut state=State::new(&c.game);
        let mut hist=HistKey::new();
        let mut own=vec![];
        let mut menu=ActionList::new();
        for &index in path {
            abstract_actions(&state,&c.sizing,&mut menu);
            if state.street()!=Street::Preflop || index>=menu.len(){return Err("invalid preflop path".into());}
            if state.to_act()==Some(*hero) {
                own.push(((infoset_key(hist.key(),*bucket as u32),menu.len()),index));
            }
            state.apply(menu.get(index));hist=hist.pushed(index);
        }
        abstract_actions(&state,&c.sizing,&mut menu);
        if state.to_act()!=Some(*hero)||state.street()!=Street::Preflop{return Err("invalid final actor".into());}
        Ok(Self{own,current:(infoset_key(hist.key(),*bucket as u32),menu.len())})
    }
    fn integrate(&self, columns:&HashMap<Key,Column>, frames:usize) -> Response {
        let n=self.current.1;
        let mut total=0.;
        let mut informed=0.;
        let mut probs=vec![0.;n];
        let current=&columns[&self.current].changes;
        let mut ci=0;
        let mut own:Vec<_>=self.own.iter().map(|&(key,a)|(&columns[&key].changes,0usize,a,key.1)).collect();
        for frame in 0..frames {
            let mut reach=1f64;
            for (changes, pos, action, menu) in &mut own {
                while *pos<changes.len() && changes[*pos].0<=frame {*pos+=1;}
                let p=pos.checked_sub(1).and_then(|i| changes[i].1.get(*action)).copied().unwrap_or(1f32 / *menu as f32);
                reach*=f64::from(p);
            }
            while ci<current.len() && current[ci].0<=frame {ci+=1;}
            let row=ci.checked_sub(1).map_or(&[][..],|i|current[i].1.as_slice());
            if !row.is_empty() && reach>0. {informed+=reach;}
            total+=reach;
            for (a,v) in probs.iter_mut().enumerate() {
                *v+=reach*f64::from(row.get(a).copied().unwrap_or(1f32/n as f32));
            }
        }
        if total>0. {for v in &mut probs{*v/=total;}}else{probs.fill(f64::from(1f32/n as f32));}
        let for_sample=probs.iter().map(|&p|p as f32).collect();
        Response{probabilities:probs,own_reach_sum:total,informed_weight_sum:informed,for_sample}
    }
}

pub struct Response{
    pub probabilities:Vec<f64>,
    pub own_reach_sum:f64,
    pub informed_weight_sum:f64,
    for_sample:Vec<f32>,
}
pub struct Cache {
    resolved: HashMap<Query,Response>,
    paths:Vec<PathBuf>,
    frames:usize,
}
impl Cache {
    pub fn new(manifest:&str)->Result<Self>{
        let read=|p:&Path|->Result<Value>{serde_json::from_reader(std::fs::File::open(p)
            .map_err(|e|e.to_string())?).map_err(|e|e.to_string())};
        let m=read(Path::new(manifest))?;
        let a=&m["storage_archive"];
        let path=Path::new(a["path"].as_str().ok_or("no bound archive")?);
        let paths=if a["format"]=="zoom8-segmented-temporal-f32-v1"{
            let index=read(path)?;
            index["chunks"].as_array().ok_or("index missing segments")?.iter()
                .map(|c|c["path"].as_str().map(PathBuf::from).ok_or("blank segment")).collect::<std::result::Result<_,_>>()?
        }else if a["format"]=="zoom8-lossless-temporal-f32-v1"{vec![path.to_owned()]}else{return Err("unsupported archive".into());};
        Ok(Self{paths,frames:m["snapshots"].as_array().ok_or("absent frame list")?.len(),resolved:HashMap::new()})
    }
    pub fn get(&self,path:&[usize],hero:usize,bucket:u8)->Result<&Response>{
        self.resolved.get(&(path.to_vec(),hero,bucket)).ok_or_else(||"query was not registered".to_owned())
    }
    /// Identify the first as-yet-unknown Hero action in every hand; later actions remain unknown.
    fn missing(&self,c:&Checkpoint,clusters:u64,seed:u64)->HashSet<Query>{
        (0..clusters).into_par_iter().fold(HashSet::new,|mut missing,cluster|{
            let deal=Deal::random(&mut Rng::new(mix(seed^mix(cluster))));
            for field in 0..3 {for hero in 0..8 {
                let mut state=State::from_deal(&c.game,&deal);
                let mut ord=[0;8];
                let mut path=Vec::new();
                while !state.is_terminal() && state.street()==Street::Preflop {
                    let actor=state.to_act().unwrap();
                    let u=action_uniform(seed,cluster,field,hero,actor,0,ord[actor]);
                    ord[actor]+=1;
                    let mut menu=ActionList::new();abstract_actions(&state,&c.sizing,&mut menu);
                    let pick=if actor!=hero {opponent_index(field,&state,menu.as_slice(),u)}else{
                        let bucket=c.tables.bucket(state.hand().hole(hero),state.hand().board()) as u8;
                        let key=(path.clone(),hero,bucket);
                        if let Some(q)=self.resolved.get(&key){sample(&q.for_sample,u)}
                        else{missing.insert(key);break;}
                    };
                    state.apply(menu.get(pick));path.push(pick);
                }
            }}
            missing
        }).reduce(HashSet::new,|mut a,b|{a.extend(b);a})
    }
    pub fn prepare(&mut self,c:&Checkpoint,clusters:u64,seed:u64)->Result<()>{
        loop {
            let wanted=self.missing(c,clusters,seed);
            if wanted.is_empty(){break;}
            let plans:Vec<_>=wanted.into_iter().map(|q|Ok((Plan::from_query(c,&q)?,q))).collect::<Result<_>>()?;
            let mut columns:HashMap<Key,Column>=HashMap::new();
            for (plan,_) in &plans {
                for &(k,_) in &plan.own {columns.entry(k).or_default();}
                columns.entry(plan.current).or_default();
            }
            let mut sorted:Vec<_>=columns.into_iter().collect();sorted.sort_unstable_by_key(|e|e.0);
            let mut first=0;
            eprintln!("phase=prepare keys={} new_queries={} known={}",sorted.len(),plans.len(),self.resolved.len());
            for path in &self.paths {
                let file=Mmap::open(path).map_err(|e|e.to_string())?;
                let seg=Segment::parse(file.bytes(),first)?;
                sorted.par_iter_mut().try_for_each(|(k,col)|seg.append(*k,col))?;
                first+=seg.frames;
            }
            if first!=self.frames{return Err("history did not cover every frame".into());}
            let columns:HashMap<_,_>=sorted.into_iter().collect();
            let answers:Vec<_>=plans.into_par_iter().map(|(plan,q)|(q,plan.integrate(&columns,self.frames))).collect();
            self.resolved.extend(answers);
        }
        Ok(())
    }
}
