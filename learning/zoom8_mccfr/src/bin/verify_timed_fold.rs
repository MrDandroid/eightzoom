//! Independent, read-only audit of one V7 fold between immutable checkpoints.
//! Compare every slot, including unchanged preflop slots and newly allocated rows.
use memmap2::Mmap;
use rayon::prelude::*;
use std::{fs::File, io, path::Path};
use zoom8_mccfr::checkpoint_encoding;

fn require(ok: bool, message: &str) -> io::Result<()> {
    if ok { Ok(()) } else { Err(io::Error::new(io::ErrorKind::InvalidData, message)) }
}
fn map(path: &Path) -> io::Result<Mmap> {
    // Only complete, immutable checkpoint files are accepted by the caller.
    unsafe { Mmap::map(&File::open(path)?) }
}
fn u64at(data: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(data[at..at+8].try_into().unwrap())
}
struct Sums { data: Mmap, header: usize, width: usize, slots: usize, count: usize }
impl Sums {
    fn open(dir: &Path) -> io::Result<Self> {
        let data=map(&dir.join("snapshots.sum"))?;
        require(data.len()>=24,"short snapshot")?;
        let width=match &data[..8] { b"PLSA1\0\0\0"=>2, b"PLSA2\0\0\0"=>8, _=>return Err(io::Error::other("snapshot magic")) };
        let count=u64at(&data,8) as usize;
        require(count<=(data.len()-24)/8,"snapshot count")?;
        let header=24+8*count;
        let slots=u64at(&data,header-8) as usize;
        require(data.len()-header==slots.checked_mul(width).ok_or_else(||io::Error::other("snapshot length"))?,"snapshot length")?;
        Ok(Self{data,header,width,slots,count})
    }
    fn value(&self, slot: usize) -> u64 {
        if slot>=self.slots { return 0; }
        let at=self.header+self.width*slot;
        if self.width==2 { u16::from_le_bytes(self.data[at..at+2].try_into().unwrap()).into() }
        else { u64at(&self.data,at) }
    }
}
fn main() -> Result<(),Box<dyn std::error::Error>> {
    let args:Vec<_>=std::env::args_os().skip(1).collect();
    require(args.len()==2,"verify_timed_fold PREVIOUS_CHECKPOINT FOLD_BOUNDARY_CHECKPOINT")?;
    let before=Path::new(&args[0]); let after=Path::new(&args[1]);
    let marker=|dir:&Path| -> io::Result<serde_json::Value> {Ok(serde_json::from_reader(File::open(dir.join("complete.json"))?)?)};
    let a=marker(before)?;let b=marker(after)?;
    require(a["config_sha256"]==b["config_sha256"] && a["seed"]==b["seed"] && b["iteration"]==b["last_snapshot_iteration"],"different lineage or not a fold boundary")?;
    let blueprint = checkpoint_encoding::check_path(after, &b)?;
    if checkpoint_encoding::payload_name(&b)? != checkpoint_encoding::RAW {
        return Err(io::Error::new(io::ErrorKind::Unsupported,
            "verify_timed_fold needs a raw PLBP4 boundary checkpoint for random-access fold arithmetic; compressed boundaries are unsupported").into());
    }
    let old=Sums::open(before)?;let new=Sums::open(after)?;
    require(new.count==old.count+1 && a["snapshot_count"]==old.count && b["snapshot_count"]==new.count,"fold count")?;
    require(old.data[16..16+8*old.count]==new.data[16..16+8*old.count],"historical coverage changed")?;
    let bp=map(&blueprint)?;
    require(bp.len()>=24 && (&bp[..8]==b"PLBP4\0\0\0" || &bp[..8]==b"PLBP5\0\0\0"),"checkpoint header")?;
    let tagged=&bp[..8]==b"PLBP5\0\0\0";
    let rows=u64at(&bp,8) as usize;let slots=u64at(&bp,16) as usize;
    let arena=24usize.checked_add(rows.checked_mul(18).ok_or("index overflow")?).ok_or("index overflow")?;
    require(bp.len().checked_sub(arena)==slots.checked_mul(4) && new.slots==slots && old.slots<=slots,"store shape")?;
    let checked=bp[24..arena].par_chunks_exact(18).map(|row| -> io::Result<usize> {
        let encoded=u64at(row,8);
        require(encoded>>46 <= if tagged {510} else {0},"invalid identity tag")?;
        let off=(encoded & ((1<<46)-1)) as usize;let n=row[16] as usize;
        let with_avg=row[17];
        require((1..=8).contains(&n) && with_avg<=1,"invalid row shape")?;
        let len=n*(1+with_avg as usize);
        require(off<=slots && len<=slots-off,"row outside arena")?;
        let mut positive=[0.0f32;8];let mut total=0.0;
        if with_avg==0 {
            for (i,v) in positive[..n].iter_mut().enumerate() {
                let p=arena+4*(off+i);
                *v=i32::from_le_bytes(bp[p..p+4].try_into().unwrap()).max(0) as f32;
                total+=*v;
            }
        }
        for i in 0..len {
            let delta=if with_avg==1 {0} else {
                let prob=if total==0.0 {1.0/n as f32} else {positive[i]/total};
                (255.0*prob).round() as u64
            };
            let slot=off+i;
            if old.value(slot).checked_add(delta)!=Some(new.value(slot)) {
                return Err(io::Error::other(format!("sum mismatch at slot {slot}")));
            }
        }
        Ok(len)
    }).try_reduce(||0usize,|x,y|Ok(x+y))?;
    require(checked==slots,"verified slot count")?;
    println!("{}", serde_json::json!({"iteration":b["iteration"],"previous_count":old.count,"count":new.count,
        "rows":rows,"slots_verified":checked,"mismatches":0}));
    Ok(())
}

