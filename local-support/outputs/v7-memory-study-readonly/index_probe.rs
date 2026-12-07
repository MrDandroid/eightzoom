//! Read-only geometrical proof for the current eight-action formal menu.
//! Only models a packed index. It neither links a trainer nor mutates a checkpoint.
use std::convert::TryInto;
use std::fs::File;
use std::io::{BufReader,Read};

const PARTS:usize = 1 << 18;
const SUFFIX:u64 = (1 << 45) - 1;
const USED:u64 = 1 << 63;
#[derive(Clone, Copy, PartialEq, Debug)]
struct Row { key:u64, offset:u64, actions:u8, avg:u8 }
impl Row {
    fn part(self)->usize{ (self.key >> 46) as usize }
    fn suffix(self)->u64 { (self.key >> 1) & SUFFIX }
    fn pack(self)->(u64,u32){
        assert!(self.key & 1 == 1 && self.offset < 1<<46);
        assert!((1..=8).contains(&self.actions) && self.avg <= 1);
        (USED | self.suffix() | ((self.offset>>32)<<45) |
            (((self.actions-1) as u64)<<59) | ((self.avg as u64)<<62), self.offset as u32)
    }
    fn unpack(part:usize,tag:u64,low:u32)->Self{
        assert_ne!(tag & USED,0);
        Self{key:((part as u64)<<46)|((tag&SUFFIX)<<1)|1,
             offset:(((tag>>45)&0x3fff)<<32)|low as u64, actions:(((tag>>59)&7)+1) as u8,
             avg:((tag>>62)&1) as u8}
    }
}
struct Index{bounds:Vec<u64>, tags:Vec<u64>, offsets:Vec<u32>}
impl Index{
    fn build(rows:&[Row])->Self{
        // Size each shard for <=65% load, with full-key recovery from the shard ID and suffix.
        let mut bounds=vec![0u64;PARTS+1];
        for row in rows{bounds[row.part()+1]+=1;}
        for p in 1..=PARTS{bounds[p]=bounds[p-1]+(bounds[p]*100).div_ceil(65);}
        let slots=bounds[PARTS] as usize;
        let mut result=Self{bounds,tags:vec![0;slots],offsets:vec![0;slots]};
        for &row in rows{let slot=result.position(row).unwrap_err();let (tag,low)=row.pack();
            result.offsets[slot]=low;result.tags[slot]=tag;}
        result
    }
    fn position(&self,r:Row)->Result<Row,usize>{
        let p=r.part();let (a,b)=(self.bounds[p] as usize,self.bounds[p+1] as usize);
        if b==a{return Err(b);}
        let mut i=a+((r.suffix() as u128*(b-a) as u128)>>45) as usize;
        loop{
            let tag=self.tags[i];
            if tag==0{return Err(i);}
            if tag&SUFFIX==r.suffix(){return Ok(Row::unpack(p,tag,self.offsets[i]));}
            i+=1;if i==b{i=a;}
        }
    }
}
fn main(){
    for key in [1,0x5555555555555555,u64::MAX]{for off in [0,1u64<<32,(1u64<<46)-1]{
        for n in 1..=8{for avg in 0..=1{let r=Row{key,offset:off,actions:n,avg};let(t,o)=r.pack();
            assert_eq!(r,Row::unpack(r.part(),t,o));}}}}
    for path in std::env::args().skip(1){
        let mut f=BufReader::new(File::open(&path).unwrap());
        let mut header=[0;24];f.read_exact(&mut header).unwrap();assert_eq!(&header[..8],b"PLBP4\0\0\0");
        let n=u64::from_le_bytes(header[8..16].try_into().unwrap()) as usize;
        let s=u64::from_le_bytes(header[16..24].try_into().unwrap());
        let mut rows=Vec::with_capacity(n);
        for _ in 0..n{let mut b=[0;18];f.read_exact(&mut b).unwrap();
            rows.push(Row{key:u64::from_le_bytes(b[0..8].try_into().unwrap()),
                offset:u64::from_le_bytes(b[8..16].try_into().unwrap()), actions:b[16],avg:b[17]});}
        let index=Index::build(&rows);
        for &row in &rows{assert_eq!(index.position(row),Ok(row));}
        rows.sort_unstable_by_key(|r|r.key);
        let mut absent=0;
        for &r in &rows{let mut test=r;test.key^=0x9e3779b97f4a7c14;
            if rows.binary_search_by_key(&test.key,|x|x.key).is_err(){assert!(index.position(test).is_err());absent+=1;}}
        let allocated=index.bounds.capacity()*8+index.tags.capacity()*8+index.offsets.capacity()*4;
        let ideal=(rows.len()*100).div_ceil(65)*16;
        println!("{}\t{}\t{}\t{}\t{}\t{}",path,n,s,ideal,allocated,absent);
    }
}
