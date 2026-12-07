// Independently counts the original PLBP4 signed cells without mapping the archive.
use std::{fs::File, io::{Read, Seek, SeekFrom}};
fn main() -> std::io::Result<()> {
    let mut f=File::open(std::env::args_os().nth(1).expect("PLBP4 input"))?;
    let mut header=[0u8;24]; f.read_exact(&mut header)?;
    assert_eq!(&header[..8],b"PLBP4\0\0\0");
    let rows=u64::from_le_bytes(header[8..16].try_into().unwrap());
    let mut left=u64::from_le_bytes(header[16..].try_into().unwrap());
    let start=24+18*rows; assert_eq!(f.metadata()?.len(),start+4*left);
    f.seek(SeekFrom::Start(start))?;
    let mut counts=[0u64;4]; let mut buf=vec![0u8;1<<22];
    while left>0 {
        let n=left.min((buf.len()/4) as u64) as usize;
        f.read_exact(&mut buf[..4*n])?;
        for bytes in buf[..4*n].chunks_exact(4) {
            let v=i32::from_le_bytes(bytes.try_into().unwrap());
            let group=if v==0 {0} else if i8::try_from(v).is_ok(){1} else if i16::try_from(v).is_ok(){2} else {3};
            counts[group]+=1;
        }
        left-=n as u64;
    }
    println!("{{\"rows\":{rows},\"zero_cells\":{},\"nonzero_i8\":{},\"nonzero_i16\":{},\"nonzero_i32\":{}}}",
             counts[0],counts[1],counts[2],counts[3]);
    Ok(())
}
