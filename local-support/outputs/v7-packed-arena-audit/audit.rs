#[path="E:/eightzoom/worktrees/v7-full-betting-history/learning/zoom8_mccfr/src/packed_arena.rs"]
mod packed_arena;
use packed_arena::PackedArena;
use std::{fs,env};
fn main(){
 for path in env::args().skip(1){
  let file=fs::read(&path).unwrap();assert_eq!(&file[..8],b"PLBP4\0\0\0");
  let n=u64::from_le_bytes(file[8..16].try_into().unwrap()) as usize;
  let count=u64::from_le_bytes(file[16..24].try_into().unwrap()) as usize;
  let data=&file[24+n*18..];assert_eq!(data.len(),count*4);
  let arena=PackedArena::new(count);
  std::thread::scope(|scope|{
    for (j,part) in data.chunks(count.div_ceil(20)*4).enumerate(){let arena=&arena;
      scope.spawn(move||for (i,bs) in part.chunks_exact(4).enumerate(){
        arena.store(j*count.div_ceil(20)+i,i32::from_le_bytes(bs.try_into().unwrap()));
      });
    }
  });
  let bytes=arena.allocated_bytes();
  for (i,bs) in data.chunks_exact(4).enumerate(){
     assert_eq!(arena.load(i),i32::from_le_bytes(bs.try_into().unwrap()));
  }
  println!("{}\t{}\t{}\t{}\t{:.6}",path,count,data.len(),bytes,1.-bytes as f64/data.len() as f64);
 }
}
