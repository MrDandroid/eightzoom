//! Experimental Windows OS boundary only; never changes policy bytes or lookup arithmetic.
use std::fs::{File,OpenOptions};
use std::io::{self,ErrorKind};
use std::os::windows::io::{AsRawHandle,FromRawHandle};
use std::os::windows::fs::OpenOptionsExt;
use std::path::Path;
use std::ffi::c_void;
use crate::compact::Advice;
type Handle=*mut c_void;
#[link(name="kernel32")]
extern "system" {
    fn CreateFileMappingW(file:Handle,security:*const c_void,protect:u32,high:u32,low:u32,name:*const u16)->Handle;
    fn MapViewOfFile(mapping:Handle,access:u32,high:u32,low:u32,len:usize)->*mut c_void;
    fn UnmapViewOfFile(view:*const c_void)->i32;
    fn CloseHandle(handle:Handle)->i32;
    fn ReOpenFile(file:Handle,access:u32,share:u32,flags:u32)->Handle;
}

pub struct Mmap {ptr:*const u8,len:usize,mapping:Handle,_file:File}
// Same contract as upstream: bytes are read-only and backing files remain immutable.
unsafe impl Send for Mmap {}
unsafe impl Sync for Mmap {}
impl Mmap {
    pub fn open(path:&Path)->io::Result<Self>{
        let file=OpenOptions::new().read(true).share_mode(1|4).open(path)?;
        let len=usize::try_from(file.metadata()?.len()).map_err(|_|io::Error::new(ErrorKind::InvalidInput,"file exceeds address width"))?;
        if len==0{return Ok(Self{ptr:std::ptr::NonNull::<u64>::dangling().as_ptr() as *const u8,len,mapping:std::ptr::null_mut(),_file:file});}
        // PAGE_READONLY, maximum size0 = current file length; FILE_MAP_READ.
        let mapping=unsafe{CreateFileMappingW(file.as_raw_handle(),std::ptr::null(),2,0,0,std::ptr::null())};
        if mapping.is_null(){return Err(io::Error::last_os_error());}
        let ptr=unsafe{MapViewOfFile(mapping,4,0,0,0)};
        if ptr.is_null(){let error=io::Error::last_os_error();unsafe{CloseHandle(mapping);}return Err(error);}
        Ok(Self{ptr:ptr as *const u8,len,mapping,_file:file})
    }
    pub fn bytes(&self)->&[u8]{unsafe{std::slice::from_raw_parts(self.ptr,self.len)}}
    pub fn len(&self)->usize{self.len}
    pub fn is_empty(&self)->bool{self.len==0}
    // No prefetch/cache-policy substitution is claimed by this pilot.
    pub fn advise(&self,_advice:Advice){}
    pub fn advise_range(&self,_off:usize,_len:usize,_advice:Advice){}
}
impl Drop for Mmap {fn drop(&mut self){if self.len!=0{unsafe{UnmapViewOfFile(self.ptr as *const c_void);CloseHandle(self.mapping);}}}}

/// ReOpenFile creates a distinct file object/cursor. DuplicateHandle/try_clone would share it.
/// Opening per operation prioritizes pread/pwrite semantics over exporter throughput.
fn independent(file:&File,write:bool)->io::Result<File>{
    let access=if write{0x4000_0000}else{0x8000_0000};
    let handle=unsafe{ReOpenFile(file.as_raw_handle(),access,1|2|4,0)};
    if handle as isize == -1{return Err(io::Error::last_os_error());}
    Ok(unsafe{File::from_raw_handle(handle)})
}
pub trait FileExt {
    fn read_exact_at(&self,buf:&mut[u8],offset:u64)->io::Result<()>;
    fn write_all_at(&self,buf:&[u8],offset:u64)->io::Result<()>;
}
impl FileExt for File {
    fn read_exact_at(&self,mut buf:&mut[u8],mut offset:u64)->io::Result<()>{
        use std::os::windows::fs::FileExt as Native;
        if buf.is_empty(){return Ok(());}
        let separate=independent(self,false)?;
        while !buf.is_empty(){match Native::seek_read(&separate,buf,offset){
            Ok(0)=>return Err(io::Error::new(ErrorKind::UnexpectedEof,"positional read reached EOF")),
            Ok(n)=>{offset=offset.checked_add(n as u64).ok_or_else(||io::Error::new(ErrorKind::InvalidInput,"offset overflow"))?;buf=&mut buf[n..];},
            Err(e) if e.kind()==ErrorKind::Interrupted=>{},Err(e)=>return Err(e),
        }}Ok(())
    }
    fn write_all_at(&self,mut buf:&[u8],mut offset:u64)->io::Result<()>{
        use std::os::windows::fs::FileExt as Native;
        if buf.is_empty(){return Ok(());}
        let separate=independent(self,true)?;
        while !buf.is_empty(){match Native::seek_write(&separate,buf,offset){
            Ok(0)=>return Err(io::Error::new(ErrorKind::WriteZero,"positional write made no progress")),
            Ok(n)=>{offset=offset.checked_add(n as u64).ok_or_else(||io::Error::new(ErrorKind::InvalidInput,"offset overflow"))?;buf=&buf[n..];},
            Err(e) if e.kind()==ErrorKind::Interrupted=>{},Err(e)=>return Err(e),
        }}Ok(())
    }
}

#[cfg(test)]mod runtime_tests {
    use super::*;
    use std::io::{Seek,SeekFrom,Write};
    fn path(name:&str)->std::path::PathBuf{std::env::temp_dir().join(format!("eightzoom-runtime-{}-{name}",std::process::id()))}
    #[test]fn read_write_offsets_do_not_change_original_cursor_and_threads_are_independent(){
        let p=path("io");let mut f=OpenOptions::new().read(true).write(true).create_new(true).open(&p).unwrap();
        f.write_all(&[0u8;4096]).unwrap();f.seek(SeekFrom::Start(117)).unwrap();
        std::thread::scope(|s|{for i in 0..8u64{let file=&f;s.spawn(move||{for _ in 0..100{
            file.write_all_at(&[i as u8;32],i*32).unwrap();let mut read=[0;32];file.read_exact_at(&mut read,i*32).unwrap();assert_eq!(read,[i as u8;32]);
        }});}});
        assert_eq!(f.stream_position().unwrap(),117);
        assert_eq!(f.read_exact_at(&mut[0;1],4096).unwrap_err().kind(),ErrorKind::UnexpectedEof);
        assert_eq!(f.stream_position().unwrap(),117);drop(f);std::fs::remove_file(p).unwrap();
    }
    #[test]fn mapping_alignment_lifetime_empty_and_errors(){
        let p=path("map");std::fs::write(&p,[7u8;8192]).unwrap();
        for _ in 0..100{let map=Mmap::open(&p).unwrap();assert_eq!((map.ptr as usize)%4096,0);assert_eq!(map.bytes(),&[7u8;8192]);}
        std::fs::remove_file(&p).unwrap();std::fs::write(&p,[]).unwrap();assert!(Mmap::open(&p).unwrap().is_empty());
        std::fs::remove_file(&p).unwrap();assert!(Mmap::open(&p).is_err());
    }
}
