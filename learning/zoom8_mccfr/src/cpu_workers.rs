//! Read-only CPU estimate; never changes process or worker affinity. Full primary
//! masks cannot prove absence of whole-group pins, job or CPU-set restrictions.
pub fn group_limit(estimate:usize,total:usize,process:usize,system:usize,groups:u16,modern:bool)->usize {
    if modern&&groups>1&&process==system&&system!=0{return total.max(1);}
    let pinned=if process==0{estimate}else{process.count_ones()as usize};
    estimate.min(total).min(pinned).max(1)
}
pub fn available()->Result<usize,String>{
    let estimate=std::thread::available_parallelism().map_err(|e|e.to_string())?.get();
    #[cfg(windows)] {return windows_count(estimate);}
    #[cfg(not(windows))] {Ok(estimate)}
}
#[cfg(windows)]
fn windows_count(estimate:usize)->Result<usize,String>{
    #[repr(C)] struct Version{size:u32,major:u32,minor:u32,build:u32,platform:u32,service:[u16;128]}
    #[link(name="kernel32")] unsafe extern "system" {
        fn GetCurrentProcess()->isize;
        fn GetActiveProcessorCount(group:u16)->u32;
        fn GetActiveProcessorGroupCount()->u16;
        fn GetProcessAffinityMask(process:isize,mask:*mut usize,system:*mut usize)->i32;
    }
    #[link(name="ntdll")] unsafe extern "system" {fn RtlGetVersion(version:*mut Version)->i32;}
    let mut v=Version{size:std::mem::size_of::<Version>()as u32,major:0,minor:0,build:0,platform:0,service:[0;128]};
    let(mut p,mut s)=(0,0);
    // Query only. Before Win11/Server2022, default affinity is one group.
    unsafe{
        let total=GetActiveProcessorCount(0xffff)as usize;
        let groups=GetActiveProcessorGroupCount();
        if total==0||groups==0||GetProcessAffinityMask(GetCurrentProcess(),&mut p,&mut s)==0 {
            return Ok(estimate); // Conservative, no unverified group override.
        }
        let modern=RtlGetVersion(&mut v)>=0&&v.build>=20348;
        Ok(group_limit(estimate,total,p,s,groups,modern))
    }
}
#[cfg(test)] mod tests {
    use super::*;
    #[test]fn modern_default_spans_groups_but_explicit_subset_is_respected(){
        assert_eq!(group_limit(64,80,usize::MAX,usize::MAX,2,true),80);
        assert_eq!(group_limit(64,80,0xffff_ffff,usize::MAX,2,true),32);
        assert_eq!(group_limit(64,80,usize::MAX,usize::MAX,2,false),64);
        for n in [1,5,10,20,40,80]{assert_eq!(group_limit(n,n,0,0,1,true),n);}
    }
    #[test]fn host_cpu_count_is_nonzero(){assert!(available().unwrap()>0);}
}
