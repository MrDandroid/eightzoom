//! Allocation gate, not a prediction of total peak training memory.
pub fn required_bytes(slots: usize) -> Result<u64, String> {
    let n=u64::try_from(slots).map_err(|_| "scale memory preflight overflow")?;
    let index=(n/2).checked_mul(10).ok_or("scale memory preflight overflow")?/7;
    let store=index.checked_mul(16).and_then(|v|n.checked_mul(4).and_then(|a|v.checked_add(a)))
        .ok_or("scale memory preflight overflow")?;
    store.checked_mul(2).and_then(|v|v.checked_add(4*1024u64.pow(3)))
        .ok_or_else(||"scale memory preflight overflow".into())
}
pub fn check(slots: usize, available: u64) -> Result<(), String> {
    let required=required_bytes(slots)?;
    if required>available { return Err(format!("scale memory preflight: need at least {required} available bytes for two Stores plus4GiB reserve, found {available}")); }
    Ok(())
}
#[cfg(windows)]
pub fn available_bytes() -> Result<u64,String> {
    #[repr(C)]
    struct MemoryStatus { length:u32, load:u32, total:u64, available:u64,
        total_page:u64, available_page:u64, total_virtual:u64, available_virtual:u64, extended:u64 }
    #[link(name="kernel32")]
    unsafe extern "system" { fn GlobalMemoryStatusEx(status:*mut MemoryStatus)->i32; }
    let mut status=MemoryStatus {length:std::mem::size_of::<MemoryStatus>() as u32,load:0,total:0,available:0,
        total_page:0,available_page:0,total_virtual:0,available_virtual:0,extended:0};
    if unsafe {GlobalMemoryStatusEx(&mut status)}==0 {return Err("scale memory preflight: cannot read host memory".into());}
    Ok(status.available)
}
#[cfg(not(windows))]
pub fn available_bytes() -> Result<u64,String> {
    let text=std::fs::read_to_string("/proc/meminfo").map_err(|e|format!("scale memory preflight: {e}"))?;
    let value=text.lines().find_map(|l| l.strip_prefix("MemAvailable:").and_then(|v|v.split_whitespace().next()))
        .ok_or("scale memory preflight: MemAvailable missing")?;
    value.parse::<u64>().map(|v|v*1024).map_err(|e|e.to_string())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn exact_store_geometry_and_reserve_gate() {
        assert_eq!(required_bytes(1<<24).unwrap(),2*(((1u64<<23)*10/7)*16+(1u64<<24)*4)+4*1024u64.pow(3));
        let n=required_bytes(1<<24).unwrap();
        assert!(check(1<<24,n).is_ok());assert!(check(1<<24,n-1).is_err());
        assert!(check(1usize<<34,32*1024u64.pow(3)).is_err());
    }
}
