//! C ABI for the standalone, in-process benchmark. See hot_bench/v7_bench_abi.h.
use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Op {
    pub key: u64,
    pub tag: u64,
    pub action: u32,
    pub delta: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hit {
    pub offset: u64,
    pub actions: u32,
    pub with_avg: u32,
}
pub type Answer = Hit;

#[repr(C)]
pub struct Api {
    pub ctx: *const c_void,
    pub capacity: u64,
    pub lookup: unsafe extern "C" fn(*const c_void, u64, u64, *mut Hit) -> i32,
    pub entry: unsafe extern "C" fn(*const c_void, u64, *mut u64, *mut u64, *mut Hit) -> i32,
    pub add: unsafe extern "C" fn(*const c_void, u64, i32) -> i32,
    pub read_cell: unsafe extern "C" fn(*const c_void, u64, *mut i32) -> i32,
    pub cas: unsafe extern "C" fn(*const c_void, u64, *mut i32, i32) -> i32,
}

pub type RunFn = unsafe extern "C" fn(*const Api, *const Op, *mut Answer, usize) -> i32;
#[repr(C)]
pub struct Descriptor {
    pub abi: u32,
    pub size: u32,
    pub api_size: u32,
    pub op_size: u32,
    pub answer_size: u32,
    pub hit_size: u32,
    pub table_layout: u32,
    pub reserved: u32,
    pub name: [u8; 64],
    pub run: Option<RunFn>,
}
const _: () = {
    assert!(std::mem::size_of::<Descriptor>() == 104);
    assert!(std::mem::size_of::<Api>() == 56);
    assert!(std::mem::size_of::<Op>() == 24);
    assert!(std::mem::size_of::<Hit>() == 16);
};
