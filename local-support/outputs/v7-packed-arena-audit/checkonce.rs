use std::sync::OnceLock;
fn main() {
 let l: OnceLock<u32>=OnceLock::new();
 let _k:Result<_,usize>=l.get_or_try_init(|| Ok(1));
}
