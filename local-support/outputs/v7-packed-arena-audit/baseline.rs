use std::sync::atomic::{AtomicI32,Ordering::SeqCst};
struct PackedArena(Vec<AtomicI32>);
impl PackedArena {
 fn new(c:usize)->Self{Self((0..c).map(|_|AtomicI32::new(0)).collect())}
 fn load(&self,i:usize)->i32{self.0[i].load(SeqCst)}
 fn store(&self,i:usize,v:i32){self.0[i].store(v,SeqCst)}
 fn fetch_add(&self,i:usize,v:i32)->i32{self.0[i].fetch_add(v,SeqCst)}
 fn compare_exchange_weak(&self,i:usize,v:i32,n:i32)->Result<i32,i32>{self.0[i].compare_exchange_weak(v,n,SeqCst,SeqCst)}
 fn allocated_bytes(&self)->usize{self.0.capacity()*4}
}
#[cfg(test)]
mod tests {
    use super::PackedArena;
    use std::sync::Barrier;

    #[test]
    fn sparse_capacity_and_interleaved_signed_width_changes() {
        let arena = PackedArena::new(1_000_000);
        assert!(arena.allocated_bytes() < 16_384, "empty capacity should occupy only its directory");
        let mut expected = vec![0; 1025];
        let boundary = [0, -1, 127, 128, -128, -129, 32767, -32768, -32769,
                        32768, i32::MIN, i32::MAX, 3];
        for round in 0..boundary.len() {
            for j in 0..expected.len() {
                let i = j * 439 % 1025;
                let value = boundary[(i + round) % boundary.len()];
                arena.store(i, value);
                expected[i] = value;
            }
            for (i, &v) in expected.iter().enumerate() {
                assert_eq!(arena.load(i), v, "round {round} cell {i}");
            }
        }
        arena.store(999_999, -130);
        assert_eq!(arena.load(999_999), -130);
        assert_eq!(arena.load(999_998), 0);
    }

    #[test]
    fn twenty_writers_promote_and_update_without_lost_values() {
        let arena = PackedArena::new(1024);
        arena.store(62, 32_760);
        arena.store(65, i32::MAX);
        let start = Barrier::new(20);
        std::thread::scope(|s| {
            for writer in 0..20 {
                let arena=&arena; let start=&start;
                s.spawn(move || {
                    start.wait();
                    for step in 0..500 {
                        arena.fetch_add(62, 1);
                        let mut old=arena.load(64);
                        loop {
                            match arena.compare_exchange_weak(64, old, old-4) {
                                Ok(_) => break,
                                Err(actual) => old=actual,
                            }
                        }
                        let adjacent = if step%2==0 { i32::MIN } else { writer+32_768 };
                        arena.store(writer as usize + 66, adjacent);
                    }
                });
            }
        });
        assert_eq!(arena.load(62), 42_760);
        assert_eq!(arena.load(64), -40_000);
        for i in 0..20 { assert_eq!(arena.load(66+i),i as i32+32_768); }
        assert_eq!(arena.fetch_add(65,1),i32::MAX);
        assert_eq!(arena.load(65),i32::MIN);
        assert_eq!(arena.compare_exchange_weak(65,0,7),Err(i32::MIN));
    }
}

