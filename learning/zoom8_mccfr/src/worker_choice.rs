//! Only time real, complete compute batches. No iteration is repeated for timing.
//! Statistics, discounting, capacity guards and snapshots stay at the old barriers.
use std::sync::Mutex;
use std::time::Instant;

const HOLD: usize = 256;

#[derive(Default)]
struct Choice {
    prefer_single: bool,
    pairs: usize,
    pending: Vec<(u64, bool, u128)>,
    nanos: [u128; 2],
    hold: usize,
}

impl Choice {
    fn single(&self, work: Option<u64>) -> bool {
        let Some(work) = work else { return self.prefer_single };
        if self.hold != 0 { return self.prefer_single; }
        if let Some(&(_, first, _)) = self.pending.iter().find(|x| x.0 == work) {
            return !first;
        }
        // Rotate the first pool in each pair. Never compare batches with
        // different numbers of scheduled supplementary traversals.
        (self.pairs + self.pending.len()) % 2 == 0
    }

    fn record(&mut self, work: u64, single: bool, elapsed: u128) {
        if self.hold != 0 {
            self.hold -= 1;
            return;
        }
        let Some(i) = self.pending.iter().position(|x| x.0 == work) else {
            self.pending.push((work, single, elapsed));
            return;
        };
        let (_, first, other) = self.pending.swap_remove(i);
        if first == single { return; }
        self.nanos[first as usize] += other;
        self.nanos[single as usize] += elapsed;
        self.pairs += 1;
        if self.pairs == 4 {
            let [both, one] = self.nanos;
            if one * 100 < both * 95 { self.prefer_single = true; }
            if both * 100 < one * 95 { self.prefer_single = false; }
            eprintln!("V7 worker timing ns one={one} both={both} prefer_one={}", self.prefer_single);
            self.hold = HOLD;
            self.pairs = 0;
            self.pending.clear();
            self.nanos = [0; 2];
        }
    }
}

pub(crate) struct Adaptive {
    local: rayon::ThreadPool,
    policy: Mutex<Choice>,
    last: std::sync::atomic::AtomicUsize,
}

impl Adaptive {
    pub(crate) fn new(local: rayon::ThreadPool) -> Self {
        Self { local, policy: Mutex::default(), last: Default::default() }
    }

    pub(crate) fn workers(&self) -> usize {
        self.last.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn restart_comparison(&mut self) {
        *self.policy.get_mut().unwrap() = Choice::default();
    }

    pub(crate) fn run<T: Send>(&self, work: Option<u64>, compute: impl FnOnce() -> T + Send) -> T {
        let single = self.policy.lock().unwrap().single(work);
        let active = if single { self.local.current_num_threads() } else { rayon::current_num_threads() };
        self.last.store(active, std::sync::atomic::Ordering::Relaxed);
        let start = Instant::now();
        let value = if single { self.local.install(compute) } else { compute() };
        if let Some(n) = work { self.policy.lock().unwrap().record(n, single, start.elapsed().as_nanos()); }
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_batches_only_switch_with_a_margin_and_revisit_both_pools() {
        let mut p = Choice::default();
        let mut single = 0;
        for _ in 0..8 {
            single += usize::from(p.single(Some(0)));
            p.record(0, p.single(Some(0)), if p.single(Some(0)) { 90 } else { 100 });
        }
        assert_eq!(single, 4);
        assert!(p.single(Some(0)));
        for _ in 0..HOLD { assert!(p.single(Some(0))); p.record(0, p.single(Some(0)), 1); }
        for _ in 0..8 { p.record(0, p.single(Some(0)), if p.single(Some(0)) { 101 } else { 100 }); }
        assert!(p.single(Some(0)), "small differences must not cause oscillation");
        for _ in 0..HOLD { p.record(0, p.single(Some(0)), 1); }
        for _ in 0..8 { p.record(0, p.single(Some(0)), if p.single(Some(0)) { 145 } else { 100 }); }
        assert!(!p.single(Some(0)));
    }

    #[test]
    fn partial_batches_use_incumbent_and_unequal_costs_are_never_paired() {
        let mut p = Choice::default();
        assert!(!p.single(None));
        for n in [6, 7, 7, 6, 6, 7, 6, 7] {
            p.record(n, p.single(Some(n)), if n == 6 { 80 } else { 120 });
        }
        assert_eq!(p.hold, HOLD);
        assert!(!p.single(None));
    }

    #[test]
    fn timings_never_replay_work_or_swallow_results() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        let adaptive = Adaptive::new(pool);
        let mut seen = Vec::new();
        for n in 0..13 {
            assert_eq!(adaptive.run((n != 3).then_some(0), || { seen.push(n); n }), n);
        }
        assert_eq!(seen, (0..13).collect::<Vec<_>>());
        assert_eq!(adaptive.policy.lock().unwrap().hold, HOLD - 4);
    }
}
