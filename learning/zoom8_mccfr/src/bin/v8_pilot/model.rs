// Row-major PyTorch Linear weights followed by biases, little-endian f32.
struct Model {
    weights: Vec<f32>,
    sz: BetSizing,
}
fn read_floats(path: &Path) -> Vec<f32> {
    let raw = fs::read(path).unwrap();
    assert_eq!(raw.len() % 4, 0);
    raw.chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
fn dense<const N: usize>(w: &mut &[f32], x: &[f32], relu: bool) -> [f32; N] {
    let (matrix, rest) = w.split_at(N * x.len());
    let (b, rest) = rest.split_at(N);
    *w = rest;
    std::array::from_fn(|i| {
        let row = &matrix[i * x.len()..(i + 1) * x.len()];
        let mut acc = [0.; 8];
        for (wa, xi) in row.chunks_exact(8).zip(x.chunks_exact(8)) {
            for j in 0..8 {
                acc[j] += wa[j] * xi[j];
            }
        }
        let z = b[i] + acc.iter().sum::<f32>();
        if relu {
            z.max(0.)
        } else {
            z
        }
    })
}
impl Model {
    fn load(out: &Path, sz: BetSizing) -> Self {
        let model = Self {
            weights: read_floats(&out.join("network.bin")),
            sz,
        };
        let checks = read_floats(&out.join("parity.bin"));
        assert_eq!(checks.len(), 128 * (D + 17));
        let mut max = 0.0_f32;
        for c in checks.chunks_exact(D + 17) {
            let (p, v) = model.forward(&c[..D], c[D] as usize);
            for (j, y) in p.into_iter().chain(v).enumerate() {
                assert!(y.is_finite());
                max = max.max((y - c[D + 1 + j]).abs());
            }
        }
        println!("max_abs_parity_error={max}");
        assert!(max < 0.001);
        model
    }
    fn forward(&self, x: &[f32], n: usize) -> ([f32; 8], [f32; 8]) {
        let mut w = self.weights.as_slice();
        let h = dense::<96>(&mut w, x, true);
        let h = dense::<64>(&mut w, &h, true);
        let y = dense::<16>(&mut w, &h, false);
        assert!(w.is_empty());
        let max = y[..n].iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut p = [0.; 8];
        let mut v = [0.; 8];
        for j in 0..n {
            p[j] = (y[j] - max).exp();
            v[j] = y[j + 8] * 100.;
        }
        (normalize(p, n).0, v)
    }
    fn predict(
        &self,
        s: &State,
        _: &Deal,
        m: &ActionList,
        path: &[usize],
        cfg: &GameConfig,
        bucket: u32,
    ) -> ([f32; 8], [f32; 8]) {
        self.forward(&features(s, m, path, cfg, &self.sz, bucket), m.len())
    }
}
#[cfg(test)]
mod pilot_tests {
    use super::*;
    #[test]
    fn independent_of_unobserved_cards() {
        let cfg = GameConfig::default();
        let sz = BetSizing::formal_v5();
        let mut d = Deal::random(&mut Rng::new(780));
        let path = [0, 0, 0, 0, 0, 0, 1, 0];
        let observe = |d: &Deal| {
            let mut s = State::from_deal(&cfg, d);
            let mut m = ActionList::new();
            for &j in &path {
                abstract_actions(&s, &sz, &mut m);
                s.apply(m.get(j));
            }
            abstract_actions(&s, &sz, &mut m);
            assert_eq!(s.street().idx(), 1);
            assert_eq!(s.to_act(), Some(1));
            features(&s, &m, &path, &cfg, &sz, 47)
        };
        let a = observe(&d);
        d.deck.swap(4, 19);
        d.holes[2][0] = d.deck[4];
        d.board[3] = d.deck[19];
        assert_eq!(a, observe(&d));
    }
    #[test]
    fn zero_regret_fallback_distinct_from_real_policy() {
        assert_eq!(
            normalize([0.; 8], 2),
            ([0.5, 0.5, 0., 0., 0., 0., 0., 0.], false)
        );
        assert_eq!(
            normalize([0., 1., 0., 0., 0., 0., 0., 0.], 2),
            ([0., 1., 0., 0., 0., 0., 0., 0.], true)
        );
    }
}
