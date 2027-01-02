//! Functions shared by the tests.

#![allow(dead_code)] // Not all tests use all functions

use pbelib::Grid1;

/// Pseudo-random numbers in [0, 1), always the same (`SplitMix64`).
pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// Irregular grid between `xmin` and 100, where the largest cell can be 1000 times the smallest.
    pub fn grid(&mut self, xmin: f64, ncells: usize) -> Grid1 {
        let widths: Vec<f64> = (0..ncells).map(|_| 1e3_f64.powf(self.next())).collect();
        let total: f64 = widths.iter().sum();
        let mut edges = vec![xmin];
        let mut sum = 0.0;
        for width in widths {
            sum += width;
            edges.push(xmin + (100.0 - xmin) * sum / total);
        }
        Grid1::from_edges(edges).unwrap()
    }

    /// Distribution with random values, and some empty cells.
    pub fn distribution(&mut self, ncells: usize) -> Vec<f64> {
        (0..ncells)
            .map(|_| (self.next() - 0.2).max(0.0) * 1e6)
            .collect()
    }
}

/// Integrate `du/dt = f(u)` from 0 to `tend` with the classical Runge-Kutta method.
pub fn integrate(
    u: Vec<f64>,
    tend: f64,
    nsteps: usize,
    mut f: impl FnMut(&[f64]) -> Vec<f64>,
) -> Vec<f64> {
    integrate_in_time(u, tend, nsteps, |_, u| f(u))
}

/// The same for `du/dt = f(t, u)`.
pub fn integrate_in_time(
    mut u: Vec<f64>,
    tend: f64,
    nsteps: usize,
    mut f: impl FnMut(f64, &[f64]) -> Vec<f64>,
) -> Vec<f64> {
    let h = tend / nsteps as f64;
    let shifted = |u: &[f64], k: &[f64], h: f64| -> Vec<f64> {
        u.iter().zip(k).map(|(u, k)| u + h * k).collect()
    };
    for step in 0..nsteps {
        let t = step as f64 * h;
        let k1 = f(t, &u);
        let k2 = f(t + h / 2.0, &shifted(&u, &k1, h / 2.0));
        let k3 = f(t + h / 2.0, &shifted(&u, &k2, h / 2.0));
        let k4 = f(t + h, &shifted(&u, &k3, h));
        for (i, u) in u.iter_mut().enumerate() {
            *u += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    u
}

#[track_caller]
pub fn assert_close(actual: f64, expected: f64, rtol: f64) {
    assert!(
        (actual - expected).abs() <= rtol * expected.abs(),
        "{actual} != {expected} (relative difference {:.1e})",
        actual / expected - 1.0
    );
}

/// The tolerance is relative to the largest expected value.
#[track_caller]
pub fn assert_all_close(actual: &[f64], expected: &[f64], rtol: f64) {
    assert_eq!(actual.len(), expected.len());
    let largest = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= rtol * largest, "{i}: {a} != {e}");
    }
}

/// Solve `a x = b` by Gaussian elimination with partial pivoting; `a` is stored by rows.
pub fn solve_linear(mut a: Vec<f64>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for k in 0..n {
        let pivot = (k..n)
            .max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))
            .unwrap();
        for j in 0..n {
            a.swap(k * n + j, pivot * n + j);
        }
        b.swap(k, pivot);
        for i in k + 1..n {
            let factor = a[i * n + k] / a[k * n + k];
            for j in k..n {
                a[i * n + j] -= factor * a[k * n + j];
            }
            b[i] -= factor * b[k];
        }
    }
    for k in (0..n).rev() {
        let sum: f64 = (k + 1..n).map(|j| a[k * n + j] * b[j]).sum();
        b[k] = (b[k] - sum) / a[k * n + k];
    }
    b
}
