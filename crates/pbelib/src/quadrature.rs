//! Numerical integration.

use std::f64::consts::PI;

/// Gauss-Legendre quadrature, exact for polynomials of degree up to `2n - 1`.
#[derive(Clone, Debug)]
pub(crate) struct GaussLegendre {
    /// Nodes and weights for the interval [-1, 1].
    points: Vec<(f64, f64)>,
}

impl GaussLegendre {
    /// Create a rule with `n` points.
    pub(crate) fn new(n: usize) -> Self {
        let points = (0..n)
            .map(|i| {
                // Newton's method for the roots of the Legendre polynomial; it converges to rounding
                // from this starting point in a few iterations
                let mut x = -(PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
                for _ in 0..10 {
                    let (p, dp) = legendre(n, x);
                    x -= p / dp;
                }
                let (_, dp) = legendre(n, x);
                (x, 2.0 / ((1.0 - x * x) * dp * dp))
            })
            .collect();
        Self { points }
    }

    /// Nodes and weights for the interval `[a, b]`. The limits are never nodes.
    pub(crate) fn points(&self, a: f64, b: f64) -> impl Iterator<Item = (f64, f64)> + '_ {
        let half = (b - a) / 2.0;
        self.points
            .iter()
            .map(move |(x, w)| (a + half * (1.0 + x), half * w))
    }

    /// Integral of a function between `a` and `b`.
    pub(crate) fn integrate(&self, a: f64, b: f64, mut f: impl FnMut(f64) -> f64) -> f64 {
        self.points(a, b).map(|(x, w)| w * f(x)).sum()
    }
}

/// Legendre polynomial of degree `n >= 1` and its derivative, for `|x| < 1`.
fn legendre(n: usize, x: f64) -> (f64, f64) {
    let (mut previous, mut p) = (1.0, x);
    for k in 2..=n {
        let k = k as f64;
        (previous, p) = (p, ((2.0 * k - 1.0) * x * p - (k - 1.0) * previous) / k);
    }
    (p, n as f64 * (x * p - previous) / (x * x - 1.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_for_polynomials() {
        for n in 1..=16 {
            let rule = GaussLegendre::new(n);
            for degree in 0..i32::try_from(2 * n).unwrap() {
                let (a, b) = (0.5_f64, 2.0_f64);
                let exact = (b.powi(degree + 1) - a.powi(degree + 1)) / f64::from(degree + 1);
                let result = rule.integrate(a, b, |x| x.powi(degree));
                assert!(
                    (result / exact - 1.0).abs() < 1e-13,
                    "{n} points, degree {degree}"
                );
            }
        }
    }
}
