//! Common functions of the internal coordinate.
//!
//! None of these functions depends on time or environment. If a coefficient does, for example through
//! the temperature, write a closure.

use crate::function::{Invariant, PairFunction};

/// Constant aggregation frequency, `a(x1, x2) = a0`.
#[must_use]
pub fn constant(a0: f64) -> impl PairFunction + 'static {
    Invariant(move |_: f64, _: f64| a0)
}

/// Sum aggregation frequency, `a(x1, x2) = a1 (x1 + x2)`.
#[must_use]
pub fn sum(a1: f64) -> impl PairFunction + 'static {
    Invariant(move |x1: f64, x2: f64| a1 * (x1 + x2))
}

/// Product aggregation frequency, `a(x1, x2) = a2 x1 x2`.
///
/// With this frequency, a particle of infinite size appears after a finite time (gelation). From then
/// on, mass leaves any finite grid.
#[must_use]
pub fn product(a2: f64) -> impl PairFunction + 'static {
    Invariant(move |x1: f64, x2: f64| a2 * x1 * x2)
}

/// Aggregation frequency for Brownian motion in the continuum regime, where `x` is the volume:
///
/// ```text
/// a(x1, x2) = a0 (x1^(1/3) + x2^(1/3)) (x1^(-1/3) + x2^(-1/3))
/// ```
///
/// For particles in a fluid of viscosity `mu`, `a0 = 2 k T / (3 mu)`.
#[must_use]
pub fn brownian(a0: f64) -> impl PairFunction + 'static {
    Invariant(move |x1: f64, x2: f64| {
        let (r1, r2) = (x1.cbrt(), x2.cbrt());
        a0 * (r1 + r2) * (1.0 / r1 + 1.0 / r2)
    })
}

/// Aggregation frequency for shear flow, where `x` is the volume:
///
/// ```text
/// a(x1, x2) = a1 (x1^(1/3) + x2^(1/3))^3
/// ```
///
/// For laminar flow with shear rate `G`, `a1 = G / pi`.
#[must_use]
pub fn shear(a1: f64) -> impl PairFunction + 'static {
    Invariant(move |x1: f64, x2: f64| a1 * (x1.cbrt() + x2.cbrt()).powi(3))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        fn value(f: &impl PairFunction, x1: f64, x2: f64) -> f64 {
            assert!(f.is_invariant());
            let mut out = [0.0];
            f.evaluate(&[x1], &[x2], 0.0, &[], &mut out).unwrap();
            out[0]
        }
        for (x1, x2) in [(8.0, 27.0), (27.0, 8.0)] {
            assert!((value(&constant(2.0), x1, x2) - 2.0).abs() < 1e-12);
            assert!((value(&sum(2.0), x1, x2) - 70.0).abs() < 1e-12);
            assert!((value(&product(2.0), x1, x2) - 432.0).abs() < 1e-12);
            assert!((value(&brownian(6.0), x1, x2) - 25.0).abs() < 1e-12);
            assert!((value(&shear(2.0), x1, x2) - 250.0).abs() < 1e-12);
        }
    }
}
