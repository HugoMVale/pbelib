//! Common functions of the internal coordinate.
//!
//! None of these functions depends on time or environment. If a coefficient does, for example through
//! the temperature, write a closure.

use crate::function::{Function, Invariant};

/// Constant aggregation frequency, `a(x, xp) = a0`.
#[must_use]
pub fn constant(a0: f64) -> impl Function<2> + 'static {
    Invariant(move |_: f64, _: f64| a0)
}

/// Sum aggregation frequency, `a(x, xp) = a1 (x + xp)`.
#[must_use]
pub fn sum(a1: f64) -> impl Function<2> + 'static {
    Invariant(move |x: f64, xp: f64| a1 * (x + xp))
}

/// Product aggregation frequency, `a(x, xp) = a2 x xp`.
///
/// With this frequency, a particle of infinite size appears after a finite time (gelation). From then
/// on, mass leaves any finite grid.
#[must_use]
pub fn product(a2: f64) -> impl Function<2> + 'static {
    Invariant(move |x: f64, xp: f64| a2 * x * xp)
}

/// Aggregation frequency for Brownian motion in the continuum regime, where `x` is the volume:
///
/// ```text
/// a(x, xp) = a0 (x^(1/3) + xp^(1/3)) (x^(-1/3) + xp^(-1/3))
/// ```
///
/// For particles in a fluid of viscosity `mu`, `a0 = 2 k T / (3 mu)`.
#[must_use]
pub fn brownian(a0: f64) -> impl Function<2> + 'static {
    Invariant(move |x: f64, xp: f64| {
        let (r1, r2) = (x.cbrt(), xp.cbrt());
        a0 * (r1 + r2) * (1.0 / r1 + 1.0 / r2)
    })
}

/// Aggregation frequency for shear flow, where `x` is the volume:
///
/// ```text
/// a(x, xp) = a1 (x^(1/3) + xp^(1/3))^3
/// ```
///
/// For laminar flow with shear rate `G`, `a1 = G / pi`.
#[must_use]
pub fn shear(a1: f64) -> impl Function<2> + 'static {
    Invariant(move |x: f64, xp: f64| a1 * (x.cbrt() + xp.cbrt()).powi(3))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        fn value(f: &impl Function<2>, x: f64, xp: f64) -> f64 {
            assert!(f.is_invariant());
            let mut out = [0.0];
            f.evaluate([&[x], &[xp]], 0.0, &[], &mut out).unwrap();
            out[0]
        }
        for (x, xp) in [(8.0, 27.0), (27.0, 8.0)] {
            assert!((value(&constant(2.0), x, xp) - 2.0).abs() < 1e-12);
            assert!((value(&sum(2.0), x, xp) - 70.0).abs() < 1e-12);
            assert!((value(&product(2.0), x, xp) - 432.0).abs() < 1e-12);
            assert!((value(&brownian(6.0), x, xp) - 25.0).abs() < 1e-12);
            assert!((value(&shear(2.0), x, xp) - 250.0).abs() < 1e-12);
        }
    }
}
