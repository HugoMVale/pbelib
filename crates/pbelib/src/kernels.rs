//! Common functions of the internal coordinates.
//!
//! None of these functions depends on time or environment. If a coefficient does, for example through
//! the temperature, write a closure.

use crate::error::Result;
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

/// Aggregation frequency for two internal coordinates, from one for a single coordinate: it is applied to
/// the total amounts, `a(x1 + x2, xp1 + xp2)`.
///
/// Use it if the coordinates are the masses or the volumes of two components, and the frequency does not
/// depend on the composition.
///
/// # Examples
///
/// ```
/// use pbelib::{kernels, terms::Aggregation2};
///
/// let aggregation = Aggregation2::from_kernel(kernels::total(kernels::brownian(1.0)));
/// ```
#[must_use]
pub fn total(kernel: impl Function<2> + 'static) -> impl Function<4> + 'static {
    Total(kernel)
}

struct Total<F>(F);

impl<F: Function<2>> Function<4> for Total<F> {
    fn evaluate(&self, x: [&[f64]; 4], t: f64, y: &[f64], out: &mut [f64]) -> Result<()> {
        let sum =
            |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a + b).collect() };
        let [x1, x2, xp1, xp2] = x;
        self.0.evaluate([&sum(x1, x2), &sum(xp1, xp2)], t, y, out)
    }

    fn is_invariant(&self) -> bool {
        self.0.is_invariant()
    }
}

/// Multiply an aggregation frequency by the probability that two particles stick together, which depends
/// on their compositions
/// ([Vale & McKenna, 2005](https://doi.org/10.1021/ie050179s), eq. 15):
///
/// ```text
/// e = e11 f1 f1' + e12 (f1 f2' + f2 f1') + e22 f2 f2'
/// ```
///
/// Here, `f1 = x1 / (x1 + x2)` and `f2 = x2 / (x1 + x2)` are the fractions of both components in a particle.
/// The `probabilities` are `[e11, e12, e22]`, where `eij` is that for pure particles of `i` and `j`.
///
/// # Examples
///
/// ```
/// use pbelib::{kernels, terms::Aggregation2};
///
/// // Case study 3 of Vale and McKenna
/// let kernel = kernels::sticking(kernels::total(kernels::brownian(1.0)), [0.8, 0.6, 0.1]);
/// let aggregation = Aggregation2::from_kernel(kernel);
/// ```
#[must_use]
pub fn sticking(
    kernel: impl Function<4> + 'static,
    probabilities: [f64; 3],
) -> impl Function<4> + 'static {
    Sticking(kernel, probabilities)
}

struct Sticking<F>(F, [f64; 3]);

impl<F: Function<4>> Function<4> for Sticking<F> {
    fn evaluate(&self, x: [&[f64]; 4], t: f64, y: &[f64], out: &mut [f64]) -> Result<()> {
        self.0.evaluate(x, t, y, out)?;
        let [e11, e12, e22] = self.1;
        for (i, out) in out.iter_mut().enumerate() {
            let [x1, x2, xp1, xp2] = x.map(|x| x[i]);
            let (f1, f2) = (x1 / (x1 + x2), x2 / (x1 + x2));
            let (fp1, fp2) = (xp1 / (xp1 + xp2), xp2 / (xp1 + xp2));
            *out *= e11 * f1 * fp1 + e12 * (f1 * fp2 + f2 * fp1) + e22 * f2 * fp2;
        }
        Ok(())
    }

    fn is_invariant(&self) -> bool {
        self.0.is_invariant()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::Pointwise;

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
    #[test]
    fn two_coordinates() {
        fn value(f: &impl Function<4>, x: [f64; 4]) -> f64 {
            let mut out = [0.0];
            f.evaluate(
                x.each_ref().map(std::slice::from_ref),
                2.0,
                &[3.0],
                &mut out,
            )
            .unwrap();
            out[0]
        }
        let digits = total(Invariant(|x: f64, xp: f64| x + 100.0 * xp));
        assert!((value(&digits, [1.0, 2.0, 3.0, 4.0]) - 703.0).abs() < 1e-12);
        assert!(digits.is_invariant());
        // The time and the environment are given to the function
        let kernel = || total(Pointwise(|_, _, t: f64, y: &[f64]| t * y[0]));
        assert!((value(&kernel(), [1.0; 4]) - 6.0).abs() < 1e-12);
        assert!(!kernel().is_invariant());

        let probability = [0.8, 0.6, 0.1];
        for (x, e) in [
            ([2.0, 0.0, 3.0, 0.0], 0.8),
            ([2.0, 0.0, 0.0, 3.0], 0.6),
            ([0.0, 2.0, 3.0, 0.0], 0.6),
            ([0.0, 2.0, 0.0, 3.0], 0.1),
            // Fractions 1/4 and 1/2 of the first component
            (
                [1.0, 3.0, 2.0, 2.0],
                0.8 / 8.0 + 0.6 / 2.0 + 0.1 * 3.0 / 8.0,
            ),
        ] {
            let kernel = sticking(kernel(), probability);
            assert!((value(&kernel, x) - 6.0 * e).abs() < 1e-12, "{x:?}");
            assert!(!kernel.is_invariant());
        }
        assert!(sticking(digits, probability).is_invariant());
    }
}
