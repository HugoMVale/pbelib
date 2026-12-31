//! Functions supplied by the user, such as growth rates and aggregation frequencies.
//!
//! The library evaluates these functions for many values of the internal coordinate at once. This
//! allows functions from other languages, such as Python, to be called only once per evaluation.
//! A Rust closure for a single value is converted with [`Pointwise`], or with [`Invariant`] if it does
//! not depend on time or environment.
//!
//! All functions receive the time `t` and the vector `y` of environment variables (concentrations,
//! temperature, volume, ...).

use crate::error::Result;

/// Function `f(x, t, y)` of one internal coordinate.
///
/// # Examples
///
/// ```
/// use pbelib::function::{Pointwise, RateFunction};
///
/// // Growth rate proportional to a concentration
/// let growth = Pointwise(|x: f64, _t: f64, y: &[f64]| y[0] * x);
/// let mut out = [0.0; 2];
/// growth.evaluate(&[1.0, 2.0], 0.0, &[3.0], &mut out)?;
/// assert_eq!(out, [3.0, 6.0]);
/// # Ok::<(), pbelib::Error>(())
/// ```
pub trait RateFunction: Send + Sync {
    /// Evaluate the function for each value of `x`, and write the results to `out`, which has the
    /// same length.
    ///
    /// # Errors
    ///
    /// If the function fails. The error should be [`Error::Function`](crate::Error::Function).
    fn evaluate(&self, x: &[f64], t: f64, y: &[f64], out: &mut [f64]) -> Result<()>;

    /// Whether the function depends only on the internal coordinates, and not on `t` or `y`. Then it
    /// is evaluated only once, and its results are kept.
    fn is_invariant(&self) -> bool {
        false
    }
}

/// Function `f(x1, x2, t, y)` of two internal coordinates, for example the aggregation frequency of
/// two particles.
pub trait PairFunction: Send + Sync {
    /// Evaluate the function for each pair `(x1[i], x2[i])`, and write the results to `out`. The
    /// three arrays have the same length.
    ///
    /// # Errors
    ///
    /// If the function fails. The error should be [`Error::Function`](crate::Error::Function).
    fn evaluate(&self, x1: &[f64], x2: &[f64], t: f64, y: &[f64], out: &mut [f64]) -> Result<()>;

    /// Whether the function depends only on the internal coordinates, and not on `t` or `y`. Then it
    /// is evaluated only once, and its results are kept.
    fn is_invariant(&self) -> bool {
        false
    }
}

/// Closure for a single value, or a single pair of values, of the internal coordinate: `f(x, t, y)` or
/// `f(x1, x2, t, y)`.
#[derive(Clone, Copy, Debug)]
pub struct Pointwise<F>(pub F);

impl<F> RateFunction for Pointwise<F>
where
    F: Fn(f64, f64, &[f64]) -> f64 + Send + Sync,
{
    fn evaluate(&self, x: &[f64], t: f64, y: &[f64], out: &mut [f64]) -> Result<()> {
        for (out, &x) in out.iter_mut().zip(x) {
            *out = (self.0)(x, t, y);
        }
        Ok(())
    }
}

impl<F> PairFunction for Pointwise<F>
where
    F: Fn(f64, f64, f64, &[f64]) -> f64 + Send + Sync,
{
    fn evaluate(&self, x1: &[f64], x2: &[f64], t: f64, y: &[f64], out: &mut [f64]) -> Result<()> {
        for ((out, &x1), &x2) in out.iter_mut().zip(x1).zip(x2) {
            *out = (self.0)(x1, x2, t, y);
        }
        Ok(())
    }
}

/// Closure that depends only on the internal coordinate, and not on `t` or `y`: `f(x)` or `f(x1, x2)`.
#[derive(Clone, Copy, Debug)]
pub struct Invariant<F>(pub F);

impl<F> RateFunction for Invariant<F>
where
    F: Fn(f64) -> f64 + Send + Sync,
{
    fn evaluate(&self, x: &[f64], _: f64, _: &[f64], out: &mut [f64]) -> Result<()> {
        for (out, &x) in out.iter_mut().zip(x) {
            *out = (self.0)(x);
        }
        Ok(())
    }

    fn is_invariant(&self) -> bool {
        true
    }
}

impl<F> PairFunction for Invariant<F>
where
    F: Fn(f64, f64) -> f64 + Send + Sync,
{
    fn evaluate(&self, x1: &[f64], x2: &[f64], _: f64, _: &[f64], out: &mut [f64]) -> Result<()> {
        for ((out, &x1), &x2) in out.iter_mut().zip(x1).zip(x2) {
            *out = (self.0)(x1, x2);
        }
        Ok(())
    }

    fn is_invariant(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    struct Failing;

    impl RateFunction for Failing {
        fn evaluate(&self, _: &[f64], _: f64, _: &[f64], _: &mut [f64]) -> Result<()> {
            Err(Error::Function("boom".into()))
        }
    }

    #[test]
    fn pairs() {
        let f: Box<dyn PairFunction> =
            Box::new(Pointwise(|x1: f64, x2: f64, t: f64, y: &[f64]| {
                x1 + 10.0 * x2 + 100.0 * t + y[0]
            }));
        let mut out = [0.0; 2];
        f.evaluate(&[1.0, 2.0], &[3.0, 4.0], 5.0, &[0.5], &mut out)
            .unwrap();
        assert_eq!(out, [531.5, 542.5]);
    }

    #[test]
    fn invariant() {
        let f: Box<dyn RateFunction> = Box::new(Invariant(|x: f64| 2.0 * x));
        let mut out = [0.0; 2];
        f.evaluate(&[1.0, 2.0], f64::NAN, &[], &mut out).unwrap();
        assert_eq!(out, [2.0, 4.0]);
        assert!(f.is_invariant());
        assert!(!RateFunction::is_invariant(&Failing));
    }

    #[test]
    fn errors_are_kept() {
        let f: Box<dyn RateFunction> = Box::new(Failing);
        let error = f.evaluate(&[1.0], 0.0, &[], &mut [0.0]).unwrap_err();
        assert!(matches!(error, Error::Function(e) if e.to_string() == "boom"));
    }
}
