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

/// Function of `N` values of the internal coordinates, the time `t`, and the environment `y`.
///
/// | `N` | One internal coordinate | Two internal coordinates |
/// |:--|:--|:--|
/// | 1 | rates and frequencies, `f(x, t, y)` | |
/// | 2 | functions of two particles, `f(x, x', t, y)` | rates and frequencies, `f(x1, x2, t, y)` |
/// | 4 | | functions of two particles, `f(x1, x2, x1', x2', t, y)` |
///
/// # Examples
///
/// ```
/// use pbelib::function::{Function, Pointwise};
///
/// // Growth rate proportional to a concentration
/// let growth = Pointwise(|x: f64, _t: f64, y: &[f64]| y[0] * x);
/// let mut out = [0.0; 2];
/// growth.evaluate([&[1.0, 2.0]], 0.0, &[3.0], &mut out)?;
/// assert_eq!(out, [3.0, 6.0]);
/// # Ok::<(), pbelib::Error>(())
/// ```
pub trait Function<const N: usize>: Send + Sync {
    /// Evaluate the function for `x[0][i], x[1][i], ...`, and write the results to `out[i]`. All these
    /// arrays have the same length.
    ///
    /// # Errors
    ///
    /// If the function fails. The error should be [`Error::Function`](crate::Error::Function).
    fn evaluate(&self, x: [&[f64]; N], t: f64, y: &[f64], out: &mut [f64]) -> Result<()>;

    /// Whether the function depends only on the internal coordinates, and not on `t` or `y`. Then it
    /// is evaluated only once, and its results are kept.
    fn is_invariant(&self) -> bool {
        false
    }
}

/// Closure for a single value of each argument: `f(x, t, y)`, `f(x, x', t, y)`, `f(x1, x2, t, y)` or
/// `f(x1, x2, x1', x2', t, y)`.
#[derive(Clone, Copy, Debug)]
pub struct Pointwise<F>(pub F);

/// Closure that depends only on the internal coordinates, and not on `t` or `y`: `f(x)`, `f(x, x')`,
/// `f(x1, x2)` or `f(x1, x2, x1', x2')`.
#[derive(Clone, Copy, Debug)]
pub struct Invariant<F>(pub F);

/// Implement [`Function`] for closures with a given number of coordinates.
macro_rules! closures {
    ($n:literal, [$($x:ident: $type:ty),+], $pattern:pat) => {
        impl<F: Fn($($type),+, f64, &[f64]) -> f64 + Send + Sync> Function<$n> for Pointwise<F> {
            fn evaluate(&self, x: [&[f64]; $n], t: f64, y: &[f64], out: &mut [f64]) -> Result<()> {
                let [$($x),+] = x;
                for ($pattern, out) in zip!($($x),+).zip(out) {
                    *out = (self.0)($($x),+, t, y);
                }
                Ok(())
            }
        }

        impl<F: Fn($($type),+) -> f64 + Send + Sync> Function<$n> for Invariant<F> {
            fn evaluate(&self, x: [&[f64]; $n], _: f64, _: &[f64], out: &mut [f64]) -> Result<()> {
                let [$($x),+] = x;
                for ($pattern, out) in zip!($($x),+).zip(out) {
                    *out = (self.0)($($x),+);
                }
                Ok(())
            }

            fn is_invariant(&self) -> bool {
                true
            }
        }
    };
}

macro_rules! zip {
    ($first:ident $(, $x:ident)*) => { $first.iter()$(.zip($x))* };
}

closures!(1, [x: f64], &x);
closures!(2, [x1: f64, x2: f64], (&x1, &x2));
closures!(4, [x1: f64, x2: f64, x3: f64, x4: f64], (((&x1, &x2), &x3), &x4));

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;

    struct Failing;

    impl Function<1> for Failing {
        fn evaluate(&self, _: [&[f64]; 1], _: f64, _: &[f64], _: &mut [f64]) -> Result<()> {
            Err(Error::Function("boom".into()))
        }
    }

    #[test]
    fn pairs() {
        let f: Box<dyn Function<2>> = Box::new(Pointwise(|x1: f64, x2: f64, t: f64, y: &[f64]| {
            x1 + 10.0 * x2 + 100.0 * t + y[0]
        }));
        let mut out = [0.0; 2];
        f.evaluate([&[1.0, 2.0], &[3.0, 4.0]], 5.0, &[0.5], &mut out)
            .unwrap();
        assert_eq!(out, [531.5, 542.5]);
    }

    #[test]
    fn four_coordinates() {
        fn values(f: &dyn Function<4>, t: f64, y: &[f64]) -> [f64; 2] {
            let mut out = [0.0; 2];
            let x = [&[1.0, 5.0], &[2.0, 6.0], &[3.0, 7.0], &[4.0, 8.0]];
            f.evaluate(x.map(<[f64; 2]>::as_slice), t, y, &mut out)
                .unwrap();
            out
        }
        let digits = |a, b, c, d| a + 10.0 * b + 100.0 * c + 1000.0 * d;
        assert_eq!(values(&Invariant(digits), f64::NAN, &[]), [4321.0, 8765.0]);
        let f = Pointwise(move |a, b, c, d, t: f64, y: &[f64]| digits(a, b, c, d) + t * y[0]);
        assert_eq!(values(&f, 2.0, &[0.25]), [4321.5, 8765.5]);
    }

    #[test]
    fn invariant() {
        let f: Box<dyn Function<1>> = Box::new(Invariant(|x: f64| 2.0 * x));
        let mut out = [0.0; 2];
        f.evaluate([&[1.0, 2.0]], f64::NAN, &[], &mut out).unwrap();
        assert_eq!(out, [2.0, 4.0]);
        assert!(f.is_invariant());
        assert!(!Function::is_invariant(&Failing));
    }

    #[test]
    fn errors_are_kept() {
        let f: Box<dyn Function<1>> = Box::new(Failing);
        let error = f.evaluate([&[1.0]], 0.0, &[], &mut [0.0]).unwrap_err();
        assert!(matches!(error, Error::Function(e) if e.to_string() == "boom"));
    }
}
