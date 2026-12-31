//! Numbers for computations that also need derivatives (forward automatic differentiation).

use std::ops::{Add, Div, Mul, Sub};

/// Number that may carry derivatives.
pub(crate) trait Scalar:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Mul<f64, Output = Self>
{
    /// Number that does not depend on the variables.
    fn constant(value: f64) -> Self;

    fn value(self) -> f64;
}

impl Scalar for f64 {
    fn constant(value: f64) -> Self {
        value
    }

    fn value(self) -> f64 {
        self
    }
}

/// Number with its derivatives with respect to `N` variables.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Dual<const N: usize> {
    pub(crate) value: f64,
    pub(crate) derivatives: [f64; N],
}

impl<const N: usize> Dual<N> {
    /// The variable with a given index.
    pub(crate) fn variable(value: f64, index: usize) -> Self {
        let mut derivatives = [0.0; N];
        derivatives[index] = 1.0;
        Self { value, derivatives }
    }

    /// Result of an operation, with its derivatives `f(da, db)`.
    fn combine(self, other: Self, value: f64, f: impl Fn(f64, f64) -> f64) -> Self {
        let derivatives = std::array::from_fn(|i| f(self.derivatives[i], other.derivatives[i]));
        Self { value, derivatives }
    }
}

impl<const N: usize> Scalar for Dual<N> {
    fn constant(value: f64) -> Self {
        Self {
            value,
            derivatives: [0.0; N],
        }
    }

    fn value(self) -> f64 {
        self.value
    }
}

impl<const N: usize> Add for Dual<N> {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        self.combine(other, self.value + other.value, |a, b| a + b)
    }
}

impl<const N: usize> Sub for Dual<N> {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self.combine(other, self.value - other.value, |a, b| a - b)
    }
}

#[allow(clippy::suspicious_arithmetic_impl)] // Product rule
impl<const N: usize> Mul for Dual<N> {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        self.combine(other, self.value * other.value, |a, b| {
            a * other.value + self.value * b
        })
    }
}

impl<const N: usize> Mul<f64> for Dual<N> {
    type Output = Self;

    fn mul(self, factor: f64) -> Self {
        self.combine(self, self.value * factor, |a, _| a * factor)
    }
}

#[allow(clippy::suspicious_arithmetic_impl)] // Quotient rule
impl<const N: usize> Div for Dual<N> {
    type Output = Self;

    fn div(self, other: Self) -> Self {
        let value = self.value / other.value;
        self.combine(other, value, |a, b| (a - value * b) / other.value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivatives() {
        let (x, y) = (Dual::<2>::variable(3.0, 0), Dual::<2>::variable(2.0, 1));
        // f = (x y - 1) / (x + y) - 4 y
        let f = (x * y - Dual::constant(1.0)) / (x + y) - y * 4.0;
        assert_eq!(f.value, -7.0);
        // df/dx = (y (x + y) - (x y - 1)) / (x + y)^2, and similar for y
        let expected = [5.0 / 25.0, 10.0 / 25.0 - 4.0];
        for (a, e) in f.derivatives.iter().zip(expected) {
            assert!((a - e).abs() < 1e-15);
        }
    }
}
