//! Source of particles.

use std::fmt;

use super::Averages;
use crate::error::Result;
use crate::function::{Pointwise, RateFunction};
use crate::grid::Grid1;

/// Source of particles that does not depend on their number density.
///
/// The rate of change of the number density `u` is `s(x, t, y)`: the number of particles that are formed
/// per unit of time, volume of the system, and internal coordinate. It is negative if particles
/// disappear.
///
/// If the particles are formed with a size much smaller than all others, it is better to define
/// nucleation at the lower limit of the grid, see [`Growth::nucleation`](super::Growth::nucleation).
///
/// # Method
///
/// The average over each cell is computed by Gauss-Legendre quadrature with 5 points. If the source is
/// narrower than the cells, or has discontinuities inside them, the number of particles is inaccurate.
///
/// # Examples
///
/// ```
/// use pbelib::{Grid1, terms::Source};
///
/// let grid = Grid1::linear(0.0, 10.0, 100)?;
/// let mut term = Source::new(|x, _t, y| y[0] * (-x).exp()).on(&grid)?;
/// let rate = term.rate(0.0, &[2.0])?;
/// assert!((grid.moment(rate, 0.0)? - 2.0).abs() < 1e-3);
/// # Ok::<(), pbelib::Error>(())
/// ```
pub struct Source(Box<dyn RateFunction>);

impl Source {
    /// Define a source with a closure for the rate, `s(x, t, y)`.
    #[must_use]
    pub fn new(rate: impl Fn(f64, f64, &[f64]) -> f64 + Send + Sync + 'static) -> Self {
        Self::from_function(Pointwise(rate))
    }

    /// Define a source with any [`RateFunction`] for the rate.
    #[must_use]
    pub fn from_function(rate: impl RateFunction + 'static) -> Self {
        Self(Box::new(rate))
    }

    /// Prepare the term for a grid.
    ///
    /// # Errors
    ///
    /// If the rate is [`Invariant`](crate::function::Invariant) and not valid.
    pub fn on(self, grid: &Grid1) -> Result<SourceTerm> {
        Ok(SourceTerm(Averages::new("source rate", self.0, grid)?))
    }
}

impl fmt::Debug for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Source").finish_non_exhaustive()
    }
}

/// Source on a given grid. Created by [`Source::on`].
pub struct SourceTerm(Averages);

impl SourceTerm {
    /// Compute the rate of change of the number density, as cell averages.
    ///
    /// The function is evaluated only if `t` or `y` is not the same as in the last call.
    ///
    /// # Errors
    ///
    /// If the function fails or is not finite.
    pub fn rate(&mut self, t: f64, y: &[f64]) -> Result<&[f64]> {
        self.0.update(t, y)
    }
}

impl fmt::Debug for SourceTerm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SourceTerm")
            .field("ncells", &self.0.values.len())
            .finish_non_exhaustive()
    }
}
