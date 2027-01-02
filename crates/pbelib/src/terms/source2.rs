//! Source of particles with two internal coordinates.

use std::fmt;

use super::Averages;
use crate::error::Result;
use crate::function::{Function, Pointwise};
use crate::grid2::Grid2;

/// Source of particles with two internal coordinates, which does not depend on their number density.
///
/// The rate of change of the number density `u` is `s(x1, x2, t, y)`: the number of particles that are
/// formed per unit of time, volume of the system, and both internal coordinates. It is negative if
/// particles disappear.
///
/// If all particles are formed with sizes much smaller than all others, it is better to define nucleation in
/// the first cell of the grid, see [`Growth2::nucleation`](super::Growth2::nucleation).
///
/// # Method
///
/// The average over each cell is computed by Gauss-Legendre quadrature with 5x5 points. If the source is
/// narrower than the cells, or has discontinuities inside them, the number of particles is inaccurate.
///
/// # Examples
///
/// ```
/// use pbelib::{Grid1, Grid2, terms::Source2};
///
/// let grid = Grid2::new(Grid1::linear(0.0, 10.0, 50)?, Grid1::linear(0.0, 20.0, 50)?);
/// let mut term = Source2::new(|x1, x2, _t, y| y[0] * (-x1 - x2).exp()).on(&grid)?;
/// let rate = term.rate(0.0, &[2.0])?;
/// assert!((grid.moment(rate, [0.0, 0.0])? - 2.0).abs() < 1e-3);
/// # Ok::<(), pbelib::Error>(())
/// ```
pub struct Source2(Box<dyn Function<2>>);

impl Source2 {
    /// Define a source with a closure for the rate, `s(x1, x2, t, y)`.
    #[must_use]
    pub fn new(rate: impl Fn(f64, f64, f64, &[f64]) -> f64 + Send + Sync + 'static) -> Self {
        Self::from_function(Pointwise(rate))
    }

    /// Define a source with any [`Function`] for the rate.
    #[must_use]
    pub fn from_function(rate: impl Function<2> + 'static) -> Self {
        Self(Box::new(rate))
    }

    /// Prepare the term for a grid.
    ///
    /// # Errors
    ///
    /// If the rate is [`Invariant`](crate::function::Invariant) and not valid.
    pub fn on(self, grid: &Grid2) -> Result<SourceTerm2> {
        let averages = Averages::on_plane("source rate", self.0, grid)?;
        Ok(SourceTerm2(averages))
    }
}

impl fmt::Debug for Source2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Source2").finish_non_exhaustive()
    }
}

/// Source on a given grid with two internal coordinates. Created by [`Source2::on`].
pub struct SourceTerm2(Averages<2>);

impl SourceTerm2 {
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

impl fmt::Debug for SourceTerm2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SourceTerm2")
            .field("ncells", &self.0.values.len())
            .finish_non_exhaustive()
    }
}
