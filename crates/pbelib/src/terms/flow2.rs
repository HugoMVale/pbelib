//! Inflow, outflow and change of volume, for particles with two internal coordinates.

use std::fmt;

use super::Averages;
use super::flow::{Closure, FlowFunction, FlowRate, FlowState};
use crate::error::Result;
use crate::function::{Function, Pointwise};
use crate::grid2::Grid2;

/// Inflow, outflow and change of volume of a well-mixed system, for two internal coordinates.
///
/// The rate of change of the number density `u` is
///
/// ```text
/// du/dt = (q_in u_in - q_out u)/V - u/V dV/dt
/// ```
///
/// where `u_in(x1, x2, t, y)` is the number density of the inflow, see [`inlet`](Self::inlet). The volume
/// and the flow rates are given by [`FlowState`], as for [`Flow`](super::Flow).
///
/// # Examples
///
/// ```
/// use pbelib::{Grid1, Grid2, terms::{Flow2, FlowState}};
///
/// // Semi-batch system, with the volume y[0]
/// let axis = Grid1::linear(0.0, 10.0, 50)?;
/// let grid = Grid2::new(axis.clone(), axis);
/// let mut term = Flow2::new(|_t, y| FlowState::new(y[0], 0.5, 0.0))
///     .inlet(|x1, x2, _t, _y| (-x1 - x2).exp())
///     .on(&grid)?;
/// let rate = term.rate(0.0, &[0.0; 2500], &[2.0])?;
/// assert!((grid.moment(rate, [0.0, 0.0])? - 0.25).abs() < 1e-4);
/// # Ok::<(), pbelib::Error>(())
/// ```
pub struct Flow2 {
    state: Box<dyn FlowFunction>,
    inlet: Option<Box<dyn Function<2>>>,
}

impl Flow2 {
    /// Define the volume and the flow rates with a closure `f(t, y)`.
    #[must_use]
    pub fn new(state: impl Fn(f64, &[f64]) -> FlowState + Send + Sync + 'static) -> Self {
        Self::from_function(Closure(state))
    }

    /// Define the volume and the flow rates with any [`FlowFunction`].
    #[must_use]
    pub fn from_function(state: impl FlowFunction + 'static) -> Self {
        Self {
            state: Box::new(state),
            inlet: None,
        }
    }

    /// Set the number density of the inflow with a closure `u_in(x1, x2, t, y)` (default: no particles).
    #[must_use]
    pub fn inlet(
        self,
        density: impl Fn(f64, f64, f64, &[f64]) -> f64 + Send + Sync + 'static,
    ) -> Self {
        self.inlet_from_function(Pointwise(density))
    }

    /// Set the number density of the inflow with any [`Function`].
    #[must_use]
    pub fn inlet_from_function(mut self, density: impl Function<2> + 'static) -> Self {
        self.inlet = Some(Box::new(density));
        self
    }

    /// Prepare the term for a grid.
    ///
    /// # Errors
    ///
    /// If the density of the inflow is [`Invariant`](crate::function::Invariant) and not valid.
    pub fn on(self, grid: &Grid2) -> Result<FlowTerm2> {
        let inlet = self
            .inlet
            .map(|density| Averages::on_plane("inlet density", density, grid))
            .transpose()?;
        Ok(FlowTerm2(FlowRate::new(self.state, inlet, grid.ncells())))
    }
}

impl fmt::Debug for Flow2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Flow2")
            .field("inlet", &self.inlet.is_some())
            .finish_non_exhaustive()
    }
}

/// Flow on a given grid with two internal coordinates. Created by [`Flow2::on`].
pub struct FlowTerm2(FlowRate<2>);

impl FlowTerm2 {
    /// Compute the rate of change of the number density, as cell averages.
    ///
    /// # Arguments
    ///
    /// - `t`: time.
    /// - `u`: cell averages of the number density.
    /// - `y`: environment variables.
    ///
    /// # Errors
    ///
    /// If the length of `u` is not the number of cells, if a function fails or is not finite, if the
    /// volume is not positive, or if a flow rate is negative.
    pub fn rate(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<&[f64]> {
        self.0.rate(t, u, y)
    }

    /// Derivative of the rate in each cell with respect to `u` of the same cell, with opposite sign. It is
    /// the same for all cells.
    pub(crate) fn dilution(&self, t: f64, y: &[f64]) -> Result<f64> {
        self.0.dilution(t, y)
    }
}

impl fmt::Debug for FlowTerm2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FlowTerm2").finish_non_exhaustive()
    }
}
