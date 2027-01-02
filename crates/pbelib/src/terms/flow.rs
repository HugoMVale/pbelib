//! Inflow, outflow and change of volume.

use std::fmt;

use super::{Averages, Jacobian};
use crate::error::{Error, Result, check_finite, check_len};
use crate::function::{Function, Pointwise};
use crate::grid::Grid1;

/// Volume and flow rates of a well-mixed system at a given time.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct FlowState {
    /// Volume `V` of the system; positive.
    pub volume: f64,
    /// Volumetric flow rate `q_in` that enters the system; not negative.
    pub inflow: f64,
    /// Volumetric flow rate `q_out` that leaves the system; not negative.
    pub outflow: f64,
    /// Rate of change of the volume, `dV/dt`.
    pub volume_change: f64,
}

impl FlowState {
    /// System where the volume changes only due to the flows: `dV/dt = q_in - q_out`.
    #[must_use]
    pub fn new(volume: f64, inflow: f64, outflow: f64) -> Self {
        Self {
            volume,
            inflow,
            outflow,
            volume_change: inflow - outflow,
        }
    }

    /// Set the rate of change of the volume, if it has other causes, such as evaporation, or if the
    /// densities of the flows are not equal.
    #[must_use]
    pub fn volume_change(mut self, rate: f64) -> Self {
        self.volume_change = rate;
        self
    }

    fn check(&self) -> Result<()> {
        check_finite(
            "flow",
            &[self.volume, self.inflow, self.outflow, self.volume_change],
        )?;
        if self.volume <= 0.0 {
            return Err(Error::invalid(
                "flow",
                format!("the volume must be positive, not {}", self.volume),
            ));
        }
        if self.inflow < 0.0 || self.outflow < 0.0 {
            return Err(Error::invalid(
                "flow",
                "the flow rates must not be negative",
            ));
        }
        Ok(())
    }
}

/// Function for the volume and flow rates. A closure is converted by [`Flow::new`].
pub trait FlowFunction: Send + Sync {
    /// Evaluate the function for the time `t` and the environment variables `y`.
    ///
    /// # Errors
    ///
    /// If the function fails. The error should be [`Error::Function`].
    fn evaluate(&self, t: f64, y: &[f64]) -> Result<FlowState>;
}

/// Closure as a [`FlowFunction`].
pub(super) struct Closure<F>(pub(super) F);

impl<F> FlowFunction for Closure<F>
where
    F: Fn(f64, &[f64]) -> FlowState + Send + Sync,
{
    fn evaluate(&self, t: f64, y: &[f64]) -> Result<FlowState> {
        Ok((self.0)(t, y))
    }
}

/// Inflow, outflow and change of volume of a well-mixed system.
///
/// The rate of change of the number density `u` is
///
/// ```text
/// du/dt = (q_in u_in - q_out u)/V - u/V dV/dt
/// ```
///
/// where `u_in(x, t, y)` is the number density of the inflow, see [`inlet`](Self::inlet). The volume and
/// the flow rates are given by [`FlowState`]. If the volume changes, it is usually one of the environment
/// variables `y`.
///
/// # Examples
///
/// ```
/// use pbelib::{Grid1, terms::{Flow, FlowState}};
///
/// // Semi-batch system, with the volume y[0]
/// let grid = Grid1::linear(0.0, 10.0, 100)?;
/// let mut term = Flow::new(|_t, y| FlowState::new(y[0], 0.5, 0.0))
///     .inlet(|x, _t, _y| (-x).exp())
///     .on(&grid)?;
/// let rate = term.rate(0.0, &[0.0; 100], &[2.0])?;
/// assert!((grid.moment(rate, 0.0)? - 0.25).abs() < 1e-4);
/// # Ok::<(), pbelib::Error>(())
/// ```
pub struct Flow {
    state: Box<dyn FlowFunction>,
    inlet: Option<Box<dyn Function<1>>>,
}

impl Flow {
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

    /// Set the number density of the inflow with a closure `u_in(x, t, y)` (default: no particles).
    #[must_use]
    pub fn inlet(self, density: impl Fn(f64, f64, &[f64]) -> f64 + Send + Sync + 'static) -> Self {
        self.inlet_from_function(Pointwise(density))
    }

    /// Set the number density of the inflow with any [`Function`].
    #[must_use]
    pub fn inlet_from_function(mut self, density: impl Function<1> + 'static) -> Self {
        self.inlet = Some(Box::new(density));
        self
    }

    /// Prepare the term for a grid.
    ///
    /// # Errors
    ///
    /// If the density of the inflow is [`Invariant`](crate::function::Invariant) and not valid.
    pub fn on(self, grid: &Grid1) -> Result<FlowTerm> {
        let inlet = self
            .inlet
            .map(|density| Averages::on_line("inlet density", density, grid))
            .transpose()?;
        Ok(FlowTerm(FlowRate::new(self.state, inlet, grid.ncells())))
    }
}

impl fmt::Debug for Flow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Flow")
            .field("inlet", &self.inlet.is_some())
            .finish_non_exhaustive()
    }
}

/// Flow on a given grid. Created by [`Flow::on`].
pub struct FlowTerm(FlowRate<1>);

impl FlowTerm {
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

    /// Add the derivatives of the rate with respect to `u`.
    pub(crate) fn add_jacobian(&mut self, t: f64, y: &[f64], out: &mut Jacobian) -> Result<()> {
        let dilution = self.0.dilution(t, y)?;
        for i in 0..self.0.net.len() {
            out.add(i, i, -dilution);
        }
        Ok(())
    }
}

impl fmt::Debug for FlowTerm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FlowTerm")
            .field("ncells", &self.0.net.len())
            .finish_non_exhaustive()
    }
}

/// Rate of change by flow, for `N` internal coordinates.
pub(super) struct FlowRate<const N: usize> {
    state: Box<dyn FlowFunction>,
    inlet: Option<Averages<N>>,
    net: Vec<f64>,
}

impl<const N: usize> FlowRate<N> {
    pub(super) fn new(
        state: Box<dyn FlowFunction>,
        inlet: Option<Averages<N>>,
        ncells: usize,
    ) -> Self {
        Self {
            state,
            inlet,
            net: vec![0.0; ncells],
        }
    }

    pub(super) fn rate(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<&[f64]> {
        check_len("u", u, self.net.len())?;
        let state = self.state(t, y)?;
        let dilution = dilution(&state);
        for (net, u) in self.net.iter_mut().zip(u) {
            *net = -dilution * u;
        }
        if let Some(inlet) = &mut self.inlet {
            let density = inlet.update(t, y)?;
            for (net, density) in self.net.iter_mut().zip(density) {
                *net += state.inflow / state.volume * density;
            }
        }
        Ok(&self.net)
    }

    /// Relative rate at which the number density of all cells decreases.
    pub(super) fn dilution(&self, t: f64, y: &[f64]) -> Result<f64> {
        Ok(dilution(&self.state(t, y)?))
    }

    fn state(&self, t: f64, y: &[f64]) -> Result<FlowState> {
        let state = self.state.evaluate(t, y)?;
        state.check()?;
        Ok(state)
    }
}

fn dilution(state: &FlowState) -> f64 {
    (state.outflow + state.volume_change) / state.volume
}
