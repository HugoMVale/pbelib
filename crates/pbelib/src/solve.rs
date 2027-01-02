//! Standalone mode: integration of the equation in time.
//!
//! The solver is an implementation detail, and none of its types are public.

mod bordered;
mod equations;

use std::cell::{Cell, RefCell};
use std::fmt;

use diffsol::error::OdeSolverError;
use diffsol::matrix::{MatrixCommon, MatrixRef};
use diffsol::vector::VectorRef;
use diffsol::{
    Bdf, DefaultDenseMatrix, DiffsolError, OdeBuilder, OdeEquations, OdeSolverMethod,
    OdeSolverStopReason, Vector,
};

use crate::error::{Error, Result, check_finite, check_len};
use crate::grid::{Grid, Grid1};
use crate::grid2::Grid2;
use crate::pbe::Pbe1;
use crate::pbe2::{Derivatives, Pbe2};
use crate::sparse::{Pattern, SparseMatrix};
use crate::terms::{Jacobian, LOSSES2, Losses, Losses2};
use equations::{DenseMatrix, Equations, MatrixOf, StateMatrix};

/// Default absolute tolerance, relative to the relative tolerance and to the typical values.
const DEFAULT_ATOL: f64 = 1e-3;
/// Step of the finite differences for the environment, relative to the values.
const DIFFERENCE: f64 = 1e-7;
const SMALL_STEPS: &str = "the steps became too small; the solution may become infinite, or the absolute \
                           tolerances may be too small";

/// Function for the derivatives of the environment variables, `dy/dt = f(t, u, y)`. A closure is
/// converted by [`Problem::dydt`].
pub trait EnvironmentFunction: Send + Sync {
    /// Evaluate the function, and write the results to `dydt`, which has the length of `y`.
    ///
    /// # Errors
    ///
    /// If the function fails. The error should be [`Error::Function`].
    fn evaluate(&self, t: f64, u: &[f64], y: &[f64], dydt: &mut [f64]) -> Result<()>;
}

/// Function `f(t, u, y)` that stops the integration when it changes sign. A closure is converted by
/// [`Problem::stop_when`].
pub trait StopFunction: Send + Sync {
    /// Evaluate the function.
    ///
    /// # Errors
    ///
    /// If the function fails. The error should be [`Error::Function`].
    fn evaluate(&self, t: f64, u: &[f64], y: &[f64]) -> Result<f64>;
}

struct Closure<F>(F);

impl<F: Fn(f64, &[f64], &[f64], &mut [f64]) + Send + Sync> EnvironmentFunction for Closure<F> {
    fn evaluate(&self, t: f64, u: &[f64], y: &[f64], dydt: &mut [f64]) -> Result<()> {
        (self.0)(t, u, y, dydt);
        Ok(())
    }
}

impl<F: Fn(f64, &[f64], &[f64]) -> f64 + Send + Sync> StopFunction for Closure<F> {
    fn evaluate(&self, t: f64, u: &[f64], y: &[f64]) -> Result<f64> {
        Ok((self.0)(t, u, y))
    }
}

/// Initial value problem for [`Pbe1::solve`] and [`Pbe2::solve`].
///
/// # Examples
///
/// The growth rate is proportional to the concentration `y[0]`, which decreases as particles grow:
///
/// ```
/// use pbelib::{Grid1, Options, Pbe1, Problem, terms::Growth};
///
/// let grid = Grid1::linear(0.0, 10.0, 100)?;
/// let u0 = grid.cell_averages(|x| x * (-2.0 * x).exp())?;
/// let mut pbe = Pbe1::builder(grid.clone())
///     .growth(Growth::new(|_x, _t, y| y[0]))
///     .build()?;
///
/// let problem = Problem::new((0.0, 5.0), u0)
///     .y0(vec![1.0])
///     .dydt(move |_t, u, y, dydt| dydt[0] = -y[0] * grid.moment(u, 0.0).unwrap());
/// let solution = pbe.solve(&problem, &Options::default())?;
///
/// let last = solution.len() - 1;
/// // The number of particles is 1/4
/// assert!((solution.y(last)[0] - (-5.0_f64 / 4.0).exp()).abs() < 1e-3);
/// # Ok::<(), pbelib::Error>(())
/// ```
pub struct Problem {
    tspan: (f64, f64),
    u0: Vec<f64>,
    y0: Vec<f64>,
    dydt: Option<Box<dyn EnvironmentFunction>>,
    stop: Option<Box<dyn StopFunction>>,
    times: Option<Vec<f64>>,
}

impl Problem {
    /// Define a problem by the initial and final time, and the initial cell averages of the number
    /// density. The final time must be larger than the initial time.
    ///
    /// The solver can step over short events, such as a source that is active only for a small part of
    /// this time. Divide the integration at such times, see the
    /// [guide](crate::guide#sudden-changes).
    #[must_use]
    pub fn new(tspan: (f64, f64), u0: impl Into<Vec<f64>>) -> Self {
        Self {
            tspan,
            u0: u0.into(),
            y0: Vec::new(),
            dydt: None,
            stop: None,
            times: None,
        }
    }

    /// Set the initial values of the environment variables (default: none). They are constant, unless
    /// their derivatives are given by [`dydt`](Self::dydt).
    #[must_use]
    pub fn y0(mut self, y0: impl Into<Vec<f64>>) -> Self {
        self.y0 = y0.into();
        self
    }

    /// Set the derivatives of the environment variables with a closure `f(t, u, y, dydt)`, which writes
    /// the results to `dydt`.
    #[must_use]
    pub fn dydt(self, f: impl Fn(f64, &[f64], &[f64], &mut [f64]) + Send + Sync + 'static) -> Self {
        self.dydt_from_function(Closure(f))
    }

    /// Set the derivatives of the environment variables with any [`EnvironmentFunction`].
    #[must_use]
    pub fn dydt_from_function(mut self, f: impl EnvironmentFunction + 'static) -> Self {
        self.dydt = Some(Box::new(f));
        self
    }

    /// Stop before the final time if a closure `f(t, u, y)` changes sign. The time when it happens is the
    /// last one of the solution.
    ///
    /// The sign is checked after each step. If it changes twice in one step, this is not noticed. The
    /// function can be 0 at the initial time, and as long as it stays 0, the integration continues.
    /// Afterwards, reaching 0 also counts as a change of sign.
    ///
    /// A condition that is true or false has no sign. For example, use `t - 5.0` instead of 0 and 1 for
    /// `t > 5.0`.
    #[must_use]
    pub fn stop_when(self, f: impl Fn(f64, &[f64], &[f64]) -> f64 + Send + Sync + 'static) -> Self {
        self.stop_when_function(Closure(f))
    }

    /// Stop before the final time if any [`StopFunction`] changes sign.
    #[must_use]
    pub fn stop_when_function(mut self, f: impl StopFunction + 'static) -> Self {
        self.stop = Some(Box::new(f));
        self
    }

    /// Set the times for which the solution is stored, in increasing order (default: the initial time
    /// and all steps of the solver).
    #[must_use]
    pub fn times(mut self, times: impl Into<Vec<f64>>) -> Self {
        self.times = Some(times.into());
        self
    }

    fn check(&self, ncells: usize) -> Result<()> {
        let (start, end) = self.tspan;
        if !(start.is_finite() && (end - start).is_finite() && start < end) {
            return Err(Error::invalid(
                "tspan",
                format!("the times must be finite and increasing, not {start} and {end}"),
            ));
        }
        check_len("u0", &self.u0, ncells)?;
        check_finite("u0", &self.u0)?;
        check_finite("y0", &self.y0)?;
        if self.dydt.is_some() && self.y0.is_empty() {
            return Err(Error::invalid("dydt", "it requires initial values, y0"));
        }
        if let Some(times) = &self.times {
            check_finite("times", times)?;
            let inside = times.iter().all(|t| start <= *t && *t <= end);
            if !inside || times.windows(2).any(|t| t[0] >= t[1]) {
                return Err(Error::invalid(
                    "times",
                    "they must be strictly increasing, and between the initial and the final time",
                ));
            }
        }
        Ok(())
    }
}

impl fmt::Debug for Problem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Problem")
            .field("tspan", &self.tspan)
            .field("y0", &self.y0)
            .field("dydt", &self.dydt.is_some())
            .field("stop", &self.stop.is_some())
            .finish_non_exhaustive()
    }
}

/// Method for the integration in time. Both choose their steps according to the tolerances.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Method {
    /// Implicit method of variable order (backward differentiation formulas). It is suitable for all
    /// problems, including stiff ones, where some cells change much faster than the whole distribution.
    /// This is common for growth on grids with very small cells, for example logarithmic grids, and for
    /// very fast breakage of the largest particles.
    #[default]
    Bdf,
    /// Explicit Runge-Kutta method of order 5 (Tsitouras). If the problem is not stiff, it is 2 to 15
    /// times faster; this is usual for aggregation, and for growth on grids with equal cells. For stiff
    /// problems it needs very many steps.
    Tsit45,
}

/// Options of the integration for [`Pbe1::solve`] and [`Pbe2::solve`].
///
/// # Examples
///
/// ```
/// use pbelib::{Method, Options};
///
/// let options = Options::default().method(Method::Tsit45).rtol(1e-8);
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    method: Method,
    rtol: f64,
    atol_u: Option<f64>,
    atol_y: Option<Vec<f64>>,
    max_steps: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            method: Method::default(),
            rtol: 1e-6,
            atol_u: None,
            atol_y: None,
            max_steps: 100_000,
        }
    }
}

impl Options {
    /// Set the method (default: [`Method::Bdf`]).
    #[must_use]
    pub fn method(mut self, method: Method) -> Self {
        self.method = method;
        self
    }

    /// Set the relative tolerance, for `u` and `y` (default: 1e-6).
    #[must_use]
    pub fn rtol(mut self, rtol: f64) -> Self {
        self.rtol = rtol;
        self
    }

    /// Set the absolute tolerance for `u`, in the units of the number density.
    ///
    /// By default, there is a different value for each cell. It is the density for which the number of
    /// particles in the cell, and the moments of order 1, 2 and 3 of each coordinate, are a fraction `rtol/1000` of the
    /// initial total. If there are no particles at the initial time, their rates of formation are used
    /// instead.
    #[must_use]
    pub fn atol_u(mut self, atol: f64) -> Self {
        self.atol_u = Some(atol);
        self
    }

    /// Set the absolute tolerance for each element of `y`, in its units.
    ///
    /// The default is a fraction `rtol/1000` of the initial value. If that is 0, the change with the
    /// initial derivative is used instead, or 1 if that is 0 too.
    #[must_use]
    pub fn atol_y(mut self, atol: impl Into<Vec<f64>>) -> Self {
        self.atol_y = Some(atol.into());
        self
    }

    /// Set the maximum number of steps, at least 1 (default: 100 000). More are an error.
    #[must_use]
    pub fn max_steps(mut self, steps: usize) -> Self {
        self.max_steps = steps;
        self
    }

    fn check(&self, ny: usize) -> Result<()> {
        if !(self.rtol >= 1e-14 && self.rtol < 1.0) {
            return Err(Error::invalid("rtol", "it must be between 1e-14 and 1"));
        }
        if self.max_steps == 0 {
            return Err(Error::invalid("max_steps", "at least 1 step is required"));
        }
        let valid = |atol: &f64| atol.is_finite() && *atol > 0.0;
        if !self.atol_u.iter().all(valid) {
            return Err(Error::invalid("atol_u", "it must be finite and positive"));
        }
        if let Some(atol) = &self.atol_y {
            check_len("atol_y", atol, ny)?;
            if !atol.iter().all(valid) {
                return Err(Error::invalid("atol_y", "it must be finite and positive"));
            }
        }
        Ok(())
    }
}

/// Why the integration ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StopReason {
    /// The final time was reached.
    Completed,
    /// The function of [`Problem::stop_when`] changed sign.
    Condition,
}

/// Work done by the solver.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Statistics {
    /// Number of steps.
    pub steps: usize,
    /// Number of evaluations of the right-hand side, including those for finite differences.
    pub rhs_evaluations: usize,
    /// Number of evaluations of the Jacobian.
    pub jacobian_evaluations: usize,
}

/// Solution of a [`Problem`], for several times. `G` is the type of the grid.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution<G: Grid = Grid1> {
    grid: G,
    times: Vec<f64>,
    u: Vec<f64>,
    y: Vec<f64>,
    losses: Vec<G::Losses>,
    stop: StopReason,
    statistics: Statistics,
}

impl<G: Grid> Solution<G> {
    /// Number of times.
    #[must_use]
    pub fn len(&self) -> usize {
        self.times.len()
    }

    /// Whether there are no times.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// Grid of the internal coordinates.
    #[must_use]
    pub fn grid(&self) -> &G {
        &self.grid
    }

    /// Times for which the solution is stored. If the integration was stopped by a condition, the last
    /// one is the time when that happened.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// Cell averages of the number density for the time with index `i`.
    ///
    /// # Panics
    ///
    /// If `i` is not less than [`len`](Self::len), as for slices.
    #[must_use]
    pub fn u(&self, i: usize) -> &[f64] {
        let n = self.grid.ncells();
        &self.u[i * n..(i + 1) * n]
    }

    /// Environment variables for the time with index `i`.
    ///
    /// # Panics
    ///
    /// If `i` is not less than [`len`](Self::len), as for slices.
    #[must_use]
    pub fn y(&self, i: usize) -> &[f64] {
        let n = self.y.len() / self.len();
        &self.y[i * n..(i + 1) * n]
    }

    /// What has left the domain of the grid since the initial time, for each time.
    #[must_use]
    pub fn losses(&self) -> &[G::Losses] {
        &self.losses
    }

    /// Why the integration ended.
    #[must_use]
    pub fn stop_reason(&self) -> StopReason {
        self.stop
    }

    /// Work done by the solver.
    #[must_use]
    pub fn statistics(&self) -> Statistics {
        self.statistics
    }
}

impl Solution {
    /// Moment of the number density for each time, see [`Grid1::moment`].
    ///
    /// # Errors
    ///
    /// The same as for [`Grid1::moment`].
    pub fn moments(&self, order: f64) -> Result<Vec<f64>> {
        (0..self.len())
            .map(|i| self.grid.moment(self.u(i), order))
            .collect()
    }
}

impl Solution<Grid2> {
    /// Moment of the number density for each time, see [`Grid2::moment`].
    ///
    /// # Errors
    ///
    /// The same as for [`Grid2::moment`].
    pub fn moments(&self, orders: [f64; 2]) -> Result<Vec<f64>> {
        (0..self.len())
            .map(|i| self.grid.moment(self.u(i), orders))
            .collect()
    }
}

/// What leaves the domain, as part of the state of the solver.
pub(crate) trait StoredLosses {
    /// Number of values.
    const LEN: usize;

    fn write(&self, out: &mut [f64]);

    fn from_slice(values: &[f64]) -> Self;
}

/// Equation that can be integrated, for any number of internal coordinates.
pub(crate) trait Equation {
    type Grid: Grid<Losses: StoredLosses>;
    /// Matrix for the derivatives of the whole state.
    type Matrix: StateMatrix;

    fn grid(&self) -> &Self::Grid;

    /// Compute the right-hand side, and the rates of loss.
    fn evaluate(
        &mut self,
        t: f64,
        u: &[f64],
        y: &[f64],
        dudt: &mut [f64],
    ) -> Result<<Self::Grid as Grid>::Losses>;

    /// Create the matrix for the derivatives of a state with `u`, `ny` environment variables and the losses.
    fn matrix(&mut self, t: f64, u: &[f64], y: &[f64], ny: usize) -> Result<Self::Matrix>;

    /// Add the derivatives of the right-hand side and of the losses with respect to `u`. They can be
    /// approximate, if Newton's method still converges.
    fn add_jacobian(
        &mut self,
        t: f64,
        u: &[f64],
        y: &[f64],
        ny: usize,
        out: &mut Self::Matrix,
    ) -> Result<()>;

    /// Density in each cell that is typical for a distribution `u`, or infinite if it is empty.
    fn typical(&self, u: &[f64]) -> Vec<f64>;
}

/// Number of values of the losses of an equation.
const fn losses_len<E: Equation>() -> usize {
    <<E::Grid as Grid>::Losses as StoredLosses>::LEN
}

/// Add a state of the solver to a solution.
fn push<G: Grid<Losses: StoredLosses>>(
    solution: &mut Solution<G>,
    t: f64,
    state: &[f64],
    y0: &[f64],
) {
    let (u, rest) = state.split_at(solution.grid.ncells());
    let (y, losses) = rest.split_at(rest.len() - G::Losses::LEN);
    solution.times.push(t);
    solution.u.extend(u);
    solution.y.extend(if y.is_empty() { y0 } else { y });
    solution.losses.push(G::Losses::from_slice(losses));
}

/// The equations in the form of the solver.
///
/// The state has `u`, `y` if it is not constant, and the losses. The time goes from 0 to 1, because the
/// solver has absolute limits for the steps, which would depend on the unit of time.
struct System<'a, E: Equation> {
    pbe: &'a mut E,
    problem: &'a Problem,
    ncells: usize,
    /// Number of environment variables that are not constant.
    ny: usize,
    /// Typical values of `u` and `y`.
    typical: Vec<f64>,
    /// Derivatives of the state, if the method needs them.
    jacobian: Option<E::Matrix>,
    /// First sign of the stop function, or None while it has been 0 since the initial time.
    stop_sign: Option<f64>,
    statistics: Statistics,
}

impl<'a, E: Equation> System<'a, E> {
    fn new(pbe: &'a mut E, problem: &'a Problem) -> Result<Self> {
        let ncells = pbe.grid().ncells();
        problem.check(ncells)?;
        let ny = problem.dydt.as_ref().map_or(0, |_| problem.y0.len());
        let mut system = Self {
            pbe,
            problem,
            ncells,
            ny,
            typical: Vec::new(),
            jacobian: None,
            stop_sign: None,
            statistics: Statistics::default(),
        };
        // This also finds errors in the functions of the user before the integration begins
        let state = system.initial_state();
        let mut rates = vec![0.0; state.len()];
        system.rhs(0.0, &state, &mut rates)?;
        system.stop(0.0, &state)?;
        system.typical = system.typical_values(&rates);
        Ok(system)
    }

    fn len(&self) -> usize {
        self.ncells + self.ny + losses_len::<E>()
    }

    fn initial_state(&self) -> Vec<f64> {
        let mut state = self.problem.u0.clone();
        state.extend(&self.problem.y0[..self.ny]);
        state.resize(self.len(), 0.0);
        state
    }

    fn time(&self, s: f64) -> f64 {
        let (start, end) = self.problem.tspan;
        if s >= 1.0 {
            end
        } else {
            start + s * (end - start)
        }
    }

    /// The variables `u` and `y` of a state.
    fn split<'b>(&'b self, state: &'b [f64]) -> (&'b [f64], &'b [f64]) {
        let (u, rest) = state.split_at(self.ncells);
        if self.ny > 0 {
            (u, &rest[..self.ny])
        } else {
            (u, &self.problem.y0)
        }
    }

    fn rhs(&mut self, s: f64, state: &[f64], out: &mut [f64]) -> Result<()> {
        self.statistics.rhs_evaluations += 1;
        let t = self.time(s);
        let (dudt, rest) = out.split_at_mut(self.ncells);
        let (dydt, losses) = rest.split_at_mut(self.ny);
        // Not `split`, because that borrows `self`
        let (u, rest) = state.split_at(self.ncells);
        let y = if self.ny > 0 {
            &rest[..self.ny]
        } else {
            &self.problem.y0
        };
        let rates = self.pbe.evaluate(t, u, y, dudt)?;
        rates.write(losses);
        self.dydt(t, u, y, dydt)?;
        let span = self.problem.tspan.1 - self.problem.tspan.0;
        for rate in out {
            *rate *= span;
        }
        Ok(())
    }

    fn dydt(&self, t: f64, u: &[f64], y: &[f64], out: &mut [f64]) -> Result<()> {
        if let Some(function) = &self.problem.dydt {
            function.evaluate(t, u, y, out)?;
            check_finite("dydt", out)?;
        }
        Ok(())
    }

    /// Function that is positive until the integration has to stop.
    ///
    /// The solver also stops if a function is still 0 after a step. This cannot be ignored afterwards,
    /// because the solver does not check the final time in such a step. Therefore, the result is 1 until
    /// the function of the user has a sign, and then relative to that sign.
    fn stop(&mut self, s: f64, state: &[f64]) -> Result<f64> {
        let Some(function) = &self.problem.stop else {
            return Ok(1.0);
        };
        let (u, y) = self.split(state);
        let value = function.evaluate(self.time(s), u, y)?;
        check_finite("stop condition", &[value])?;
        if self.stop_sign.is_none() && value != 0.0 {
            self.stop_sign = Some(value.signum());
        }
        Ok(self.stop_sign.map_or(1.0, |sign| sign * value))
    }

    /// Typical values of `u` and `y`, given the initial derivatives. They are positive.
    fn typical_values(&self, rates: &[f64]) -> Vec<f64> {
        let mut u = self.pbe.typical(&self.problem.u0);
        if u.iter().all(|u| u.is_infinite()) {
            // No particles yet
            u = self.pbe.typical(&rates[..self.ncells]);
        }
        let first = |values: [f64; 3]| values.into_iter().find(|v| *v > 0.0).unwrap_or(1.0);
        let y = (0..self.ny)
            .map(|i| first([self.problem.y0[i].abs(), rates[self.ncells + i].abs(), 1.0]));
        u.into_iter().chain(y).collect()
    }

    /// Absolute tolerance of each element of the state.
    fn atol(&self, options: &Options) -> Result<Vec<f64>> {
        let factor = DEFAULT_ATOL * options.rtol;
        let (u, y) = self.typical.split_at(self.ncells);
        let mut atol: Vec<f64> = match options.atol_u {
            Some(atol) => vec![atol; self.ncells],
            None if u.iter().all(|u| u.is_finite()) => u.iter().map(|u| factor * u).collect(),
            None => {
                return Err(Error::invalid(
                    "atol_u",
                    "it must be given, because no particles exist or are formed at the initial time",
                ));
            }
        };
        match &options.atol_y {
            Some(values) => atol.extend(&values[..self.ny]),
            None => atol.extend(y.iter().map(|y| factor * y)),
        }
        // The losses do not affect the steps
        atol.resize(self.len(), f64::MAX.sqrt());
        Ok(atol)
    }

    /// Create the matrix for the derivatives, with the structure for all times.
    fn prepare_jacobian(&mut self) -> Result<&E::Matrix> {
        let (problem, t) = (self.problem, self.problem.tspan.0);
        let matrix = self.pbe.matrix(t, &problem.u0, &problem.y0, self.ny)?;
        Ok(self.jacobian.insert(matrix))
    }

    fn write_jacobian(&mut self, s: f64, state: &[f64], out: &mut MatrixOf<E>) -> Result<()> {
        self.statistics.jacobian_evaluations += 1;
        if self.jacobian.is_none() {
            self.prepare_jacobian()?;
        }
        if let Some(mut jacobian) = self.jacobian.take() {
            jacobian.reset();
            self.add_jacobian(s, state, &mut jacobian)?;
            jacobian.write(self.problem.tspan.1 - self.problem.tspan.0, out);
            self.jacobian = Some(jacobian);
        }
        Ok(())
    }

    /// Add the derivatives with respect to the state, where the rates are for the original time.
    fn add_jacobian(&mut self, s: f64, state: &[f64], out: &mut E::Matrix) -> Result<()> {
        let n = state.len();
        let ncells = self.ncells;
        let (t, span) = (self.time(s), self.problem.tspan.1 - self.problem.tspan.0);

        // The environment depends on functions of the user, so finite differences are needed. They are
        // first, so that the terms keep their results for the original y
        if self.ny > 0 {
            // Exact difference of two arguments
            let steps: Vec<f64> = state
                .iter()
                .zip(&self.typical)
                .map(|(x, typical)| (x + DIFFERENCE * x.abs().max(*typical)) - x)
                .collect();
            let (mut base, mut rates) = (vec![0.0; n], vec![0.0; n]);
            let mut shifted = state.to_vec();
            self.rhs(s, state, &mut base)?;
            for j in ncells..ncells + self.ny {
                shifted[j] = state[j] + steps[j];
                self.rhs(s, &shifted, &mut rates)?;
                shifted[j] = state[j];
                for i in 0..n {
                    out.add(i, j, (rates[i] - base[i]) / (span * steps[j]));
                }
            }
            let mut dydt = vec![0.0; self.ny];
            for j in 0..ncells {
                shifted[j] = state[j] + steps[j];
                let (u, y) = self.split(&shifted);
                self.dydt(t, u, y, &mut dydt)?;
                shifted[j] = state[j];
                for (i, rate) in dydt.iter().enumerate() {
                    let difference = rate - base[ncells + i] / span;
                    out.add(ncells + i, j, difference / steps[j]);
                }
            }
        }

        let (u, rest) = state.split_at(ncells);
        let y = if self.ny > 0 {
            &rest[..self.ny]
        } else {
            &self.problem.y0
        };
        self.pbe.add_jacobian(t, u, y, self.ny, out)
    }
}

/// The solver cannot receive errors from the equations. The first one is stored here, and all results
/// after it are NaN.
struct Guard<'a, E: Equation> {
    system: RefCell<System<'a, E>>,
    error: RefCell<Option<Error>>,
    /// Last time that was reached.
    time: Cell<f64>,
}

impl<'a, E: Equation> Guard<'a, E> {
    fn call(&self, out: &mut [f64], f: impl FnOnce(&mut System<'a, E>, &mut [f64]) -> Result<()>) {
        if self.error.borrow().is_none() {
            match f(&mut self.system.borrow_mut(), out) {
                Ok(()) => return,
                Err(error) => *self.error.borrow_mut() = Some(error),
            }
        }
        out.fill(f64::NAN);
    }

    /// Write the Jacobian of the state, which is NaN after an error.
    fn write_jacobian(&self, s: f64, state: &[f64], out: &mut MatrixOf<E>) {
        if self.error.borrow().is_none() {
            match (self.system.borrow_mut()).write_jacobian(s, state, out) {
                Ok(()) => return,
                Err(error) => *self.error.borrow_mut() = Some(error),
            }
        }
        if let Some(matrix) = &self.system.borrow().jacobian {
            matrix.write(f64::NAN, out);
        }
    }

    /// Result of the solver, with the error that caused it.
    fn check<T>(&self, result: Result<T, DiffsolError>) -> Result<T> {
        if let Some(error) = self.error.borrow_mut().take() {
            return Err(error);
        }
        // The messages of the solver have the normalized time
        result.map_err(|error| {
            self.failure(match error {
                DiffsolError::OdeSolverError(OdeSolverError::StepSizeTooSmall { .. }) => {
                    SMALL_STEPS.into()
                }
                DiffsolError::OdeSolverError(OdeSolverError::TooManyErrorTestFailures {
                    ..
                }) => "the tolerances cannot be met".into(),
                DiffsolError::OdeSolverError(OdeSolverError::TooManyNonlinearSolverFailures {
                    ..
                }) => "the equations of the implicit method cannot be solved".into(),
                error => error.to_string(),
            })
        })
    }

    fn failure(&self, reason: String) -> Error {
        let t = self.system.borrow().time(self.time.get());
        Error::Integration { t, reason }
    }
}

impl StoredLosses for Losses {
    const LEN: usize = 3;

    fn write(&self, out: &mut [f64]) {
        out.copy_from_slice(&[self.moment, self.lower, self.upper]);
    }

    fn from_slice(values: &[f64]) -> Self {
        Self {
            moment: values[0],
            lower: values[1],
            upper: values[2],
        }
    }
}

impl StoredLosses for Losses2 {
    const LEN: usize = LOSSES2;

    fn write(&self, out: &mut [f64]) {
        out.copy_from_slice(&self.to_array());
    }

    fn from_slice(values: &[f64]) -> Self {
        Self::from_array(std::array::from_fn(|i| values[i]))
    }
}

impl Equation for Pbe1 {
    type Grid = Grid1;
    type Matrix = DenseMatrix;

    fn grid(&self) -> &Grid1 {
        self.grid()
    }

    fn evaluate(&mut self, t: f64, u: &[f64], y: &[f64], dudt: &mut [f64]) -> Result<Losses> {
        self.evaluate(t, u, y, dudt)
    }

    fn matrix(&mut self, _t: f64, u: &[f64], _y: &[f64], ny: usize) -> Result<DenseMatrix> {
        let size = u.len() + ny + Losses::LEN;
        Ok(DenseMatrix {
            size,
            values: vec![0.0; size * size],
        })
    }

    fn add_jacobian(
        &mut self,
        t: f64,
        u: &[f64],
        y: &[f64],
        ny: usize,
        out: &mut DenseMatrix,
    ) -> Result<()> {
        let losses = Some(u.len() + ny);
        self.add_jacobian(
            t,
            u,
            y,
            &mut Jacobian::new(&mut out.values, out.size, losses),
        )
    }

    /// The density for which the smallest of the moments of order 0 to 3 of the cell is the total one.
    fn typical(&self, u: &[f64]) -> Vec<f64> {
        let grid = self.grid();
        let cells = || grid.widths().iter().zip(grid.centers());
        let totals = [0, 1, 2, 3].map(|k| {
            let cells = u.iter().zip(cells());
            cells
                .map(|(u, (width, x))| u.abs() * width * x.abs().powi(k))
                .sum::<f64>()
        });
        cells()
            .map(|(width, x)| {
                let densities = (0..).zip(totals).map(|(k, total)| {
                    // The moment of a cell at 0 is always small
                    total / (width * x.abs().powi(k))
                });
                densities.filter(|u| *u > 0.0).fold(f64::INFINITY, f64::min)
            })
            .collect()
    }
}

impl Equation for Pbe2 {
    type Grid = Grid2;
    type Matrix = SparseMatrix;

    fn grid(&self) -> &Grid2 {
        self.grid()
    }

    fn evaluate(&mut self, t: f64, u: &[f64], y: &[f64], dudt: &mut [f64]) -> Result<Losses2> {
        self.evaluate(t, u, y, dudt)
    }

    fn matrix(&mut self, t: f64, u: &[f64], y: &[f64], ny: usize) -> Result<SparseMatrix> {
        let n = u.len();
        let size = n + ny + LOSSES2;
        let mut pattern = Pattern::new(size)?;
        self.positions(t, u, y, |i, j| {
            pattern.insert(if i < n { i } else { i + ny }, j);
        })?;
        // The derivatives of the environment and with respect to it can have any value
        for k in n..n + ny {
            (0..size).for_each(|i| pattern.insert(i, k));
            (0..n + ny).for_each(|j| pattern.insert(k, j));
        }
        pattern.matrix()
    }

    fn add_jacobian(
        &mut self,
        t: f64,
        u: &[f64],
        y: &[f64],
        ny: usize,
        out: &mut SparseMatrix,
    ) -> Result<()> {
        let n = u.len();
        self.add_jacobian(t, u, y, Derivatives::Approximate, |i, j, value| {
            out.add(if i < n { i } else { i + ny }, j, value);
        })
    }

    /// The density for which the smallest of the moments of order 0 to 3 of both coordinates is the total one.
    ///
    /// Mixed moments are not needed, because those of each coordinate limit them (inequality of Hoelder). They
    /// would be wrong if almost all particles are pure: a trace of mixed ones would define the tolerance. For
    /// the same reason, a moment is ignored if the particles that have it are less than the rounding error of
    /// the total number.
    fn typical(&self, u: &[f64]) -> Vec<f64> {
        let grid = self.grid();
        let [x1, x2] = grid.pivots();
        // For all cells, in the same order as `u`
        let cells = || {
            let pivots = x1.iter().flat_map(|x1| x2.iter().map(move |x2| [*x1, *x2]));
            grid.areas().iter().zip(pivots)
        };
        let numbers: Vec<f64> = (u.iter().zip(grid.areas()))
            .map(|(u, area)| u.abs() * area)
            .collect();
        let number: f64 = numbers.iter().sum();
        let mut typical = vec![f64::INFINITY; u.len()];
        for (axis, order) in [(0, 0), (0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)] {
            let power = |x: [f64; 2]| x[axis].abs().powi(order);
            let (mut total, mut contributing) = (0.0, 0.0);
            for (number, (_, x)) in numbers.iter().zip(cells()) {
                total += number * power(x);
                if power(x) > 0.0 {
                    contributing += number;
                }
            }
            if contributing <= f64::EPSILON * number {
                continue;
            }
            for (typical, (area, x)) in typical.iter_mut().zip(cells()) {
                // Infinite for a pivot at 0
                *typical = typical.min(total / (area * power(x)));
            }
        }
        typical
    }
}

impl Pbe2 {
    /// Integrate the equation in time.
    ///
    /// The default method, [`Method::Bdf`], uses the
    /// [approximate Jacobian](Self::approximate_jacobian), and is suitable for all problems. With aggregation,
    /// it conserves both moments within the tolerance, and [`Method::Tsit45`] to rounding. For aggregation alone,
    /// both methods need about the same time; for growth on grids with equal cells, [`Method::Tsit45`] is faster.
    ///
    /// Growth with order 5 on a grid with very small cells needs many steps, as for one coordinate. A lower
    /// [order](crate::terms::Growth2::order) can be much faster.
    ///
    /// # Errors
    ///
    /// If the problem or the options are not valid, if a term cannot be computed, for example because a
    /// function of the user fails, if there is not enough memory, or if the solver cannot continue
    /// ([`Error::Integration`]).
    ///
    /// # Examples
    ///
    /// Breakage of particles with two components, where the fragments have the same composition:
    ///
    /// ```
    /// use pbelib::terms::{Breakage2, Daughters, Daughters2};
    /// use pbelib::{Grid1, Grid2, Options, Pbe2, Problem};
    ///
    /// let axis = Grid1::logarithmic(1e-3, 20.0, 20)?;
    /// let grid = Grid2::new(axis.clone(), axis);
    /// let u0 = grid.cell_averages(|x1, x2| (-x1 - x2).exp())?;
    /// let mass = grid.moment(&u0, [1.0, 0.0])?;
    /// let mut pbe = Pbe2::builder(grid)
    ///     .breakage(Breakage2::new(
    ///         |x1, x2, _t, _y| x1 + x2,
    ///         Daughters2::same_composition(Daughters::uniform()),
    ///     ))
    ///     .build()?;
    ///
    /// let solution = pbe.solve(&Problem::new((0.0, 1.0), u0), &Options::default())?;
    /// // Some fragments are smaller than the grid
    /// let last = solution.len() - 1;
    /// let lost = solution.losses()[last].moments[0];
    /// let total = solution.moments([1.0, 0.0])?[last] + lost;
    /// assert!(lost > 0.0 && (total / mass - 1.0).abs() < 1e-12);
    /// # Ok::<(), pbelib::Error>(())
    /// ```
    pub fn solve(&mut self, problem: &Problem, options: &Options) -> Result<Solution<Grid2>> {
        solve(self, problem, options)
    }
}

impl Pbe1 {
    /// Integrate the equation in time.
    ///
    /// # Errors
    ///
    /// If the problem or the options are not valid, if a term cannot be computed, for example because a
    /// function of the user fails, or if the solver cannot continue ([`Error::Integration`]).
    ///
    /// # Examples
    ///
    /// Breakage until there are 3 times as many particles:
    ///
    /// ```
    /// use pbelib::terms::{Breakage, Daughters};
    /// use pbelib::{Grid1, Options, Pbe1, Problem, StopReason};
    ///
    /// let grid = Grid1::logarithmic(1e-4, 50.0, 100)?;
    /// let u0 = grid.cell_averages(|x| (-x).exp())?;
    /// let mut pbe = Pbe1::builder(grid.clone())
    ///     .breakage(Breakage::new(|x, _t, _y| x, Daughters::uniform()))
    ///     .build()?;
    ///
    /// let problem = Problem::new((0.0, 100.0), u0)
    ///     .stop_when(move |_t, u, _y| grid.moment(u, 0.0).unwrap() - 3.0);
    /// let solution = pbe.solve(&problem, &Options::default())?;
    /// assert_eq!(solution.stop_reason(), StopReason::Condition);
    /// assert!((solution.times().last().unwrap() - 2.0).abs() < 0.02);
    /// # Ok::<(), pbelib::Error>(())
    /// ```
    pub fn solve(&mut self, problem: &Problem, options: &Options) -> Result<Solution> {
        solve(self, problem, options)
    }
}

pub(crate) fn solve<E: Equation>(
    equation: &mut E,
    problem: &Problem,
    options: &Options,
) -> Result<Solution<E::Grid>>
where
    <MatrixOf<E> as MatrixCommon>::V: DefaultDenseMatrix,
    for<'b> &'b <MatrixOf<E> as MatrixCommon>::V: VectorRef<<MatrixOf<E> as MatrixCommon>::V>,
    for<'b> &'b MatrixOf<E>: MatrixRef<MatrixOf<E>>,
{
    options.check(problem.y0.len())?;
    let grid = equation.grid().clone();
    let mut system = System::new(equation, problem)?;
    let atol = system.atol(options)?;
    for typical in system.typical.iter_mut().filter(|v| v.is_infinite()) {
        *typical = options.atol_u.unwrap_or(1.0) / (DEFAULT_ATOL * options.rtol);
    }
    let state = system.initial_state();
    let sparsity = match options.method {
        Method::Bdf => system.prepare_jacobian()?.sparsity(),
        Method::Tsit45 => Ok(None),
    };
    let guard = Guard {
        system: RefCell::new(system),
        error: RefCell::new(None),
        time: Cell::new(0.0),
    };

    let equations = OdeBuilder::<MatrixOf<E>>::new()
        .rtol(options.rtol)
        .atol(atol)
        .build_from_eqn(Equations::new(&guard, &state, guard.check(sparsity)?));
    let mut equations = guard.check(equations)?;
    // `integrate` counts the steps
    equations.ode_options.max_number_timesteps = usize::MAX;
    // The default is absolute, and too large for the first steps of a long integration. Its purpose is
    // that every step advances the time, which is checked by `integrate`
    equations.ode_options.min_timestep = f64::MIN_POSITIVE;
    let ncells = grid.ncells();
    let solution = Solution {
        grid,
        times: Vec::new(),
        u: Vec::new(),
        y: Vec::new(),
        losses: Vec::new(),
        stop: StopReason::Completed,
        statistics: Statistics::default(),
    };
    match options.method {
        Method::Bdf => {
            let initial = guard.check(equations.bdf_state::<SolverOf<E>>())?;
            let linear_solver = E::Matrix::linear_solver(state.len() - ncells);
            let solver: Bdf<Equations<E>, SolverOf<E>> =
                guard.check(Bdf::new(&equations, initial, linear_solver))?;
            integrate(solver, &guard, solution, problem, options, &state)
        }
        Method::Tsit45 => {
            let solver = guard.check(equations.tsit45())?;
            integrate(solver, &guard, solution, problem, options, &state)
        }
    }
}

/// Linear solver for an equation.
type SolverOf<E> = <<E as Equation>::Matrix as StateMatrix>::LinearSolver;

fn integrate<'a, E, Q, S>(
    mut solver: S,
    guard: &Guard<E>,
    mut solution: Solution<E::Grid>,
    problem: &Problem,
    options: &Options,
    state: &[f64],
) -> Result<Solution<E::Grid>>
where
    E: Equation,
    Q: OdeEquations<T = f64, V: DefaultDenseMatrix> + 'a,
    S: OdeSolverMethod<'a, Q>,
{
    let (start, end) = problem.tspan;
    let normalized = |t: f64| (t - start) / (end - start);
    let mut times = problem.times.iter().flatten().copied().peekable();
    if problem.times.is_none() || times.next_if(|t| *t <= start).is_some() {
        push(&mut solution, start, state, &problem.y0);
    }

    guard.check(solver.set_stop_time(1.0))?;
    let mut steps = 0;
    loop {
        if steps == options.max_steps {
            return Err(guard.failure(format!(
                "the maximum number of steps, {steps}, was reached; the problem may be stiff"
            )));
        }
        let reason = guard.check(solver.step())?;
        steps += 1;

        let condition = matches!(reason, OdeSolverStopReason::RootFound(..));
        let completed = matches!(reason, OdeSolverStopReason::TstopReached);
        let reached = match reason {
            OdeSolverStopReason::RootFound(s, _) => s,
            OdeSolverStopReason::TstopReached => 1.0,
            OdeSolverStopReason::InternalTimestep => solver.state().t,
        };
        let previous = guard.time.replace(reached);
        let small = reached - previous < f64::EPSILON * reached;
        if small && matches!(reason, OdeSolverStopReason::InternalTimestep) {
            return Err(guard.failure(SMALL_STEPS.into()));
        }
        let time = guard.system.borrow().time(reached);
        let store = |solution: &mut Solution<E::Grid>, t: f64, s: f64| -> Result<()> {
            let state = guard.check(solver.interpolate(s))?;
            push(solution, t, &state.clone_as_vec(), &problem.y0);
            Ok(())
        };
        while let Some(t) = times.next_if(|t| completed || *t <= time) {
            // Rounding can give a time outside the step, where the solver does not interpolate
            store(&mut solution, t, normalized(t).max(previous).min(reached))?;
        }
        if (problem.times.is_none() || condition) && solution.times.last() != Some(&time) {
            store(&mut solution, time, reached)?;
        }
        if condition || completed {
            if condition {
                solution.stop = StopReason::Condition;
            }
            solution.statistics = guard.system.borrow().statistics;
            solution.statistics.steps = steps;
            return Ok(solution);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels;
    use crate::terms::{Aggregation, Breakage, Daughters, Flow, FlowState, Growth};

    /// The Jacobian of the state, with the environment and the losses, against central differences.
    #[test]
    fn jacobian() {
        let n = 8;
        let grid = Grid1::logarithmic(0.5, 5.0, n).unwrap();
        let mut pbe = Pbe1::builder(grid)
            .aggregation(Aggregation::from_kernel(kernels::sum(0.2)))
            .breakage(Breakage::new(|x, _, y| x * y[0], Daughters::uniform()))
            .growth(Growth::new(|x, _, y| y[1] * (2.0 - x)).nucleation(|_, y| y[0]))
            .growth(Growth::new(|x, _, y| y[1] * (x - 2.0)))
            .flow(Flow::new(|_, y| FlowState::new(y[1], 1.0, 0.5)))
            .build()
            .unwrap();
        let u0: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64).sin().abs()).collect();
        let problem = Problem::new((1.0, 4.0), u0)
            .y0([2.0, 3.0])
            .dydt(|t, u, y, dydt| {
                dydt[0] = t * u[1] * y[0];
                dydt[1] = u.iter().sum::<f64>() * y[1] * y[0];
            });
        let mut system = System::new(&mut pbe, &problem).unwrap();
        let state = system.initial_state();
        let len = state.len();
        assert_eq!(len, n + 2 + 3);
        let s = 0.3;
        let mut matrix = system.pbe.matrix(1.0, &state[..n], &[], 2).unwrap();
        system.add_jacobian(s, &state, &mut matrix).unwrap();
        // For the time of the solver, which is 3 times shorter
        let jacobian = matrix.values;
        for j in 0..len {
            let step = 1e-5;
            let mut shifted = |sign: f64| {
                let mut state = state.clone();
                state[j] += sign * step;
                let mut rates = vec![0.0; len];
                system.rhs(s, &state, &mut rates).unwrap();
                rates
            };
            let (after, before) = (shifted(1.0), shifted(-1.0));
            let column: Vec<f64> = jacobian[j..].iter().step_by(len).map(|v| 3.0 * v).collect();
            for i in 0..len {
                let expected = (after[i] - before[i]) / (2.0 * step);
                assert!(
                    (column[i] - expected).abs() < 1e-4 * (1.0 + expected.abs()),
                    "{i}, {j}: {} != {expected}",
                    column[i]
                );
            }
        }
    }

    /// The same with two coordinates, where the derivatives of the cells are checked elsewhere. The structure
    /// is that of the initial time, when breakage has not begun.
    #[test]
    fn jacobian_with_two_coordinates() {
        use crate::terms::{Breakage2, Daughters2, Flow2, Growth2};
        let axis = |n| Grid1::logarithmic(0.5, 5.0, n).unwrap();
        let grid = Grid2::new(axis(4), axis(3));
        let n = grid.ncells();
        let fragments = Daughters2::new(|_, _, x1, x2, _, _| 2.0 / (x1 * x2));
        let growth = Growth2::new(
            |x1, _, _, y| y[1] * (2.0 - x1),
            |x1, x2, _, y| y[0] * (x2 - x1),
        );
        let mut pbe = Pbe2::builder(grid)
            .breakage(Breakage2::new(
                |x1, x2, t, y| x1 * x2 * y[0] * (t - 1.0),
                fragments,
            ))
            .growth(growth.nucleation(|_, y| y[0]))
            .flow(Flow2::new(|_, y| FlowState::new(y[1], 1.0, 0.5)))
            .build()
            .unwrap();
        let u0: Vec<f64> = (0..n).map(|i| 1.0 + (i as f64).sin().abs()).collect();
        let problem = Problem::new((1.0, 4.0), u0)
            .y0([2.0, 3.0])
            .dydt(|t, u, y, dydt| {
                dydt[0] = t * u[1] * y[0];
                dydt[1] = u.iter().sum::<f64>() * y[1] * y[0];
            });
        let mut system = System::new(&mut pbe, &problem).unwrap();
        let state = system.initial_state();
        let len = state.len();
        assert_eq!(len, n + 2 + 6);
        system.prepare_jacobian().unwrap();
        let mut matrix = system.jacobian.take().unwrap();
        let s = 0.3;
        system.add_jacobian(s, &state, &mut matrix).unwrap();
        for j in 0..len {
            let step = 1e-5;
            let mut shifted = |sign: f64| {
                let mut state = state.clone();
                state[j] += sign * step;
                let mut rates = vec![0.0; len];
                system.rhs(s, &state, &mut rates).unwrap();
                rates
            };
            let (after, before) = (shifted(1.0), shifted(-1.0));
            let mut column = vec![0.0; len];
            for k in matrix.starts()[j]..matrix.starts()[j + 1] {
                // For the time of the solver, which is 3 times shorter
                column[matrix.rows()[k]] = 3.0 * matrix.values()[k];
            }
            for i in 0..len {
                let expected = (after[i] - before[i]) / (2.0 * step);
                assert!(
                    (column[i] - expected).abs() < 1e-4 * (1.0 + expected.abs()),
                    "{i}, {j}: {} != {expected}",
                    column[i]
                );
            }
        }
    }
}
