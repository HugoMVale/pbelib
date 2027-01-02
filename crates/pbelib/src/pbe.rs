//! Population balance equation with any combination of terms.

use crate::error::{Error, Result, check_len};
use crate::grid::Grid1;
use crate::terms::{
    Aggregation, AggregationTerm, Breakage, BreakageTerm, Flow, FlowTerm, Growth, GrowthTerm,
    Jacobian, Losses, Source, SourceTerm,
};

/// Population balance equation with one internal coordinate.
///
/// ```text
/// du/dt = growth + aggregation + breakage + source + flow
/// ```
///
/// The state `u` has the averages of the number density over each cell of the grid. All terms can depend
/// on the time `t` and on a vector `y` of environment variables, such as concentrations.
///
/// There are two ways to use it:
///
/// - **Embedded**: [`rhs`](Self::rhs) gives the right-hand side, and [`jacobian`](Self::jacobian) its
///   derivatives, for use with any ODE or nonlinear solver.
/// - **Standalone**: [`solve`] integrates the equation. This requires the feature `solver`,
///   which is enabled by default.
///
/// # Examples
///
/// Aggregation and breakage, with one step of the explicit Euler method:
///
/// ```
/// use pbelib::terms::{Aggregation, Breakage, Daughters};
/// use pbelib::{Grid1, Pbe1};
///
/// let grid = Grid1::geometric(0.0, 100.0, 1.1, 80)?;
/// let mut u = grid.cell_averages(|x| (-x).exp())?;
/// let mut pbe = Pbe1::builder(grid)
///     .aggregation(Aggregation::new(|_x, _xp, _t, _y| 1.0))
///     .breakage(Breakage::new(|x, _t, _y| 0.1 * x, Daughters::uniform()))
///     .build()?;
///
/// let mut dudt = vec![0.0; 80];
/// pbe.rhs(0.0, &u, &[], &mut dudt)?;
/// for (u, dudt) in u.iter_mut().zip(&dudt) {
///     *u += 0.01 * dudt;
/// }
/// # Ok::<(), pbelib::Error>(())
/// ```
///
#[cfg_attr(feature = "solver", doc = "[`solve`]: Self::solve")]
#[cfg_attr(
    not(feature = "solver"),
    doc = "[`solve`]: https://docs.rs/pbelib/latest/pbelib/struct.Pbe1.html#method.solve"
)]
#[derive(Debug)]
pub struct Pbe1 {
    grid: Grid1,
    aggregation: Vec<AggregationTerm>,
    breakage: Vec<BreakageTerm>,
    growth: Vec<GrowthTerm>,
    source: Vec<SourceTerm>,
    flow: Option<FlowTerm>,
}

impl Pbe1 {
    /// Start the definition of an equation. Without terms, the right-hand side is 0.
    pub fn builder(grid: Grid1) -> Pbe1Builder {
        Pbe1Builder {
            grid,
            aggregation: Vec::new(),
            breakage: Vec::new(),
            growth: Vec::new(),
            source: Vec::new(),
            flow: Vec::new(),
        }
    }

    /// Grid of the internal coordinate.
    #[must_use]
    pub fn grid(&self) -> &Grid1 {
        &self.grid
    }

    /// Compute the right-hand side of the equation, `du/dt`.
    ///
    /// The functions of the user are evaluated only if `t` or `y` is not the same as in the last call,
    /// except that of [`Flow`].
    ///
    /// # Arguments
    ///
    /// - `t`: time.
    /// - `u`: cell averages of the number density.
    /// - `y`: environment variables; empty if the functions do not use them.
    /// - `dudt`: result, with the same length as `u`.
    ///
    /// # Errors
    ///
    /// If the length of `u` or `dudt` is not the number of cells, or if a term cannot be computed, for
    /// example because a function of the user fails. Then `dudt` has no valid values.
    pub fn rhs(&mut self, t: f64, u: &[f64], y: &[f64], dudt: &mut [f64]) -> Result<()> {
        self.evaluate(t, u, y, dudt).map(|_| ())
    }

    /// Compute the rates at which particles leave the domain of the grid.
    ///
    /// The arguments and errors are those of [`rhs`](Self::rhs).
    ///
    /// # Errors
    ///
    /// The same as for [`rhs`](Self::rhs).
    pub fn losses(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<Losses> {
        self.evaluate(t, u, y, &mut vec![0.0; self.grid.ncells()])
    }

    /// Compute the right-hand side, and the rates of loss.
    pub(crate) fn evaluate(
        &mut self,
        t: f64,
        u: &[f64],
        y: &[f64],
        dudt: &mut [f64],
    ) -> Result<Losses> {
        let mut losses = Losses::default();
        check_len("u", u, self.grid.ncells())?;
        check_len("dudt", dudt, self.grid.ncells())?;
        dudt.fill(0.0);
        for term in &mut self.aggregation {
            let rates = term.rates(t, u, y)?;
            add(dudt, rates.birth, 1.0);
            add(dudt, rates.death, -1.0);
            losses.moment += rates.loss;
        }
        for term in &mut self.breakage {
            let rates = term.rates(t, u, y)?;
            add(dudt, rates.birth, 1.0);
            add(dudt, rates.death, -1.0);
            losses.moment += rates.loss;
        }
        for term in &mut self.growth {
            add(dudt, term.rates(t, u, y)?.net, 1.0);
            let growth = term.losses();
            losses.lower += growth.lower;
            losses.upper += growth.upper;
        }
        for term in &mut self.source {
            add(dudt, term.rate(t, y)?, 1.0);
        }
        if let Some(term) = &mut self.flow {
            add(dudt, term.rate(t, u, y)?, 1.0);
        }
        Ok(losses)
    }

    /// Compute the Jacobian matrix of the right-hand side with respect to `u`.
    ///
    /// The derivatives are exact, without finite differences. Where the right-hand side has no
    /// derivative, because a limiter becomes active or the direction of growth changes, they are those
    /// of one side.
    ///
    /// # Arguments
    ///
    /// - `t`, `u`, `y`: as in [`rhs`](Self::rhs).
    /// - `out`: result, with `ncells^2` elements. The derivative of `dudt[i]` with respect to `u[j]` is
    ///   `out[i * ncells + j]`.
    ///
    /// # Errors
    ///
    /// The same as for [`rhs`](Self::rhs).
    pub fn jacobian(&mut self, t: f64, u: &[f64], y: &[f64], out: &mut [f64]) -> Result<()> {
        let n = self.grid.ncells();
        check_len("u", u, n)?;
        check_len("out", out, n * n)?;
        out.fill(0.0);
        self.add_jacobian(t, u, y, &mut Jacobian::new(out, n, None))
    }

    /// Add the derivatives of the right-hand side, and of the losses if they are needed.
    pub(crate) fn add_jacobian(
        &mut self,
        t: f64,
        u: &[f64],
        y: &[f64],
        out: &mut Jacobian,
    ) -> Result<()> {
        for term in &mut self.aggregation {
            term.add_jacobian(t, u, y, out)?;
        }
        for term in &mut self.breakage {
            term.add_jacobian(t, y, out)?;
        }
        for term in &mut self.growth {
            term.add_jacobian(t, u, y, out)?;
        }
        if let Some(term) = &mut self.flow {
            term.add_jacobian(t, y, out)?;
        }
        Ok(())
    }
}

pub(crate) fn add(sum: &mut [f64], values: &[f64], factor: f64) {
    for (sum, value) in sum.iter_mut().zip(values) {
        *sum += factor * value;
    }
}

/// Definition of a [`Pbe1`]. Created by [`Pbe1::builder`].
///
/// All terms are optional. Except for the flow, there can be several of each type, for example two
/// mechanisms of breakage; their rates are added.
#[derive(Debug)]
#[must_use]
pub struct Pbe1Builder {
    grid: Grid1,
    aggregation: Vec<Aggregation>,
    breakage: Vec<Breakage>,
    growth: Vec<Growth>,
    source: Vec<Source>,
    flow: Vec<Flow>,
}

impl Pbe1Builder {
    /// Add aggregation.
    pub fn aggregation(mut self, term: Aggregation) -> Self {
        self.aggregation.push(term);
        self
    }

    /// Add breakage.
    pub fn breakage(mut self, term: Breakage) -> Self {
        self.breakage.push(term);
        self
    }

    /// Add growth, and nucleation at the lower limit of the grid.
    pub fn growth(mut self, term: Growth) -> Self {
        self.growth.push(term);
        self
    }

    /// Add a source.
    pub fn source(mut self, term: Source) -> Self {
        self.source.push(term);
        self
    }

    /// Add inflow, outflow and change of volume.
    pub fn flow(mut self, term: Flow) -> Self {
        self.flow.push(term);
        self
    }

    /// Prepare the equation.
    ///
    /// # Errors
    ///
    /// If a term is not valid for the grid, if aggregation and breakage do not conserve the same moment,
    /// or if there is more than one flow.
    pub fn build(self) -> Result<Pbe1> {
        check_moments(
            "moment",
            (self.aggregation.iter().map(Aggregation::conserved_moment))
                .chain(self.breakage.iter().map(Breakage::conserved_moment)),
        )?;
        if self.flow.len() > 1 {
            return Err(Error::invalid("flow", "there can be only one flow term"));
        }

        let grid = &self.grid;
        Ok(Pbe1 {
            aggregation: collect(self.aggregation, |term| term.on(grid))?,
            breakage: collect(self.breakage, |term| term.on(grid))?,
            growth: collect(self.growth, |term| term.on(grid))?,
            source: collect(self.source, |term| term.on(grid))?,
            flow: collect(self.flow, |term| term.on(grid))?.pop(),
            grid: self.grid,
        })
    }
}

/// Check that all aggregation and breakage terms conserve the same moments.
pub(crate) fn check_moments<T: PartialEq + std::fmt::Debug>(
    name: &'static str,
    mut moments: impl Iterator<Item = T>,
) -> Result<()> {
    // They are given by the user, not computed, so they can be compared
    if let Some(first) = moments.next()
        && let Some(other) = moments.find(|moment| *moment != first)
    {
        return Err(Error::invalid(
            name,
            format!(
                "all aggregation and breakage terms must conserve the same {name}, not {first:?} and \
                 {other:?}"
            ),
        ));
    }
    Ok(())
}

pub(crate) fn collect<A, B>(terms: Vec<A>, prepare: impl Fn(A) -> Result<B>) -> Result<Vec<B>> {
    terms.into_iter().map(prepare).collect()
}
