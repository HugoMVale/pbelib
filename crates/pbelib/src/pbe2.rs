//! Population balance equation with two internal coordinates.

use crate::error::{Error, Result, check_len};
use crate::grid2::Grid2;
use crate::pbe::{add, check_moments, collect};
use crate::sparse::{Pattern, SparseMatrix};
use crate::terms::{
    Aggregation2, AggregationTerm2, Breakage2, BreakageTerm2, Flow2, FlowTerm2, Growth2,
    GrowthTerm2, Losses2, Source2, SourceTerm2,
};

/// Population balance equation with two internal coordinates, `x1` and `x2`.
///
/// ```text
/// du/dt = growth + aggregation + breakage + source + flow
/// ```
///
/// The state `u` has the averages of the number density over each cell of the grid, in the order that is
/// described in [`Grid2`]. All terms can depend on the time `t` and on a vector `y` of environment
/// variables, such as concentrations.
///
/// There are two ways to use it, as for [`Pbe1`](crate::Pbe1):
///
/// - **Embedded**: [`rhs`](Self::rhs) gives the right-hand side, and [`jacobian`](Self::jacobian) its
///   derivatives, for use with any ODE or nonlinear solver.
/// - **Standalone**: [`solve`] integrates the equation. This requires the feature `solver`,
///   which is enabled by default.
///
/// # Examples
///
/// Aggregation of particles with two components, with one step of the explicit Euler method:
///
/// ```
/// use pbelib::terms::Aggregation2;
/// use pbelib::{Grid1, Grid2, Pbe2, kernels};
///
/// let axis = Grid1::geometric(0.0, 100.0, 1.3, 20)?;
/// let grid = Grid2::new(axis.clone(), axis);
/// let mut u = grid.cell_averages(|x1, x2| (-x1 - x2).exp())?;
/// // The frequency depends only on the total mass
/// let mut pbe = Pbe2::builder(grid)
///     .aggregation(Aggregation2::from_kernel(kernels::total(kernels::sum(1.0))))
///     .build()?;
///
/// let mut dudt = vec![0.0; 400];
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
    doc = "[`solve`]: https://docs.rs/pbelib/latest/pbelib/struct.Pbe2.html#method.solve"
)]
#[derive(Debug)]
pub struct Pbe2 {
    grid: Grid2,
    aggregation: Vec<AggregationTerm2>,
    breakage: Vec<BreakageTerm2>,
    growth: Vec<GrowthTerm2>,
    source: Vec<SourceTerm2>,
    flow: Option<FlowTerm2>,
}

/// Derivatives of aggregation.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Derivatives {
    Exact,
    /// Only those of the rate of death in a cell with respect to `u` of the same cell, which keep the
    /// matrix sparse.
    Approximate,
}

impl Pbe2 {
    /// Start the definition of an equation. Without terms, the right-hand side is 0.
    pub fn builder(grid: Grid2) -> Pbe2Builder {
        Pbe2Builder {
            grid,
            aggregation: Vec::new(),
            breakage: Vec::new(),
            growth: Vec::new(),
            source: Vec::new(),
            flow: Vec::new(),
            threads: 1,
        }
    }

    /// Grid of the internal coordinates.
    #[must_use]
    pub fn grid(&self) -> &Grid2 {
        &self.grid
    }

    /// Compute the right-hand side of the equation, `du/dt`.
    ///
    /// The functions of the user are evaluated only if `t` or `y` is not the same as in the last call,
    /// except that of [`Flow2`].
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
    pub fn losses(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<Losses2> {
        self.evaluate(t, u, y, &mut vec![0.0; self.grid.ncells()])
    }

    /// Compute the right-hand side, and the rates of loss.
    pub(crate) fn evaluate(
        &mut self,
        t: f64,
        u: &[f64],
        y: &[f64],
        dudt: &mut [f64],
    ) -> Result<Losses2> {
        let mut losses = Losses2::default();
        check_len("u", u, self.grid.ncells())?;
        check_len("dudt", dudt, self.grid.ncells())?;
        dudt.fill(0.0);
        for term in &mut self.aggregation {
            let rates = term.rates(t, u, y)?;
            add(dudt, rates.birth, 1.0);
            add(dudt, rates.death, -1.0);
            add(&mut losses.moments, &rates.loss, 1.0);
        }
        for term in &mut self.breakage {
            let rates = term.rates(t, u, y)?;
            add(dudt, rates.birth, 1.0);
            add(dudt, rates.death, -1.0);
            add(&mut losses.moments, &rates.loss, 1.0);
        }
        let [n1, n2] = self.grid.shape();
        for term in &mut self.growth {
            let rates = term.rates(t, u, y)?;
            add(dudt, rates.net, 1.0);
            // Edges at the limits of both coordinates
            let [fluxes1, fluxes2] = rates.fluxes;
            losses.lower[0] -= fluxes1[..n2].iter().sum::<f64>();
            losses.upper[0] += fluxes1[n1 * n2..].iter().sum::<f64>();
            for line in fluxes2.chunks(n2 + 1) {
                losses.lower[1] -= line[0];
                losses.upper[1] += line[n2];
            }
        }
        for term in &mut self.source {
            add(dudt, term.rate(t, y)?, 1.0);
        }
        if let Some(term) = &mut self.flow {
            add(dudt, term.rate(t, u, y)?, 1.0);
        }
        Ok(losses)
    }

    /// Compute the Jacobian matrix of the right-hand side with respect to `u`. The derivative of `dudt[i]`
    /// with respect to `u[j]` is in row `i` and column `j`.
    ///
    /// The derivatives are exact, without finite differences. Where the right-hand side has no
    /// derivative, because a limiter becomes active or the direction of growth changes, they are those
    /// of one side.
    ///
    /// With aggregation, **all elements are stored**, because the particles of each cell aggregate with
    /// those of all others. For 80x80 cells, this takes 660 MB. Implicit methods usually work as well with the
    /// [approximation](Self::approximate_jacobian).
    ///
    /// The positions of the stored elements do not depend on `u`. They only depend on `t` and `y` if the
    /// density of the fragments in breakage does.
    ///
    /// # Arguments
    ///
    /// - `t`, `u`, `y`: as in [`rhs`](Self::rhs).
    ///
    /// # Errors
    ///
    /// The same as for [`rhs`](Self::rhs), or if there is not enough memory.
    pub fn jacobian(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<SparseMatrix> {
        self.sparse_jacobian(t, u, y, Derivatives::Exact)
    }

    /// Compute an approximation of the [Jacobian matrix](Self::jacobian) that is always sparse.
    ///
    /// For aggregation, it has only the derivatives of the rate at which the particles of a cell disappear,
    /// with respect to their own number. All other terms are exact. It is suitable for Newton's method in an
    /// implicit solver, where it does not change the solution, and it is the one that `solve` uses.
    ///
    /// # Errors
    ///
    /// The same as for [`jacobian`](Self::jacobian).
    pub fn approximate_jacobian(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<SparseMatrix> {
        self.sparse_jacobian(t, u, y, Derivatives::Approximate)
    }

    fn sparse_jacobian(
        &mut self,
        t: f64,
        u: &[f64],
        y: &[f64],
        derivatives: Derivatives,
    ) -> Result<SparseMatrix> {
        let n = self.grid.ncells();
        check_len("u", u, n)?;
        let mut pattern = Pattern::new(n)?;
        if derivatives == Derivatives::Exact && !self.aggregation.is_empty() {
            (0..n).for_each(|j| (0..n).for_each(|i| pattern.insert(i, j)));
        } else {
            self.add_jacobian(t, u, y, derivatives, |i, j, _| {
                if i < n {
                    pattern.insert(i, j);
                }
            })?;
        }
        let mut matrix = pattern.matrix()?;
        self.add_jacobian(t, u, y, derivatives, |i, j, value| {
            if i < n {
                matrix.add(i, j, value);
            }
        })?;
        Ok(matrix)
    }

    /// Give all derivatives to `add(row, column, value)`, where the rows after those of the cells are for
    /// [`Losses2::to_array`]. Values for the same position have to be added. If the derivatives of aggregation
    /// are approximate, its losses are not included.
    pub(crate) fn add_jacobian(
        &mut self,
        t: f64,
        u: &[f64],
        y: &[f64],
        derivatives: Derivatives,
        mut add: impl FnMut(usize, usize, f64),
    ) -> Result<()> {
        let n = self.grid.ncells();
        for term in &mut self.aggregation {
            match derivatives {
                Derivatives::Exact => term.add_jacobian(t, u, y, &mut add)?,
                Derivatives::Approximate => {
                    for (i, derivative) in term.death_derivatives(t, u, y)?.iter().enumerate() {
                        add(i, i, -derivative);
                    }
                }
            }
        }
        for term in &mut self.breakage {
            term.add_jacobian(t, y, &mut add)?;
        }
        for term in &mut self.growth {
            let mut leaving = Vec::new();
            term.add_jacobian(t, u, y, &mut add, |limit, column, value| {
                // The losses are in the order lower x1, lower x2, upper x1, upper x2
                leaving.push((n + 2 + limit / 2 + 2 * (limit % 2), column, value));
            })?;
            for (row, column, value) in leaving {
                add(row, column, value);
            }
        }
        if let Some(term) = &self.flow {
            let dilution = term.dilution(t, y)?;
            for i in 0..n {
                add(i, i, -dilution);
            }
        }
        Ok(())
    }

    /// Give the positions of all derivatives to `insert(row, column)`, also of those that are possible at other
    /// times and for other environments.
    #[cfg(feature = "solver")]
    pub(crate) fn positions(
        &mut self,
        t: f64,
        u: &[f64],
        y: &[f64],
        mut insert: impl FnMut(usize, usize),
    ) -> Result<()> {
        self.add_jacobian(t, u, y, Derivatives::Approximate, |i, j, _| insert(i, j))?;
        for term in &self.breakage {
            term.variable_positions(&mut insert);
        }
        Ok(())
    }
}

/// Definition of a [`Pbe2`]. Created by [`Pbe2::builder`].
///
/// All terms are optional. Except for the flow, there can be several of each type, for example two
/// mechanisms of breakage; their rates are added.
#[derive(Debug)]
#[must_use]
pub struct Pbe2Builder {
    grid: Grid2,
    aggregation: Vec<Aggregation2>,
    breakage: Vec<Breakage2>,
    growth: Vec<Growth2>,
    source: Vec<Source2>,
    flow: Vec<Flow2>,
    threads: usize,
}

impl Pbe2Builder {
    /// Set the number of threads for aggregation (default: 1).
    ///
    /// Aggregation needs most of the time, because all pairs of cells are added. With 40x40 cells or
    /// more, this sum is about 4 times faster with 6 threads on 6 cores. The results do not depend on the
    /// number of threads. More threads than cores of the processor are not useful, and neither are several
    /// threads if many equations are solved at the same time.
    ///
    /// The other terms, and the functions of the user, always use the thread of the caller.
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }

    /// Add aggregation.
    pub fn aggregation(mut self, term: Aggregation2) -> Self {
        self.aggregation.push(term);
        self
    }

    /// Add breakage.
    pub fn breakage(mut self, term: Breakage2) -> Self {
        self.breakage.push(term);
        self
    }

    /// Add growth, and nucleation in the first cell of the grid.
    pub fn growth(mut self, term: Growth2) -> Self {
        self.growth.push(term);
        self
    }

    /// Add a source.
    pub fn source(mut self, term: Source2) -> Self {
        self.source.push(term);
        self
    }

    /// Add inflow, outflow and change of volume.
    pub fn flow(mut self, term: Flow2) -> Self {
        self.flow.push(term);
        self
    }

    /// Prepare the equation.
    ///
    /// # Errors
    ///
    /// If a term is not valid for the grid, if aggregation and breakage do not conserve the same moments,
    /// or if there is more than one flow.
    pub fn build(self) -> Result<Pbe2> {
        check_moments(
            "moments",
            (self.aggregation.iter().map(Aggregation2::conserved_moments))
                .chain(self.breakage.iter().map(Breakage2::conserved_moments)),
        )?;
        if self.flow.len() > 1 {
            return Err(Error::invalid("flow", "there can be only one flow term"));
        }

        if self.threads == 0 {
            return Err(Error::invalid("threads", "there must be at least 1"));
        }

        let grid = &self.grid;
        Ok(Pbe2 {
            aggregation: collect(self.aggregation, |term| {
                let mut term = term.on(grid)?;
                term.set_threads(self.threads);
                Ok(term)
            })?,
            breakage: collect(self.breakage, |term| term.on(grid))?,
            growth: collect(self.growth, |term| term.on(grid))?,
            source: collect(self.source, |term| term.on(grid))?,
            flow: collect(self.flow, |term| term.on(grid))?.pop(),
            grid: self.grid,
        })
    }
}
