//! Growth for two internal coordinates, by finite volumes with WENO reconstruction.

use std::fmt;

use super::growth::Line;
use super::{OutOfDomain, Stored, check_not_negative};
use crate::error::{Error, Result, check_len};
use crate::function::{Function, Pointwise};
use crate::grid::AVERAGE_POINTS;
use crate::grid2::Grid2;
use crate::scalar::{Dual, Scalar};
use crate::weno::{WINDOW, window_index};

/// Growth of particles with two internal coordinates, and nucleation at the lower limits of the grid.
///
/// The rate of change of the number density `u` is
///
/// ```text
/// du/dt = -d(g1 u)/dx1 - d(g2 u)/dx2
/// ```
///
/// where `g1(x1, x2, t, y)` and `g2(x1, x2, t, y)` are the growth rates, `dx1/dt` and `dx2/dt` of a particle. They
/// can be negative (dissolution, evaporation), and change sign in the domain. If only one coordinate grows, the
/// other rate is 0.
///
/// # Method
///
/// Each row and each column of cells is a line with the method of [`Growth`](super::Growth): the density at the
/// edges is obtained by a WENO reconstruction of order 5 ([Shu, 1998](https://doi.org/10.1007/BFb0096355)). The
/// flux through an edge is this density multiplied by the average of the growth rate over the edge. The fluxes
/// of all rows and columns are computed for the same time, without splitting.
///
/// For smooth distributions on uniform grids, the order is 5 if `g1` depends only on `x1`, and `g2` only on `x2`.
/// Otherwise it is 2, because the density and the rate are averaged separately over each edge. With less than
/// about 50 cells per coordinate this additional error is small, and the errors decrease with a
/// higher order.
///
/// Nuclei can form a line of particles that is much narrower than the cells. Then the widths of adjacent cells
/// should differ by less than a factor of 1.5. With a factor of 1.7, order 5 amplifies rounding errors: the
/// number of particles is right, but 10% of them are in other cells. Order 3 does not have this problem.
///
/// All particles of a cell are spread over it, also in the cells with pivots at 0, see
/// [`Grid2::pivots_at_start`]. Growth therefore cannot represent pure particles exactly.
///
/// # Limits of the grid
///
/// - No particles enter from outside, except the nuclei given by [`nucleation`](Self::nucleation).
/// - Particles that reach a limit leave the domain (default), or stay in the nearest cell, see
///   [`out_of_domain`](Self::out_of_domain).
///
/// # Examples
///
/// ```
/// use pbelib::{Grid1, Grid2, terms::Growth2};
///
/// // Length and width of crystals
/// let grid = Grid2::new(Grid1::linear(0.0, 10.0, 50)?, Grid1::linear(0.0, 5.0, 40)?);
/// let u = grid.cell_averages(|x1, x2| (-x1 - 4.0 * x2).exp())?;
///
/// // All rates proportional to a variable of the environment
/// let mut term = Growth2::new(|_x1, _x2, _t, y| 0.5 * y[0], |_x1, _x2, _t, y| 0.1 * y[0])
///     .nucleation(|_t, y| 3.0 * y[0])
///     .on(&grid)?;
/// let rates = term.rates(0.0, &u, &[2.0])?;
///
/// // The number of particles increases due to nucleation
/// assert_eq!(rates.nucleation, 6.0);
/// assert!((grid.moment(rates.net, [0.0, 0.0])? - 6.0).abs() < 1e-4);
/// # Ok::<(), pbelib::Error>(())
/// ```
pub struct Growth2 {
    rates: [Box<dyn Function<2>>; 2],
    nucleation: Option<Box<dyn Function<2>>>,
    order: usize,
    out_of_domain: OutOfDomain,
}

impl Growth2 {
    /// Define growth with closures for the rates of both coordinates, `g1(x1, x2, t, y)` and
    /// `g2(x1, x2, t, y)`.
    #[must_use]
    pub fn new(
        rate1: impl Fn(f64, f64, f64, &[f64]) -> f64 + Send + Sync + 'static,
        rate2: impl Fn(f64, f64, f64, &[f64]) -> f64 + Send + Sync + 'static,
    ) -> Self {
        Self::from_functions(Pointwise(rate1), Pointwise(rate2))
    }

    /// Define growth with any [`Function`] for the rates of both coordinates.
    #[must_use]
    pub fn from_functions(
        rate1: impl Function<2> + 'static,
        rate2: impl Function<2> + 'static,
    ) -> Self {
        Self {
            rates: [Box::new(rate1), Box::new(rate2)],
            nucleation: None,
            order: 5,
            out_of_domain: OutOfDomain::default(),
        }
    }

    /// Set the nucleation rate `B(t, y)`: the number of particles that are formed at the lower limits of both
    /// coordinates, per unit of time and volume of the system. They enter the first cell, for any growth rates.
    /// Negative values are taken as 0.
    ///
    /// For nuclei with a distribution of sizes, use a source.
    #[must_use]
    pub fn nucleation(self, rate: impl Fn(f64, &[f64]) -> f64 + Send + Sync + 'static) -> Self {
        let rate = move |_: f64, _: f64, t: f64, y: &[f64]| rate(t, y);
        self.nucleation_from_function(Pointwise(rate))
    }

    /// Set the nucleation rate with any [`Function`]. It is evaluated at the lower limits of the grid.
    /// Negative values are an error if the function is invariant.
    #[must_use]
    pub fn nucleation_from_function(mut self, rate: impl Function<2> + 'static) -> Self {
        self.nucleation = Some(Box::new(rate));
        self
    }

    /// Set the order of the reconstruction: 1, 3 or 5 (default). With order 1, there are no oscillations
    /// at all, but discontinuities are smeared over many cells.
    #[must_use]
    pub fn order(mut self, order: usize) -> Self {
        self.order = order;
        self
    }

    /// Set what happens to particles that reach a limit of the grid (default: they leave the domain).
    /// [`OutOfDomain::Move`] keeps them in the first or last cells of that coordinate.
    #[must_use]
    pub fn out_of_domain(mut self, rule: OutOfDomain) -> Self {
        self.out_of_domain = rule;
        self
    }

    /// Prepare the term for a grid.
    ///
    /// # Errors
    ///
    /// If the order is not 1, 3 or 5, or if a rate is [`Invariant`](crate::function::Invariant) and not
    /// valid.
    pub fn on(self, grid: &Grid2) -> Result<GrowthTerm2> {
        GrowthTerm2::new(self, grid)
    }
}

impl fmt::Debug for Growth2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Growth2")
            .field("nucleation", &self.nucleation.is_some())
            .field("order", &self.order)
            .field("out_of_domain", &self.out_of_domain)
            .finish_non_exhaustive()
    }
}

/// Rates of growth for two internal coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct GrowthRates2<'a> {
    /// Rate of change of the number density, as cell averages.
    pub net: &'a [f64],
    /// Number of particles that cross each edge of the cells per unit of time and volume of the system, for
    /// both coordinates; positive towards larger values. For a grid with `[n1, n2]` cells, the edge `i` of
    /// `x1` next to the cells `j` of `x2` has the index `i * n2 + j` in `fluxes[0]`, and the edge `j` of `x2` next
    /// to the cells `i` of `x1` has the index `i * (n2 + 1) + j` in `fluxes[1]`. Nucleation is not included.
    pub fluxes: [&'a [f64]; 2],
    /// Number of nuclei that enter the first cell per unit of time and volume of the system.
    pub nucleation: f64,
}

/// Growth on a given grid with two internal coordinates. Created by [`Growth2::on`].
pub struct GrowthTerm2 {
    directions: [Direction; 2],
    nucleation: Option<Stored<2>>,
    grid: Grid2,
    net: Vec<f64>,
}

/// Growth along one coordinate.
struct Direction {
    axis: usize,
    line: Line,
    /// Growth rate at the points of the quadrature of all edges.
    points: Stored<2>,
    /// Weights of the points, divided by the length of the edge.
    weights: Vec<f64>,
    /// Average of the growth rate over each edge.
    rates: Vec<f64>,
    fluxes: Vec<f64>,
}

/// Position of a cell in its line along one coordinate.
struct Position {
    /// Index of the cell in the line.
    i: usize,
    /// Index of the first cell of the line, and distance between its cells.
    first: usize,
    stride: usize,
    /// Index of the edge before the cell. The distance to the next one is `stride` too.
    edge: usize,
}

/// Position of the cell `(i, j)` in the line along the coordinate `axis`, for `n2` cells of `x2`.
fn position(axis: usize, i: usize, j: usize, n2: usize) -> Position {
    if axis == 0 {
        Position {
            i,
            first: j,
            stride: n2,
            edge: i * n2 + j,
        }
    } else {
        Position {
            i: j,
            first: i * n2,
            stride: 1,
            edge: i * (n2 + 1) + j,
        }
    }
}

impl GrowthTerm2 {
    fn new(definition: Growth2, grid: &Grid2) -> Result<Self> {
        let [rate1, rate2] = definition.rates;
        let direction = |axis, rate| {
            Direction::new(axis, rate, grid, definition.order, definition.out_of_domain)
        };
        let corner = || [0, 1].map(|axis| vec![grid.axes()[axis].edges()[0]]);
        let mut term = Self {
            directions: [direction(0, rate1)?, direction(1, rate2)?],
            nucleation: definition
                .nucleation
                .map(|function| Stored::new(function, corner())),
            grid: grid.clone(),
            net: vec![0.0; grid.ncells()],
        };
        // Errors of invariant functions can be found now, and the values are kept
        for direction in &mut term.directions {
            if direction.points.function.is_invariant() {
                direction.update(0.0, &[])?;
            }
        }
        if term
            .nucleation
            .as_ref()
            .is_some_and(|b| b.function.is_invariant())
        {
            term.update_nucleation(0.0, &[])?;
        }
        Ok(term)
    }

    /// Compute the rate of change of the number density.
    ///
    /// The functions are evaluated only if `t` or `y` is not the same as in the last call.
    ///
    /// # Arguments
    ///
    /// - `t`: time.
    /// - `u`: cell averages of the number density.
    /// - `y`: environment variables.
    ///
    /// # Errors
    ///
    /// If the length of `u` is not the number of cells, or if a function fails or is not finite. At the
    /// lower limit of its coordinate, a growth rate can be `+∞`, for example for `g1 = 1/x1`, because no
    /// particles enter there.
    pub fn rates(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<GrowthRates2<'_>> {
        let [n1, n2] = self.grid.shape();
        check_len("u", u, self.grid.ncells())?;
        self.update(t, y)?;

        let nucleation = self.nuclei();
        self.net.fill(0.0);
        for axis in 0..2 {
            let widths = self.grid.axes()[1 - axis].widths();
            let mut fluxes = std::mem::take(&mut self.directions[axis].fluxes);
            fluxes.fill(0.0);
            let cells = || (0..n1).flat_map(|i| (0..n2).map(move |j| (i, j)));
            for (i, j) in cells() {
                let position = position(axis, i, j, n2);
                let width = widths[if axis == 0 { j } else { i }];
                let (before, after) = self.outflow(axis, i * n2 + j, &position, width, |k| u[k]);
                fluxes[position.edge] += before * width;
                fluxes[position.edge + position.stride] += after * width;
            }
            for (i, j) in cells() {
                let Position { edge, stride, .. } = position(axis, i, j, n2);
                self.net[i * n2 + j] += fluxes[edge] - fluxes[edge + stride];
            }
            self.directions[axis].fluxes = fluxes;
        }
        self.net[0] += nucleation;
        for (net, area) in self.net.iter_mut().zip(self.grid.areas()) {
            *net /= area;
        }
        Ok(GrowthRates2 {
            net: &self.net,
            fluxes: self.directions.each_ref().map(|d| d.fluxes.as_slice()),
            nucleation,
        })
    }

    /// Give all derivatives of the net rate to `add(row, column, value)`, where `column` is the index of `u`, and
    /// `row` that of the rate of change. Values for the same position have to be added. The particles that leave
    /// the grid are given to `leave(limit, column, value)`, where `limit` is 0 and 1 for the lower and upper
    /// limits of `x1`, and 2 and 3 for those of `x2`.
    pub(crate) fn add_jacobian(
        &mut self,
        t: f64,
        u: &[f64],
        y: &[f64],
        mut add: impl FnMut(usize, usize, f64),
        mut leave: impl FnMut(usize, usize, f64),
    ) -> Result<()> {
        let [n1, n2] = self.grid.shape();
        check_len("u", u, self.grid.ncells())?;
        self.update(t, y)?;
        let areas = self.grid.areas();
        for axis in 0..2 {
            let widths = self.grid.axes()[1 - axis].widths();
            let n = self.directions[axis].line.ncells;
            for cell in 0..n1 * n2 {
                let (i, j) = (cell / n2, cell % n2);
                let position = position(axis, i, j, n2);
                let width = widths[if axis == 0 { j } else { i }];
                let mut variable = 0;
                let (before, after) = self.outflow(axis, cell, &position, width, |k| {
                    variable += 1;
                    Dual::<WINDOW>::variable(u[k], variable - 1)
                });
                for k in 0..WINDOW {
                    let column = position.cell(window_index(position.i, k, n));
                    let (before, after) =
                        (before.derivatives[k] * width, after.derivatives[k] * width);
                    add(cell, column, (before - after) / areas[cell]);
                    if position.i > 0 {
                        let neighbor = cell - position.stride;
                        add(neighbor, column, -before / areas[neighbor]);
                    } else {
                        leave(2 * axis, column, -before);
                    }
                    if position.i + 1 < n {
                        let neighbor = cell + position.stride;
                        add(neighbor, column, after / areas[neighbor]);
                    } else {
                        leave(2 * axis + 1, column, after);
                    }
                }
            }
        }
        Ok(())
    }

    /// Evaluate the functions of the user.
    fn update(&mut self, t: f64, y: &[f64]) -> Result<()> {
        for direction in &mut self.directions {
            direction.update(t, y)?;
        }
        self.update_nucleation(t, y)
    }

    fn update_nucleation(&mut self, t: f64, y: &[f64]) -> Result<()> {
        if let Some(nucleation) = &mut self.nucleation {
            let invariant = nucleation.function.is_invariant();
            nucleation.update(t, y, |b| {
                check_not_negative("nucleation rate", b, invariant)
            })?;
        }
        Ok(())
    }

    fn nuclei(&self) -> f64 {
        self.nucleation.as_ref().map_or(0.0, |rate| rate.values[0])
    }

    /// Fluxes along one coordinate of the particles that leave a cell, per length of its edges, see
    /// [`Line::outflow`]. `u` gives the density of each cell of the window, in order.
    fn outflow<T: Scalar>(
        &self,
        axis: usize,
        cell: usize,
        position: &Position,
        width: f64,
        mut u: impl FnMut(usize) -> T,
    ) -> (T, T) {
        let direction = &self.directions[axis];
        let n = direction.line.ncells;
        let window = std::array::from_fn(|k| u(position.cell(window_index(position.i, k, n))));
        let rates = [
            direction.rates[position.edge],
            direction.rates[position.edge + position.stride],
        ];
        // As if all nuclei came from outside along this coordinate, which is right if the other one does not
        // grow. It is only used to limit the density at the edges of the first cell
        let nuclei = if cell == 0 {
            self.nuclei() / width
        } else {
            0.0
        };
        direction.line.outflow(position.i, &window, rates, nuclei)
    }
}

impl Position {
    /// Index of the cell at position `i` of the same line.
    fn cell(&self, i: usize) -> usize {
        self.first + i * self.stride
    }
}

impl Direction {
    fn new(
        axis: usize,
        rate: Box<dyn Function<2>>,
        grid: &Grid2,
        order: usize,
        rule: OutOfDomain,
    ) -> Result<Self> {
        let edges = grid.axes()[axis].edges();
        // Points along the edges, for each cell of the other coordinate
        let (points, weights) = grid.axes()[1 - axis].average_points();
        let cells = || {
            points
                .chunks(AVERAGE_POINTS)
                .zip(weights.chunks(AVERAGE_POINTS))
        };
        let (mut x, mut all_weights): ([Vec<f64>; 2], _) = ([vec![], vec![]], vec![]);
        let mut add = |edge: f64, (points, weights): (&[f64], &[f64])| {
            for (point, weight) in points.iter().zip(weights) {
                x[axis].push(edge);
                x[1 - axis].push(*point);
                all_weights.push(*weight);
            }
        };
        // In the order of the edges, see `GrowthRates2`
        if axis == 0 {
            for edge in edges {
                for cell in cells() {
                    add(*edge, cell);
                }
            }
        } else {
            for cell in cells() {
                for edge in edges {
                    add(*edge, cell);
                }
            }
        }
        let n = all_weights.len() / AVERAGE_POINTS;
        Ok(Self {
            axis,
            line: Line::new(edges, order, rule)?,
            points: Stored::new(rate, x),
            weights: all_weights,
            rates: vec![0.0; n],
            fluxes: vec![0.0; n],
        })
    }

    fn update(&mut self, t: f64, y: &[f64]) -> Result<()> {
        let Self {
            points,
            weights,
            rates,
            line,
            axis,
            ..
        } = self;
        // Whether an edge is at the lower limit of the coordinate that grows
        let n = line.ncells;
        let ncells = rates.len() / (n + 1);
        let is_lower = |edge: usize| {
            if *axis == 0 {
                edge < ncells
            } else {
                edge.is_multiple_of(n + 1)
            }
        };
        points.update(t, y, |g| {
            // At the lower limit, only a negative rate is multiplied by a density
            let valid = |(i, g): (usize, &f64)| {
                g.is_finite() || (*g == f64::INFINITY && is_lower(i / AVERAGE_POINTS))
            };
            if let Some(index) = g.iter().enumerate().position(|g| !valid(g)) {
                return Err(Error::NotFinite {
                    name: "growth rate",
                    index,
                });
            }
            let cells = g.chunks(AVERAGE_POINTS).zip(weights.chunks(AVERAGE_POINTS));
            for (rate, (g, weights)) in rates.iter_mut().zip(cells) {
                let average = |value: fn(f64) -> f64| -> f64 {
                    let pairs = g.iter().zip(weights);
                    pairs.map(|(g, weight)| value(*g) * weight).sum()
                };
                *rate = average(|g| g);
                // Particles can still leave at the other points of an edge at the lower limit
                if *rate == f64::INFINITY && g.iter().any(|g| *g < 0.0) {
                    *rate = average(|g| g.min(0.0));
                }
            }
            Ok(())
        })?;
        Ok(())
    }
}

impl fmt::Debug for GrowthTerm2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GrowthTerm2")
            .field("shape", &self.grid.shape())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Grid1;

    #[test]
    fn derivatives() {
        let grid = Grid2::new(
            Grid1::geometric(0.0, 5.0, 1.2, 7).unwrap(),
            Grid1::linear(0.0, 3.0, 6).unwrap(),
        );
        let n = grid.ncells();
        let u: Vec<f64> = (0..n).map(|i| 2.0 + (0.7 * i as f64).sin()).collect();
        let (t, y) = (0.5, [2.0]);
        for rule in [OutOfDomain::Discard, OutOfDomain::Move] {
            // Particles enter and leave at all limits
            for phase in [0.0, 1.5, 3.0, 4.5] {
                let mut term = Growth2::new(
                    move |x1, x2, t, y| t * y[0] * (x1 + phase).cos() + 0.1 * x2,
                    move |x1, x2, _, _| (2.0 * x2 - phase).sin() - 0.1 * x1,
                )
                .nucleation(|_, y| y[0])
                .out_of_domain(rule)
                .on(&grid)
                .unwrap();
                let mut jacobian = vec![0.0; n * n];
                let mut leaving = vec![0.0; 4 * n];
                term.add_jacobian(
                    t,
                    &u,
                    &y,
                    |i, j, value| jacobian[i * n + j] += value,
                    |limit, j, value| leaving[limit * n + j] += value,
                )
                .unwrap();
                for j in 0..n {
                    let h = 1e-6;
                    let mut shifted = |h: f64| {
                        let mut u = u.clone();
                        u[j] += h;
                        let rates = term.rates(t, &u, &y).unwrap();
                        let [f1, f2] = rates.fluxes;
                        let sum = |fluxes: &[f64], first, step| -> f64 {
                            fluxes.iter().skip(first).step_by(step).sum()
                        };
                        let limits = [
                            -f1[..6].iter().sum::<f64>(),
                            f1[7 * 6..].iter().sum(),
                            -sum(f2, 0, 7),
                            sum(f2, 6, 7),
                        ];
                        (rates.net.to_vec(), limits)
                    };
                    let (after, before) = (shifted(h), shifted(-h));
                    for i in 0..n {
                        let expected = (after.0[i] - before.0[i]) / (2.0 * h);
                        let exact = jacobian[i * n + j];
                        assert!(
                            (exact - expected).abs() < 1e-7,
                            "{i} {j}: {exact} != {expected}"
                        );
                    }
                    for limit in 0..4 {
                        let expected = (after.1[limit] - before.1[limit]) / (2.0 * h);
                        let exact = leaving[limit * n + j];
                        assert!(
                            (exact - expected).abs() < 1e-7,
                            "{limit} {j}: {exact} != {expected}"
                        );
                    }
                }
            }
        }
    }
}
