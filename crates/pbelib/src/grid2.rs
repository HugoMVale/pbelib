//! Grids for two internal coordinates.

use crate::error::{Error, Result, check_finite, check_len};
use crate::function::Function;
use crate::grid::{AVERAGE_POINTS, Grid1, average};

/// One of two internal coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// The first coordinate, `x1`.
    X1,
    /// The second coordinate, `x2`.
    X2,
}

/// Grid with two internal coordinates, `x1` and `x2`, divided into rectangular cells.
///
/// It has a [`Grid1`] for each coordinate. All values of the cells are stored in one vector, where `x2`
/// changes fastest: for a grid with `[n1, n2]` cells, the cell `(i, j)` has the index `i * n2 + j`.
///
/// In aggregation and breakage, all particles of a cell are taken to be at one point, its *pivot*. This
/// is the center of the cell, unless it is changed by [`pivots_at_start`](Self::pivots_at_start).
///
/// # Examples
///
/// ```
/// use pbelib::{Grid1, Grid2};
///
/// // Masses of two components
/// let grid = Grid2::new(Grid1::linear(0.0, 20.0, 40)?, Grid1::linear(0.0, 30.0, 50)?);
/// assert_eq!((grid.shape(), grid.ncells()), ([40, 50], 2000));
///
/// let u = grid.cell_averages(|x1, x2| (-x1 - x2).exp())?;
/// let (number, mass1) = (grid.moment(&u, [0.0, 0.0])?, grid.moment(&u, [1.0, 0.0])?);
/// assert!((number - 1.0).abs() < 1e-6 && (mass1 - 1.0).abs() < 0.03);
/// # Ok::<(), pbelib::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Grid2 {
    axes: [Grid1; 2],
    pivots: [Vec<f64>; 2],
    areas: Vec<f64>,
}

impl Grid2 {
    /// Create a grid from those of both coordinates.
    #[must_use]
    pub fn new(x1: Grid1, x2: Grid1) -> Self {
        let areas = product(x1.widths(), x2.widths()).collect();
        Self {
            pivots: [x1.centers().to_vec(), x2.centers().to_vec()],
            axes: [x1, x2],
            areas,
        }
    }

    /// Choose, for each coordinate, whether the pivots of the first cells are at 0 instead of at their
    /// center (default: no).
    ///
    /// Use it if the coordinates are the amounts of two components, and there are pure particles. The
    /// first cells of `x2` then represent particles without the second component, and those formed from
    /// two of them have exactly none of it either. With the pivot at the center, they would have a small
    /// amount.
    ///
    /// # Errors
    ///
    /// If a coordinate with this option does not start at 0.
    ///
    /// # Examples
    ///
    /// ```
    /// use pbelib::{Grid1, Grid2};
    ///
    /// // A first cell for pure particles, and then a logarithmic grid
    /// let mut edges = vec![0.0];
    /// edges.extend(Grid1::logarithmic(1e-3, 1e3, 30)?.edges());
    /// let axis = Grid1::from_edges(edges)?;
    ///
    /// let grid = Grid2::new(axis.clone(), axis).pivots_at_start([true, true])?;
    /// assert_eq!(grid.pivots()[0][0], 0.0);
    /// # Ok::<(), pbelib::Error>(())
    /// ```
    pub fn pivots_at_start(mut self, at_start: [bool; 2]) -> Result<Self> {
        for ((axis, pivots), at_start) in self.axes.iter().zip(&mut self.pivots).zip(at_start) {
            if at_start && axis.edges()[0] != 0.0 {
                return Err(Error::invalid(
                    "pivots_at_start",
                    format!("the grid must start at 0, not {}", axis.edges()[0]),
                ));
            }
            pivots[0] = if at_start { 0.0 } else { axis.centers()[0] };
        }
        Ok(self)
    }

    /// Number of cells.
    #[must_use]
    pub fn ncells(&self) -> usize {
        self.areas.len()
    }

    /// Number of cells of each coordinate.
    #[must_use]
    pub fn shape(&self) -> [usize; 2] {
        [self.axes[0].ncells(), self.axes[1].ncells()]
    }

    /// Grids of both coordinates.
    #[must_use]
    pub fn axes(&self) -> &[Grid1; 2] {
        &self.axes
    }

    /// Pivots of both coordinates. The pivot of the cell `(i, j)` is `(pivots[0][i], pivots[1][j])`.
    #[must_use]
    pub fn pivots(&self) -> [&[f64]; 2] {
        [&self.pivots[0], &self.pivots[1]]
    }

    /// Areas of the cells. The number of particles in a cell is its area multiplied by the average of
    /// the number density.
    #[must_use]
    pub fn areas(&self) -> &[f64] {
        &self.areas
    }

    /// Average of a function `f(x1, x2)` over each cell, by Gauss-Legendre quadrature with 5x5 points.
    ///
    /// This converts an initial number density to the state vector `u`. If the function has
    /// discontinuities, place them at edges of the grid; otherwise the averages of those cells are
    /// inaccurate.
    ///
    /// # Errors
    ///
    /// If a value of the function is not finite.
    pub fn cell_averages(&self, mut f: impl FnMut(f64, f64) -> f64) -> Result<Vec<f64>> {
        let ([x1, x2], weights) = self.average_points();
        let values: Vec<f64> = x1.iter().zip(&x2).map(|(x1, x2)| f(*x1, *x2)).collect();
        average(&weights, &values, AVERAGE_POINTS.pow(2))
    }

    /// The same as [`cell_averages`](Self::cell_averages), with any [`Function`]. It is evaluated for
    /// `t = 0`, without environment variables.
    ///
    /// # Errors
    ///
    /// If the function fails, or if one of its values is not finite.
    pub fn cell_averages_from_function(&self, f: &impl Function<2>) -> Result<Vec<f64>> {
        let ([x1, x2], weights) = self.average_points();
        let mut values = vec![0.0; x1.len()];
        f.evaluate([&x1, &x2], 0.0, &[], &mut values)?;
        average(&weights, &values, AVERAGE_POINTS.pow(2))
    }

    /// Coordinates of the points where a function has to be evaluated to compute its averages, one cell
    /// after the other, and their weights.
    pub(crate) fn average_points(&self) -> ([Vec<f64>; 2], Vec<f64>) {
        let [(x1, w1), (x2, w2)] = [&self.axes[0], &self.axes[1]].map(Grid1::average_points);
        let (mut points, mut weights) = ([vec![], vec![]], vec![]);
        for (x1, w1) in x1.chunks(AVERAGE_POINTS).zip(w1.chunks(AVERAGE_POINTS)) {
            for (x2, w2) in x2.chunks(AVERAGE_POINTS).zip(w2.chunks(AVERAGE_POINTS)) {
                for (x1, x2) in pairs(x1, x2) {
                    points[0].push(x1);
                    points[1].push(x2);
                }
                weights.extend(product(w1, w2));
            }
        }
        (points, weights)
    }

    /// Cell averages of a distribution of pure particles, which have only the component of `axis`.
    /// `f(x)` is its number density with respect to the amount of that component.
    ///
    /// All of them are in the first cells of the other coordinate. To add them to other particles, add
    /// the results.
    ///
    /// # Errors
    ///
    /// If the other coordinate has no pivot at 0, see [`pivots_at_start`](Self::pivots_at_start), or if a
    /// value of the function is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use pbelib::{Axis, Grid1, Grid2};
    ///
    /// let axis = Grid1::linear(0.0, 20.0, 50)?;
    /// let grid = Grid2::new(axis.clone(), axis).pivots_at_start([true, true])?;
    /// let u = grid.pure_averages(Axis::X1, |x1| (-x1).exp())?;
    /// assert!((grid.moment(&u, [0.0, 0.0])? - 1.0).abs() < 1e-8);
    /// assert_eq!(grid.moment(&u, [0.0, 1.0])?, 0.0);
    /// # Ok::<(), pbelib::Error>(())
    /// ```
    pub fn pure_averages(&self, axis: Axis, f: impl FnMut(f64) -> f64) -> Result<Vec<f64>> {
        self.place_pure(axis, |grid| grid.cell_averages(f))
    }

    /// The same as [`pure_averages`](Self::pure_averages), with any [`Function`]. It is evaluated for
    /// `t = 0`, without environment variables.
    ///
    /// # Errors
    ///
    /// The same as for [`pure_averages`](Self::pure_averages), or if the function fails.
    pub fn pure_averages_from_function(
        &self,
        axis: Axis,
        f: &impl Function<1>,
    ) -> Result<Vec<f64>> {
        self.place_pure(axis, |grid| grid.cell_averages_from_function(f))
    }

    /// Put the averages for one coordinate in the first cells of the other one.
    fn place_pure(
        &self,
        axis: Axis,
        averages: impl FnOnce(&Grid1) -> Result<Vec<f64>>,
    ) -> Result<Vec<f64>> {
        let (this, other) = (axis as usize, 1 - axis as usize);
        if self.pivots[other][0] != 0.0 {
            return Err(Error::invalid(
                "axis",
                "pure particles require that the other coordinate has a pivot at 0",
            ));
        }
        let averages = averages(&self.axes[this])?;
        let width = self.axes[other].widths()[0];
        let n2 = self.shape()[1];
        let mut u = vec![0.0; self.ncells()];
        for (k, average) in averages.iter().enumerate() {
            let cell = match axis {
                Axis::X1 => k * n2,
                Axis::X2 => k,
            };
            u[cell] = average / width;
        }
        Ok(u)
    }

    /// Number density of all particles with respect to one coordinate only, as averages over the cells
    /// of its [grid](Self::axes). It is the sum over the cells of the other coordinate.
    ///
    /// # Errors
    ///
    /// If the length of `u` is not the number of cells.
    pub fn marginal(&self, u: &[f64], axis: Axis) -> Result<Vec<f64>> {
        check_len("u", u, self.ncells())?;
        let [n1, n2] = self.shape();
        let mut marginal = vec![0.0; self.shape()[axis as usize]];
        for i in 0..n1 {
            for j in 0..n2 {
                let (cell, width) = match axis {
                    Axis::X1 => (i, self.axes[1].widths()[j]),
                    Axis::X2 => (j, self.axes[0].widths()[i]),
                };
                marginal[cell] += u[i * n2 + j] * width;
            }
        }
        Ok(marginal)
    }

    /// Moment of a number density `u`, given by its cell averages:
    ///
    /// ```text
    /// M = sum(u[i, j] * areas[i, j] * pivots[0][i]^orders[0] * pivots[1][j]^orders[1])
    /// ```
    ///
    /// The particles of a cell are taken to be at its pivot. For this definition, aggregation and
    /// breakage are exactly conservative.
    ///
    /// # Errors
    ///
    /// If the length of `u` is not the number of cells, or if a power is not finite (a negative
    /// pivot with a fractional order, or a pivot at 0 with a negative order).
    pub fn moment(&self, u: &[f64], orders: [f64; 2]) -> Result<f64> {
        check_len("u", u, self.ncells())?;
        let power = |axis: usize| -> Vec<f64> {
            let pivots = self.pivots[axis].iter();
            pivots.map(|x| x.powf(orders[axis])).collect()
        };
        let powers = [power(0), power(1)];
        check_finite("pivots^order", &powers[0])?;
        check_finite("pivots^order", &powers[1])?;
        Ok(u.iter()
            .zip(&self.areas)
            .zip(product(&powers[0], &powers[1]))
            .map(|((u, area), power)| u * area * power)
            .sum())
    }
}

/// All pairs of values, where the second changes fastest.
fn pairs<'a>(a: &'a [f64], b: &'a [f64]) -> impl Iterator<Item = (f64, f64)> + 'a {
    a.iter().flat_map(move |&a| b.iter().map(move |&b| (a, b)))
}

/// Products of all pairs of values, where the second changes fastest.
fn product<'a>(a: &'a [f64], b: &'a [f64]) -> impl Iterator<Item = f64> + 'a {
    pairs(a, b).map(|(a, b)| a * b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::function::Invariant;

    /// Different in both coordinates, to find exchanged indices.
    fn grid() -> Grid2 {
        Grid2::new(
            Grid1::geometric(0.0, 3.0, 1.3, 4).unwrap(),
            Grid1::linear(0.0, 2.0, 3).unwrap(),
        )
    }

    fn assert_all_close(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert!((a - b).abs() <= 1e-13 * b.abs(), "{a} != {b}");
        }
    }

    #[allow(clippy::needless_range_loop)] // Clearer with indices
    #[test]
    fn order_of_the_cells() {
        let grid = grid();
        assert_eq!((grid.shape(), grid.ncells()), ([4, 3], 12));
        let u = grid.cell_averages(|x1, x2| x1 + 100.0 * x2).unwrap();
        // The average of a linear function is its value at the center
        let [x1, x2] = grid.pivots();
        for i in 0..4 {
            for j in 0..3 {
                let cell = i * 3 + j;
                assert_all_close(&u[cell..=cell], &[x1[i] + 100.0 * x2[j]]);
                let area = grid.axes()[0].widths()[i] * grid.axes()[1].widths()[j];
                assert_all_close(&grid.areas()[cell..=cell], &[area]);
            }
        }
    }

    /// Averages, moments and marginal distributions of products are those of one coordinate.
    #[test]
    fn products() {
        let grid = grid();
        let (f, g) = (|x: f64| (-x).exp(), |x: f64| (1.0 + x).ln());
        let u = grid.cell_averages(|x1, x2| f(x1) * g(x2)).unwrap();
        let [a1, a2] = grid.axes();
        let (u1, u2) = (a1.cell_averages(f).unwrap(), a2.cell_averages(g).unwrap());
        assert_all_close(&u, &product(&u1, &u2).collect::<Vec<_>>());
        assert_eq!(
            u,
            grid.cell_averages_from_function(&Invariant(|x1, x2| f(x1) * g(x2)))
                .unwrap()
        );

        for orders in [[0.0, 0.0], [1.0, 2.0], [0.5, 3.0]] {
            let expected = a1.moment(&u1, orders[0]).unwrap() * a2.moment(&u2, orders[1]).unwrap();
            assert_all_close(&[grid.moment(&u, orders).unwrap()], &[expected]);
        }

        let (n1, n2) = (a1.moment(&u1, 0.0).unwrap(), a2.moment(&u2, 0.0).unwrap());
        let scaled = |u: &[f64], n: f64| -> Vec<f64> { u.iter().map(|u| u * n).collect() };
        assert_all_close(&grid.marginal(&u, Axis::X1).unwrap(), &scaled(&u1, n2));
        assert_all_close(&grid.marginal(&u, Axis::X2).unwrap(), &scaled(&u2, n1));
    }

    #[test]
    fn pure_particles() {
        let grid = grid().pivots_at_start([true, true]).unwrap();
        for (axis, orders) in [(Axis::X1, [1.0, 0.0]), (Axis::X2, [0.0, 1.0])] {
            let u = grid.pure_averages(axis, |x| x * x).unwrap();
            let this = &grid.axes()[axis as usize];
            let pure = this.cell_averages(|x| x * x).unwrap();
            let same = grid.pure_averages_from_function(axis, &Invariant(|x: f64| x * x));
            assert_eq!(same.unwrap(), u);
            assert_all_close(&grid.marginal(&u, axis).unwrap(), &pure);
            assert!(grid.moment(&u, orders).unwrap() > 0.0);
            assert_eq!(grid.moment(&u, [orders[1], orders[0]]).unwrap(), 0.0);
        }
    }

    #[test]
    fn pivots() {
        let centers = grid().pivots().map(<[f64]>::to_vec);
        let changed = grid().pivots_at_start([false, true]).unwrap();
        assert_eq!(changed.pivots()[0], centers[0]);
        assert_eq!(
            (changed.pivots()[1][0], &changed.pivots()[1][1..]),
            (0.0, &centers[1][1..])
        );
        assert_ne!(changed, grid());
        assert_eq!(changed.pivots_at_start([false, false]).unwrap(), grid());
        // Only the coordinate that has the pivot at 0 represents pure particles
        let changed = grid().pivots_at_start([false, true]).unwrap();
        assert!(changed.pure_averages(Axis::X1, |_| 1.0).is_ok());
        assert!(changed.pure_averages(Axis::X2, |_| 1.0).is_err());
    }

    #[test]
    fn errors() {
        let axis = Grid1::linear(1.0, 2.0, 2).unwrap();
        let start = Grid2::new(Grid1::linear(0.0, 2.0, 2).unwrap(), axis);
        assert!(start.clone().pivots_at_start([true, false]).is_ok());
        assert!(start.clone().pivots_at_start([false, true]).is_err());
        assert!(start.cell_averages(|_, _| f64::NAN).is_err());
        assert!(start.moment(&[1.0; 3], [0.0, 0.0]).is_err());
        assert!(start.marginal(&[1.0; 3], Axis::X1).is_err());
        let start = start.pivots_at_start([true, false]).unwrap();
        assert!(start.moment(&[1.0; 4], [-1.0, 0.0]).is_err());
        assert!(start.moment(&[1.0; 4], [0.0, -1.0]).is_ok());
    }
}
