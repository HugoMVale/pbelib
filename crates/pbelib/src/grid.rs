//! Grids for the internal coordinate.

#[cfg(feature = "solver")]
use std::fmt;

use crate::error::{Error, Result, check_finite, check_len};
use crate::function::Function;
use crate::quadrature::GaussLegendre;

#[cfg(feature = "solver")]
mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Grid1 {}
    impl Sealed for crate::grid2::Grid2 {}
}

/// Grid for any number of internal coordinates. Only the grids of this library implement it.
#[cfg(feature = "solver")]
pub trait Grid: Clone + fmt::Debug + PartialEq + sealed::Sealed {
    /// What leaves the domain of this grid.
    type Losses: Clone + fmt::Debug + PartialEq;

    /// Number of cells.
    fn ncells(&self) -> usize;
}

#[cfg(feature = "solver")]
impl Grid for Grid1 {
    type Losses = crate::terms::Losses;

    fn ncells(&self) -> usize {
        self.ncells()
    }
}

#[cfg(feature = "solver")]
impl Grid for crate::grid2::Grid2 {
    type Losses = crate::terms::Losses2;

    fn ncells(&self) -> usize {
        self.ncells()
    }
}

/// Points of the quadrature in each cell, to compute averages.
pub(crate) const AVERAGE_POINTS: usize = 5;

/// Grid with one internal coordinate, divided into adjacent cells.
///
/// ```text
///  |  ...  |------(i)------|------(i+1)------|  ...  |
/// xmin   edges[i]      edges[i+1]                   xmax
/// ```
///
/// The first cell has index 0. All cells have a positive width.
///
/// # Examples
///
/// ```
/// use pbelib::Grid1;
///
/// let grid = Grid1::linear(0.0, 10.0, 5)?;
/// assert_eq!(grid.centers(), [1.0, 3.0, 5.0, 7.0, 9.0]);
/// # Ok::<(), pbelib::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Grid1 {
    edges: Vec<f64>,
    centers: Vec<f64>,
    widths: Vec<f64>,
}

impl Grid1 {
    /// Create a grid from the edges of its cells.
    ///
    /// # Errors
    ///
    /// If there are less than 2 edges, or if they are not finite and strictly increasing.
    pub fn from_edges(edges: impl Into<Vec<f64>>) -> Result<Self> {
        let edges = edges.into();
        if edges.len() < 2 {
            return Err(Error::invalid("edges", "at least 2 edges are required"));
        }
        check_finite("edges", &edges)?;
        if edges.windows(2).any(|e| e[0] >= e[1]) {
            return Err(Error::invalid(
                "edges",
                "the edges must be strictly increasing; the cells may be too small for double \
                 precision",
            ));
        }
        // Halves are added, because the sum of two edges could overflow
        let centers: Vec<f64> = edges.windows(2).map(|e| e[0] / 2.0 + e[1] / 2.0).collect();
        let widths: Vec<f64> = edges.windows(2).map(|e| e[1] - e[0]).collect();
        check_finite("widths", &widths)?;
        Ok(Self {
            edges,
            centers,
            widths,
        })
    }

    /// Create a grid with cells of equal width.
    ///
    /// # Errors
    ///
    /// If `xmin >= xmax`, `ncells` is 0, or a limit is not finite.
    pub fn linear(xmin: f64, xmax: f64, ncells: usize) -> Result<Self> {
        check_domain(xmin, xmax)?;
        check_ncells(ncells)?;
        let mut edges = Vec::with_capacity(ncells + 1);
        edges.push(xmin);
        extend_linear(&mut edges, xmax, ncells);
        Self::from_edges(edges)
    }

    /// Create a grid with two linear parts: `ncells[0]` cells between `xmin` and `xcross`, and
    /// `ncells[1]` cells between `xcross` and `xmax`.
    ///
    /// # Errors
    ///
    /// If the limits are not finite and increasing, or a number of cells is 0.
    pub fn bilinear(xmin: f64, xcross: f64, xmax: f64, ncells: [usize; 2]) -> Result<Self> {
        check_domain(xmin, xcross)?;
        check_domain(xcross, xmax)?;
        check_ncells(ncells[0])?;
        check_ncells(ncells[1])?;
        let mut edges = Vec::with_capacity(ncells[0] + ncells[1] + 1);
        edges.push(xmin);
        extend_linear(&mut edges, xcross, ncells[0]);
        extend_linear(&mut edges, xmax, ncells[1]);
        Self::from_edges(edges)
    }

    /// Create a grid with cells of equal width in terms of `log(x)`.
    ///
    /// # Errors
    ///
    /// If `xmin <= 0`, `xmin >= xmax`, `ncells` is 0, or a limit is not finite.
    pub fn logarithmic(xmin: f64, xmax: f64, ncells: usize) -> Result<Self> {
        check_domain(xmin, xmax)?;
        check_ncells(ncells)?;
        if xmin <= 0.0 {
            return Err(Error::invalid(
                "xmin",
                "a logarithmic grid requires xmin > 0",
            ));
        }
        // The ratio xmax/xmin could overflow
        let step = (xmax.ln() - xmin.ln()) / ncells as f64;
        let mut edges = Vec::with_capacity(ncells + 1);
        edges.push(xmin);
        edges.extend((1..ncells).map(|i| (xmin.ln() + step * i as f64).exp()));
        edges.push(xmax);
        Self::from_edges(edges)
    }

    /// Create a grid where each cell is `ratio` times wider than the previous one.
    ///
    /// # Errors
    ///
    /// If `xmin >= xmax`, `ratio <= 0`, `ncells` is 0, an argument is not finite, or the smallest
    /// cells cannot be represented in double precision.
    pub fn geometric(xmin: f64, xmax: f64, ratio: f64, ncells: usize) -> Result<Self> {
        check_domain(xmin, xmax)?;
        check_ncells(ncells)?;
        if !(ratio.is_finite() && ratio > 0.0) {
            return Err(Error::invalid("ratio", "it must be finite and positive"));
        }
        // Cumulative sum of the relative widths, always from the widest cell to the narrowest. Unlike
        // the closed formula, this is accurate for ratios close to 1 and cannot overflow.
        let factor = ratio.min(1.0 / ratio);
        let mut sums = Vec::with_capacity(ncells + 1);
        let (mut sum, mut width) = (0.0, 1.0);
        sums.push(sum);
        for _ in 0..ncells {
            sum += width;
            width *= factor;
            sums.push(sum);
        }
        let length = xmax - xmin;
        let mut edges: Vec<f64> = if ratio <= 1.0 {
            sums.iter().map(|s| xmin + length * (s / sum)).collect()
        } else {
            sums.iter()
                .rev()
                .map(|s| xmax - length * (s / sum))
                .collect()
        };
        edges[0] = xmin;
        edges[ncells] = xmax;
        Self::from_edges(edges)
    }

    /// Number of cells.
    #[must_use]
    pub fn ncells(&self) -> usize {
        self.centers.len()
    }

    /// Edges of the cells, in increasing order; there is one more than cells.
    #[must_use]
    pub fn edges(&self) -> &[f64] {
        &self.edges
    }

    /// Centers of the cells.
    #[must_use]
    pub fn centers(&self) -> &[f64] {
        &self.centers
    }

    /// Widths of the cells.
    #[must_use]
    pub fn widths(&self) -> &[f64] {
        &self.widths
    }

    /// Average of a function over each cell, by Gauss-Legendre quadrature with 5 points.
    ///
    /// This converts an initial number density to the state vector `u`. If the function has
    /// discontinuities, place them at edges of the grid; otherwise the averages of those cells are
    /// inaccurate.
    ///
    /// # Errors
    ///
    /// If a value of the function is not finite.
    ///
    /// # Examples
    ///
    /// ```
    /// use pbelib::Grid1;
    ///
    /// let grid = Grid1::linear(0.0, 2.0, 2)?;
    /// let u = grid.cell_averages(|x| 2.0 * x)?;
    /// assert!((u[0] - 1.0).abs() < 1e-14 && (u[1] - 3.0).abs() < 1e-14);
    /// # Ok::<(), pbelib::Error>(())
    /// ```
    pub fn cell_averages(&self, mut f: impl FnMut(f64) -> f64) -> Result<Vec<f64>> {
        let (x, weights) = self.average_points();
        let values: Vec<f64> = x.into_iter().map(&mut f).collect();
        average(&weights, &values, AVERAGE_POINTS)
    }

    /// The same as [`cell_averages`](Self::cell_averages), with any [`Function`]. It is evaluated for
    /// `t = 0`, without environment variables.
    ///
    /// # Errors
    ///
    /// If the function fails, or if one of its values is not finite.
    pub fn cell_averages_from_function(&self, f: &impl Function<1>) -> Result<Vec<f64>> {
        let (x, weights) = self.average_points();
        let mut values = vec![0.0; x.len()];
        f.evaluate([&x], 0.0, &[], &mut values)?;
        average(&weights, &values, AVERAGE_POINTS)
    }

    /// Points where a function has to be evaluated to compute its averages, [`AVERAGE_POINTS`] for each
    /// cell, and their weights.
    pub(crate) fn average_points(&self) -> (Vec<f64>, Vec<f64>) {
        let rule = GaussLegendre::new(AVERAGE_POINTS);
        self.edges
            .windows(2)
            .zip(&self.widths)
            .flat_map(|(e, width)| rule.points(e[0], e[1]).map(move |(x, w)| (x, w / width)))
            .unzip()
    }

    /// Moment of a number density `u`, given by its cell averages:
    ///
    /// ```text
    /// M = sum(u[i] * widths[i] * centers[i]^order)
    /// ```
    ///
    /// The particles of a cell are taken to be at its center, as in the fixed pivot method.
    /// Therefore, this is the definition of moment for which aggregation and breakage are exactly
    /// conservative.
    ///
    /// # Errors
    ///
    /// If the length of `u` is not the number of cells, or if the power is not finite (a negative
    /// center with a fractional order, or a center at 0 with a negative order).
    pub fn moment(&self, u: &[f64], order: f64) -> Result<f64> {
        check_len("u", u, self.ncells())?;
        let powers: Vec<f64> = self.centers.iter().map(|x| x.powf(order)).collect();
        check_finite("centers^order", &powers)?;
        Ok(u.iter()
            .zip(&self.widths)
            .zip(&powers)
            .map(|((u, width), power)| u * width * power)
            .sum())
    }
}

/// Averages of a function over each cell, from its values at a number of points in each cell.
pub(crate) fn average(weights: &[f64], values: &[f64], points: usize) -> Result<Vec<f64>> {
    let cells = weights.chunks(points).zip(values.chunks(points));
    let averages: Vec<f64> = cells
        .map(|(weights, values)| weights.iter().zip(values).map(|(w, v)| w * v).sum())
        .collect();
    check_finite("cell averages", &averages)?;
    Ok(averages)
}

/// Append the edges of `ncells` cells of equal width, from the last edge to `xmax`.
fn extend_linear(edges: &mut Vec<f64>, xmax: f64, ncells: usize) {
    let xmin = edges[edges.len() - 1];
    let width = (xmax - xmin) / ncells as f64;
    edges.extend((1..ncells).map(|i| xmin + width * i as f64));
    edges.push(xmax);
}

fn check_domain(xmin: f64, xmax: f64) -> Result<()> {
    if xmin.is_finite() && xmax.is_finite() && xmin < xmax {
        Ok(())
    } else {
        Err(Error::invalid(
            "domain",
            format!("the limits must be finite and increasing, not {xmin} and {xmax}"),
        ))
    }
}

fn check_ncells(ncells: usize) -> Result<()> {
    if ncells == 0 {
        return Err(Error::invalid("ncells", "at least 1 cell is required"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_are_exact() {
        let (a, b) = (0.1, 0.7);
        for grid in [
            Grid1::linear(a, b, 7),
            Grid1::bilinear(a, 0.3, b, [3, 4]),
            Grid1::logarithmic(a, b, 7),
            Grid1::geometric(a, b, 1.3, 7),
            Grid1::geometric(a, b, 0.7, 7),
        ] {
            let grid = grid.unwrap();
            assert_eq!(grid.ncells(), 7);
            assert_eq!((grid.edges()[0], grid.edges()[7]), (a, b));
        }
    }

    #[test]
    fn geometric_ratio() {
        for ratio in [0.8, 1.0, 1.0 + 1e-12, 1.25] {
            let grid = Grid1::geometric(0.0, 1.0, ratio, 20).unwrap();
            for w in grid.widths().windows(2) {
                assert!((w[1] / w[0] - ratio).abs() < 1e-10, "ratio {ratio}");
            }
        }
    }

    #[test]
    fn cell_averages_of_arrays() {
        let grid = Grid1::geometric(0.0, 3.0, 1.2, 10).unwrap();
        let expected = grid.cell_averages(f64::exp).unwrap();
        let function = crate::function::Invariant(f64::exp);
        assert_eq!(
            grid.cell_averages_from_function(&function).unwrap(),
            expected
        );
        let function = crate::function::Invariant(f64::ln_1p);
        assert_ne!(
            grid.cell_averages_from_function(&function).unwrap(),
            expected
        );
        let function = crate::function::Invariant(|_| f64::NAN);
        assert!(grid.cell_averages_from_function(&function).is_err());
    }

    #[test]
    fn invalid_grids() {
        let nan = f64::NAN;
        assert!(Grid1::linear(1.0, 1.0, 5).is_err());
        assert!(Grid1::linear(0.0, f64::INFINITY, 5).is_err());
        assert!(Grid1::linear(nan, 1.0, 5).is_err());
        assert!(Grid1::linear(0.0, 1.0, 0).is_err());
        assert!(Grid1::linear(-f64::MAX, f64::MAX, 1).is_err());
        assert!(Grid1::linear(1.0, 1.0 + f64::EPSILON, 2).is_err());
        assert!(Grid1::bilinear(0.0, 2.0, 1.0, [1, 1]).is_err());
        assert!(Grid1::bilinear(0.0, 1.0, 2.0, [1, 0]).is_err());
        assert!(Grid1::logarithmic(0.0, 1.0, 5).is_err());
        assert!(Grid1::geometric(0.0, 1.0, 0.0, 5).is_err());
        assert!(Grid1::geometric(0.0, 1.0, nan, 5).is_err());
        assert!(Grid1::geometric(1.0, 2.0, 1e10, 5).is_err());
        assert!(Grid1::from_edges([1.0]).is_err());
        assert!(Grid1::from_edges([0.0, nan]).is_err());
        assert!(Grid1::from_edges([0.0, 2.0, 1.0]).is_err());
    }

    #[test]
    fn averages_and_moments_of_an_exponential() {
        let grid = Grid1::geometric(0.0, 50.0, 1.02, 400).unwrap();
        let u = grid.cell_averages(|x| (-x).exp()).unwrap();
        // The number is exact; the other moments have the error of the pivots
        assert!((grid.moment(&u, 0.0).unwrap() - 1.0).abs() < 1e-14);
        assert!((grid.moment(&u, 1.0).unwrap() - 1.0).abs() < 1e-3);
        assert!((grid.moment(&u, 2.0).unwrap() - 2.0).abs() < 1e-2);
        assert!((grid.moment(&u, 0.5).unwrap() - std::f64::consts::PI.sqrt() / 2.0).abs() < 1e-3);
    }

    #[test]
    fn invalid_averages_and_moments() {
        let grid = Grid1::linear(-1.0, 1.0, 3).unwrap();
        assert!(grid.cell_averages(|x| 1.0 / (x - x)).is_err());
        assert!(grid.moment(&[1.0; 2], 0.0).is_err());
        assert!(grid.moment(&[1.0; 3], 0.5).is_err());
        assert!(grid.moment(&[1.0; 3], 1.0).is_ok());
    }
}
