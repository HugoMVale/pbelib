//! Weighted essentially non-oscillatory (WENO) reconstruction.
//!
//! Source: Shu (1997), ICASE report 97-65, also published as <https://doi.org/10.1007/BFb0096355>. The
//! numbers of equations refer to the report.

use crate::scalar::Scalar;

/// Number of cells on which the values at the edges of a cell depend, centered at that cell.
pub(crate) const WINDOW: usize = 5;
/// Edges beyond each limit of the grid that are used to compute the constants.
const GHOST_EDGES: usize = 4;
/// Smoothing factor, relative to the mean square of the values.
const EPS: f64 = 1e-6;
/// Smallest mean square for which the smoothing factor is relative. Below it, the derivatives could
/// overflow.
const MIN_MEAN_SQUARE: f64 = 1e-200;

/// Constants of the candidate stencils for one edge: `c[r + 1][j]` is the constant of cell `j` of the
/// stencil that begins `r` cells to the left of the cell before the edge, `r >= -1`.
type Constants = [[f64; 3]; 4];

/// Reconstruction of the values at the edges of the cells, from the cell averages.
///
/// The order is `2k - 1` for smooth functions on uniform grids. It decreases to `k` on irregular grids,
/// because the linear weights and the smoothness indicators are those of a uniform grid.
///
/// In the `k - 1` cells next to the limits of the grid, only the candidate stencils inside the grid are
/// used, and the order is at least `k`. Taking the function to be constant beyond the grid would reduce the
/// order to 1. However, a single stencil cannot avoid a discontinuity, so the caller must limit the values
/// in these cells.
#[derive(Clone, Debug)]
pub(crate) struct Weno {
    k: usize,
    constants: Vec<Constants>,
}

impl Weno {
    /// Prepare the reconstruction for a grid, with `k` cells per candidate stencil (1, 2 or 3).
    pub(crate) fn new(edges: &[f64], k: usize) -> Self {
        debug_assert!((1..=3).contains(&k));
        Self {
            k,
            constants: constants(edges, k),
        }
    }

    /// Compute the values at the left and right edges of cell `i`, inside the cell.
    ///
    /// `v` has the averages of the cells `i - 2` to `i + 2`. Beyond the grid, it must have the average
    /// of the first or last cell.
    pub(crate) fn edges<T: Scalar>(&self, i: usize, v: &[T; WINDOW]) -> (T, T) {
        if self.k == 1 {
            return (v[2], v[2]);
        }
        let n = self.constants.len() - 1;
        // Without enough cells for one stencil, the function is constant beyond the grid
        let only_inside = n >= self.k;
        // Whether the stencil that begins r cells before this one can be used
        let used = |r: usize| !only_inside || (i >= r && i - r + self.k <= n);
        let c = &self.constants[i..=i + 1];
        if self.k == 2 {
            let scale = scale(&v[1..4]);
            third_order(v, &c[0], &c[1], scale, [used(0), used(1)])
        } else {
            let scale = scale(v);
            fifth_order(v, &c[0], &c[1], scale, [used(0), used(1), used(2)])
        }
    }
}

/// Scale of the squares of the values, for the smoothing factor.
///
/// The factor is proportional to the squares of the values of the stencil, instead of a constant, so that
/// the result does not depend on the units, and distributions with values of very different magnitude
/// have no oscillations in the cells with small values.
fn scale<T: Scalar>(v: &[T]) -> T {
    let one = T::constant(1.0);
    let sum = v.iter().fold(T::constant(0.0), |sum, &v| sum + v * v);
    let mean = sum * (1.0 / v.len() as f64);
    if mean.value() >= MIN_MEAN_SQUARE {
        one / mean
    } else {
        one
    }
}

/// Nonlinear weight, except for the linear weight and the normalization (equations 2.58-2.59).
fn weight<T: Scalar>(beta: T, scale: T) -> T {
    let sum = T::constant(EPS) + beta * scale;
    T::constant(1.0) / (sum * sum)
}

/// Combination of the candidates of `K` stencils. `d` are the linear weights.
fn combine<T: Scalar, const K: usize>(
    d: [f64; K],
    w: &[T; K],
    used: [bool; K],
    constants: [&[f64; 3]; K],
    stencils: [&[T]; K],
) -> T {
    let zero = T::constant(0.0);
    let (mut sum, mut total) = (zero, zero);
    for i in (0..K).filter(|&i| used[i]) {
        let candidate = constants[i]
            .iter()
            .zip(stencils[i])
            .fold(zero, |sum, (&c, &v)| sum + v * c);
        let alpha = w[i] * d[i];
        sum = sum + alpha * candidate;
        total = total + alpha;
    }
    sum / total
}

/// Reconstruction with k = 2 for the cell in the middle of `v`. `cl` and `cr` are the constants for its
/// left and right edges, and `used` tells which stencils can be used.
fn third_order<T: Scalar>(
    v: &[T; WINDOW],
    cl: &Constants,
    cr: &Constants,
    scale: T,
    used: [bool; 2],
) -> (T, T) {
    let [_, b, c, d, _] = *v;
    // Equation 2.62
    let square = |x: T| x * x;
    let w = [weight(square(d - c), scale), weight(square(c - b), scale)];
    // Stencils that begin at the cell itself and at the cell before it
    let stencils = [&v[2..4], &v[1..3]];
    // The linear weights are reversed at the left edge
    let (small, large) = (1.0 / 3.0, 2.0 / 3.0);
    (
        combine([small, large], &w, used, [&cl[0], &cl[1]], stencils),
        combine([large, small], &w, used, [&cr[1], &cr[2]], stencils),
    )
}

/// Reconstruction with k = 3, see [`third_order`].
fn fifth_order<T: Scalar>(
    v: &[T; WINDOW],
    cl: &Constants,
    cr: &Constants,
    scale: T,
    used: [bool; 3],
) -> (T, T) {
    let [a, b, c, d, e] = *v;
    // Equation 2.63
    let beta = |p: T, q: T| p * p * (13.0 / 12.0) + q * q * 0.25;
    let w = [
        weight(beta(c - d * 2.0 + e, c * 3.0 - d * 4.0 + e), scale),
        weight(beta(b - c * 2.0 + d, b - d), scale),
        weight(beta(a - b * 2.0 + c, a - b * 4.0 + c * 3.0), scale),
    ];
    let stencils = [&v[2..5], &v[1..4], &v[0..3]];
    let (left, right) = ([&cl[0], &cl[1], &cl[2]], [&cr[1], &cr[2], &cr[3]]);
    (
        combine([0.1, 0.6, 0.3], &w, used, left, stencils),
        combine([0.3, 0.6, 0.1], &w, used, right, stencils),
    )
}

/// Index of the cell at position `j` of the window around cell `i`, for a grid with `n` cells.
pub(crate) fn window_index(i: usize, j: usize, n: usize) -> usize {
    (i + j).saturating_sub(WINDOW / 2).min(n - 1)
}

/// Constants of the candidate stencils for all edges (equation 2.20).
fn constants(edges: &[f64], k: usize) -> Vec<Constants> {
    let n = edges.len() - 1;
    // Cells beyond the grid have the width of the first or last cell
    let (first, last) = (edges[1] - edges[0], edges[n] - edges[n - 1]);
    let before = (1..=GHOST_EDGES).rev().map(|i| edges[0] - first * i as f64);
    let after = (1..=GHOST_EDGES).map(|i| edges[n] + last * i as f64);
    let x: Vec<f64> = before.chain(edges.iter().copied()).chain(after).collect();

    (0..=n)
        .map(|i| {
            let mut c = [[0.0; 3]; 4];
            for (shift, c) in c.iter_mut().enumerate().take(k + 1) {
                // Edges of the k cells of the stencil; r = shift - 1
                let nodes = &x[GHOST_EDGES + i - shift..=GHOST_EDGES + i - shift + k];
                let at = x[GHOST_EDGES + i];
                for (j, c) in c.iter_mut().enumerate().take(k) {
                    let sum: f64 = (j + 1..=k).map(|m| lagrange_slope(nodes, m, at)).sum();
                    *c = sum * (nodes[j + 1] - nodes[j]);
                }
            }
            c
        })
        .collect()
}

/// Derivative at `x` of the Lagrange polynomial that is 1 at `nodes[m]` and 0 at the other nodes.
fn lagrange_slope(nodes: &[f64], m: usize, x: f64) -> f64 {
    let others = || (0..nodes.len()).filter(move |&l| l != m);
    let numerator: f64 = others()
        .map(|l| {
            others()
                .filter(|&q| q != l)
                .map(|q| x - nodes[q])
                .product::<f64>()
        })
        .sum();
    let denominator: f64 = others().map(|l| nodes[m] - nodes[l]).product();
    numerator / denominator
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Grid1;

    fn run(weno: &Weno, v: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = v.len();
        (0..n)
            .map(|i| weno.edges(i, &std::array::from_fn(|j| v[window_index(i, j, n)])))
            .unzip()
    }

    /// Largest relative error at the edges of some cells.
    fn error(grid: &Grid1, k: usize, cells: impl Fn(usize) -> std::ops::Range<usize>) -> f64 {
        // Without extremes, where the order with k = 2 is lower
        let f = |x: f64| (0.5 * x).exp();
        let v = grid.cell_averages(f).unwrap();
        let (left, right) = run(&Weno::new(grid.edges(), k), &v);
        cells(v.len())
            .map(|i| {
                let error = |value: f64, x: f64| (value / f(x) - 1.0).abs();
                error(left[i], grid.edges()[i]).max(error(right[i], grid.edges()[i + 1]))
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn order_for_smooth_functions() {
        let check = |k, order: f64, cells: fn(usize) -> std::ops::Range<usize>| {
            let errors = [40, 80].map(|n| error(&Grid1::linear(0.0, 6.0, n).unwrap(), k, cells));
            let actual = (errors[0] / errors[1]).log2();
            assert!(actual > order - 0.2, "k = {k}: {actual}, {errors:?}");
        };
        for (k, inside, limits) in [(1, 1.0, 1.0), (2, 3.0, 2.0), (3, 5.0, 3.0)] {
            check(k, inside, |n| 3..n - 3);
            check(k, limits, |_| 0..3);
            check(k, limits, |n| n - 3..n);
        }
    }

    /// Polynomials of degree `k - 1` are exact on any grid, because all candidate stencils are.
    #[test]
    fn exact_for_polynomials() {
        let edges = [0.0, 1.0, 1.5, 4.0, 4.1, 7.0, 9.0, 9.5, 12.0];
        let polynomials: [fn(f64) -> f64; 3] = [|_| 2.0, |x| 1.0 + x, |x| 1.0 + x * x];
        for (k, f) in (1..=3).zip(polynomials) {
            let v = Grid1::from_edges(edges).unwrap().cell_averages(f).unwrap();
            let (left, right) = run(&Weno::new(&edges, k), &v);
            for i in 0..8 {
                assert!((left[i] / f(edges[i]) - 1.0).abs() < 1e-12);
                assert!((right[i] / f(edges[i + 1]) - 1.0).abs() < 1e-12);
            }
        }
    }

    /// The values for cells of width 1 are those of the definition: a mean of the polynomials with the given
    /// averages, with weights that decrease with the integrals of the squares of their derivatives
    /// (equations 2.58-2.61).
    #[test]
    fn definition_for_equal_cells() {
        // Averages with a different smoothness in each stencil; the cell is the one in the middle
        let v = [1.0, 1.7, 2.0, 3.5, 2.6];
        let edges: Vec<f64> = (0..=5).map(f64::from).collect();
        let eps = |v: &[f64]| EPS * v.iter().map(|v| v * v).sum::<f64>() / v.len() as f64;
        let mean = |candidates: &[(f64, f64)]| {
            let total: f64 = candidates.iter().map(|(weight, _)| weight).sum();
            candidates.iter().map(|(w, value)| w * value).sum::<f64>() / total
        };
        // Value of a + b x + c x^2 at the right edge, x = 1/2, where x = 0 is the center of the cell
        let candidate = |d: f64, eps: f64, [a, b, c]: [f64; 3]| {
            // Integrals of (b + 2 c x)^2 and (2 c)^2 over the cell
            let beta = b * b + c * c / 3.0 + 4.0 * c * c;
            (d / (eps + beta).powi(2), a + b / 2.0 + c / 4.0)
        };

        let line = |slope: f64| [v[2], slope, 0.0];
        let expected = mean(&[
            candidate(2.0 / 3.0, eps(&v[1..4]), line(v[3] - v[2])),
            candidate(1.0 / 3.0, eps(&v[1..4]), line(v[2] - v[1])),
        ]);
        let actual = run(&Weno::new(&edges, 2), &v).1[2];
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");

        // Parabola for the cells j - 1, j and j + 1
        let parabola = |j: usize| {
            let c = ((v[j + 1] - v[j]) - (v[j] - v[j - 1])) / 2.0;
            let slope = (v[j + 1] - v[j - 1]) / 2.0;
            let b = slope + 2.0 * c * (2.0 - j as f64);
            // The average over the cell is v[2]
            [v[2] - c / 12.0, b, c]
        };
        let expected = mean(&[
            candidate(0.3, eps(&v), parabola(3)),
            candidate(0.6, eps(&v), parabola(2)),
            candidate(0.1, eps(&v), parabola(1)),
        ]);
        let actual = run(&Weno::new(&edges, 3), &v).1[2];
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");

        // The left edge is the right one of the mirrored values
        let mirrored: Vec<f64> = v.iter().rev().copied().collect();
        for k in [2, 3] {
            let weno = Weno::new(&edges, k);
            let (left, right) = (run(&weno, &v).0[2], run(&weno, &mirrored).1[2]);
            assert!((left - right).abs() < 1e-12, "k = {k}: {left} != {right}");
        }
    }

    /// The result does not depend on the magnitude of the values.
    #[test]
    fn independent_of_the_magnitude() {
        let edges: Vec<f64> = (0..=20).map(f64::from).collect();
        let v: Vec<f64> = (0..20).map(|i| if i < 10 { 1.0 } else { 0.0 }).collect();
        for k in [2, 3] {
            let weno = Weno::new(&edges, k);
            let (_, expected) = run(&weno, &v);
            for factor in [1e-90, 1e-6, 1e20, 1e100] {
                let scaled: Vec<f64> = v.iter().map(|v| v * factor).collect();
                let (_, right) = run(&weno, &scaled);
                for (a, e) in right.iter().zip(&expected) {
                    assert!((a / factor - e).abs() < 1e-14, "{factor}: {a} != {e}");
                    assert!(*e > -1e-3 && *e < 1.001);
                }
            }
            // Values so small that their squares are 0, or have an infinite inverse
            for factor in [1e-300, 1e-161, 1e-155] {
                let tiny: Vec<f64> = v.iter().map(|v| v * factor).collect();
                assert!(run(&weno, &tiny).1.iter().all(|v| v.is_finite()));
            }
            assert_eq!(run(&weno, &[0.0; 20]).0, [0.0; 20]);
        }
    }

    #[test]
    fn single_cell() {
        for k in 1..=3 {
            let (left, right) = run(&Weno::new(&[0.0, 1.0], k), &[3.0]);
            assert!((left[0] - 3.0).abs() < 1e-14 && (right[0] - 3.0).abs() < 1e-14);
        }
    }
}
