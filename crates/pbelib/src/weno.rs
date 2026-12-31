//! Weighted essentially non-oscillatory (WENO) reconstruction, ported from
//! [HR-WENO](https://github.com/HugoMVale/HR-WENO) 0.2.0.
//!
//! Source: Shu (1997), ICASE report 97-65, also published as <https://doi.org/10.1007/BFb0096355>. The
//! numbers of equations refer to the report.

/// Cells beyond each limit of the grid that are used by the reconstruction.
const GHOSTS: usize = 2;
/// Edges beyond each limit of the grid that are used to compute the constants.
const GHOST_EDGES: usize = 4;
/// Smoothing factor, relative to the mean square of the values.
const EPS: f64 = 1e-6;

/// Constants of the candidate stencils for one edge: `c[r + 1][j]` is the constant of cell `j` of the
/// stencil that begins `r` cells to the left of the cell before the edge, `r >= -1`.
type Constants = [[f64; 3]; 4];

/// Reconstruction of the values at the edges of the cells, from the cell averages.
///
/// The order is `2k - 1` for smooth functions on uniform grids. It decreases to `k` on irregular grids,
/// because the linear weights and the smoothness indicators are those of a uniform grid.
///
/// In the `k - 1` cells next to the limits of the grid, only the candidate stencils inside the grid are
/// used, and the order is at least `k`. HR-WENO takes the function to be constant beyond the grid, which
/// reduces the order to 1. However, a single stencil cannot avoid a discontinuity, so the caller must
/// limit the values in these cells.
#[derive(Clone, Debug)]
pub(crate) struct Weno {
    k: usize,
    constants: Vec<Constants>,
    /// Values with ghost cells.
    extended: Vec<f64>,
    /// Smoothing factor that does not depend on the values, and stencils beyond the grid.
    #[cfg(test)]
    as_hrweno: bool,
}

impl Weno {
    /// Prepare the reconstruction for a grid, with `k` cells per candidate stencil (1, 2 or 3).
    pub(crate) fn new(edges: &[f64], k: usize) -> Self {
        debug_assert!((1..=3).contains(&k));
        Self {
            k,
            constants: constants(edges, k),
            extended: vec![0.0; edges.len() - 1 + 2 * GHOSTS],
            #[cfg(test)]
            as_hrweno: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn like_hrweno(mut self) -> Self {
        self.as_hrweno = true;
        self
    }

    /// Compute the values at the left and right edges of each cell, inside the cell. All arrays have
    /// one element per cell.
    pub(crate) fn reconstruct(&mut self, v: &[f64], left: &mut [f64], right: &mut [f64]) {
        let n = v.len();
        if self.k == 1 {
            left.copy_from_slice(v);
            right.copy_from_slice(v);
            return;
        }
        self.extended[..GHOSTS].fill(v[0]);
        self.extended[GHOSTS..GHOSTS + n].copy_from_slice(v);
        self.extended[GHOSTS + n..].fill(v[n - 1]);

        // Without enough cells for one stencil, the function is constant beyond the grid
        #[allow(unused_mut)]
        let mut only_inside = n >= self.k;
        #[cfg(test)]
        {
            only_inside &= !self.as_hrweno;
        }
        let edges = self.constants.windows(2);
        for (i, (v, c)) in self.extended.windows(5).zip(edges).enumerate() {
            let v = [v[0], v[1], v[2], v[3], v[4]];
            // Whether the stencil that begins r cells before this one can be used
            let used = |r: usize| !only_inside || (i >= r && i - r + self.k <= n);
            (left[i], right[i]) = if self.k == 2 {
                let scale = self.scale(&v[1..4]);
                third_order(&v, &c[0], &c[1], scale, [used(0), used(1)])
            } else {
                let scale = self.scale(&v);
                fifth_order(&v, &c[0], &c[1], scale, [used(0), used(1), used(2)])
            };
        }
    }

    /// Smoothing factor, and the scale of the squares of the values.
    ///
    /// HR-WENO uses a constant. Here it is proportional to the squares of the values of the stencil, so
    /// that the result does not depend on the units, and distributions with values of very different
    /// magnitude have no oscillations in the cells with small values.
    #[cfg_attr(not(test), allow(clippy::unused_self))]
    fn scale(&self, v: &[f64]) -> f64 {
        #[cfg(test)]
        if self.as_hrweno {
            return 1.0;
        }
        let mean = v.iter().map(|v| v * v).sum::<f64>() / v.len() as f64;
        // Below this value, the inverse is infinite
        if mean >= f64::MIN_POSITIVE {
            1.0 / mean
        } else {
            1.0
        }
    }
}

/// Nonlinear weight, except for the linear weight and the normalization (equations 2.58-2.59).
fn weight(beta: f64, scale: f64) -> f64 {
    1.0 / (EPS + beta * scale).powi(2)
}

fn dot(c: &[f64; 3], v: &[f64]) -> f64 {
    c.iter().zip(v).map(|(c, v)| c * v).sum()
}

/// Reconstruction with k = 2 for the cell in the middle of `v`. `cl` and `cr` are the constants for its
/// left and right edges, and `used` tells which stencils can be used.
fn third_order(
    v: &[f64; 5],
    cl: &Constants,
    cr: &Constants,
    scale: f64,
    used: [bool; 2],
) -> (f64, f64) {
    const D: [f64; 2] = [2.0 / 3.0, 1.0 / 3.0];
    let [_, b, c, d, _] = *v;
    // Equation 2.62
    let w = [
        weight((d - c).powi(2), scale),
        weight((c - b).powi(2), scale),
    ];
    // Stencils that begin at the cell itself and at the cell before it
    let stencils = [&v[2..4], &v[1..3]];
    let combine = |weights: [f64; 2], constants: [&[f64; 3]; 2]| {
        let mut sums = (0.0, 0.0);
        for i in 0..2 {
            let alpha = if used[i] { weights[i] * w[i] } else { 0.0 };
            sums.0 += alpha * dot(constants[i], stencils[i]);
            sums.1 += alpha;
        }
        sums.0 / sums.1
    };
    // The linear weights are reversed at the left edge
    (
        combine([D[1], D[0]], [&cl[0], &cl[1]]),
        combine(D, [&cr[1], &cr[2]]),
    )
}

/// Reconstruction with k = 3, see [`third_order`].
fn fifth_order(
    v: &[f64; 5],
    cl: &Constants,
    cr: &Constants,
    scale: f64,
    used: [bool; 3],
) -> (f64, f64) {
    let [a, b, c, d, e] = *v;
    // Equation 2.63
    let beta = |p: f64, q: f64| 13.0 / 12.0 * p * p + 0.25 * q * q;
    let w = [
        weight(beta(c - 2.0 * d + e, 3.0 * c - 4.0 * d + e), scale),
        weight(beta(b - 2.0 * c + d, b - d), scale),
        weight(beta(a - 2.0 * b + c, a - 4.0 * b + 3.0 * c), scale),
    ];
    let stencils = [&v[2..5], &v[1..4], &v[0..3]];
    let combine = |weights: [f64; 3], constants: [&[f64; 3]; 3]| {
        let mut sums = (0.0, 0.0);
        for i in 0..3 {
            let alpha = if used[i] { weights[i] * w[i] } else { 0.0 };
            sums.0 += alpha * dot(constants[i], stencils[i]);
            sums.1 += alpha;
        }
        sums.0 / sums.1
    };
    (
        combine([0.1, 0.6, 0.3], [&cl[0], &cl[1], &cl[2]]),
        combine([0.3, 0.6, 0.1], [&cr[1], &cr[2], &cr[3]]),
    )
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
    use serde_json::Value;

    fn array(value: &Value) -> Vec<f64> {
        let values = value.as_array().unwrap();
        values.iter().map(|v| v.as_f64().unwrap()).collect()
    }

    fn run(weno: &mut Weno, v: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let (mut left, mut right) = (vec![0.0; v.len()], vec![0.0; v.len()]);
        weno.reconstruct(v, &mut left, &mut right);
        (left, right)
    }

    /// Same results as HR-WENO 0.2.0, for all grids and orders. Error 16 of pbepack is due to an older
    /// version.
    #[test]
    fn comparison_with_hrweno() {
        let data: Value = serde_json::from_str(include_str!("../tests/data/pbepack.json")).unwrap();
        let cases = data["weno"].as_array().unwrap();
        assert_eq!(cases.len(), 12);
        for case in cases {
            let name = case["grid"].as_str().unwrap();
            let k = usize::try_from(case["k"].as_u64().unwrap()).unwrap();
            let edges = array(&data["grids"][name]["edges"]);
            let mut weno = Weno::new(&edges, k).like_hrweno();
            let (left, right) = run(&mut weno, &array(&case["u"]));
            for (actual, key) in [(left, "left"), (right, "right")] {
                for (i, (a, e)) in actual.iter().zip(array(&case[key])).enumerate() {
                    assert!(
                        (a - e).abs() < 1e-12,
                        "{name}, k = {k}, {key} {i}: {a} != {e}"
                    );
                }
            }
        }
    }

    /// Largest relative error at the edges of some cells.
    fn error(grid: &Grid1, k: usize, cells: impl Fn(usize) -> std::ops::Range<usize>) -> f64 {
        // Without extremes, where the order with k = 2 is lower
        let f = |x: f64| (0.5 * x).exp();
        let v = grid.cell_averages(f).unwrap();
        let (left, right) = run(&mut Weno::new(grid.edges(), k), &v);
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

    /// Parabolas are exact on any grid, because all candidate stencils are.
    #[test]
    fn exact_for_parabolas() {
        let edges = [0.0, 1.0, 1.5, 4.0, 4.1, 7.0, 9.0, 9.5, 12.0];
        let f = |x: f64| 1.0 + x * x;
        let v = Grid1::from_edges(edges).unwrap().cell_averages(f).unwrap();
        let (left, right) = run(&mut Weno::new(&edges, 3), &v);
        for i in 0..8 {
            assert!((left[i] / f(edges[i]) - 1.0).abs() < 1e-12);
            assert!((right[i] / f(edges[i + 1]) - 1.0).abs() < 1e-12);
        }
    }

    /// Error 7 of pbepack: the result depended on the magnitude of the values.
    #[test]
    fn independent_of_the_magnitude() {
        let edges: Vec<f64> = (0..=20).map(f64::from).collect();
        let v: Vec<f64> = (0..20).map(|i| if i < 10 { 1.0 } else { 0.0 }).collect();
        for k in [2, 3] {
            let mut weno = Weno::new(&edges, k);
            let (_, expected) = run(&mut weno, &v);
            for factor in [1e-100, 1e-6, 1e20, 1e100] {
                let scaled: Vec<f64> = v.iter().map(|v| v * factor).collect();
                let (_, right) = run(&mut weno, &scaled);
                for (a, e) in right.iter().zip(&expected) {
                    assert!((a / factor - e).abs() < 1e-14, "{factor}: {a} != {e}");
                    assert!(*e > -1e-3 && *e < 1.001);
                }
            }
            // Values so small that their squares are 0, or have an infinite inverse
            for factor in [1e-300, 1e-161, 1e-155] {
                let tiny: Vec<f64> = v.iter().map(|v| v * factor).collect();
                assert!(run(&mut weno, &tiny).1.iter().all(|v| v.is_finite()));
            }
            assert_eq!(run(&mut weno, &[0.0; 20]).0, [0.0; 20]);
        }
    }

    #[test]
    fn single_cell() {
        for k in 1..=3 {
            let (left, right) = run(&mut Weno::new(&[0.0, 1.0], k), &[3.0]);
            assert!((left[0] - 3.0).abs() < 1e-14 && (right[0] - 3.0).abs() < 1e-14);
        }
    }
}
