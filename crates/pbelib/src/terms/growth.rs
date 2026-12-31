//! Growth, by finite volumes with WENO reconstruction.

use std::fmt;

use super::{Jacobian, LOSS_LOWER, LOSS_UPPER, Losses, OutOfDomain, Stored, check_not_negative};
use crate::error::{Error, Result, check_len};
use crate::function::{Pointwise, RateFunction};
use crate::grid::Grid1;
use crate::scalar::{Dual, Scalar};
use crate::weno::{WINDOW, Weno, window_index};

/// Growth of particles, and nucleation at the lower limit of the grid.
///
/// The rate of change of the number density `u` is
///
/// ```text
/// du/dt = -d(g u)/dx
/// ```
///
/// where `g(x, t, y)` is the growth rate, `dx/dt` of a particle. It can be negative (dissolution,
/// evaporation), and change sign in the domain.
///
/// # Method
///
/// The fluxes `g u` are computed at the edges of the cells, with the density `u` of the side from which
/// the particles come. That density is obtained from the cell averages by a WENO reconstruction of order
/// 5 ([Shu, 1998](https://doi.org/10.1007/BFb0096355)), which has only
/// small oscillations next to discontinuities. The order is lower on irregular grids, and in the 2 cells next to each limit
/// of the grid. A limiter prevents oscillations in those cells.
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
/// use pbelib::{Grid1, terms::Growth};
///
/// let grid = Grid1::linear(0.0, 10.0, 100)?;
/// let u = grid.cell_averages(|x| (-x).exp())?;
///
/// // Both rates proportional to a variable of the environment
/// let mut term = Growth::new(|_x, _t, y| 0.5 * y[0])
///     .nucleation(|_t, y| 3.0 * y[0])
///     .on(&grid)?;
/// let rates = term.rates(0.0, &u, &[2.0])?;
///
/// // The number of particles increases due to nucleation
/// assert_eq!(rates.fluxes[0], 6.0);
/// let total = grid.moment(rates.net, 0.0)?;
/// assert!((total - (rates.fluxes[0] - rates.fluxes[100])).abs() < 1e-12);
/// # Ok::<(), pbelib::Error>(())
/// ```
pub struct Growth {
    rate: Box<dyn RateFunction>,
    nucleation: Option<Box<dyn RateFunction>>,
    order: usize,
    out_of_domain: OutOfDomain,
}

impl Growth {
    /// Define growth with a closure for the rate, `g(x, t, y)`.
    #[must_use]
    pub fn new(rate: impl Fn(f64, f64, &[f64]) -> f64 + Send + Sync + 'static) -> Self {
        Self::from_function(Pointwise(rate))
    }

    /// Define growth with any [`RateFunction`] for the rate.
    #[must_use]
    pub fn from_function(rate: impl RateFunction + 'static) -> Self {
        Self {
            rate: Box::new(rate),
            nucleation: None,
            order: 5,
            out_of_domain: OutOfDomain::default(),
        }
    }

    /// Set the nucleation rate `B(t, y)`: the number of particles that are formed at the lower limit of
    /// the grid, per unit of time and volume of the system. They enter the first cell, for any growth
    /// rate. Negative values are taken as 0.
    #[must_use]
    pub fn nucleation(self, rate: impl Fn(f64, &[f64]) -> f64 + Send + Sync + 'static) -> Self {
        self.nucleation_from_function(Pointwise(move |_: f64, t: f64, y: &[f64]| rate(t, y)))
    }

    /// Set the nucleation rate with any [`RateFunction`]. It is evaluated at the lower limit of the grid.
    /// Negative values are an error if the function is invariant.
    #[must_use]
    pub fn nucleation_from_function(mut self, rate: impl RateFunction + 'static) -> Self {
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
    /// [`OutOfDomain::Move`] keeps them in the first or last cell.
    #[must_use]
    pub fn out_of_domain(mut self, rule: OutOfDomain) -> Self {
        self.out_of_domain = rule;
        self
    }

    /// Prepare the term for a grid.
    ///
    /// # Errors
    ///
    /// If the order is not 1, 3 or 5.
    pub fn on(self, grid: &Grid1) -> Result<GrowthTerm> {
        GrowthTerm::new(self, grid)
    }
}

impl fmt::Debug for Growth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Growth")
            .field("nucleation", &self.nucleation.is_some())
            .field("order", &self.order)
            .field("out_of_domain", &self.out_of_domain)
            .finish_non_exhaustive()
    }
}

/// Rates of growth.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct GrowthRates<'a> {
    /// Rate of change of the number density, as cell averages.
    pub net: &'a [f64],
    /// Number of particles that cross each edge of the grid per unit of time and volume of the system;
    /// positive towards larger values of `x`. The first includes nucleation.
    pub fluxes: &'a [f64],
}

/// Growth on a given grid. Created by [`Growth::on`].
pub struct GrowthTerm {
    rate: Stored,
    nucleation: Option<Stored>,
    out_of_domain: OutOfDomain,
    widths: Vec<f64>,
    weno: Weno,
    /// Number of cells next to each limit where the reconstruction has to be limited.
    limited: usize,
    fluxes: Vec<f64>,
    net: Vec<f64>,
}

impl GrowthTerm {
    fn new(definition: Growth, grid: &Grid1) -> Result<Self> {
        let order = definition.order;
        if !matches!(order, 1 | 3 | 5) {
            return Err(Error::invalid("order", "it must be 1, 3 or 5"));
        }
        let n = grid.ncells();
        let nucleation = definition.nucleation;
        Ok(Self {
            rate: Stored::new(definition.rate, grid.edges()),
            nucleation: nucleation.map(|function| Stored::new(function, &grid.edges()[..1])),
            out_of_domain: definition.out_of_domain,
            widths: grid.widths().to_vec(),
            weno: Weno::new(grid.edges(), order.div_ceil(2)),
            limited: order / 2,
            fluxes: vec![0.0; n + 1],
            net: vec![0.0; n],
        })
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
    /// If the length of `u` is not the number of cells, if a function fails or is not finite, or if an
    /// invariant nucleation rate is negative. At the lower limit of the grid, the growth rate can be `+∞`, for
    /// example for `g = 1/x`, because no particles enter there.
    pub fn rates(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<GrowthRates<'_>> {
        let n = self.widths.len();
        check_len("u", u, n)?;
        self.update(t, y)?;

        self.fluxes.fill(0.0);
        self.fluxes[0] = self.nuclei();
        for i in 0..n {
            let (left, right) = self.outflow(i, &std::array::from_fn(|j| u[window_index(i, j, n)]));
            self.fluxes[i] += left;
            self.fluxes[i + 1] += right;
        }
        for ((net, flux), width) in self
            .net
            .iter_mut()
            .zip(self.fluxes.windows(2))
            .zip(&self.widths)
        {
            *net = (flux[0] - flux[1]) / width;
        }
        Ok(GrowthRates {
            net: &self.net,
            fluxes: &self.fluxes,
        })
    }

    /// Particles that leave the grid, for the last rates computed.
    pub(crate) fn losses(&self) -> Losses {
        Losses {
            moment: 0.0,
            lower: self.nuclei() - self.fluxes[0],
            upper: self.fluxes[self.widths.len()],
        }
    }

    /// Add the derivatives of the net rate with respect to `u`.
    pub(crate) fn add_jacobian(
        &mut self,
        t: f64,
        u: &[f64],
        y: &[f64],
        out: &mut Jacobian,
    ) -> Result<()> {
        let n = self.widths.len();
        self.update(t, y)?;
        for i in 0..n {
            let window: [Dual<WINDOW>; WINDOW] =
                std::array::from_fn(|j| Dual::variable(u[window_index(i, j, n)], j));
            let (left, right) = self.outflow(i, &window);
            for j in 0..WINDOW {
                let column = window_index(i, j, n);
                let (left, right) = (left.derivatives[j], right.derivatives[j]);
                out.add(i, column, (left - right) / self.widths[i]);
                if i > 0 {
                    out.add(i - 1, column, -left / self.widths[i - 1]);
                } else {
                    out.add_loss(LOSS_LOWER, column, -left);
                }
                if i + 1 < n {
                    out.add(i + 1, column, right / self.widths[i + 1]);
                } else {
                    out.add_loss(LOSS_UPPER, column, right);
                }
            }
        }
        Ok(())
    }

    /// Evaluate the functions of the user.
    fn update(&mut self, t: f64, y: &[f64]) -> Result<()> {
        self.rate.update(t, y, |g| {
            // At the lower limit, only a negative rate is multiplied by a density
            let valid = |(i, g): (usize, &f64)| g.is_finite() || (i == 0 && *g == f64::INFINITY);
            match g.iter().enumerate().position(|g| !valid(g)) {
                Some(index) => Err(Error::NotFinite {
                    name: "growth rate",
                    index,
                }),
                None => Ok(()),
            }
        })?;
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

    /// Fluxes of the particles that leave cell `i` through its left and right edges; 0 if they do not
    /// leave there. `u` has the densities of the cells around it, see [`Weno::edges`].
    fn outflow<T: Scalar>(&self, i: usize, u: &[T; WINDOW]) -> (T, T) {
        let n = self.widths.len();
        let g = &self.rate.values;
        let (first, last) = (i == 0, i + 1 == n);
        let open = self.out_of_domain == OutOfDomain::Discard;
        let to_left = g[i] < 0.0 && (open || !first);
        let to_right = g[i + 1] > 0.0 && (open || !last);
        let zero = T::constant(0.0);
        if !(to_left || to_right) {
            return (zero, zero);
        }

        let (mut left, mut right) = self.weno.edges(i, u);
        let [_, previous, cell, next, _] = *u;
        // Next to the limits, the reconstruction does not have all stencils. The density outside is that
        // of the nuclei at the lower limit, and 0 at the upper limit. It is only known if particles
        // enter there.
        let limited = i.min(n - 1 - i) < self.limited;
        if to_right {
            if last {
                right = limit_outflow(right, cell, previous);
            } else if limited && (!first || g[0] > 0.0) {
                let nuclei = || T::constant(self.nuclei() / g[0]);
                let upwind = if first { nuclei() } else { previous };
                right = limit(right, cell, upwind, next);
            }
        }
        if to_left {
            if first {
                left = limit_outflow(left, cell, next);
            } else if limited && (!last || g[n] < 0.0) {
                let upwind = if last { zero } else { next };
                left = limit(left, cell, upwind, previous);
            }
        }
        (
            if to_left { left * g[i] } else { zero },
            if to_right { right * g[i + 1] } else { zero },
        )
    }
}

impl fmt::Debug for GrowthTerm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GrowthTerm")
            .field("ncells", &self.widths.len())
            .finish_non_exhaustive()
    }
}

/// Limit the density at the edge of a cell where particles leave it, such that the scheme does not
/// create new extremes (Sweby, 1984). The density is between those of the cell and of the next one
/// (`downwind`), and differs from that of the cell by at most twice the difference to the previous one
/// (`upwind`).
fn limit<T: Scalar>(edge: T, cell: T, upwind: T, downwind: T) -> T {
    let (before, after) = (cell - upwind, downwind - cell);
    if before.value() * after.value() > 0.0 {
        let sign = after.value().signum();
        let change = (edge.value() - cell.value()) * sign;
        if change <= 0.0 {
            cell
        } else if change <= (after.value() * sign).min(2.0 * before.value() * sign) {
            edge
        } else if after.value() * sign < 2.0 * before.value() * sign {
            downwind
        } else {
            cell + before * 2.0
        }
    } else {
        cell
    }
}

/// The same as [`limit`] at a limit of the grid where particles leave. The reconstruction extrapolates
/// there. If the density decreases towards the limit, it cannot become negative.
fn limit_outflow<T: Scalar>(edge: T, cell: T, upwind: T) -> T {
    let decreases = cell.value() < upwind.value();
    let downwind = if decreases { 0.0 } else { f64::INFINITY };
    limit(edge, cell, upwind, T::constant(downwind))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn array(value: &Value) -> Vec<f64> {
        let values = value.as_array().unwrap();
        values.iter().map(|v| v.as_f64().unwrap()).collect()
    }

    #[test]
    fn limits() {
        // Between the cell and the next one, and at most twice the difference to the previous one
        assert_eq!(limit(2.5, 2.0, 1.0, 3.0), 2.5);
        assert_eq!(limit(3.5, 2.0, 1.0, 3.0), 3.0);
        assert_eq!(limit(1.5, 2.0, 1.0, 3.0), 2.0);
        assert_eq!(limit(2.9, 2.0, 1.75, 3.0), 2.5);
        assert_eq!(limit(0.5, 1.0, f64::INFINITY, 0.0), 0.5);
        // Extremes, and equal values
        assert_eq!(limit(2.5, 2.0, 3.0, 3.0), 2.0);
        assert_eq!(limit(2.5, 2.0, 2.0, 3.0), 2.0);

        assert_eq!(limit_outflow(0.4, 0.5, 1.0), 0.4);
        assert_eq!(limit_outflow(-0.6, 0.1, 1.0), 0.0);
        assert_eq!(limit_outflow(1.2, 1.0, 0.5), 1.2);
        assert_eq!(limit_outflow(0.3, 0.0, 0.0), 0.0);
    }

    /// Same results as pbepack with the same reconstruction, except next to the limits, where pbelib uses
    /// another method, and pbepack has error 5.
    #[test]
    fn comparison_with_pbepack() {
        let data: Value =
            serde_json::from_str(include_str!("../../tests/data/pbepack.json")).unwrap();
        let cases = data["growth"].as_array().unwrap();
        assert_eq!(cases.len(), 8);
        for case in cases {
            let name = case["grid"].as_str().unwrap();
            let grid = Grid1::from_edges(array(&data["grids"][name]["edges"])).unwrap();
            let linear = case["rate"] == "linear";
            let mut term = Growth::new(move |x, _, _| if linear { x } else { 1.0 })
                .on(&grid)
                .unwrap();
            term.weno = term.weno.like_hrweno();
            let rates = term.rates(0.0, &array(&case["u"]), &[]).unwrap();
            let expected = array(&case["udot"]);
            let scale = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for (i, (a, e)) in rates.net.iter().zip(&expected).enumerate().take(29).skip(3) {
                assert!(
                    (a - e).abs() < 1e-12 * scale,
                    "{name}, cell {i}: {a} != {e}"
                );
            }
        }
    }
}
