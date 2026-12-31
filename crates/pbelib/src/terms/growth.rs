//! Growth, by finite volumes with WENO reconstruction.

use std::fmt;

use super::{OutOfDomain, Validity};
use crate::error::{Error, Result, check_finite, check_len};
use crate::function::{Pointwise, RateFunction};
use crate::grid::Grid1;
use crate::weno::Weno;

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
    /// rate.
    #[must_use]
    pub fn nucleation(self, rate: impl Fn(f64, &[f64]) -> f64 + Send + Sync + 'static) -> Self {
        self.nucleation_from_function(Pointwise(move |_: f64, t: f64, y: &[f64]| rate(t, y)))
    }

    /// Set the nucleation rate with any [`RateFunction`]. It is evaluated at the lower limit of the grid.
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
pub struct GrowthRates<'a> {
    /// Rate of change of the number density, as cell averages.
    pub net: &'a [f64],
    /// Number of particles that cross each edge of the grid per unit of time and volume of the system;
    /// positive towards larger values of `x`. The first includes nucleation.
    pub fluxes: &'a [f64],
}

/// Rate that is evaluated at given values of `x`.
struct Stored {
    function: Box<dyn RateFunction>,
    validity: Validity,
    x: Vec<f64>,
    values: Vec<f64>,
}

impl Stored {
    fn new(function: Box<dyn RateFunction>, x: &[f64]) -> Self {
        Self {
            validity: Validity::new(function.is_invariant()),
            function,
            x: x.to_vec(),
            values: vec![0.0; x.len()],
        }
    }

    fn update(
        &mut self,
        t: f64,
        y: &[f64],
        check: impl FnOnce(&mut [f64]) -> Result<()>,
    ) -> Result<&[f64]> {
        self.validity.update(t, y, || {
            self.function.evaluate(&self.x, t, y, &mut self.values)?;
            check(&mut self.values)
        })?;
        Ok(&self.values)
    }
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
    left: Vec<f64>,
    right: Vec<f64>,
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
            left: vec![0.0; n],
            right: vec![0.0; n],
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
    /// If the length of `u` is not the number of cells, if a function fails or is not finite, or if the
    /// nucleation rate is negative. At the lower limit of the grid, the growth rate can be `+∞`, for
    /// example for `g = 1/x`, because no particles enter there.
    pub fn rates(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<GrowthRates<'_>> {
        let n = self.widths.len();
        check_len("u", u, n)?;
        let g = self.rate.update(t, y, |g| {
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
        let nuclei = match &mut self.nucleation {
            None => 0.0,
            Some(rate) => rate.update(t, y, |b| {
                check_finite("nucleation rate", b)?;
                if b[0] < 0.0 {
                    return Err(Error::invalid("nucleation rate", "it must not be negative"));
                }
                Ok(())
            })?[0],
        };

        self.weno.reconstruct(u, &mut self.left, &mut self.right);
        // Next to the limits, the reconstruction does not have all stencils. The density outside is that
        // of the nuclei at the lower limit, and 0 at the upper limit. It is only known if particles
        // enter there.
        let cells = (0..n).filter(|i| i.min(&(n - 1 - i)) < &self.limited);
        for i in cells {
            if i + 1 < n && g[i + 1] > 0.0 && (i > 0 || g[0] > 0.0) {
                let upwind = if i > 0 { u[i - 1] } else { nuclei / g[0] };
                self.right[i] = limit(self.right[i], u[i], upwind, u[i + 1]);
            }
            if i > 0 && g[i] < 0.0 && (i + 1 < n || g[n] < 0.0) {
                let upwind = if i + 1 < n { u[i + 1] } else { 0.0 };
                self.left[i] = limit(self.left[i], u[i], upwind, u[i - 1]);
            }
        }
        for i in 1..n {
            let upwind = if g[i] > 0.0 {
                self.right[i - 1]
            } else {
                self.left[i]
            };
            self.fluxes[i] = g[i] * upwind;
        }
        // Nothing enters from outside, except the nuclei
        let leave = self.out_of_domain == OutOfDomain::Discard;
        let (second, before_last) = (1.min(n - 1), n.saturating_sub(2));
        self.fluxes[0] = nuclei;
        if leave && g[0] < 0.0 {
            self.fluxes[0] += g[0] * limit_outflow(self.left[0], u[0], u[second]);
        }
        self.fluxes[n] = if leave && g[n] > 0.0 {
            g[n] * limit_outflow(self.right[n - 1], u[n - 1], u[before_last])
        } else {
            0.0
        };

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
fn limit(edge: f64, cell: f64, upwind: f64, downwind: f64) -> f64 {
    let (before, after) = (cell - upwind, downwind - cell);
    if before * after > 0.0 {
        let largest = after.abs().min(2.0 * before.abs());
        cell + after.signum() * ((edge - cell) * after.signum()).clamp(0.0, largest)
    } else {
        cell
    }
}

/// The same as [`limit`] at a limit of the grid where particles leave. The reconstruction extrapolates
/// there. If the density decreases towards the limit, it cannot become negative.
fn limit_outflow(edge: f64, cell: f64, upwind: f64) -> f64 {
    let downwind = if cell < upwind { 0.0 } else { f64::INFINITY };
    limit(edge, cell, upwind, downwind)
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
