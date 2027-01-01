//! Aggregation, by the fixed pivot method of Kumar and Ramkrishna (1996).

use std::fmt;

use super::{
    Jacobian, LOSS_MOMENT, OutOfDomain, Pivots, Rates, Target, Validity, check_not_negative,
};
use crate::error::{Result, check_len};
use crate::function::{PairFunction, Pointwise};
use crate::grid::Grid1;

/// Aggregation of particles.
///
/// Two particles `x1` and `x2` form a particle `x`, with `x^m = x1^m + x2^m`. The conserved moment `m`
/// is 1 (default) if the internal coordinate is a mass or a volume, and 3 if it is a diameter. For
/// `m = 1`, the rate of change of the number density `u` is
///
/// ```text
/// du/dt = 1/2 ∫(0,x) a(x-x', x') u(x-x') u(x') dx' - u(x) ∫(0,∞) a(x, x') u(x') dx'
/// ```
///
/// The aggregation frequency `a(x1, x2, t, y)` must be symmetric. It is evaluated only for `x1 <= x2`.
/// Negative values are taken as 0, or are an error if the function is
/// [`Invariant`](crate::function::Invariant).
///
/// # Method
///
/// The particles of each cell are taken to be at its center (pivot). A new particle between two pivots
/// is distributed over both, such that the number of particles and the moment `m` are conserved
/// ([Kumar & Ramkrishna, 1996](https://doi.org/10.1016/0009-2509(96)88489-2)). Between the last pivot
/// and the end of the grid, only the moment `m` can be conserved. [`OutOfDomain`] defines what happens
/// beyond the end of the grid.
///
/// The method overestimates the number of large particles if the grid is coarse.
///
/// # Examples
///
/// ```
/// use pbelib::{Grid1, terms::Aggregation};
///
/// let grid = Grid1::geometric(0.0, 100.0, 1.1, 80)?;
/// let u = grid.cell_averages(|x| (-x).exp())?;
///
/// // Frequency proportional to a variable of the environment
/// let mut term = Aggregation::new(|_x1, _x2, _t, y| y[0]).on(&grid)?;
/// let rates = term.rates(0.0, &u, &[2.0])?;
///
/// // Each event removes two particles and creates one
/// let (birth, death) = (grid.moment(rates.birth, 0.0)?, grid.moment(rates.death, 0.0)?);
/// assert!((birth / death - 0.5).abs() < 1e-12);
/// # Ok::<(), pbelib::Error>(())
/// ```
pub struct Aggregation {
    frequency: Box<dyn PairFunction>,
    moment: f64,
    out_of_domain: OutOfDomain,
}

impl Aggregation {
    /// Define aggregation with a closure for the frequency, `a(x1, x2, t, y)`.
    #[must_use]
    pub fn new(frequency: impl Fn(f64, f64, f64, &[f64]) -> f64 + Send + Sync + 'static) -> Self {
        Self::from_kernel(Pointwise(frequency))
    }

    /// Define aggregation with one of the [`kernels`](crate::kernels), or with any other
    /// [`PairFunction`].
    #[must_use]
    pub fn from_kernel(frequency: impl PairFunction + 'static) -> Self {
        Self {
            frequency: Box::new(frequency),
            moment: 1.0,
            out_of_domain: OutOfDomain::default(),
        }
    }

    /// Set the conserved moment (default: 1). It can be fractional.
    #[must_use]
    pub fn moment(mut self, moment: f64) -> Self {
        self.moment = moment;
        self
    }

    pub(crate) fn conserved_moment(&self) -> f64 {
        self.moment
    }

    /// Set what happens to particles larger than the grid (default: they are discarded).
    #[must_use]
    pub fn out_of_domain(mut self, rule: OutOfDomain) -> Self {
        self.out_of_domain = rule;
        self
    }

    /// Prepare the term for a grid.
    ///
    /// # Errors
    ///
    /// If the grid has negative values, if the moment is not finite and positive, or if the frequency is
    /// [`Invariant`](crate::function::Invariant) and not valid.
    pub fn on(self, grid: &Grid1) -> Result<AggregationTerm> {
        AggregationTerm::new(self, grid)
    }
}

impl fmt::Debug for Aggregation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Aggregation")
            .field("moment", &self.moment)
            .field("out_of_domain", &self.out_of_domain)
            .finish_non_exhaustive()
    }
}

/// Aggregation on a given grid. Created by [`Aggregation::on`].
///
/// All pairs of cells `(j, k)`, with `j <= k`, are stored in the order (0, 0), (0, 1), ..., (1, 1), ...
pub struct AggregationTerm {
    frequency: Box<dyn PairFunction>,
    widths: Vec<f64>,
    x1: Vec<f64>,
    x2: Vec<f64>,
    targets: Vec<Target>,
    /// Frequency of each pair, for the time and environment of `validity`. For equal cells it is
    /// divided by 2, not to count the events twice.
    values: Vec<f64>,
    validity: Validity,
    numbers: Vec<f64>,
    /// Birth in each cell, followed by the loss and by an element that is not used.
    birth: Vec<f64>,
    death: Vec<f64>,
}

impl AggregationTerm {
    fn new(definition: Aggregation, grid: &Grid1) -> Result<Self> {
        let n = grid.ncells();
        let pivots = Pivots::new(grid, definition.moment, definition.out_of_domain)?;
        let npairs = n * (n + 1) / 2;
        let mut x1 = Vec::with_capacity(npairs);
        let mut x2 = Vec::with_capacity(npairs);
        let mut targets = Vec::with_capacity(npairs);
        for j in 0..n {
            for k in j..n {
                x1.push(grid.centers()[j]);
                x2.push(grid.centers()[k]);
                targets.push(pivots.assign(pivots.volumes[j] + pivots.volumes[k]));
            }
        }
        let mut term = Self {
            validity: Validity::new(definition.frequency.is_invariant()),
            frequency: definition.frequency,
            widths: grid.widths().to_vec(),
            x1,
            x2,
            targets,
            values: vec![0.0; npairs],
            numbers: vec![0.0; n],
            birth: vec![0.0; n + 2],
            death: vec![0.0; n],
        };
        if term.frequency.is_invariant() {
            // Errors can be found now, and the values are kept
            term.update_values(0.0, &[])?;
        }
        Ok(term)
    }

    /// Compute the rates of birth and death.
    ///
    /// The frequency is evaluated only if `t` or `y` is not the same as in the last call.
    ///
    /// # Arguments
    ///
    /// - `t`: time.
    /// - `u`: cell averages of the number density.
    /// - `y`: environment variables.
    ///
    /// # Errors
    ///
    /// If the length of `u` is not the number of cells, or if the frequency fails or is not finite.
    pub fn rates(&mut self, t: f64, u: &[f64], y: &[f64]) -> Result<Rates<'_>> {
        let n = self.widths.len();
        check_len("u", u, n)?;
        self.update_values(t, y)?;

        for ((number, u), width) in self.numbers.iter_mut().zip(u).zip(&self.widths) {
            *number = u * width;
        }
        self.birth.fill(0.0);
        self.death.fill(0.0);
        let mut pairs = self.values.iter().zip(&self.targets);
        for j in 0..n {
            let mut death = 0.0;
            for (k, (value, target)) in (j..n).zip(&mut pairs) {
                let events = value * self.numbers[j] * self.numbers[k];
                death += events;
                self.death[k] += events;
                self.birth[target.lower] += target.weights[0] * events;
                self.birth[target.lower + 1] += target.weights[1] * events;
            }
            self.death[j] += death;
        }
        for ((birth, death), width) in self.birth.iter_mut().zip(&mut self.death).zip(&self.widths)
        {
            *birth /= width;
            *death /= width;
        }
        Ok(Rates {
            birth: &self.birth[..n],
            death: &self.death,
            loss: self.birth[n],
        })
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
        self.update_values(t, y)?;
        let mut pairs = self.values.iter().zip(&self.targets);
        for j in 0..n {
            for (k, (value, target)) in (j..n).zip(&mut pairs) {
                // Derivatives of the number of events, which is proportional to u[j] u[k]
                let factor = value * self.widths[j] * self.widths[k];
                for (column, events) in [(j, factor * u[k]), (k, factor * u[j])] {
                    for (i, weight) in (target.lower..n).zip(target.weights) {
                        out.add(i, column, weight * events / self.widths[i]);
                    }
                    if target.lower == n {
                        out.add_loss(LOSS_MOMENT, column, target.weights[0] * events);
                    }
                    for i in [j, k] {
                        out.add(i, column, -events / self.widths[i]);
                    }
                }
            }
        }
        Ok(())
    }

    fn update_values(&mut self, t: f64, y: &[f64]) -> Result<()> {
        let n = self.widths.len();
        let invariant = self.frequency.is_invariant();
        self.validity.update(t, y, || {
            self.frequency
                .evaluate(&self.x1, &self.x2, t, y, &mut self.values)?;
            check_not_negative("aggregation frequency", &mut self.values, invariant)?;
            let mut diagonal = 0;
            for j in 0..n {
                self.values[diagonal] /= 2.0;
                diagonal += n - j;
            }
            Ok(())
        })
    }
}

impl fmt::Debug for AggregationTerm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AggregationTerm")
            .field("ncells", &self.widths.len())
            .finish_non_exhaustive()
    }
}
