//! Terms of the population balance equation.
//!
//! Each term has two types: the definition given by the user (e.g. [`Aggregation`]), and the same term
//! prepared for a grid (e.g. [`AggregationTerm`]).

mod aggregation;
mod aggregation2;
mod breakage;
mod breakage2;
mod flow;
mod growth;
mod growth2;
mod pivots2;
mod source;

pub use aggregation::{Aggregation, AggregationTerm};
pub use aggregation2::{Aggregation2, AggregationTerm2};
pub use breakage::{Breakage, BreakageTerm, Daughters};
pub use breakage2::{Breakage2, BreakageTerm2, Daughters2};
pub use flow::{Flow, FlowFunction, FlowState, FlowTerm};
pub use growth::{Growth, GrowthRates, GrowthTerm};
pub use growth2::{Growth2, GrowthRates2, GrowthTerm2};
pub use source::{Source, SourceTerm};

use crate::error::{Error, Result, check_finite};
use crate::function::Function;
use crate::grid::{AVERAGE_POINTS, Grid1, average};

/// What happens to particles that are formed outside the domain of the grid, or grow out of it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutOfDomain {
    /// The particles are discarded. The amount is reported in [`Rates::loss`] and
    /// [`GrowthRates::fluxes`].
    #[default]
    Discard,
    /// The particles are moved to the nearest cell, or stay there. Aggregation and breakage then keep
    /// the conserved moment, but not the number of particles; growth keeps their number.
    Move,
}

/// Rates of birth and death of particles by aggregation or breakage, as cell averages of the number density.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Rates<'a> {
    /// Rate of birth in each cell.
    pub birth: &'a [f64],
    /// Rate of death in each cell; positive if particles disappear.
    pub death: &'a [f64],
    /// Rate at which the conserved moment leaves the domain of the grid.
    pub loss: f64,
}

/// Rates of birth and death of particles by aggregation or breakage, for two internal coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Rates2<'a> {
    /// Rate of birth in each cell, as cell averages of the number density.
    pub birth: &'a [f64],
    /// Rate of death in each cell; positive if particles disappear.
    pub death: &'a [f64],
    /// Rates at which the conserved moments of both coordinates leave the domain of the grid.
    pub loss: [f64; 2],
}

/// Where a new particle goes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Target {
    /// Index of the pivot below the new particle; the other one is the next. If the particle is
    /// discarded, this is the number of cells.
    lower: usize,
    /// Numbers of particles for both pivots. If the particle is discarded, the first is its volume.
    weights: [f64; 2],
}

/// Volumes of the particles at the cell centers (pivots) and at the limits of the grid. Here, volume
/// is the power of `x` that is conserved.
#[derive(Clone, Debug)]
struct Pivots {
    volumes: Vec<f64>,
    start: f64,
    end: f64,
    rule: OutOfDomain,
}

impl Pivots {
    fn new(grid: &Grid1, moment: f64, rule: OutOfDomain) -> Result<Self> {
        Self::with_pivots(grid, grid.centers(), moment, rule)
    }

    /// The same for other pivots than the cell centers. The first one can be 0.
    fn with_pivots(grid: &Grid1, pivots: &[f64], moment: f64, rule: OutOfDomain) -> Result<Self> {
        if !(moment.is_finite() && moment > 0.0) {
            return Err(Error::invalid("moment", "it must be finite and positive"));
        }
        let (start, end) = (grid.edges()[0], grid.edges()[grid.ncells()]);
        if start < 0.0 {
            return Err(Error::invalid(
                "grid",
                "aggregation and breakage require a grid without negative values",
            ));
        }
        let volumes: Vec<f64> = pivots.iter().map(|x| x.powf(moment)).collect();
        let end = end.powf(moment);
        let valid = (volumes[0] > 0.0 || pivots[0] == 0.0)
            && volumes.windows(2).all(|v| v[0] < v[1])
            && end.is_finite();
        if !valid {
            return Err(Error::invalid(
                "moment",
                "the powers of the pivots are not distinct in double precision",
            ));
        }
        Ok(Self {
            volumes,
            start: start.powf(moment),
            end,
            rule,
        })
    }

    fn contains(&self, volume: f64) -> bool {
        self.start <= volume && volume <= self.end
    }

    /// Distribute a new particle over the pivots.
    fn assign(&self, volume: f64) -> Target {
        let n = self.volumes.len();
        let above = self.volumes.partition_point(|&v| v <= volume);
        if 0 < above && above < n {
            // Kumar and Ramkrishna (1996), birth term of the discrete equations for aggregation
            let (a, b) = (self.volumes[above - 1], self.volumes[above]);
            let weight = (b - volume) / (b - a);
            return Target {
                lower: above - 1,
                weights: [weight, 1.0 - weight],
            };
        }
        if self.contains(volume) || self.rule == OutOfDomain::Move {
            // Only the volume can be conserved with a single pivot
            let lower = above.saturating_sub(1);
            let pivot = self.volumes[lower];
            // The only pivot of a grid can be at 0
            let at_pivot = volume == 0.0 && pivot == 0.0;
            Target {
                lower,
                weights: [if at_pivot { 1.0 } else { volume / pivot }, 0.0],
            }
        } else {
            Target {
                lower: n,
                weights: [volume, 0.0],
            }
        }
    }
}

/// Check values that cannot be negative, such as frequencies.
///
/// The solvers try environments that are not quite physical, for example slightly negative
/// concentrations. A function of them can then be negative, which means that nothing happens. If the
/// function is invariant, there is no such reason, and the definition is wrong.
fn check_not_negative(name: &'static str, values: &mut [f64], invariant: bool) -> Result<()> {
    check_finite(name, values)?;
    if invariant && values.iter().any(|v| *v < 0.0) {
        return Err(Error::invalid(name, "it must not be negative"));
    }
    for value in values {
        *value = value.max(0.0);
    }
    Ok(())
}

/// Time and environment for which stored results are valid.
#[derive(Clone, Debug)]
struct Validity {
    invariant: bool,
    last: Option<(f64, Vec<f64>)>,
}

impl Validity {
    /// Create the state for results that were not computed yet.
    fn new(invariant: bool) -> Self {
        Self {
            invariant,
            last: None,
        }
    }

    /// Update the results, if those stored are for another time or environment.
    fn update(&mut self, t: f64, y: &[f64], compute: impl FnOnce() -> Result<()>) -> Result<()> {
        if let Some((last_t, last_y)) = &self.last {
            #[allow(clippy::float_cmp)] // The results are only valid for the same values
            if self.invariant || (*last_t == t && last_y == y) {
                return Ok(());
            }
        }
        // If the computation fails, the stored results are incomplete
        self.last = None;
        compute()?;
        self.last = Some((t, y.to_vec()));
        Ok(())
    }
}

/// Function of the user that is evaluated at given values of `N` coordinates, and its last results.
struct Stored<const N: usize = 1> {
    function: Box<dyn Function<N>>,
    validity: Validity,
    x: [Vec<f64>; N],
    values: Vec<f64>,
}

impl<const N: usize> Stored<N> {
    fn new(function: Box<dyn Function<N>>, x: [Vec<f64>; N]) -> Self {
        Self {
            validity: Validity::new(function.is_invariant()),
            function,
            values: vec![0.0; x[0].len()],
            x,
        }
    }

    fn update(
        &mut self,
        t: f64,
        y: &[f64],
        check: impl FnOnce(&mut [f64]) -> Result<()>,
    ) -> Result<&[f64]> {
        self.validity.update(t, y, || {
            let x = self.x.each_ref().map(Vec::as_slice);
            self.function.evaluate(x, t, y, &mut self.values)?;
            check(&mut self.values)
        })?;
        Ok(&self.values)
    }
}

/// Averages of a function of the user over each cell.
struct Averages {
    /// Name of the function for the error messages.
    name: &'static str,
    points: Stored,
    /// Weights of the points, divided by the width of the cell.
    weights: Vec<f64>,
    values: Vec<f64>,
}

impl Averages {
    /// Prepare the averages. If the function is invariant, they are computed now.
    fn new(name: &'static str, function: Box<dyn Function<1>>, grid: &Grid1) -> Result<Self> {
        let (x, weights) = grid.average_points();
        let invariant = function.is_invariant();
        let mut averages = Self {
            name,
            points: Stored::new(function, [x]),
            weights,
            values: vec![0.0; grid.ncells()],
        };
        if invariant {
            averages.update(0.0, &[])?;
        }
        Ok(averages)
    }

    fn update(&mut self, t: f64, y: &[f64]) -> Result<&[f64]> {
        let (name, weights, averages) = (self.name, &self.weights, &mut self.values);
        self.points.update(t, y, |values| {
            check_finite(name, values)?;
            *averages = average(weights, values, AVERAGE_POINTS)?;
            Ok(())
        })?;
        Ok(&self.values)
    }
}

/// What leaves the domain of the grid, per unit of volume of the system. It is not reduced by outflow.
///
/// These are rates in the result of [`Pbe1::losses`](crate::Pbe1::losses), and totals since the initial
/// time in [`Solution`].
///
#[cfg_attr(feature = "solver", doc = "[`Solution`]: crate::Solution")]
#[cfg_attr(
    not(feature = "solver"),
    doc = "[`Solution`]: https://docs.rs/pbelib/latest/pbelib/struct.Solution.html"
)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct Losses {
    /// Conserved moment of the particles that are formed by aggregation and breakage outside the grid.
    pub moment: f64,
    /// Number of particles that reach the lower limit of the grid by negative growth.
    pub lower: f64,
    /// Number of particles that reach the upper limit of the grid by growth.
    pub upper: f64,
}

/// Matrix of derivatives, stored by rows. The rate of `u[i]` is in row `i`, and `u[j]` in column `j`.
pub(crate) struct Jacobian<'a> {
    values: &'a mut [f64],
    ncolumns: usize,
    /// First of the rows for [`Losses`], if they are needed.
    losses: Option<usize>,
}

/// Position of each element of [`Losses`].
const LOSS_MOMENT: usize = 0;
const LOSS_LOWER: usize = 1;
const LOSS_UPPER: usize = 2;

impl<'a> Jacobian<'a> {
    /// Create a matrix with zeros.
    pub(crate) fn zeros(values: &'a mut [f64], ncolumns: usize, losses: Option<usize>) -> Self {
        values.fill(0.0);
        Self {
            values,
            ncolumns,
            losses,
        }
    }

    pub(crate) fn add(&mut self, i: usize, j: usize, value: f64) {
        self.values[i * self.ncolumns + j] += value;
    }

    fn add_loss(&mut self, loss: usize, j: usize, value: f64) {
        if let Some(first) = self.losses {
            self.add(first + loss, j, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_moments_and_grids() {
        let grid = Grid1::linear(0.0, 1.0, 10).unwrap();
        let pivots = |grid: &Grid1, moment| Pivots::new(grid, moment, OutOfDomain::Discard);
        for moment in [0.0, -1.0, f64::NAN, f64::INFINITY, 1000.0] {
            assert!(pivots(&grid, moment).is_err(), "{moment}");
        }
        assert!(pivots(&grid, 1.0 / 3.0).is_ok());
        assert!(pivots(&Grid1::linear(-1.0, 1.0, 10).unwrap(), 1.0).is_err());
        assert!(pivots(&Grid1::linear(1.0, 1e10, 10).unwrap(), 40.0).is_err());
    }

    #[test]
    fn targets() {
        // Pivots 2, 4 and 6
        let grid = Grid1::linear(1.0, 7.0, 3).unwrap();
        for (volume, discard, moved) in [
            (0.5, (3, [0.5, 0.0]), (0, [0.25, 0.0])),
            (1.0, (0, [0.5, 0.0]), (0, [0.5, 0.0])),
            (2.0, (0, [1.0, 0.0]), (0, [1.0, 0.0])),
            (2.5, (0, [0.75, 0.25]), (0, [0.75, 0.25])),
            (6.0, (2, [1.0, 0.0]), (2, [1.0, 0.0])),
            (7.0, (2, [7.0 / 6.0, 0.0]), (2, [7.0 / 6.0, 0.0])),
            (9.0, (3, [9.0, 0.0]), (2, [1.5, 0.0])),
        ] {
            for (rule, (lower, weights)) in
                [(OutOfDomain::Discard, discard), (OutOfDomain::Move, moved)]
            {
                let pivots = Pivots::new(&grid, 1.0, rule).unwrap();
                assert_eq!(pivots.assign(volume), Target { lower, weights });
            }
        }
    }

    #[test]
    fn validity() {
        let count = |invariant, calls: &[(f64, &[f64])]| {
            let mut validity = Validity::new(invariant);
            let mut n = 0;
            for (t, y) in calls {
                validity
                    .update(*t, y, || {
                        n += 1;
                        Ok(())
                    })
                    .unwrap();
            }
            n
        };
        let calls: [(f64, &[f64]); 5] = [
            (0.0, &[1.0]),
            (0.0, &[1.0]),
            (1.0, &[1.0]),
            (1.0, &[2.0]),
            (1.0, &[2.0]),
        ];
        assert_eq!(count(false, &calls), 3);
        assert_eq!(count(true, &calls), 1);
    }

    #[test]
    fn failed_results_are_not_kept() {
        let mut validity = Validity::new(true);
        assert!(
            validity
                .update(0.0, &[], || Err(Error::Function("boom".into())))
                .is_err()
        );
        let mut called = false;
        validity
            .update(0.0, &[], || {
                called = true;
                Ok(())
            })
            .unwrap();
        assert!(called);
    }
}
