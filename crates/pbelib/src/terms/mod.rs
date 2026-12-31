//! Terms of the population balance equation.
//!
//! Each term has two types: the definition given by the user (e.g. [`Aggregation`]), and the same term
//! prepared for a grid (e.g. [`AggregationTerm`]).

mod aggregation;
mod breakage;
mod growth;

pub use aggregation::{Aggregation, AggregationTerm};
pub use breakage::{Breakage, BreakageTerm, Daughters};
pub use growth::{Growth, GrowthRates, GrowthTerm};

use crate::error::{Error, Result};
use crate::grid::Grid1;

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
pub struct Rates<'a> {
    /// Rate of birth in each cell.
    pub birth: &'a [f64],
    /// Rate of death in each cell; positive if particles disappear.
    pub death: &'a [f64],
    /// Rate at which the conserved moment leaves the domain of the grid.
    pub loss: f64,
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
        let volumes: Vec<f64> = grid.centers().iter().map(|x| x.powf(moment)).collect();
        let end = end.powf(moment);
        let valid = volumes[0] > 0.0 && volumes.windows(2).all(|v| v[0] < v[1]) && end.is_finite();
        if !valid {
            return Err(Error::invalid(
                "moment",
                "the powers of the cell centers are not distinct in double precision",
            ));
        }
        Ok(Self {
            volumes,
            start: start.powf(moment),
            end,
            rule,
        })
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
        let inside = self.start <= volume && volume <= self.end;
        if inside || self.rule == OutOfDomain::Move {
            // Only the volume can be conserved with a single pivot
            let lower = above.saturating_sub(1);
            Target {
                lower,
                weights: [volume / self.volumes[lower], 0.0],
            }
        } else {
            Target {
                lower: n,
                weights: [volume, 0.0],
            }
        }
    }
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
