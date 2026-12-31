//! Terms of the population balance equation.
//!
//! Each term has two types: the definition given by the user (e.g. [`Aggregation`]), and the same term
//! prepared for a grid (e.g. [`AggregationTerm`]).

mod aggregation;

pub use aggregation::{Aggregation, AggregationTerm};

use crate::error::{Error, Result};
use crate::grid::Grid1;

/// What happens to particles that are formed outside the domain of the grid.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutOfDomain {
    /// The particles are discarded. The conserved moment decreases, see [`Rates::loss`].
    #[default]
    Discard,
    /// The particles are moved to the nearest cell. The conserved moment is kept, but not the number
    /// of particles.
    Move,
}

/// Rates of birth and death of particles, as cell averages of the number density.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rates<'a> {
    /// Rate of birth in each cell.
    pub birth: &'a [f64],
    /// Rate of death in each cell; positive if particles disappear.
    pub death: &'a [f64],
    /// Rate at which the conserved moment leaves the domain of the grid.
    pub loss: f64,
}

/// Volume of the particles at the cell centers, in a generalized sense: the power of `x` that is
/// conserved.
fn pivots(grid: &Grid1, moment: f64) -> Result<Vec<f64>> {
    if !(moment.is_finite() && moment > 0.0) {
        return Err(Error::invalid("moment", "it must be finite and positive"));
    }
    if grid.edges()[0] < 0.0 {
        return Err(Error::invalid(
            "grid",
            "aggregation and breakage require a grid without negative values",
        ));
    }
    let pivots: Vec<f64> = grid.centers().iter().map(|x| x.powf(moment)).collect();
    let valid = pivots[0] > 0.0
        && pivots.windows(2).all(|v| v[0] < v[1])
        && grid.edges()[grid.ncells()].powf(moment).is_finite();
    if !valid {
        return Err(Error::invalid(
            "moment",
            "the powers of the cell centers are not distinct in double precision",
        ));
    }
    Ok(pivots)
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
        for moment in [0.0, -1.0, f64::NAN, f64::INFINITY, 1000.0] {
            assert!(pivots(&grid, moment).is_err(), "{moment}");
        }
        assert!(pivots(&grid, 1.0 / 3.0).is_ok());
        assert!(pivots(&Grid1::linear(-1.0, 1.0, 10).unwrap(), 1.0).is_err());
        assert!(pivots(&Grid1::linear(1.0, 1e10, 10).unwrap(), 40.0).is_err());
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
