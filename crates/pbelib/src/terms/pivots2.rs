//! Distribution of new particles over the pivots of a grid with two internal coordinates.

use super::{OutOfDomain, Pivots};
use crate::error::Result;
use crate::grid2::Grid2;

/// Where a new particle goes: to the cells `(lower[0] + a, lower[1] + b)`, with `a` and `b` equal to 0 or
/// 1. If the weight is 0, such a cell may not exist.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Target2 {
    pub(super) lower: [usize; 2],
    /// Number of particles for each of these cells, `weights[a][b]`.
    pub(super) weights: [[f64; 2]; 2],
}

/// Volumes of the particles at the pivots of both coordinates. Here, volumes are the powers of `x1` and
/// `x2` that are conserved.
#[derive(Clone, Debug)]
pub(super) struct Pivots2 {
    pub(super) axes: [Pivots; 2],
    rule: OutOfDomain,
}

impl Pivots2 {
    pub(super) fn new(grid: &Grid2, moments: [f64; 2], rule: OutOfDomain) -> Result<Self> {
        let axis =
            |k: usize| Pivots::with_pivots(&grid.axes()[k], grid.pivots()[k], moments[k], rule);
        Ok(Self {
            axes: [axis(0)?, axis(1)?],
            rule,
        })
    }

    /// Whether the pivot of the first cell is at (0, 0), so that its particles have no mass.
    pub(super) fn has_empty_corner(&self) -> bool {
        self.axes.iter().all(|axis| axis.volumes[0] == 0.0)
    }

    /// Distribute a new particle over the pivots. Both volumes are conserved, unless the result is
    /// `None`: then the particle is out of the domain.
    ///
    /// Between the pivots, this is eq. 4 of Vale and `McKenna` (2005), which also conserves the number of
    /// particles and the product of the volumes. Elsewhere, a particle is replaced by `number` particles of
    /// the same composition that are between the pivots.
    pub(super) fn assign(&self, volumes: [f64; 2]) -> Option<Target2> {
        let inside = self.axes[0].contains(volumes[0]) && self.axes[1].contains(volumes[1]);
        if !inside && self.rule == OutOfDomain::Discard {
            return None;
        }
        let (number, volumes) = self.scale(volumes)?;
        let [(i, w1), (j, w2)] = [0, 1].map(|k| {
            let target = self.axes[k].assign(volumes[k]);
            (target.lower, target.weights)
        });
        let mut weights = w1.map(|w1| w2.map(|w2| number * w1 * w2));
        if i == 0 && j == 0 && weights[0][0] > 0.0 && self.has_empty_corner() {
            // A pivot without mass is useless: both volumes go to the pivots of pure particles
            let share = |k: usize| number * volumes[k] / self.axes[k].volumes[1];
            // If a coordinate has a single cell, its volume is 0
            let [s1, s2] = [0, 1].map(|k| if volumes[k] > 0.0 { share(k) } else { 0.0 });
            weights = [[0.0, s2], [s1, 0.0]];
        }
        Some(Target2 {
            lower: [i, j],
            weights,
        })
    }

    /// Replace a particle by `number` particles of the same composition, such that their volumes are
    /// between the first and the last pivots: `(number, volumes / number)`.
    fn scale(&self, volumes: [f64; 2]) -> Option<(f64, [f64; 2])> {
        let first = [0, 1].map(|k| self.axes[k].volumes[0]);
        let last = [0, 1].map(|k| self.axes[k].volumes[self.axes[k].volumes.len() - 1]);
        let (above, below) = (
            volumes[0] > last[0] || volumes[1] > last[1],
            volumes[0] < first[0] || volumes[1] < first[1],
        );
        // The coordinate `k` is moved to its limit; the other one then is on the right side of its own. A
        // pivot at 0 is only a limit from above, and it cannot be reached from there
        let (k, number, limits) = if above {
            let ratio = |k: usize| {
                if volumes[k] > 0.0 {
                    volumes[k] / last[k]
                } else {
                    0.0
                }
            };
            let k = usize::from(ratio(1) > ratio(0));
            (k, ratio(k), last)
        } else if below {
            let ratio = |k: usize| {
                if first[k] > 0.0 {
                    volumes[k] / first[k]
                } else {
                    f64::INFINITY
                }
            };
            let k = usize::from(ratio(1) < ratio(0));
            (k, ratio(k), first)
        } else {
            return Some((1.0, volumes));
        };
        if !(number.is_finite() && number > 0.0) {
            return None;
        }
        let mut scaled = volumes.map(|volume| volume / number);
        scaled[k] = limits[k];
        // Without the error of rounding
        let other = 1 - k;
        scaled[other] = if above {
            scaled[other].min(last[other])
        } else {
            scaled[other].max(first[other])
        };
        let valid = (0..2).all(|k| first[k] <= scaled[k] && scaled[k] <= last[k]);
        valid.then_some((number, scaled))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Grid1;

    /// Pivots 2, 4, 6, 8 and 1, 3, 5; or with the first ones at 0.
    fn pivots(at_start: [bool; 2], rule: OutOfDomain) -> Pivots2 {
        let axis = |edges: &[f64]| Grid1::from_edges(edges.to_vec()).unwrap();
        let first = |at_start, edge| if at_start { 0.0 } else { edge };
        let grid = Grid2::new(
            axis(&[first(at_start[0], 1.0), 3.0, 5.0, 7.0, 9.0]),
            axis(&[0.0, 2.0, 4.0, 6.0]),
        );
        Pivots2::new(&grid.pivots_at_start(at_start).unwrap(), [1.0, 1.0], rule).unwrap()
    }

    /// Number and volumes of the particles that are assigned.
    fn totals(pivots: &Pivots2, target: &Target2) -> [f64; 3] {
        let mut totals = [0.0; 3];
        for (a, weights) in target.weights.iter().enumerate() {
            for (b, &weight) in weights.iter().enumerate() {
                if weight == 0.0 {
                    continue;
                }
                assert!(weight > 0.0);
                let cell = [target.lower[0] + a, target.lower[1] + b];
                totals[0] += weight;
                totals[1] += weight * pivots.axes[0].volumes[cell[0]];
                totals[2] += weight * pivots.axes[1].volumes[cell[1]];
            }
        }
        totals
    }

    #[track_caller]
    fn assert_all_close(actual: [f64; 3], expected: [f64; 3]) {
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 1e-13, "{actual:?} != {expected:?}");
        }
    }

    #[test]
    fn between_pivots() {
        let pivots = pivots([false, false], OutOfDomain::Discard);
        let target = pivots.assign([4.5, 2.5]).unwrap();
        assert_eq!(target.lower, [1, 0]);
        assert_eq!(
            target.weights,
            [[0.75 * 0.25, 0.75 * 0.75], [0.25 * 0.25, 0.25 * 0.75]]
        );
        // On a pivot, and on the last one
        let target = pivots.assign([4.0, 3.0]).unwrap();
        assert_eq!((target.lower, target.weights[0][0]), ([1, 1], 1.0));
        let target = pivots.assign([8.0, 5.0]).unwrap();
        assert_eq!((target.lower, target.weights[0][0]), ([3, 2], 1.0));
    }

    #[test]
    fn same_composition_at_the_limits() {
        let discard = pivots([false, false], OutOfDomain::Discard);
        let moved = pivots([false, false], OutOfDomain::Move);
        // Volumes, number of particles that replace it, and whether it is inside the grid
        for (v, number, inside) in [
            ([8.8, 3.0], 1.1, true),
            ([6.0, 5.5], 1.1, true),
            ([8.8, 6.0], 1.2, true),
            ([1.0, 1.5], 0.5, true),
            ([3.0, 0.5], 0.5, true),
            ([1.5, 0.5], 0.5, true),
            ([16.0, 4.0], 2.0, false),
            ([0.5, 1.0], 0.25, false),
        ] {
            let expected = [number, v[0], v[1]];
            assert_all_close(totals(&moved, &moved.assign(v).unwrap()), expected);
            match discard.assign(v) {
                Some(target) => assert_all_close(totals(&discard, &target), expected),
                None => assert!(!inside, "{v:?}"),
            }
            assert_eq!(discard.assign(v).is_some(), inside);
        }
        // No particles of the same composition are between the pivots
        for v in [
            [4.0, 50.0],
            [8.5, 0.5],
            [1.0, 5.0],
            [8.0, 0.1],
            [0.0, 1.0],
            [0.0, 0.0],
        ] {
            assert_eq!(moved.assign(v), None, "{v:?}");
        }
    }

    #[test]
    fn pivots_at_zero() {
        let pivots = pivots([true, true], OutOfDomain::Move);
        assert!(pivots.has_empty_corner());
        // Pure particles stay pure
        let target = pivots.assign([5.0, 0.0]).unwrap();
        assert_eq!(target.lower, [1, 0]);
        assert_eq!(target.weights, [[0.5, 0.0], [0.5, 0.0]]);
        let target = pivots.assign([12.0, 0.0]).unwrap();
        assert_eq!(target.lower, [3, 0]);
        assert_eq!(target.weights, [[1.5, 0.0], [0.0, 0.0]]);
        // Nothing goes to the corner
        for (v, weights) in [
            ([1.0, 1.5], [[0.0, 0.5], [0.25, 0.0]]),
            ([0.0, 1.5], [[0.0, 0.5], [0.0, 0.0]]),
            ([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]),
        ] {
            let target = pivots.assign(v).unwrap();
            assert_eq!((target.lower, target.weights), ([0, 0], weights));
        }
    }

    #[test]
    fn one_pivot_at_zero() {
        let pivots = pivots([true, false], OutOfDomain::Move);
        assert!(!pivots.has_empty_corner());
        let target = pivots.assign([0.0, 0.5]).unwrap();
        assert_all_close(totals(&pivots, &target), [0.5, 0.0, 0.5]);
        let target = pivots.assign([1.0, 0.5]).unwrap();
        assert_all_close(totals(&pivots, &target), [0.5, 1.0, 0.5]);
        assert_eq!(pivots.assign([1.0, 0.0]), None);
    }

    /// A single cell with its pivot at 0 cannot have particles with that component.
    #[test]
    fn single_cells() {
        let axis = || Grid1::linear(0.0, 2.0, 1).unwrap();
        for at_start in [[true, true], [true, false], [false, true]] {
            let grid = Grid2::new(axis(), axis())
                .pivots_at_start(at_start)
                .unwrap();
            let pivots = Pivots2::new(&grid, [1.0, 1.0], OutOfDomain::Move).unwrap();
            assert_eq!(pivots.assign([1.0, 1.0]), None);
            let pure = at_start.map(|zero| if zero { 0.0 } else { 1.5 });
            let target = pivots.assign(pure).unwrap();
            let number = if at_start == [true, true] { 0.0 } else { 1.5 };
            assert_all_close(totals(&pivots, &target), [number, pure[0], pure[1]]);
        }
    }

    #[test]
    fn moments_are_checked() {
        let axis = Grid1::linear(0.0, 2.0, 5).unwrap();
        let grid = Grid2::new(axis.clone(), axis)
            .pivots_at_start([true, false])
            .unwrap();
        let new = |moments| Pivots2::new(&grid, moments, OutOfDomain::Discard);
        assert!(new([3.0, 0.5]).is_ok());
        for moments in [[0.0, 1.0], [1.0, f64::NAN], [1.0, 2000.0]] {
            assert!(new(moments).is_err(), "{moments:?}");
        }
    }
}
