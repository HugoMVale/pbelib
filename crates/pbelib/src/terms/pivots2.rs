//! Distribution of new particles over the pivots of a grid with two internal coordinates.

use super::{OutOfDomain, Pivots, Target};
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

    /// Whether new particles of this size stay in the domain.
    pub(super) fn contains(&self, volumes: [f64; 2]) -> bool {
        self.rule == OutOfDomain::Move
            || self.axes[0].contains(volumes[0]) && self.axes[1].contains(volumes[1])
    }

    /// For each coordinate, whether a volume is below the first pivot.
    pub(super) fn below(&self, volumes: [f64; 2]) -> [bool; 2] {
        [0, 1].map(|k| volumes[k] < self.axes[k].volumes[0])
    }

    /// Distribute a new particle, which is not below the first pivots, over the pivots. Both volumes are
    /// conserved, unless the result is `None`: then the particle is out of the domain.
    ///
    /// Between the pivots, this is eq. 4 of Vale and `McKenna` (2005), which also conserves the number of
    /// particles and the product of the volumes. Above the last pivots, a particle is replaced by several of
    /// the same composition that are between the pivots.
    pub(super) fn assign(&self, volumes: [f64; 2]) -> Option<Target2> {
        if !self.contains(volumes) {
            return None;
        }
        let last = [0, 1].map(|k| self.axes[k].volumes[self.axes[k].volumes.len() - 1]);
        if volumes[0] <= last[0] && volumes[1] <= last[1] {
            return self.between(1.0, volumes);
        }
        let ratios = [0, 1].map(|k| {
            if volumes[k] > 0.0 {
                volumes[k] / last[k]
            } else {
                0.0
            }
        });
        let k = usize::from(ratios[1] > ratios[0]);
        let number = ratios[k];
        let mut scaled = volumes.map(|volume| volume / number);
        scaled[k] = last[k];
        // Not above its last pivot, except for rounding
        scaled[1 - k] = scaled[1 - k].min(last[1 - k]);
        self.between(number, scaled)
    }

    /// Distribute several particles that are below the first pivot of a coordinate, given their total
    /// volumes. They are replaced by particles with their average composition, as small as the pivots allow.
    /// Both volumes are conserved, unless the result is `None`.
    pub(super) fn assign_small(&self, volumes: [f64; 2]) -> Option<Target2> {
        // A pivot at 0 is not a limit
        let first = [0, 1].map(|k| self.axes[k].volumes[0]);
        let ratios = [0, 1].map(|k| {
            if first[k] > 0.0 {
                volumes[k] / first[k]
            } else {
                f64::INFINITY
            }
        });
        let k = usize::from(ratios[1] < ratios[0]);
        let number = ratios[k];
        let mut scaled = volumes.map(|volume| volume / number);
        scaled[k] = first[k];
        scaled[1 - k] = scaled[1 - k].max(first[1 - k]);
        // Particles of the last cell with their own composition must not be lost by rounding
        let pivots = &self.axes[1 - k].volumes;
        let last = pivots[pivots.len() - 1];
        if scaled[1 - k] <= last * (1.0 + 1e-12) {
            scaled[1 - k] = scaled[1 - k].min(last);
        }
        self.between(number, scaled)
    }

    /// Distribute a number of equal particles, if they are between the first and the last pivots.
    fn between(&self, number: f64, volumes: [f64; 2]) -> Option<Target2> {
        let valid = number.is_finite()
            && number > 0.0
            && self.axes.iter().zip(volumes).all(|(axis, volume)| {
                let pivots = &axis.volumes;
                pivots[0] <= volume && volume <= pivots[pivots.len() - 1]
            });
        let targets = [0, 1].map(|k| self.axes[k].assign(volumes[k]));
        valid.then(|| self.product(number, volumes, targets))
    }

    /// Combine the targets of both coordinates, for a number of equal particles between the pivots.
    pub(super) fn product(&self, number: f64, volumes: [f64; 2], targets: [Target; 2]) -> Target2 {
        let [w1, w2] = targets.map(|target| target.weights);
        let lower = targets.map(|target| target.lower);
        let mut weights = w1.map(|w1| w2.map(|w2| number * w1 * w2));
        if lower == [0, 0] && weights[0][0] > 0.0 && self.has_empty_corner() {
            // A pivot without mass is useless: both volumes go to the pivots of pure particles
            let share = |k: usize| number * volumes[k] / self.axes[k].volumes[1];
            // If a coordinate has a single cell, its volume is 0
            let [s1, s2] = [0, 1].map(|k| if volumes[k] > 0.0 { share(k) } else { 0.0 });
            weights = [[0.0, s2], [s1, 0.0]];
        }
        Target2 { lower, weights }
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
            let small = moved.below(v) != [false, false];
            let assign = |pivots: &Pivots2| {
                if small {
                    pivots.assign_small(v)
                } else {
                    pivots.assign(v)
                }
            };
            assert_all_close(totals(&moved, &assign(&moved).unwrap()), expected);
            assert_eq!(discard.contains(v), inside);
            if inside {
                assert_all_close(totals(&discard, &assign(&discard).unwrap()), expected);
            } else if !small {
                assert_eq!(discard.assign(v), None);
            }
        }
        // No particles of the same composition are between the pivots
        for v in [[4.0, 50.0], [8.5, 0.5]] {
            assert_eq!(moved.assign(v), None, "{v:?}");
        }
        for v in [[1.0, 5.0], [8.0, 0.1], [0.0, 1.0], [0.0, 0.0]] {
            assert_eq!(moved.assign_small(v), None, "{v:?}");
        }
        // The composition of a particle of the last cell, with an error of rounding
        let target = moved.assign_small([8.0 + 1e-14, 1.0]).unwrap();
        assert_eq!((target.lower, target.weights[0][0]), ([3, 0], 1.0));
        // Several small particles: the total volumes can be above the pivots
        let target = moved.assign_small([30.0, 30.0]).unwrap();
        assert_eq!(target.lower, [0, 0]);
        assert_all_close(totals(&moved, &target), [15.0, 30.0, 30.0]);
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
        let target = pivots.assign_small([0.0, 0.5]).unwrap();
        assert_all_close(totals(&pivots, &target), [0.5, 0.0, 0.5]);
        let target = pivots.assign_small([1.0, 0.5]).unwrap();
        assert_all_close(totals(&pivots, &target), [0.5, 1.0, 0.5]);
        assert_eq!(pivots.assign_small([1.0, 0.0]), None);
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
