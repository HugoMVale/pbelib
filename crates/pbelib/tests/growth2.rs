//! Tests of growth with two internal coordinates: balances, limits, results in 1D, and analytical solutions.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{Random, assert_close, integrate};
use pbelib::function::Invariant;
use pbelib::terms::{Growth, Growth2, GrowthRates2, GrowthTerm2, OutOfDomain};
use pbelib::{Error, Grid1, Grid2};

fn solve(term: &mut GrowthTerm2, u0: Vec<f64>, t: f64, nsteps: usize) -> Vec<f64> {
    integrate(u0, t, nsteps, |u| {
        term.rates(0.0, u, &[]).unwrap().net.to_vec()
    })
}

/// Number of particles that leave at the lower and upper limits of `x1` and `x2`.
fn leaving(rates: &GrowthRates2, [n1, n2]: [usize; 2]) -> [f64; 4] {
    let [f1, f2] = rates.fluxes;
    let at = |j: usize| (0..n1).map(|i| f2[i * (n2 + 1) + j]).sum::<f64>();
    [
        -f1[..n2].iter().sum::<f64>(),
        f1[n1 * n2..].iter().sum(),
        -at(0),
        at(n2),
    ]
}

#[track_caller]
fn assert_all_close(a: &[f64], b: &[f64], rtol: f64) {
    assert_eq!(a.len(), b.len());
    let largest = b.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (a, b) in a.iter().zip(b) {
        assert!((a - b).abs() <= rtol * largest, "{a} != {b}");
    }
}

/// The number of particles changes only at the limits and by nucleation, for any grid, order and rates.
#[test]
fn balance_of_particles() {
    let mut random = Random(1);
    for case in 0..20 {
        let phase = f64::from(case % 4) * std::f64::consts::FRAC_PI_2;
        let grid = Grid2::new(random.grid(0.0, 15), random.grid(0.0, 11));
        let u = random.distribution(grid.ncells());
        let number = grid.moment(&u, [0.0, 0.0]).unwrap();
        for order in [1, 3, 5] {
            for rule in [OutOfDomain::Discard, OutOfDomain::Move] {
                let mut term = Growth2::new(
                    move |x1, x2, _, _| (x1 / 10.0 + x2 / 50.0 + phase + 0.1).cos(),
                    move |x1, x2, _, _| (x2 / 10.0 - x1 / 50.0 + phase + 0.1).sin(),
                )
                .nucleation(move |_, _| number)
                .order(order)
                .out_of_domain(rule)
                .on(&grid)
                .unwrap();
                let rates = term.rates(0.0, &u, &[]).unwrap();
                assert_close(rates.nucleation, number, 0.0);
                let leaving = leaving(&rates, grid.shape());
                // No particles enter from outside
                assert!(leaving.iter().all(|n| *n >= 0.0));
                if rule == OutOfDomain::Move {
                    assert_eq!(leaving, [0.0; 4]);
                }
                let total = grid.moment(rates.net, [0.0, 0.0]).unwrap();
                let expected = number - leaving.iter().sum::<f64>();
                assert!((total - expected).abs() < 1e-11 * number);
            }
        }
    }
}

/// If only one coordinate grows, each line is a problem with one coordinate.
#[test]
fn growth_of_one_coordinate() {
    let mut random = Random(2);
    for phase in [0.0, 1.5, 3.0, 4.5] {
        let (this, other) = (random.grid(0.0, 20), random.grid(0.0, 7));
        let values = random.distribution(20 * 7);
        let g = move |x: f64| (x / 10.0 + phase).cos();
        let b = 1e6;
        for order in [1, 3, 5] {
            for axis in 0..2 {
                // Element `i` of the line `j`
                let cell = move |i: usize, j: usize| if axis == 0 { i * 7 + j } else { j * 20 + i };
                let (grid, growth) = if axis == 0 {
                    let grid = Grid2::new(this.clone(), other.clone());
                    (grid, Growth2::new(move |x, _, _, _| g(x), |_, _, _, _| 0.0))
                } else {
                    let grid = Grid2::new(other.clone(), this.clone());
                    (grid, Growth2::new(|_, _, _, _| 0.0, move |_, x, _, _| g(x)))
                };
                let mut term = growth
                    .order(order)
                    .nucleation(move |_, _| b)
                    .on(&grid)
                    .unwrap();
                let rates = term.rates(0.0, &values, &[]).unwrap();
                for j in 0..7 {
                    let nuclei = if j == 0 { b / other.widths()[0] } else { 0.0 };
                    let mut line = Growth::new(move |x, _, _| g(x))
                        .nucleation(move |_, _| nuclei)
                        .order(order)
                        .on(&this)
                        .unwrap();
                    let u: Vec<f64> = (0..20).map(|i| values[cell(i, j)]).collect();
                    let actual: Vec<f64> = (0..20).map(|i| rates.net[cell(i, j)]).collect();
                    assert_all_close(&actual, line.rates(0.0, &u, &[]).unwrap().net, 1e-12);
                }
            }
        }
    }
}

/// For rates that depend only on their own coordinate, the rates for a product of two distributions are those
/// of the rule for products.
#[test]
fn separable_rates() {
    let mut random = Random(3);
    for _ in 0..10 {
        let (a1, a2) = (random.grid(0.0, 20), random.grid(0.0, 15));
        let (u1, u2) = (random.distribution(20), random.distribution(15));
        let (g1, g2) = (|x: f64| (x / 10.0).cos(), |x: f64| 1.0 - x / 30.0);
        let product = |a: &[f64], b: &[f64]| -> Vec<f64> {
            a.iter()
                .flat_map(|a| b.iter().map(move |b| a * b))
                .collect()
        };
        let net = |g: fn(f64) -> f64, grid: &Grid1, u: &[f64]| {
            let mut term = Growth::from_function(Invariant(g)).on(grid).unwrap();
            term.rates(0.0, u, &[]).unwrap().net.to_vec()
        };
        let (net1, net2) = (net(g1, &a1, &u1), net(g2, &a2, &u2));
        let expected: Vec<f64> = product(&net1, &u2)
            .iter()
            .zip(product(&u1, &net2))
            .map(|(a, b)| a + b)
            .collect();
        let grid = Grid2::new(a1, a2);
        let growth = Growth2::from_functions(
            Invariant(move |x1, _| g1(x1)),
            Invariant(move |_, x2| g2(x2)),
        );
        let mut term = growth.on(&grid).unwrap();
        let rates = term.rates(0.0, &product(&u1, &u2), &[]).unwrap();
        assert_all_close(rates.net, &expected, 1e-10);
    }
}

/// Exchanging the coordinates exchanges the results.
#[test]
fn exchange_of_the_coordinates() {
    let mut random = Random(4);
    let (a, b) = (random.grid(0.0, 12), random.grid(0.0, 7));
    let u = random.distribution(12 * 7);
    let transposed = |u: &[f64]| -> Vec<f64> {
        let cells = (0..7).flat_map(|j| (0..12).map(move |i| i * 7 + j));
        cells.map(|cell| u[cell]).collect()
    };
    let g = |a: f64, b: f64| (a / 10.0 + b / 20.0).cos();
    let f = |a: f64, b: f64| (b / 15.0 - a / 30.0).sin();
    let mut term = Growth2::new(move |x1, x2, _, _| g(x1, x2), move |x1, x2, _, _| f(x1, x2))
        .nucleation(|_, _| 1e6)
        .on(&Grid2::new(a.clone(), b.clone()))
        .unwrap();
    let mut exchanged = Growth2::new(move |x1, x2, _, _| f(x2, x1), move |x1, x2, _, _| g(x2, x1))
        .nucleation(|_, _| 1e6)
        .on(&Grid2::new(b, a))
        .unwrap();
    let net = transposed(term.rates(0.0, &u, &[]).unwrap().net);
    let u = transposed(&u);
    assert_all_close(exchanged.rates(0.0, &u, &[]).unwrap().net, &net, 1e-13);
}

type Rate = fn(f64, f64) -> f64;

/// Error after the time 1, relative to the number of particles, if `g1 = rates.0` and `g2 = rates.1`. The initial
/// distribution is a peak, and `start(x1, x2)` gives the initial position of a particle and the factor of its
/// density.
fn error(ncells: usize, rates: (Rate, Rate), start: fn(f64, f64) -> (f64, f64, f64)) -> f64 {
    let axis = Grid1::linear(0.0, 10.0, ncells).unwrap();
    let grid = Grid2::new(axis.clone(), axis);
    let peak = |x1: f64, x2: f64| (-(x1 - 4.0).powi(2) - (x2 - 5.0).powi(2)).exp();
    let exact = |x1, x2| {
        let (x1, x2, factor) = start(x1, x2);
        factor * peak(x1, x2)
    };
    let mut term = Growth2::from_functions(Invariant(rates.0), Invariant(rates.1))
        .on(&grid)
        .unwrap();
    let u = solve(&mut term, grid.cell_averages(peak).unwrap(), 1.0, ncells);
    let exact = grid.cell_averages(exact).unwrap();
    let difference: Vec<f64> = u.iter().zip(&exact).map(|(a, b)| (a - b).abs()).collect();
    let number = |u| grid.moment(u, [0.0, 0.0]).unwrap();
    number(&difference) / number(&exact)
}

/// Exact solutions. The order is 5 if each rate depends only on its own coordinate; it is between 4 and 5 for these
/// grids, and 4.8 from 80 to 160 cells per coordinate. Otherwise it decreases to 2 for fine grids.
#[test]
fn analytical_solutions() {
    let order = |errors: [f64; 2]| (errors[0] / errors[1]).log2();
    for errors in [
        // Constant rates move the distribution
        [40, 80].map(|n| {
            error(n, (|_, _| 1.0, |_, _| -0.5), |x1, x2| {
                (x1 - 1.0, x2 + 0.5, 1.0)
            })
        }),
        // Each coordinate grows exponentially
        [40, 80].map(|n| {
            error(n, (|x1, _| 0.3 * x1, |_, x2| -0.2 * x2), |x1, x2| {
                (x1 * (-0.3_f64).exp(), x2 * 0.2_f64.exp(), (-0.1_f64).exp())
            })
        }),
    ] {
        assert!(errors[1] < 5e-4 && order(errors) > 4.0, "{errors:?}");
    }
    for errors in [
        // The rate depends only on the other coordinate
        [40, 80].map(|n| {
            error(n, (|_, x2| 0.2 * x2, |_, _| 0.0), |x1, x2| {
                (x1 - 0.2 * x2, x2, 1.0)
            })
        }),
        // Rotation by 1 around the center
        [40, 80].map(|n| {
            error(n, (|_, x2| 5.0 - x2, |x1, _| x1 - 5.0), |x1, x2| {
                let ((sin, cos), (a, b)) = (1.0_f64.sin_cos(), (x1 - 5.0, x2 - 5.0));
                (5.0 + a * cos + b * sin, 5.0 - a * sin + b * cos, 1.0)
            })
        }),
        // The rate depends on both coordinates
        [40, 80].map(|n| {
            error(n, (|x1, x2| x1 * x2 / 25.0, |_, _| 0.0), |x1, x2| {
                let factor = (-x2 / 25.0).exp();
                (x1 * factor, x2, factor)
            })
        }),
    ] {
        assert!(errors[1] < 1e-3 && order(errors) > 2.5, "{errors:?}");
    }
}

/// Particles leave the domain, or stay in the cells next to the limits.
#[test]
fn limits_of_the_grid() {
    let axis = Grid1::linear(0.0, 1.0, 10).unwrap();
    let grid = Grid2::new(axis.clone(), axis);
    for (g1, g2, corner) in [
        (2.0, 2.0, 99),
        (2.0, -2.0, 90),
        (-2.0, 2.0, 9),
        (-2.0, -2.0, 0),
    ] {
        let term = |rule| {
            let growth = Growth2::new(move |_, _, _, _| g1, move |_, _, _, _| g2);
            growth.out_of_domain(rule).on(&grid).unwrap()
        };
        let u = solve(&mut term(OutOfDomain::Discard), vec![1.0; 100], 1.5, 150);
        assert!(grid.moment(&u, [0.0, 0.0]).unwrap().abs() < 1e-3);
        let u = solve(&mut term(OutOfDomain::Move), vec![1.0; 100], 1.5, 150);
        assert_close(grid.moment(&u, [0.0, 0.0]).unwrap(), 1.0, 1e-12);
        assert_close(u[corner] * 0.01, 1.0, 2e-2);
    }
}

/// Nuclei enter the first cell for any rates, and then grow along a line.
#[test]
fn nucleation() {
    let axis = Grid1::linear(0.0, 10.0, 40).unwrap();
    let grid = Grid2::new(axis.clone(), axis);
    let term = |g: f64| {
        let growth = Growth2::new(move |_, _, _, _| g, move |_, _, _, _| g / 2.0);
        growth.nucleation(|_, _| 6.0).on(&grid).unwrap()
    };
    let u = solve(&mut term(0.0), vec![0.0; 1600], 1.0, 10);
    assert_close(u[0] * grid.areas()[0], 6.0, 1e-14);
    assert!(u[1..].iter().all(|u| *u == 0.0));

    // After the time 2, the nuclei have all sizes from (0, 0) to (4, 2).
    let u = solve(&mut term(2.0), vec![0.0; 1600], 2.0, 100);
    let moment = |orders| grid.moment(&u, orders).unwrap();
    assert_close(moment([0.0, 0.0]), 12.0, 1e-12);
    for (orders, mean) in [([1.0, 0.0], 2.0), ([0.0, 1.0], 1.0)] {
        assert_close(moment(orders) / 12.0, mean, 1e-2);
    }
    let largest = u.iter().copied().fold(0.0, f64::max);
    assert!(u.iter().all(|u| *u > -1e-2 * largest));
}

/// An infinite rate on a part of an edge at the lower limit does not stop the particles that leave next to it.
#[test]
fn infinite_rates() {
    let axis = Grid1::linear(0.0, 1.0, 4).unwrap();
    let grid = Grid2::new(axis.clone(), axis);
    // The sign changes at the center of the first cells of `x2`
    let rate = |x1: f64, x2: f64| if x2 < 0.125 { 1.0 / x1 } else { -1.0 };
    let growth = Growth2::new(move |x1, x2, _, _| rate(x1, x2), |_, _, _, _| 0.0);
    let mut term = growth.on(&grid).unwrap();
    let rates = term.rates(0.0, &[1.0; 16], &[]).unwrap();
    // The point of the quadrature at the center, with a weight of 64/225, also has a negative rate
    let weight = 0.5 + 32.0 / 225.0;
    assert_close(rates.fluxes[0][0], -0.25 * weight, 1e-12);
    for flux in &rates.fluxes[0][1..4] {
        assert_close(*flux, -0.25, 1e-12);
    }
}

#[test]
fn functions_are_evaluated_only_if_necessary() {
    let axis = |n| Grid1::linear(0.0, 1.0, n).unwrap();
    let grid = Grid2::new(axis(4), axis(3));
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let mut term = Growth2::new(
        move |_, _, t, y| {
            counter.fetch_add(1, Ordering::Relaxed);
            t + y[0]
        },
        |_, _, _, _| 0.0,
    )
    .on(&grid)
    .unwrap();
    // 5 points for each of the 5x3 edges
    for (t, y, expected) in [
        (1.0, 1.0, 75),
        (1.0, 1.0, 75),
        (1.0, 2.0, 150),
        (2.0, 2.0, 225),
    ] {
        let rates = term.rates(t, &[1.0; 12], &[y]).unwrap();
        assert_close(rates.fluxes[0][6], (t + y) / 3.0, 1e-14);
        assert_eq!(calls.load(Ordering::Relaxed), expected);
    }
}

#[test]
fn errors() {
    let axis = Grid1::linear(0.0, 1.0, 4).unwrap();
    let grid = Grid2::new(axis.clone(), axis);
    let one = || Growth2::new(|_, _, _, _| 1.0, |_, _, _, _| 1.0);
    for order in [0, 2, 4, 7] {
        assert!(one().order(order).on(&grid).is_err());
    }
    let mut term = one().on(&grid).unwrap();
    assert!(matches!(
        term.rates(0.0, &[0.0; 4], &[]),
        Err(Error::LengthMismatch { name: "u", .. })
    ));
    // Infinite at the lower limit, where it is not needed
    let u = [1.0; 16];
    let mut term = Growth2::new(|x1, _, _, _| 1.0 / x1, |_, x2, _, _| 1.0 / x2)
        .on(&grid)
        .unwrap();
    let rates = term.rates(0.0, &u, &[]).unwrap();
    assert!(rates.net.iter().all(|net| net.is_finite()));
    for g in [f64::NAN, f64::NEG_INFINITY] {
        let rate = move |x: f64| if x > 0.0 { 1.0 } else { g };
        let mut term = Growth2::new(move |x1, _, _, _| rate(x1), |_, _, _, _| 0.0)
            .on(&grid)
            .unwrap();
        assert!(matches!(
            term.rates(0.0, &u, &[]),
            Err(Error::NotFinite { .. })
        ));
    }
    // Infinite at the upper limit
    let mut term = Growth2::new(|_, _, _, _| 0.0, |_, x2, _, _| 1.0 / (1.0 - x2))
        .on(&grid)
        .unwrap();
    assert!(matches!(
        term.rates(0.0, &u, &[]),
        Err(Error::NotFinite { .. })
    ));
    let mut term = one().nucleation(|_, _| f64::NAN).on(&grid).unwrap();
    assert!(term.rates(0.0, &u, &[]).is_err());
    // Found before the first calculation
    assert!(
        one()
            .nucleation_from_function(Invariant(|_, _| -1.0))
            .on(&grid)
            .is_err()
    );
    let invalid = Growth2::from_functions(Invariant(|_, _| f64::NAN), Invariant(|_, _| 0.0));
    assert!(invalid.on(&grid).is_err());
}
