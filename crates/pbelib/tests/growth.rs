//! Tests of growth: balances of particles, boundaries, and analytical solutions.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{Random, assert_close, integrate};
use pbelib::function::Invariant;
use pbelib::terms::{Growth, GrowthTerm, OutOfDomain};
use pbelib::{Error, Grid1};

fn solve(term: &mut GrowthTerm, u0: Vec<f64>, t: f64, nsteps: usize) -> Vec<f64> {
    integrate(u0, t, nsteps, |u| {
        term.rates(0.0, u, &[]).unwrap().net.to_vec()
    })
}

/// Mean absolute error, relative to the number of particles.
fn error(grid: &Grid1, u: &[f64], exact: &[f64]) -> f64 {
    let difference: Vec<f64> = u.iter().zip(exact).map(|(a, b)| (a - b).abs()).collect();
    grid.moment(&difference, 0.0).unwrap() / grid.moment(exact, 0.0).unwrap()
}

/// The number of particles changes only at the limits, for any grid, order and growth rate; and the
/// rates are proportional to `u`.
#[test]
fn balance_of_particles() {
    let mut random = Random(1);
    for case in 0..50 {
        // Particles enter or leave at the limits
        let phase = f64::from(case % 4) * std::f64::consts::FRAC_PI_2;
        let grid = random.grid(0.0, 40);
        let u = random.distribution(40);
        let scaled: Vec<f64> = u.iter().map(|u| u * 1e-15).collect();
        let number = grid.moment(&u, 0.0).unwrap();
        for order in [1, 3, 5] {
            for rule in [OutOfDomain::Discard, OutOfDomain::Move] {
                let mut term = Growth::new(move |x, _, _| (x / 10.0 + phase + 0.1).cos())
                    .order(order)
                    .out_of_domain(rule)
                    .on(&grid)
                    .unwrap();
                let rates = term.rates(0.0, &u, &[]).unwrap();
                let total = grid.moment(rates.net, 0.0).unwrap();
                let expected = rates.fluxes[0] - rates.fluxes[40];
                assert!((total - expected).abs() < 1e-12 * number);
                // No particles enter from outside
                assert!(rates.fluxes[0] <= 0.0 && rates.fluxes[40] >= 0.0);
                let net = rates.net.to_vec();
                let largest = net.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                let rates = term.rates(0.0, &scaled, &[]).unwrap();
                for (a, b) in rates.net.iter().zip(&net) {
                    assert!((a / 1e-15 - b).abs() < 1e-10 * largest);
                }
            }
        }
    }
}

/// With negative growth, no particles enter at the upper limit, and they leave at the lower limit.
#[test]
fn limits_of_the_grid() {
    let grid = Grid1::linear(0.0, 1.0, 10).unwrap();
    for order in [1, 3, 5] {
        for (g, first, last) in [(-2.0, -2.0, 0.0), (2.0, 0.0, 2.0)] {
            let term = |rule| {
                let growth = Growth::new(move |_, _, _| g).order(order);
                growth.out_of_domain(rule).on(&grid).unwrap()
            };
            let mut open = term(OutOfDomain::Discard);
            let rates = open.rates(0.0, &[1.0; 10], &[]).unwrap();
            assert_close(rates.fluxes[0], first, 1e-14);
            assert_close(rates.fluxes[10], last, 1e-14);
            // All particles leave
            let u = solve(&mut open, vec![1.0; 10], 1.5, 150);
            assert!(grid.moment(&u, 0.0).unwrap().abs() < 1e-3, "{order} {u:?}");

            // All particles stay, in the first or last cell
            let mut closed = term(OutOfDomain::Move);
            let u = solve(&mut closed, vec![1.0; 10], 1.5, 150);
            assert_close(grid.moment(&u, 0.0).unwrap(), 1.0, 1e-13);
            let cell = if g < 0.0 { 0 } else { 9 };
            assert_close(u[cell] * 0.1, 1.0, 1e-2);
        }
    }
}

/// No oscillations if the density is small, here only in a part of the grid.
#[test]
fn no_oscillations() {
    let grid = Grid1::linear(0.0, 10.0, 200).unwrap();
    // Two rectangles with very different densities
    let u0: Vec<f64> = grid
        .centers()
        .iter()
        .map(|x| match x {
            1.0..2.0 => 1e15,
            4.0..5.0 => 1e3,
            _ => 0.0,
        })
        .collect();
    let mut term = Growth::new(|_, _, _| 1.0).on(&grid).unwrap();
    let u = solve(&mut term, u0, 2.0, 200);
    let cells = |from: f64, to: f64| {
        let pairs = grid.centers().iter().zip(&u);
        pairs
            .filter(move |(x, _)| **x > from && **x < to)
            .map(|(_, u)| *u)
            .collect::<Vec<_>>()
    };
    for (values, height) in [(cells(2.0, 5.0), 1e15), (cells(5.7, 10.0), 1e3)] {
        let max = values.iter().copied().fold(0.0, f64::max);
        let min = values.iter().copied().fold(0.0, f64::min);
        assert!(max < 1.01 * height && max > 0.99 * height, "{max}");
        assert!(min > -0.01 * height, "{min}");
    }
}

/// Constant growth moves the distribution, with order 5 if it is smooth.
#[test]
fn constant_growth() {
    for sign in [1.0, -1.0] {
        let errors = [80, 160, 320].map(|n| {
            let grid = Grid1::linear(0.0, 10.0, n).unwrap();
            let exact = |center: f64| {
                grid.cell_averages(|x| (-2.0 * (x - center).powi(2)).exp())
                    .unwrap()
            };
            let mut term = Growth::new(move |_, _, _| sign).on(&grid).unwrap();
            let u = solve(&mut term, exact(5.0 - sign), 2.0, 400);
            error(&grid, &u, &exact(5.0 + sign))
        });
        assert!(
            errors[1] / errors[2] > 28.0 && errors[2] < 1e-5,
            "{errors:?}"
        );
    }
}

/// `g = x` and `u(x, 0) = f(x)`: `u = exp(-t) f(x exp(-t))`.
#[test]
fn linear_growth() {
    let t = 0.5_f64;
    let s = (-t).exp();
    let f = |x: f64| x * x * (-x).exp();
    let run = |grid: &Grid1| {
        let mut term = Growth::from_function(Invariant(|x: f64| x))
            .on(grid)
            .unwrap();
        let u = solve(&mut term, grid.cell_averages(f).unwrap(), t, 400);
        let exact = grid.cell_averages(|x| s * f(s * x)).unwrap();
        error(grid, &u, &exact)
    };
    let uniform = [100, 200].map(|n| run(&Grid1::linear(0.0, 40.0, n).unwrap()));
    let logarithmic = [100, 200].map(|n| run(&Grid1::logarithmic(1e-3, 40.0, n).unwrap()));
    for errors in [uniform, logarithmic] {
        assert!(
            errors[1] < 5e-4 && errors[0] / errors[1] > 10.0,
            "{errors:?}"
        );
    }
}

/// Nuclei form a rectangle with the density `B/g`.
#[test]
fn nucleation() {
    let grid = Grid1::linear(0.0, 10.0, 100).unwrap();
    let growth = |g: f64| Growth::new(move |_, _, _| g).nucleation(|_, _| 6.0);
    let mut term = growth(2.0).on(&grid).unwrap();
    let u = solve(&mut term, vec![0.0; 100], 2.5, 250);
    assert_close(grid.moment(&u, 0.0).unwrap(), 15.0, 1e-12);
    let exact = grid
        .cell_averages(|x| if x < 5.0 { 3.0 } else { 0.0 })
        .unwrap();
    // The front is smeared over a few cells, of the 50 that are filled
    assert!(error(&grid, &u, &exact) < 0.04);

    // Without growth, they stay in the first cell; with dissolution, they leave as fast as they form
    let mut term = growth(0.0).on(&grid).unwrap();
    let u = solve(&mut term, vec![0.0; 100], 1.0, 10);
    assert_close(u[0] * 0.1, 6.0, 1e-14);
    assert_eq!(u[1..], [0.0; 99]);
    let mut term = growth(-2.0).on(&grid).unwrap();
    let u = solve(&mut term, vec![0.0; 100], 5.0, 500);
    assert!(u[0] > 1.0 && u[0] < 3.0);
    let rates = term.rates(0.0, &u, &[]).unwrap();
    assert!(rates.fluxes[0].abs() < 1e-10);
}

/// Mixed crystallizer in steady state: `u = B/g exp(-x/(g tau))`.
#[test]
fn crystallizer() {
    let (g, b, tau) = (0.5, 2.0, 2.0);
    let errors = [50, 100, 200].map(|n| {
        let grid = Grid1::linear(0.0, 15.0, n).unwrap();
        let mut term = Growth::new(move |_, _, _| g)
            .nucleation(move |_, _| b)
            .on(&grid)
            .unwrap();
        let u = integrate(vec![0.0; n], 60.0, 800, |u| {
            let rates = term.rates(0.0, u, &[]).unwrap();
            let pairs = rates.net.iter().zip(u);
            pairs.map(|(rate, u)| rate - u / tau).collect()
        });
        let exact = grid
            .cell_averages(|x| b / g * (-x / (g * tau)).exp())
            .unwrap();
        error(&grid, &u, &exact)
    });
    // At least third order. With a constant function beyond the grid, the last error would be 5e-3,
    // because the order would be 1 next to the limits
    assert!(errors[2] < 2e-5, "{errors:?}");
    assert!(
        errors[0] / errors[1] > 8.0 && errors[1] / errors[2] > 8.0,
        "{errors:?}"
    );
}

/// Nuclei that begin and stop to form have no oscillations, although there are no upwind stencils in the
/// first cells. The same for particles that enter the first or last cells from others.
#[test]
fn no_oscillations_at_the_limits() {
    let grid = Grid1::linear(0.0, 10.0, 100).unwrap();
    for order in [1, 3, 5] {
        let mut term = Growth::new(|_, _, _| 1.0)
            .order(order)
            .nucleation(|_, y| y[0])
            .on(&grid)
            .unwrap();
        let mut extremes = (0.0_f64, 0.0_f64);
        let mut u = vec![0.0; 100];
        for (time, rate) in [(1.0, 1e6), (11.0, 0.0)] {
            u = integrate(u, time, 400, |u| {
                for u in u {
                    extremes = (extremes.0.min(*u), extremes.1.max(*u));
                }
                term.rates(0.0, u, &[rate]).unwrap().net.to_vec()
            });
        }
        // Order 5 has overshoots of a few % for peaks of a few cells, also far from the limits
        assert!(
            extremes.0 > -1e4 && extremes.1 < 1.03e6,
            "{order}: {extremes:?}"
        );
        // All have left, except those delayed by the smearing of order 1
        if order > 1 {
            assert!(grid.moment(&u, 0.0).unwrap().abs() < 1e4);
        }
    }
}

/// The method has no preferred direction.
#[test]
fn symmetry() {
    let mut random = Random(2);
    for _ in 0..20 {
        let grid = random.grid(0.0, 30);
        let reverse = |v: &[f64]| v.iter().rev().copied().collect::<Vec<_>>();
        let edges: Vec<f64> = grid.edges().iter().rev().map(|x| -x).collect();
        let mirror = Grid1::from_edges(edges).unwrap();
        let u = random.distribution(30);
        for order in [1, 3, 5] {
            let term = |sign: f64, grid: &Grid1| {
                let growth = Growth::new(move |x, _, _| sign * (x.abs() / 10.0).cos());
                growth.order(order).on(grid).unwrap()
            };
            let mut original = term(1.0, &grid);
            let mut mirrored = term(-1.0, &mirror);
            let a = original.rates(0.0, &u, &[]).unwrap().net;
            let b = mirrored.rates(0.0, &reverse(&u), &[]).unwrap().net;
            let largest = a.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for (a, b) in a.iter().zip(reverse(b)) {
                assert!((a - b).abs() < 1e-9 * largest, "{a} != {b}");
            }
        }
    }
}

#[test]
fn functions_are_evaluated_only_if_necessary() {
    let grid = Grid1::linear(0.0, 1.0, 5).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let mut term = Growth::new(move |_, t, y| {
        counter.fetch_add(1, Ordering::Relaxed);
        t + y[0]
    })
    .on(&grid)
    .unwrap();
    for (t, y, expected) in [(1.0, 1.0, 6), (1.0, 1.0, 6), (1.0, 2.0, 12), (2.0, 2.0, 18)] {
        let rates = term.rates(t, &[1.0; 5], &[y]).unwrap();
        assert_close(rates.fluxes[3], t + y, 1e-14);
        assert_eq!(calls.load(Ordering::Relaxed), expected);
    }
}

#[test]
fn errors() {
    let grid = Grid1::linear(0.0, 1.0, 5).unwrap();
    let u = [1.0; 5];
    for order in [0, 2, 4, 7] {
        assert!(Growth::new(|_, _, _| 1.0).order(order).on(&grid).is_err());
    }
    // Infinite at the lower limit, where it is not needed
    let mut term = Growth::new(|x, _, _| 1.0 / x).on(&grid).unwrap();
    assert!(term.rates(0.0, &u, &[]).is_ok());
    assert!(matches!(
        term.rates(0.0, &[0.0; 4], &[]),
        Err(Error::LengthMismatch { name: "u", .. })
    ));
    for g in [f64::NAN, f64::NEG_INFINITY] {
        let rate = move |x: f64, _: f64, _: &[f64]| if x > 0.0 { 1.0 } else { g };
        let mut term = Growth::new(rate).on(&grid).unwrap();
        let result = term.rates(0.0, &u, &[]);
        assert!(matches!(result, Err(Error::NotFinite { index: 0, .. })));
    }
    let mut term = Growth::new(|x, _, _| 1.0 / (x * (x - 1.0)).abs())
        .on(&grid)
        .unwrap();
    let result = term.rates(0.0, &u, &[]);
    assert!(matches!(result, Err(Error::NotFinite { index: 5, .. })));
    let growth = || Growth::new(|_, _, _| 1.0);
    let mut term = growth().nucleation(|_, _| f64::NAN).on(&grid).unwrap();
    assert!(term.rates(0.0, &u, &[]).is_err());
    // Found before the first calculation
    let negative = growth().nucleation_from_function(Invariant(|_| -1.0));
    assert!(negative.on(&grid).is_err());
}
