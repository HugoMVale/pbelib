//! Tests of aggregation with two internal coordinates: conservation laws and analytical solutions.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{Random, assert_close, integrate};
use pbelib::function::{Function, Invariant};
use pbelib::terms::{Aggregation, Aggregation2, OutOfDomain};
use pbelib::{Axis, Error, Grid1, Grid2, kernels};

/// A kernel that depends on all coordinates.
fn kernel() -> impl Function<4> + 'static {
    Invariant(|x1: f64, x2: f64, xp1: f64, xp2: f64| 1.0 + x1 + xp1 + 0.1 * x2 * xp2)
}

/// Both conserved moments, in any domain and for any grid, moments and distribution.
#[test]
fn conservation() {
    let mut random = Random(1);
    for case in 0..24 {
        let at_start = [case % 2 == 0, case % 4 < 2];
        let xmin = at_start.map(|at_start| if at_start || case % 3 == 0 { 0.0 } else { 1.0 });
        let grid = Grid2::new(random.grid(xmin[0], 12), random.grid(xmin[1], 9))
            .pivots_at_start(at_start)
            .unwrap();
        let mut u = random.distribution(grid.ncells());
        for moments in [[1.0, 1.0], [3.0, 1.0 / 3.0], [1.8, 1.0]] {
            for rule in [OutOfDomain::Discard, OutOfDomain::Move] {
                let mut term = Aggregation2::from_kernel(kernel())
                    .moments(moments)
                    .out_of_domain(rule)
                    .on(&grid)
                    .unwrap();
                let rates = term.rates(0.0, &u, &[]).unwrap();
                assert!(rates.birth.iter().all(|birth| *birth >= 0.0));
                for (orders, loss) in [
                    ([moments[0], 0.0], rates.loss[0]),
                    ([0.0, moments[1]], rates.loss[1]),
                ] {
                    let birth = grid.moment(rates.birth, orders).unwrap();
                    let death = grid.moment(rates.death, orders).unwrap();
                    assert_close(birth + loss, death, 1e-13);
                    assert_eq!(loss > 0.0, rule == OutOfDomain::Discard);
                }
            }
        }

        // If all new particles are below the last pivots, the number and the product are conserved too
        let (n2, pivots) = (grid.shape()[1], grid.pivots().map(<[f64]>::to_vec));
        for (cell, u) in u.iter_mut().enumerate() {
            let (x1, x2) = (pivots[0][cell / n2], pivots[1][cell % n2]);
            if x1 > pivots[0][11] / 2.0 || x2 > pivots[1][8] / 2.0 || (x1, x2) == (0.0, 0.0) {
                *u = 0.0;
            }
        }
        if u.iter().all(|u| *u == 0.0) {
            continue;
        }
        let constant = Aggregation2::new(|_, _, _, _, _, _| 1.0);
        let mut term = constant.on(&grid).unwrap();
        let rates = term.rates(0.0, &u, &[]).unwrap();
        assert_eq!(rates.loss, [0.0, 0.0]);
        let net = |orders| {
            grid.moment(rates.birth, orders).unwrap() - grid.moment(rates.death, orders).unwrap()
        };
        // Exact equations of the moments for a constant frequency
        let m = |orders| grid.moment(&u, orders).unwrap();
        assert_close(net([0.0, 0.0]), -m([0.0, 0.0]).powi(2) / 2.0, 1e-12);
        let product = m([1.0, 0.0]) * m([0.0, 1.0]);
        assert_close(net([1.0, 1.0]), product, 1e-10);
    }
}

/// A particle above the last pivot is replaced by more particles of the same composition at the end of the grid.
#[test]
fn particles_at_the_end_of_the_grid() {
    // Pivots 1, 3 and 5
    let axis = Grid1::linear(0.0, 6.0, 3).unwrap();
    let grid = Grid2::new(axis.clone(), axis);
    let particle = |cell: usize| {
        let mut u = vec![0.0; 9];
        u[cell] = 1.0 / 4.0;
        u
    };
    let term = |rule| {
        Aggregation2::from_kernel(kernels::total(kernels::constant(1.0)))
            .out_of_domain(rule)
            .on(&grid)
            .unwrap()
    };
    // Two particles (3, 1) form (6, 2), at the end of the grid: 1.2 particles (5, 5/3)
    let mut discard = term(OutOfDomain::Discard);
    let rates = discard.rates(0.0, &particle(3), &[]).unwrap();
    let mut expected = [0.0; 9];
    expected[6] = 0.5 * 1.2 * (2.0 / 3.0) / 4.0;
    expected[7] = 0.5 * 1.2 * (1.0 / 3.0) / 4.0;
    for (birth, expected) in rates.birth.iter().zip(expected) {
        assert!((birth - expected).abs() < 1e-15, "{birth} != {expected}");
    }
    assert_eq!(rates.loss, [0.0, 0.0]);

    // Two particles (5, 3) form (10, 6), which is outside: 2 particles (5, 3)
    let rates = discard.rates(0.0, &particle(7), &[]).unwrap();
    assert_eq!((rates.birth, rates.loss), ([0.0; 9].as_slice(), [5.0, 3.0]));
    let mut moved = term(OutOfDomain::Move);
    let rates = moved.rates(0.0, &particle(7), &[]).unwrap();
    assert_eq!(
        (rates.birth, rates.loss),
        (particle(7).as_slice(), [0.0, 0.0])
    );
}

/// The number density of the initial distributions of Gelbard and Seinfeld (1978), in the form used by Vale
/// and `McKenna` (2005), for a total number of 1.
#[derive(Clone, Copy)]
enum Case {
    /// Case study 1, eq. 10 of Vale and `McKenna`.
    One,
    /// Case study 2, eq. 11 of Vale and `McKenna`.
    Two,
}

/// Number density at the dimensionless time `tau`, with a constant frequency.
///
/// These are eqs. B1 and B10 of Vale and `McKenna` (2005), as series, where the first term is the initial
/// distribution. They follow from the Laplace transform: `L = 4 L0 / (tau + 2)^2 / (1 - tau / (tau + 2) L0)`.
fn exact(case: Case, tau: f64, mean: [f64; 2], x1: f64, x2: f64) -> f64 {
    let (a, b) = (x1 / mean[0], x2 / mean[1]);
    let ratio = tau / (tau + 2.0);
    // Term k is the distribution of k + 1 initial particles
    let (first, step): (_, fn(f64) -> f64) = match case {
        Case::One => (16.0 * a * b, |k| 2.0 * k * (2.0 * k + 1.0)),
        Case::Two => (4.0 * a, |k| k),
    };
    let factor = match case {
        Case::One => (4.0 * a * b).powi(2),
        Case::Two => 4.0 * a * a * b,
    };
    let (mut term, mut sum) = (1.0, 1.0);
    for k in 1..1000 {
        let k = f64::from(k);
        term *= ratio * factor / (step(k) * 2.0 * k * (2.0 * k + 1.0));
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    let exponent = match case {
        Case::One => -2.0 * a - 2.0 * b,
        Case::Two => -2.0 * a - b,
    };
    4.0 / (tau + 2.0).powi(2) * first * exponent.exp() * sum / (mean[0] * mean[1])
}

/// Solution at the dimensionless time `tau`, for a constant frequency.
fn solve(grid: &Grid2, mut u0: Vec<f64>, tau: f64, nsteps: usize) -> Vec<f64> {
    let kernel = kernels::total(kernels::constant(1.0));
    let mut term = Aggregation2::from_kernel(kernel).on(grid).unwrap();
    // The variable of the integration is s = ln(1 + time/2), because the number of particles is exp(-s). The time
    // is the last element of the vector
    u0.push(0.0);
    let n = grid.ncells();
    let mut u = integrate(u0, (1.0 + tau / 2.0).ln(), nsteps, |u| {
        let speed = u[n] + 2.0;
        let rates = term.rates(0.0, &u[..n], &[]).unwrap();
        let net = rates.birth.iter().zip(rates.death).map(|(b, d)| b - d);
        net.chain([1.0]).map(|rate| rate * speed).collect()
    });
    u.truncate(n);
    u
}

/// Table 1 of Vale and `McKenna` (2005): errors of the moments for case study 1 at `tau = 100`.
///
/// The paper does not give the limits of the grids. Those of `x1` are the limits of its figures, and those of
/// `x2` are 5 times larger, as the mean mass, because the table has the same errors for both coordinates.
#[test]
fn moments_of_case_1() {
    std::thread::scope(|scope| {
        for (ncells, table) in [
            (30, [13.1, 45.6, 13.3]),
            (40, [7.2, 23.5, 7.3]),
            (50, [4.3, 13.7, 4.4]),
        ] {
            scope.spawn(move || check_moments_of_case_1(ncells, table));
        }
    });
}

/// The errors, in %, are those of the moments (2, 0), (3, 0) and (2, 1), and of those with exchanged orders.
fn check_moments_of_case_1(ncells: usize, table: [f64; 3]) {
    let (tau, mean) = (100.0, [1.0, 5.0]);
    // The tolerance of 3e-5 below is the error of the integration with 40 steps
    let grid = Grid2::new(
        Grid1::logarithmic(1e-3, 1e4, ncells).unwrap(),
        Grid1::logarithmic(5e-3, 5e4, ncells).unwrap(),
    );
    let u0 = grid
        .cell_averages(|x1, x2| exact(Case::One, 0.0, mean, x1, x2))
        .unwrap();
    let initial = |orders| grid.moment(&u0, orders).unwrap();
    let u = solve(&grid, u0.clone(), tau, 40);
    // Growth of each moment, relative to its exact value
    let n0 = initial([0.0, 0.0]);
    let ratio = |orders, exact: f64| grid.moment(&u, orders).unwrap() / initial(orders) / exact;
    assert_close(ratio([0.0, 0.0], 2.0 / (2.0 + n0 * tau)), 1.0, 3e-5);
    assert_close(ratio([1.0, 0.0], 1.0), 1.0, 1e-12);
    assert_close(ratio([0.0, 1.0], 1.0), 1.0, 1e-12);
    // The initial averages have a slightly different M11 / (M10 M01) than 1, and the exact result depends on it
    let m11 = 1.0 + initial([1.0, 0.0]) * initial([0.0, 1.0]) / initial([1.0, 1.0]) * tau;
    assert_close(ratio([1.0, 1.0], m11), 1.0, 3e-5);

    let second = 1.0 + 2.0 / 3.0 * tau;
    let third = (1.0 + tau) * (2.0 + tau) / 2.0;
    let mixed = 1.0 + 7.0 / 3.0 * tau + tau * tau;
    for (orders, exact, expected) in [
        ([2.0, 0.0], second, table[0]),
        ([0.0, 2.0], second, table[0]),
        ([3.0, 0.0], third, table[1]),
        ([0.0, 3.0], third, table[1]),
        ([1.0, 2.0], mixed, table[2]),
        ([2.0, 1.0], mixed, table[2]),
    ] {
        let error = 100.0 * (ratio(orders, exact) - 1.0);
        assert!(
            (error / expected - 1.0).abs() < 0.05,
            "{ncells} {orders:?}: {error}%, not {expected}%"
        );
    }
}

/// Both analytical solutions. The order approaches 2 when the grid is refined: the errors are divided by 3.3
/// from 30 to 60 cells per coordinate, and by 3.5 from 45 to 90, which takes too long for a test.
#[test]
fn analytical_solutions() {
    let (tau, mean) = (5.0, [1.0, 2.0]);
    for case in [Case::One, Case::Two] {
        let fine = Grid2::new(
            Grid1::logarithmic(1e-4, 150.0, 200).unwrap(),
            Grid1::logarithmic(1e-4, 300.0, 200).unwrap(),
        );
        // The exact solutions have the right moments
        for tau in [0.0, tau] {
            let u = fine
                .cell_averages(|x1, x2| exact(case, tau, mean, x1, x2))
                .unwrap();
            for (orders, expected) in [
                ([0.0, 0.0], 2.0 / (2.0 + tau)),
                ([1.0, 0.0], mean[0]),
                ([0.0, 1.0], mean[1]),
                ([1.0, 1.0], mean[0] * mean[1] * (1.0 + tau)),
            ] {
                assert_close(fine.moment(&u, orders).unwrap(), expected, 2.5e-3);
            }
        }

        let mut errors = vec![];
        for ncells in [15, 30, 60] {
            let grid = Grid2::new(
                Grid1::logarithmic(1e-2, 150.0, ncells).unwrap(),
                Grid1::logarithmic(1e-3, 300.0, ncells).unwrap(),
            );
            let averages = |tau| {
                grid.cell_averages(|x1, x2| exact(case, tau, mean, x1, x2))
                    .unwrap()
            };
            let u = solve(&grid, averages(0.0), tau, 13);
            let difference: Vec<f64> = u
                .iter()
                .zip(averages(tau))
                .map(|(a, b)| (a - b).abs())
                .collect();
            errors.push(grid.moment(&difference, [0.0, 0.0]).unwrap() * (2.0 + tau) / 2.0);
        }
        assert!(errors[2] < 0.035, "{errors:?}");
        assert!(errors[1] / errors[2] > 3.2, "{errors:?}");
    }
}

/// Grid with pivots at 0, 1, 2, ..., so that sums of pivots are pivots too.
fn lattice(n: usize) -> Grid1 {
    let mut edges = vec![0.0];
    edges.extend((0..n).map(|i| i as f64 + 0.5));
    Grid1::from_edges(edges).unwrap()
}

/// If the frequency depends only on the total mass, so does the change of its distribution: it is that of
/// aggregation with one coordinate.
#[test]
fn total_mass() {
    let n = 21;
    let grid = Grid2::new(lattice(n), lattice(n))
        .pivots_at_start([true, true])
        .unwrap();
    // Without the first cell of `lattice`, which has no mass
    let grid1 = Grid1::linear(0.5, n as f64 - 0.5, n - 1).unwrap();
    let mut u = Random(2).distribution(n * n);
    // All new particles are inside the grid
    for (cell, u) in u.iter_mut().enumerate() {
        if cell / n + cell % n > (n - 1) / 2 || cell == 0 {
            *u = 0.0;
        }
    }
    // Number of particles with each total mass; the cells of `grid1` have a width of 1
    let totals = |u: &[f64]| {
        let mut totals = vec![0.0; 2 * n - 1];
        for (cell, (u, area)) in u.iter().zip(grid.areas()).enumerate() {
            totals[cell / n + cell % n] += u * area;
        }
        assert!(totals[0] == 0.0 && totals[n..].iter().all(|n| *n == 0.0));
        totals[1..n].to_vec()
    };
    let mut term2 = Aggregation2::from_kernel(kernels::total(kernels::brownian(1.0)))
        .on(&grid)
        .unwrap();
    let mut term1 = Aggregation::from_kernel(kernels::brownian(1.0))
        .on(&grid1)
        .unwrap();
    let u1 = totals(&u);
    let (rates2, rates1) = (
        term2.rates(0.0, &u, &[]).unwrap(),
        term1.rates(0.0, &u1, &[]).unwrap(),
    );
    for (a, b) in [(rates2.birth, rates1.birth), (rates2.death, rates1.death)] {
        for (a, b) in totals(a).iter().zip(b) {
            assert!((a - b).abs() <= 1e-12 * b, "{a} != {b}");
        }
    }
}

/// Particles with a single component stay exactly pure, and aggregate as with one coordinate.
#[test]
fn pure_particles() {
    let mut random = Random(3);
    for axis in [Axis::X1, Axis::X2] {
        let (this, other) = (random.grid(0.0, 20), random.grid(0.0, 6));
        let axes = match axis {
            Axis::X1 => [this.clone(), other],
            Axis::X2 => [other, this.clone()],
        };
        let [x1, x2] = axes;
        let grid = Grid2::new(x1, x2).pivots_at_start([true, true]).unwrap();
        // The first cell has other pivots in both cases, so it must be empty
        let first = this.edges()[1];
        let f = |x: f64| if x < first { 0.0 } else { (-x / 20.0).exp() };
        let (u2, u1) = (
            grid.pure_averages(axis, f).unwrap(),
            this.cell_averages(f).unwrap(),
        );

        let mut term2 = Aggregation2::from_kernel(kernels::total(kernels::sum(1.0)))
            .on(&grid)
            .unwrap();
        let mut term1 = Aggregation::from_kernel(kernels::sum(1.0))
            .on(&this)
            .unwrap();
        let (rates2, rates1) = (
            term2.rates(0.0, &u2, &[]).unwrap(),
            term1.rates(0.0, &u1, &[]).unwrap(),
        );
        for (rate2, rate1) in [(rates2.birth, rates1.birth), (rates2.death, rates1.death)] {
            for (a, b) in grid.marginal(rate2, axis).unwrap().iter().zip(rate1) {
                assert!((a - b).abs() <= 1e-12 * b, "{a} != {b}");
            }
            // Exactly none of the other component
            let n2 = grid.shape()[1];
            for (cell, rate) in rate2.iter().enumerate() {
                let other = match axis {
                    Axis::X1 => cell % n2,
                    Axis::X2 => cell / n2,
                };
                assert!(other == 0 || *rate == 0.0);
            }
        }
        assert_close(rates2.loss[axis as usize], rates1.loss, 1e-12);
        assert_eq!(rates2.loss[1 - axis as usize], 0.0);
    }
}

/// Exchanging the coordinates exchanges the results.
#[test]
fn exchange_of_the_coordinates() {
    let mut random = Random(4);
    let (a, b) = (random.grid(0.0, 12), random.grid(1.0, 7));
    let u = random.distribution(12 * 7);
    let transposed = |u: &[f64]| -> Vec<f64> {
        (0..7)
            .flat_map(|j| (0..12).map(move |i| i * 7 + j))
            .map(|cell| u[cell])
            .collect()
    };
    let f = |x1: f64, x2: f64, xp1: f64, xp2: f64| 1.0 + x1 * xp1 + x2 + xp2;
    for rule in [OutOfDomain::Discard, OutOfDomain::Move] {
        let mut term = Aggregation2::new(move |x1, x2, xp1, xp2, _, _| f(x1, x2, xp1, xp2))
            .moments([1.0, 2.0])
            .out_of_domain(rule)
            .on(&Grid2::new(a.clone(), b.clone()))
            .unwrap();
        let mut exchanged = Aggregation2::new(move |x1, x2, xp1, xp2, _, _| f(x2, x1, xp2, xp1))
            .moments([2.0, 1.0])
            .out_of_domain(rule)
            .on(&Grid2::new(b.clone(), a.clone()))
            .unwrap();
        let rates = term.rates(0.0, &u, &[]).unwrap();
        let u = transposed(&u);
        let others = exchanged.rates(0.0, &u, &[]).unwrap();
        for (a, b) in [(rates.birth, others.birth), (rates.death, others.death)] {
            for (a, b) in transposed(a).iter().zip(b) {
                assert!((a - b).abs() <= 1e-12 * b, "{a} != {b}");
            }
        }
        for k in 0..2 {
            assert!((rates.loss[k] - others.loss[1 - k]).abs() <= 1e-12 * rates.loss[k]);
        }
    }
}

#[test]
fn frequency_is_evaluated_only_if_necessary() {
    let axis = |n| Grid1::linear(0.0, 1.0, n).unwrap();
    let grid = Grid2::new(axis(3), axis(2));
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let mut term = Aggregation2::new(move |_, _, _, _, t, y| {
        counter.fetch_add(1, Ordering::Relaxed);
        t + y[0]
    })
    .on(&grid)
    .unwrap();
    let mut death = |t, u, y| term.rates(t, &[u; 6], &[y]).unwrap().death[1];
    let first = death(1.0, 1.0, 1.0);
    assert_close(death(1.0, 2.0, 1.0), 4.0 * first, 1e-15);
    assert_eq!(calls.load(Ordering::Relaxed), 21);
    assert_close(death(1.0, 1.0, 2.0), 1.5 * first, 1e-15);
    assert_close(death(3.0, 1.0, 1.0), 2.0 * first, 1e-15);
    assert_eq!(calls.load(Ordering::Relaxed), 63);
}

/// Most frequencies are infinite or NaN for particles without mass.
#[test]
fn particles_without_mass_do_not_aggregate() {
    let axis = Grid1::linear(0.0, 4.0, 4).unwrap();
    let grid = Grid2::new(axis.clone(), axis)
        .pivots_at_start([true, true])
        .unwrap();
    let kernel = kernels::sticking(kernels::total(kernels::brownian(1.0)), [0.8, 0.6, 0.1]);
    let mut term = Aggregation2::from_kernel(kernel).on(&grid).unwrap();
    let rates = term.rates(0.0, &[1.0; 16], &[]).unwrap();
    assert_eq!((rates.birth[0], rates.death[0]), (0.0, 0.0));
    assert!(rates.death[1..].iter().all(|death| *death > 0.0));
    // A grid with only this cell has no pairs
    let axis = Grid1::linear(0.0, 1.0, 1).unwrap();
    let grid = Grid2::new(axis.clone(), axis)
        .pivots_at_start([true, true])
        .unwrap();
    let mut term = Aggregation2::new(|_, _, _, _, _, _| f64::NAN)
        .on(&grid)
        .unwrap();
    let rates = term.rates(0.0, &[1.0], &[]).unwrap();
    assert_eq!(
        (rates.birth, rates.death),
        ([0.0].as_slice(), [0.0].as_slice())
    );
}

#[test]
fn errors() {
    let axis = Grid1::linear(0.0, 1.0, 2).unwrap();
    let grid = Grid2::new(axis.clone(), axis.clone());
    let one = || Aggregation2::new(|_, _, _, _, _, _| 1.0);
    assert!(one().moments([1.0, 0.0]).on(&grid).is_err());
    let negative = Grid1::linear(-1.0, 1.0, 2).unwrap();
    assert!(one().on(&Grid2::new(axis, negative)).is_err());
    let invariant = Invariant(|_: f64, _: f64, _: f64, _: f64| -1.0);
    assert!(Aggregation2::from_kernel(invariant).on(&grid).is_err());

    let mut term = Aggregation2::new(|_, _, _, _, t, _| 1.0 / t)
        .on(&grid)
        .unwrap();
    assert!(matches!(
        term.rates(1.0, &[0.0; 3], &[]),
        Err(Error::LengthMismatch { name: "u", .. })
    ));
    assert!(matches!(
        term.rates(0.0, &[0.0; 4], &[]),
        Err(Error::NotFinite { .. })
    ));
    // The term can still be used; negative values are taken as 0
    assert!(term.rates(1.0, &[0.0; 4], &[]).is_ok());
    assert_eq!(term.rates(-1.0, &[1.0; 4], &[]).unwrap().death, [0.0; 4]);
}
