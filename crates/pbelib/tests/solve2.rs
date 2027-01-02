//! Tests of the standalone mode with two internal coordinates. The exact solutions are also compared with the
//! embedded mode.

#![cfg(feature = "solver")]

mod common;

use std::cell::Cell;

use common::{assert_close, integrate};
use pbelib::terms::{
    Aggregation2, Breakage2, Daughters, Daughters2, Flow2, FlowState, Growth2, OutOfDomain, Source2,
};
use pbelib::{
    Axis, Error, Grid1, Grid2, Method, Options, Pbe2, Problem, Solution, StopReason, kernels,
};

const METHODS: [Method; 2] = [Method::Bdf, Method::Tsit45];

fn square(axis: Grid1) -> Grid2 {
    Grid2::new(axis.clone(), axis)
}

fn exponential(grid: &Grid2) -> Vec<f64> {
    grid.cell_averages(|x1, x2| (-x1 - x2).exp()).unwrap()
}

fn solve(pbe: &mut Pbe2, problem: &Problem, method: Method) -> Solution<Grid2> {
    pbe.solve(problem, &Options::default().method(method))
        .unwrap()
}

/// Solutions for a final time with both methods, and with the embedded mode, without environment.
fn all_solutions(pbe: &mut Pbe2, u0: &[f64], tend: f64, nsteps: usize) -> [Vec<f64>; 3] {
    let problem = Problem::new((0.0, tend), u0).times([tend]);
    let [bdf, tsit45] = METHODS.map(|method| solve(pbe, &problem, method).u(0).to_vec());
    let embedded = integrate(u0.to_vec(), tend, nsteps, |u| {
        let mut dudt = vec![0.0; u.len()];
        pbe.rhs(0.0, u, &[], &mut dudt).unwrap();
        dudt
    });
    [bdf, tsit45, embedded]
}

/// Sum of the differences of all cells, relative to the number of particles.
fn difference(grid: &Grid2, u: &[f64], expected: &[f64]) -> f64 {
    let errors: Vec<f64> = u.iter().zip(expected).map(|(u, e)| (u - e).abs()).collect();
    let sizes: Vec<f64> = expected.iter().map(|e| e.abs()).collect();
    grid.moment(&errors, [0.0; 2]).unwrap() / grid.moment(&sizes, [0.0; 2]).unwrap()
}

/// Modified Bessel function of the first kind and order 0.
fn bessel(x: f64) -> f64 {
    let (mut term, mut sum) = (1.0, 1.0);
    for k in 1..200 {
        term *= (x / (2.0 * f64::from(k))).powi(2);
        sum += term;
    }
    sum
}

/// Aggregation with a constant kernel, from `exp(-x1 - x2)`: eq. B10 of Vale and `McKenna` (2005), for the
/// same mean mass of both components. The moments (0, 0) and (1, 1) also have an exact solution for the
/// discrete equations.
#[test]
fn aggregation() {
    let grid = square(Grid1::geometric(0.0, 40.0, 1.15, 24).unwrap());
    let u0 = exponential(&grid);
    let mut pbe = Pbe2::builder(grid.clone())
        .aggregation(Aggregation2::from_kernel(kernels::total(
            kernels::constant(1.0),
        )))
        .build()
        .unwrap();
    let t = 2.0;
    let exact = grid
        .cell_averages(|x1, x2| {
            let root = (t / (t + 2.0) * x1 * x2).sqrt();
            4.0 / (t + 2.0_f64).powi(2) * (-x1 - x2).exp() * bessel(2.0 * root)
        })
        .unwrap();
    let moment = |u: &[f64], orders| grid.moment(u, orders).unwrap();
    let (n0, mass) = (moment(&u0, [0.0, 0.0]), moment(&u0, [1.0, 0.0]));
    for u in all_solutions(&mut pbe, &u0, t, 50) {
        assert!(difference(&grid, &u, &exact) < 0.06);
        // 2 particles are lost per million
        assert_close(moment(&u, [0.0, 0.0]), 2.0 * n0 / (2.0 + n0 * t), 1e-5);
        assert_close(moment(&u, [1.0, 0.0]), mass, 1e-5);
        assert_close(moment(&u, [0.0, 1.0]), mass, 1e-5);
        let product = moment(&u0, [1.0, 1.0]) + mass * mass * t;
        assert_close(moment(&u, [1.0, 1.0]), product, 1e-4);
    }
}

/// Breakage with the composition of the particle, a frequency `x1 + x2` and uniform fragments. The solution
/// for the total mass `v` is known, and that for the composition does not change.
#[test]
fn breakage() {
    let grid = square(Grid1::logarithmic(1e-3, 20.0, 30).unwrap());
    let u0 = exponential(&grid);
    let daughters = Daughters2::same_composition(Daughters::uniform());
    let mut pbe = Pbe2::builder(grid.clone())
        .breakage(Breakage2::new(|x1, x2, _, _| x1 + x2, daughters))
        .build()
        .unwrap();
    let t = 1.0;
    let exact = grid
        .cell_averages(|x1, x2| {
            let v = x1 + x2;
            (-v * (1.0 + t)).exp() * (v + 2.0 * t * (v + 1.0) + t * t * (v + 2.0)) / v
        })
        .unwrap();
    let moment = |u: &[f64], orders| grid.moment(u, orders).unwrap();
    let u = all_solutions(&mut pbe, &u0, t, 400);
    for u in &u {
        assert!(difference(&grid, u, &exact) < 0.03);
        assert_close(moment(u, [0.0, 0.0]), 1.0 + 2.0 * t, 0.02);
        assert_close(moment(u, [1.0, 0.0]), moment(u, [0.0, 1.0]), 1e-10);
    }
    assert!(difference(&grid, &u[0], &u[2]) < 1e-5);
    assert!(difference(&grid, &u[1], &u[2]) < 1e-5);
}

/// Constant growth moves the distribution.
#[test]
fn growth() {
    let grid = Grid2::new(
        Grid1::linear(0.0, 10.0, 60).unwrap(),
        Grid1::linear(0.0, 8.0, 48).unwrap(),
    );
    let peak = |x1: f64, x2: f64| (-(x1 - 3.0).powi(2) - (x2 - 4.0).powi(2)).exp();
    let u0 = grid.cell_averages(peak).unwrap();
    let mut pbe = Pbe2::builder(grid.clone())
        .growth(Growth2::new(|_, _, _, _| 1.5, |_, _, _, _| -0.5))
        .build()
        .unwrap();
    let exact = grid
        .cell_averages(|x1, x2| peak(x1 - 3.0, x2 + 1.0))
        .unwrap();
    for u in all_solutions(&mut pbe, &u0, 2.0, 100) {
        let error = difference(&grid, &u, &exact);
        assert!(error < 0.0025, "{error}");
    }
}

/// The number of nuclei and a solute depend on each other: `dN/dt = c y` and `dy/dt = -N y`. Both change much
/// faster than the particles grow. The exact solution is a hyperbolic tangent, because `y + N^2/(2c)` is
/// constant.
#[test]
fn strong_coupling_to_the_environment() {
    let grid = square(Grid1::geometric(0.0, 20.0, 1.1, 20).unwrap());
    let u0 = exponential(&grid);
    let n0 = grid.moment(&u0, [0.0; 2]).unwrap();
    for c in [10.0, 1e4, 1e8] {
        let mut pbe = Pbe2::builder(grid.clone())
            .growth(
                Growth2::new(|_, _, _, y| y[0], |_, _, _, y| 2.0 * y[0]).nucleation(
                    // The solver also tries slightly negative values
                    move |_, y| c * y[0],
                ),
            )
            .build()
            .unwrap();
        let environment = {
            let grid = grid.clone();
            move |_: f64, u: &[f64], y: &[f64], dydt: &mut [f64]| {
                dydt[0] = -grid.moment(u, [0.0; 2]).unwrap() * y[0];
                dydt[1] = y[0];
            }
        };
        let times = [0.01, 0.1, 1.0];
        let problem = Problem::new((0.0, 1.0), u0.clone())
            .y0([1.0, 0.0])
            .dydt(environment)
            .times(times);
        let solution = solve(&mut pbe, &problem, Method::Bdf);
        let numbers = solution.moments([0.0; 2]).unwrap();
        let a = (2.0 * c + n0 * n0).sqrt();
        for (i, t) in times.iter().enumerate() {
            let expected = a * (a * t / 2.0 + (n0 / a).atanh()).tanh();
            assert_close(numbers[i], expected, 2e-5);
            // The absolute tolerance is not enough to have all digits of what is left
            let left = 1.0 - (expected * expected - n0 * n0) / (2.0 * c);
            assert!((solution.y(i)[0] - left).abs() < 2e-5, "{c}, {t}");
        }
        // Newton's method converges: otherwise, the steps become very small
        let statistics = solution.statistics();
        assert!(statistics.steps < 1500, "{c}: {statistics:?}");
        assert!(statistics.jacobian_evaluations < 60, "{c}: {statistics:?}");
    }
}

/// The frequency of the Brownian kernel is very large for particles of very different size. The derivatives
/// that are not included in the Jacobian then have the same size as the others.
#[test]
fn brownian_kernel() {
    let grid = square(Grid1::logarithmic(1e-4, 1e3, 18).unwrap());
    let u0 = exponential(&grid);
    let mut pbe = Pbe2::builder(grid.clone())
        .aggregation(Aggregation2::from_kernel(kernels::total(
            kernels::brownian(1.0),
        )))
        .build()
        .unwrap();
    let problem = Problem::new((0.0, 50.0), u0).times([1.0, 50.0]);
    let [bdf, tsit45] = METHODS.map(|method| solve(&mut pbe, &problem, method));
    for i in 0..2 {
        assert!(difference(&grid, bdf.u(i), tsit45.u(i)) < 1e-5);
    }
    let statistics = bdf.statistics();
    assert!(statistics.steps < 500, "{statistics:?}");
    assert!(statistics.jacobian_evaluations < 20, "{statistics:?}");
}

/// The two methods, and an integration with the embedded mode, give the same result for all terms
/// together.
#[test]
fn all_terms() {
    let grid = Grid2::new(
        Grid1::geometric(0.0, 20.0, 1.3, 9).unwrap(),
        Grid1::linear(0.0, 12.0, 7).unwrap(),
    );
    let n = grid.ncells();
    let u0 = exponential(&grid);
    let build = || {
        let daughters = Daughters2::discrete([(0.3, 0.4, 1.0), (0.7, 0.6, 1.0)]);
        Pbe2::builder(grid.clone())
            .aggregation(Aggregation2::from_kernel(kernels::total(kernels::sum(0.1))))
            .breakage(Breakage2::new(|x1, x2, t, _| 0.1 * t * x1 * x2, daughters))
            .growth(
                Growth2::new(|_, _, _, y| y[1], |x1, _, _, y| 0.1 * x1 * y[1])
                    .nucleation(|_, y| 3.0 * y[1]),
            )
            .source(Source2::new(|x1, x2, _, _| 0.1 * (-x1 - x2).exp()))
            .flow(Flow2::new(|_, y| FlowState::new(y[0], 0.5, 0.2)))
            .build()
            .unwrap()
    };
    let environment = {
        let grid = grid.clone();
        move |t: f64, u: &[f64], y: &[f64], dydt: &mut [f64]| {
            dydt[0] = 0.3;
            dydt[1] = -0.2 * y[1] * grid.moment(u, [1.0, 1.0]).unwrap() + 0.1 * t;
        }
    };
    let y0 = [2.0, 0.5];

    let mut pbe = build();
    let mut state = u0.clone();
    state.extend(y0);
    let time = Cell::new(0.0);
    let stages = Cell::new(0_usize);
    let nsteps = 500;
    let expected = integrate(state, 2.0, nsteps, |state| {
        // Times of the stages of the Runge-Kutta method
        let (step, stage) = (stages.get() / 4, stages.get() % 4);
        time.set(2.0 / nsteps as f64 * (step as f64 + [0.0, 0.5, 0.5, 1.0][stage]));
        stages.set(stages.get() + 1);
        let (u, y) = state.split_at(n);
        let mut rates = vec![0.0; n + 2];
        let (dudt, dydt) = rates.split_at_mut(n);
        pbe.rhs(time.get(), u, y, dudt).unwrap();
        environment(time.get(), u, y, dydt);
        rates
    });

    for method in METHODS {
        let problem = Problem::new((0.0, 2.0), u0.clone())
            .y0(y0)
            .dydt(environment.clone());
        let solution = solve(&mut build(), &problem, method);
        let last = solution.len() - 1;
        let error = difference(&grid, solution.u(last), &expected[..n]);
        assert!(error < 2e-5, "{method:?}: {error}");
        for (a, e) in solution.y(last).iter().zip(&expected[n..]) {
            assert_close(*a, *e, 2e-5);
        }
        assert!(solution.statistics().steps < 500, "{method:?}");
    }
}

/// The structure of the Jacobian is found at the initial time. Breakage begins later, and the density of the
/// fragments changes with time.
#[test]
fn breakage_that_begins_later() {
    let grid = square(Grid1::geometric(0.0, 10.0, 1.3, 6).unwrap());
    let u0 = exponential(&grid);
    // Independent amounts of both components, with 2 or 4 fragments
    let density = |x1: f64, x2: f64, xp1: f64, xp2: f64, t: f64, _: &[f64]| {
        let (z1, z2, share) = (x1 / xp1, x2 / xp2, (t - 1.0).clamp(0.0, 1.0));
        let four = 36.0 * ((1.0 - z1) * (1.0 - z2)).powi(2);
        (2.0 * (1.0 - share) + four * share) / (xp1 * xp2)
    };
    let frequency = |x1: f64, x2: f64, t: f64, _: &[f64]| 3.0 * (t - 0.5).max(0.0) * x1 * x2;
    let mut pbe = Pbe2::builder(grid.clone())
        .breakage(Breakage2::new(frequency, Daughters2::new(density)))
        .build()
        .unwrap();
    let problem = Problem::new((0.0, 2.0), u0).times([0.5, 2.0]);
    let [bdf, tsit45] = METHODS.map(|method| solve(&mut pbe, &problem, method));
    let error = difference(&grid, bdf.u(1), tsit45.u(1));
    assert!(error < 1e-5, "{error}");
    assert!(difference(&grid, bdf.u(0), bdf.u(1)) > 0.1);
    let statistics = bdf.statistics();
    assert!(statistics.steps < 400, "{statistics:?}");
    assert!(statistics.jacobian_evaluations < 30, "{statistics:?}");
}

/// Particles that leave at all limits by growth. Their number is conserved to rounding.
#[test]
fn losses_by_growth() {
    let axis = Grid1::geometric(1.0, 4.0, 1.1, 10).unwrap();
    let grid = square(axis);
    let u0 = grid.cell_averages(|x1, x2| x1 + 2.0 * x2).unwrap();
    let n0 = grid.moment(&u0, [0.0; 2]).unwrap();
    let mut pbe = Pbe2::builder(grid)
        .growth(Growth2::new(|x1, _, _, _| x1 - 2.0, |_, x2, _, _| x2 - 3.0))
        .build()
        .unwrap();
    for method in METHODS {
        let problem = Problem::new((0.0, 1.0), u0.clone()).times([0.0, 0.5, 1.0]);
        let solution = solve(&mut pbe, &problem, method);
        let numbers = solution.moments([0.0; 2]).unwrap();
        for (i, (losses, number)) in solution.losses().iter().zip(numbers).enumerate() {
            let left = losses.lower.iter().chain(&losses.upper);
            assert_close(number + left.clone().sum::<f64>(), n0, 1e-12);
            assert!(i == 0 || left.clone().all(|left| *left > 0.01 * n0));
        }
    }
}

/// What is lost by aggregation and breakage. With BDF, aggregation is only conserved within the tolerance,
/// because the Jacobian is approximate; breakage is conserved to rounding.
#[test]
fn losses_of_the_conserved_moments() {
    let grid = Grid2::new(
        Grid1::geometric(0.5, 8.0, 1.1, 12).unwrap(),
        Grid1::geometric(0.1, 9.0, 1.2, 10).unwrap(),
    );
    let u0 = exponential(&grid);
    let aggregation = || Aggregation2::from_kernel(kernels::total(kernels::constant(1.0)));
    let breakage = |rule| {
        let daughters = Daughters2::same_composition(Daughters::uniform());
        Breakage2::new(|x1, x2, _, _| x1 + x2, daughters).out_of_domain(rule)
    };
    let builder = || Pbe2::builder(grid.clone());
    for (builder, lost, tolerances) in [
        (builder().aggregation(aggregation()), true, [1e-6, 1e-12]),
        (
            builder().breakage(breakage(OutOfDomain::Discard)),
            true,
            [1e-12; 2],
        ),
        (
            builder().breakage(breakage(OutOfDomain::Move)),
            false,
            [1e-12; 2],
        ),
    ] {
        let mut pbe = builder.build().unwrap();
        for (method, tolerance) in METHODS.into_iter().zip(tolerances) {
            let problem = Problem::new((0.0, 2.0), u0.clone()).times([2.0]);
            let solution = solve(&mut pbe, &problem, method);
            let losses = solution.losses()[0];
            for axis in 0..2 {
                let orders = [[1.0, 0.0], [0.0, 1.0]][axis];
                let total = solution.moments(orders).unwrap()[0] + losses.moments[axis];
                assert_close(total, grid.moment(&u0, orders).unwrap(), tolerance);
                // Scaling to the first pivots can still be impossible
                assert!(!lost || losses.moments[axis] > 1e-3);
            }
        }
    }
}

/// Pure particles of two components, where the first pivots are at 0. All particles of one component stay
/// pure if they only meet their own kind.
#[test]
fn pure_particles() {
    let axis = Grid1::geometric(0.0, 50.0, 1.2, 16).unwrap();
    let grid = square(axis).pivots_at_start([true, true]).unwrap();
    let pure = |axis| grid.pure_averages(axis, |x| (-x).exp()).unwrap();
    let mut u0: Vec<f64> = (pure(Axis::X1).iter().zip(pure(Axis::X2)))
        .map(|(a, b)| a + b)
        .collect();
    // Particles at the corner would have no mass
    u0[0] = 0.0;
    let same_kind = |x1: f64, x2: f64, xp1: f64, xp2: f64, _: f64, _: &[f64]| {
        f64::from((x2 == 0.0 && xp2 == 0.0) || (x1 == 0.0 && xp1 == 0.0))
    };
    let mut pbe = Pbe2::builder(grid.clone())
        .aggregation(Aggregation2::new(same_kind))
        .build()
        .unwrap();
    for method in METHODS {
        let problem = Problem::new((0.0, 2.0), u0.clone()).times([2.0]);
        let solution = solve(&mut pbe, &problem, method);
        assert_eq!(solution.moments([1.0, 1.0]).unwrap(), [0.0]);
        // Twice the solution for one component, with an initial number of 1
        let n0 = grid.moment(&u0, [0.0; 2]).unwrap() / 2.0;
        let number = solution.moments([0.0; 2]).unwrap()[0];
        assert_close(number, 2.0 * 2.0 * n0 / (2.0 + 2.0 * n0), 1e-5);
    }
}

/// A negligible number of particles with both components, or with the second one, does not change the
/// tolerances, so the number of steps is the same.
#[test]
fn traces() {
    let axis = Grid1::geometric(0.0, 50.0, 1.2, 12).unwrap();
    let grid = square(axis).pivots_at_start([true, true]).unwrap();
    let pure = |axis| grid.pure_averages(axis, |x| (-x).exp()).unwrap();
    let one: Vec<f64> = pure(Axis::X1);
    let both: Vec<f64> = (one.iter().zip(pure(Axis::X2)))
        .map(|(a, b)| a + b)
        .collect();
    let mut pbe = Pbe2::builder(grid.clone())
        .aggregation(Aggregation2::from_kernel(kernels::total(
            kernels::constant(1.0),
        )))
        .build()
        .unwrap();
    for method in METHODS {
        for u0 in [&one, &both] {
            let mut solve = |trace: f64| {
                let mut u0 = u0.clone();
                u0[5 * 12 + 5] = trace;
                let problem = Problem::new((0.0, 2.0), u0).times([2.0]);
                solve(&mut pbe, &problem, method)
            };
            let expected = solve(0.0);
            for trace in [1e-20, 1e-100, 1e-200, 1e-300] {
                let solution = solve(trace);
                let (steps, usual) = (solution.statistics().steps, expected.statistics().steps);
                assert!(steps < usual + 10, "{method:?}, {trace}: {steps}, {usual}");
                assert!(difference(&grid, solution.u(0), expected.u(0)) < 1e-5);
            }
        }
    }
}

/// From an empty system, the tolerances follow from the rates of formation.
#[test]
fn without_initial_particles() {
    let grid = square(Grid1::linear(0.0, 20.0, 10).unwrap());
    let ncells = grid.ncells();
    let mut pbe = Pbe2::builder(grid.clone())
        .source(Source2::new(|x1, x2, _, _| (-x1 - x2).exp()))
        .flow(Flow2::new(|_, _| FlowState::new(1.0, 0.5, 0.5)))
        .build()
        .unwrap();
    for method in METHODS {
        let problem = Problem::new((0.0, 3.0), vec![0.0; ncells]).times([3.0]);
        let solution = solve(&mut pbe, &problem, method);
        let source = grid.moment(&exponential(&grid), [0.0; 2]).unwrap();
        let number = solution.moments([0.0; 2]).unwrap()[0];
        assert_close(number, 2.0 * source * (1.0 - (-1.5_f64).exp()), 1e-5);
    }

    let mut pbe = Pbe2::builder(grid).build().unwrap();
    let problem = Problem::new((0.0, 3.0), vec![0.0; ncells]);
    assert!(pbe.solve(&problem, &Options::default()).is_err());
    let options = Options::default().atol_u(1.0);
    assert!(pbe.solve(&problem, &options).is_ok());
}

/// Aggregation until half of the particles are left, at `t = 2/N0`.
#[test]
fn stop_condition() {
    let grid = square(Grid1::geometric(0.0, 60.0, 1.2, 15).unwrap());
    let u0 = exponential(&grid);
    let n0 = grid.moment(&u0, [0.0; 2]).unwrap();
    let mut pbe = Pbe2::builder(grid.clone())
        .aggregation(Aggregation2::from_kernel(kernels::total(
            kernels::constant(1.0),
        )))
        .build()
        .unwrap();
    for method in METHODS {
        let grid = grid.clone();
        let problem = Problem::new((0.0, 100.0), u0.clone())
            .stop_when(move |_, u, _| grid.moment(u, [0.0; 2]).unwrap() - n0 / 2.0);
        let solution = solve(&mut pbe, &problem, method);
        assert_eq!(solution.stop_reason(), StopReason::Condition);
        assert_close(*solution.times().last().unwrap(), 2.0 / n0, 1e-5);
    }
}

/// Errors in any function end the integration, also if they happen later, and never cause a panic.
#[test]
fn errors() {
    let grid = square(Grid1::linear(0.0, 10.0, 5).unwrap());
    let u0 = exponential(&grid);
    let later = |t: f64| if t > 0.5 { f64::NAN } else { 1.0 };
    let builder = || Pbe2::builder(grid.clone());
    let daughters = || Daughters2::same_composition(Daughters::uniform());
    for method in METHODS {
        for builder in [
            builder().breakage(Breakage2::new(move |_, _, t, _| later(t), daughters())),
            builder().aggregation(Aggregation2::new(move |_, _, _, _, t, _| later(t))),
            builder().growth(Growth2::new(move |_, _, t, _| later(t), |_, _, _, _| 1.0)),
            builder().source(Source2::new(move |_, _, t, _| later(t))),
            builder().flow(Flow2::new(move |t, _| FlowState::new(later(t), 1.0, 1.0))),
        ] {
            let mut pbe = builder.build().unwrap();
            let problem = Problem::new((0.0, 1.0), u0.clone());
            let error = pbe
                .solve(&problem, &Options::default().method(method))
                .unwrap_err();
            let other = matches!(error, Error::Integration { .. });
            assert!(!other, "{method:?}: {error}");
        }

        // The density becomes infinite at t = 1
        let mut pbe = builder()
            .source(Source2::new(|x1, x2, _, y| y[0] * (-x1 - x2).exp()))
            .build()
            .unwrap();
        let problem = Problem::new((0.0, 2.0), u0.clone())
            .y0([1.0])
            .dydt(|_, _, y, dydt| dydt[0] = y[0] * y[0]);
        let error = pbe
            .solve(&problem, &Options::default().method(method))
            .unwrap_err();
        let Error::Integration { t, .. } = error else {
            panic!("{error}")
        };
        assert!((t - 1.0).abs() < 1e-3, "{t}");

        let problem = Problem::new((0.0, 1.0), vec![1.0; 24]);
        let options = Options::default().method(method);
        assert!(pbe.solve(&problem, &options).is_err());
    }
}
