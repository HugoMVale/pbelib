//! Tests of the standalone mode.

#![cfg(feature = "solver")]

mod common;

use std::cell::Cell;

use common::{assert_close, integrate};
use pbelib::terms::{
    Aggregation, Breakage, Daughters, Flow, FlowState, Growth, OutOfDomain, Source,
};
use pbelib::{Error, Grid1, Method, Options, Pbe1, Problem, Solution, StopReason, kernels};

const METHODS: [Method; 2] = [Method::Bdf, Method::Tsit45];

fn exponential(grid: &Grid1) -> Vec<f64> {
    grid.cell_averages(|x| (-x).exp()).unwrap()
}

fn options(method: Method) -> Options {
    Options::default().method(method)
}

fn solve(pbe: &mut Pbe1, problem: &Problem, method: Method) -> Solution {
    pbe.solve(problem, &options(method)).unwrap()
}

/// Number and mass for constant aggregation, with the exact solution of the discrete equations. The
/// mass, including what is lost, is conserved to rounding.
#[test]
fn aggregation() {
    let grid = Grid1::logarithmic(1e-3, 20.0, 60).unwrap();
    let u0 = exponential(&grid);
    let n0 = grid.moment(&u0, 0.0).unwrap();
    let mass = grid.moment(&u0, 1.0).unwrap();
    let mut pbe = Pbe1::builder(grid)
        .aggregation(Aggregation::from_kernel(kernels::constant(1.0)))
        .build()
        .unwrap();
    for method in METHODS {
        let times = [0.0, 0.5, 1.0, 5.0];
        let problem = Problem::new((0.0, 5.0), u0.clone()).times(times);
        let solution = solve(&mut pbe, &problem, method);
        assert_eq!(solution.times(), times);
        assert_eq!(solution.stop_reason(), StopReason::Completed);
        let numbers = solution.moments(0.0).unwrap();
        for (t, number) in times.iter().zip(&numbers).take(3) {
            assert_close(*number, 2.0 * n0 / (2.0 + n0 * t), 1e-4);
        }
        let masses = solution.moments(1.0).unwrap();
        for (losses, m) in solution.losses().iter().zip(&masses) {
            assert_close(m + losses.moment, mass, 1e-12);
        }
        assert!(solution.losses()[3].moment > 1e-3);
    }
}

/// The two methods, and an integration with the embedded mode, give the same result for all terms
/// together.
#[test]
fn all_terms() {
    let grid = Grid1::geometric(0.0, 20.0, 1.05, 50).unwrap();
    let u0 = exponential(&grid);
    let build = || {
        Pbe1::builder(grid.clone())
            .aggregation(Aggregation::from_kernel(kernels::sum(0.1)))
            .breakage(Breakage::new(|x, t, _| 0.1 * t * x, Daughters::uniform()))
            .growth(Growth::new(|_, _, y| y[1]).nucleation(|_, y| 3.0 * y[1]))
            .source(Source::new(|x, _, _| 0.1 * (-x).exp()))
            .flow(Flow::new(|_, y| FlowState::new(y[0], 0.5, 0.2)))
            .build()
            .unwrap()
    };
    let environment = {
        let grid = grid.clone();
        move |t: f64, u: &[f64], y: &[f64], dydt: &mut [f64]| {
            dydt[0] = 0.3;
            dydt[1] = -0.2 * y[1] * grid.moment(u, 2.0).unwrap() + 0.1 * t;
        }
    };
    let y0 = [2.0, 0.5];

    let mut pbe = build();
    let mut state = u0.clone();
    state.extend(y0);
    let time = Cell::new(0.0);
    let stages = Cell::new(0_usize);
    let nsteps = 1000;
    let expected = integrate(state, 2.0, nsteps, |state| {
        // Times of the stages of the Runge-Kutta method
        let (step, stage) = (stages.get() / 4, stages.get() % 4);
        time.set(2.0 / nsteps as f64 * (step as f64 + [0.0, 0.5, 0.5, 1.0][stage]));
        stages.set(stages.get() + 1);
        let (u, y) = state.split_at(50);
        let mut rates = vec![0.0; 52];
        let (dudt, dydt) = rates.split_at_mut(50);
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
        for (a, e) in solution.u(last).iter().zip(&expected) {
            assert!((a - e).abs() < 2e-5 * expected[0], "{method:?}: {a} != {e}");
        }
        for (a, e) in solution.y(last).iter().zip(&expected[50..]) {
            assert_close(*a, *e, 2e-5);
        }
        assert!(solution.statistics().steps < 500, "{solution:?}");
    }
}

/// Particles that leave at the limits by growth. Their number is conserved to rounding.
#[test]
fn losses_by_growth() {
    let grid = Grid1::linear(0.0, 10.0, 50).unwrap();
    let u0 = exponential(&grid);
    let n0 = grid.moment(&u0, 0.0).unwrap();
    for method in METHODS {
        for (g, tend) in [(-1.0, 2.0), (1.0, 9.0)] {
            let mut pbe = Pbe1::builder(grid.clone())
                .growth(Growth::new(move |_, _, _| g).nucleation(|_, _| 0.1))
                .build()
                .unwrap();
            let solution = solve(&mut pbe, &Problem::new((0.0, tend), u0.clone()), method);
            let last = solution.len() - 1;
            let losses = solution.losses()[last];
            let number = solution.moments(0.0).unwrap()[last];
            assert_close(number + losses.lower + losses.upper, n0 + 0.1 * tend, 1e-11);
            // Initially, particles have x > 0, and those with x < 2 or x > 1 leave. The nuclei also leave
            // at the lower limit
            let (loss, none, exact) = if g < 0.0 {
                (losses.lower, losses.upper, 1.2 - (-2.0_f64).exp())
            } else {
                (
                    losses.upper,
                    losses.lower,
                    (-1.0_f64).exp() - (-10.0_f64).exp(),
                )
            };
            assert!(none.abs() < 1e-9, "{none}");
            assert_close(loss, exact, 0.03);
        }
    }
}

/// Without `dydt`, the environment is constant.
#[test]
fn constant_environment() {
    let grid = Grid1::linear(0.0, 1.0, 1).unwrap();
    let mut pbe = Pbe1::builder(grid)
        .source(Source::new(|_, _, y| y[1]))
        .build()
        .unwrap();
    for method in METHODS {
        let problem = Problem::new((0.0, 3.0), [1.0]).y0([7.0, 2.0]);
        let solution = solve(&mut pbe, &problem, method);
        for i in 0..solution.len() {
            assert_eq!(solution.y(i), [7.0, 2.0]);
            assert_close(solution.u(i)[0], 1.0 + 2.0 * solution.times()[i], 1e-9);
        }
    }
}

/// The environment can depend on `u`. A solute is consumed by growth, such that the mass of both is
/// constant. The number of particles is constant, so the solution is logistic.
#[test]
fn coupled_environment() {
    let grid = Grid1::linear(0.0, 5.0, 100).unwrap();
    // The density is 0 near the limits
    let u0 = grid
        .cell_averages(|x| (-8.0 * (x - 1.5_f64).powi(2)).exp())
        .unwrap();
    let n = grid.moment(&u0, 0.0).unwrap();
    for method in METHODS {
        let mut pbe = Pbe1::builder(grid.clone())
            .growth(Growth::new(|_, _, y| y[0]))
            .build()
            .unwrap();
        let moments = grid.clone();
        let problem = Problem::new((0.0, 3.0), u0.clone())
            .y0([1.0])
            .dydt(move |_, u, y, dydt| dydt[0] = -y[0] * moments.moment(u, 0.0).unwrap());
        let solution = solve(&mut pbe, &problem, method);
        let masses = solution.moments(1.0).unwrap();
        for (i, mass) in masses.iter().enumerate() {
            let y = solution.y(i)[0];
            assert_close(y, (-n * solution.times()[i]).exp(), 1e-4);
            assert_close(mass + y, masses[0] + 1.0, 1e-4);
        }
    }
}

/// The tolerances do not depend on the units. The same problem in other units of density and time has
/// the same solution, with the same number of steps.
#[test]
fn units() {
    let grid = Grid1::logarithmic(1e-3, 30.0, 40).unwrap();
    for method in METHODS {
        let run = |density: f64, time: f64| {
            let mut pbe = Pbe1::builder(grid.clone())
                .aggregation(Aggregation::from_kernel(kernels::constant(
                    1.0 / (density * time),
                )))
                .breakage(Breakage::new(
                    move |x, _, y| y[0] * x / time,
                    Daughters::uniform(),
                ))
                .build()
                .unwrap();
            let u0: Vec<f64> = exponential(&grid).iter().map(|u| u * density).collect();
            let problem = Problem::new((0.0, 2.0 * time), u0)
                .y0([1.0])
                .dydt(move |_, _, y, dydt| dydt[0] = -y[0] / time)
                .times([2.0 * time]);
            solve(&mut pbe, &problem, method)
        };
        let expected = run(1.0, 1.0);
        for (density, time) in [(1e-20, 1.0), (1e20, 1.0), (1.0, 1e-9), (1e15, 1e9)] {
            let solution = run(density, time);
            let steps = solution.statistics().steps;
            assert!(steps.abs_diff(expected.statistics().steps) <= 1);
            for (a, e) in solution.u(0).iter().zip(expected.u(0)) {
                assert!((a / density - e).abs() < 1e-6 * expected.u(0)[0]);
            }
        }
    }
}

/// The default tolerance is suitable for all cells, although the densities differ by many orders of
/// magnitude: the few large particles have most of the mass.
#[test]
fn different_magnitudes() {
    let grid = Grid1::logarithmic(1e-6, 100.0, 60).unwrap();
    let u0 = grid
        .cell_averages(|x| 1e15 * (-1e5 * x).exp() + 1e3 * (-0.1 * (x - 20.0).powi(2)).exp())
        .unwrap();
    let mut pbe = Pbe1::builder(grid)
        .breakage(Breakage::new(|x, _, _| 0.1 * x, Daughters::equal(2)))
        .build()
        .unwrap();
    for method in METHODS {
        let problem = Problem::new((0.0, 1.0), u0.clone()).times([1.0]);
        let solution = solve(&mut pbe, &problem, method);
        let accurate = pbe.solve(&problem, &options(method).rtol(1e-10)).unwrap();
        for (a, e) in solution.u(0).iter().zip(accurate.u(0)).skip(40) {
            assert!((a - e).abs() <= 1e-4 * e + 1e-3, "{method:?} {a} != {e}");
        }
    }
}

/// Mixed crystallizer, from an empty system to the steady state `u = B/g exp(-x/(g tau))`.
#[test]
fn crystallizer() {
    let grid = Grid1::linear(0.0, 15.0, 100).unwrap();
    let mut pbe = Pbe1::builder(grid.clone())
        .growth(Growth::new(|_, _, _| 0.5).nucleation(|_, _| 2.0))
        .flow(Flow::new(|_, _| FlowState::new(4.0, 2.0, 2.0)))
        .build()
        .unwrap();
    let exact = grid.cell_averages(|x| 4.0 * (-x).exp()).unwrap();
    for method in METHODS {
        let problem = Problem::new((0.0, 60.0), vec![0.0; 100]).times([60.0]);
        let solution = solve(&mut pbe, &problem, method);
        for (a, e) in solution.u(0).iter().zip(&exact) {
            assert!((a - e).abs() < 4e-3, "{method:?}: {a} != {e}");
        }
    }
}

#[test]
fn stop_condition() {
    let grid = Grid1::linear(0.0, 1.0, 1).unwrap();
    let mut pbe = Pbe1::builder(grid)
        .source(Source::new(|_, t, _| 2.0 * t))
        .build()
        .unwrap();
    for method in METHODS {
        // u = t^2 for t between 1 and 10
        let problem =
            |level: f64| Problem::new((1.0, 10.0), [1.0]).stop_when(move |_, u, _| u[0] - level);
        let solution = solve(&mut pbe, &problem(9.0), method);
        let last = solution.len() - 1;
        assert_eq!(solution.stop_reason(), StopReason::Condition);
        assert_close(solution.times()[last], 3.0, 1e-5);
        assert_close(solution.u(last)[0], 9.0, 1e-10);

        // With given times, the time of the condition is added
        let times = [1.0, 2.0, 5.0];
        let solution = solve(&mut pbe, &problem(9.0).times(times), method);
        assert_eq!(solution.len(), 3);
        assert_eq!(solution.times()[..2], [1.0, 2.0]);
        assert_close(solution.times()[2], 3.0, 1e-5);

        let solution = solve(&mut pbe, &problem(200.0).times(times), method);
        assert_eq!(solution.stop_reason(), StopReason::Completed);
        assert_eq!(solution.times(), times);
        assert_close(solution.u(2)[0], 25.0, 1e-5);
    }
}

/// A condition without a sign does not stop the integration, and the final time is still exact.
#[test]
fn stop_condition_that_stays_zero() {
    let grid = Grid1::linear(0.0, 1.0, 1).unwrap();
    // The solver needs small steps
    let mut pbe = Pbe1::builder(grid)
        .source(Source::new(|_, t, _| (20.0 * t).cos()))
        .build()
        .unwrap();
    let zero_until_2 = |f: fn(f64) -> f64| move |t: f64| if t < 2.0 { 0.0 } else { f(t) };
    for method in METHODS {
        let expected = solve(&mut pbe, &Problem::new((0.0, 10.0), [1.0]), method);
        assert_eq!(expected.times()[expected.len() - 1], 10.0);
        let mut run = |f: Box<dyn Fn(f64) -> f64 + Send + Sync>| {
            let problem = Problem::new((0.0, 10.0), [1.0]).stop_when(move |t, _, _| f(t));
            solve(&mut pbe, &problem, method)
        };
        // The same steps as without a condition
        assert_eq!(run(Box::new(|_| 0.0)), expected);
        for sign in [|_| 1.0, |_| -1.0] {
            assert_eq!(run(Box::new(zero_until_2(sign))), expected);
        }
        // It changes sign afterwards
        for f in [|t| 5.0 - t, |t| t - 5.0] {
            let solution = run(Box::new(zero_until_2(f)));
            assert_eq!(solution.stop_reason(), StopReason::Condition);
            assert_close(*solution.times().last().unwrap(), 5.0, 1e-9);
        }
    }
}

/// Times next to the steps of the solver. Those of the solver are normalized, so the rounding is different.
#[test]
fn times_next_to_the_steps() {
    let grid = Grid1::logarithmic(1e-3, 20.0, 20).unwrap();
    let u0 = exponential(&grid);
    let mut pbe = Pbe1::builder(grid)
        .breakage(Breakage::new(|x, _, _| x, Daughters::uniform()))
        .build()
        .unwrap();
    for method in METHODS {
        for tspan in [(0.0, 7.0), (-5.0, 5.3), (-1.0, 9.9), (100.0, 110.7)] {
            let steps = solve(&mut pbe, &Problem::new(tspan, u0.clone()), method);
            let interior = 1..steps.len() - 1;
            for shift in [f64::next_up, f64::next_down] {
                let times: Vec<f64> = interior.clone().map(|i| shift(steps.times()[i])).collect();
                let problem = Problem::new(tspan, u0.clone()).times(times.clone());
                let solution = solve(&mut pbe, &problem, method);
                assert_eq!(solution.times(), times);
                for i in interior.clone() {
                    for (a, e) in solution.u(i - 1).iter().zip(steps.u(i)) {
                        assert!((a - e).abs() < 1e-9 * u0[0], "{a} != {e}");
                    }
                }
            }
        }
    }
}

/// The example of the README: breakage is slow, so the number of particles decreases.
#[test]
fn example_of_the_readme() {
    let grid = Grid1::logarithmic(1e-4, 100.0, 100).unwrap();
    let u0 = exponential(&grid);
    let mut pbe = Pbe1::builder(grid)
        .aggregation(Aggregation::from_kernel(kernels::sum(0.5)))
        .breakage(Breakage::new(|x, _, _| 0.1 * x, Daughters::uniform()))
        .build()
        .unwrap();
    let solution = solve(&mut pbe, &Problem::new((0.0, 1.0), u0), Method::Bdf);
    let numbers = solution.moments(0.0).unwrap();
    assert!(numbers[solution.len() - 1] < numbers[0]);
}

/// The first steps can be much smaller than the rounding error of the final time.
#[test]
fn long_times() {
    let grid = Grid1::logarithmic(1e-3, 20.0, 20).unwrap();
    let u0 = exponential(&grid);
    let mass = grid.moment(&u0, 1.0).unwrap();
    let mut pbe = Pbe1::builder(grid)
        .breakage(Breakage::new(|x, _, _| x, Daughters::uniform()))
        .build()
        .unwrap();
    let short = Problem::new((0.0, 2.0), u0.clone()).times([1.0, 2.0]);
    let expected = solve(&mut pbe, &short, Method::Bdf);
    for end in [1e9, 1e12, 1e15, 1e20, 1e30] {
        let problem = Problem::new((0.0, end), u0.clone()).times([1.0, 2.0, end]);
        let solution = solve(&mut pbe, &problem, Method::Bdf);
        assert!(solution.statistics().steps < 2000);
        for i in 0..2 {
            for (a, e) in solution.u(i).iter().zip(expected.u(i)) {
                assert!((a - e).abs() < 1e-4 * u0[0], "{end}: {a} != {e}");
            }
        }
        // In the end, only the first cell has particles, or all have left
        let total = solution.moments(1.0).unwrap()[2] + solution.losses()[2].moment;
        assert_close(total, mass, 1e-11);
    }
    // The explicit method needs small steps always, but not because of the final time
    let problem = Problem::new((0.0, 1e20), u0).stop_when(|t, _, _| t - 2.0);
    let solution = solve(&mut pbe, &problem, Method::Tsit45);
    assert_close(*solution.times().last().unwrap(), 2.0, 1e-9);
}

/// Problems can be shared by threads, for example to compare several equations.
#[test]
fn threads() {
    let grid = Grid1::linear(0.0, 1.0, 1).unwrap();
    let problem = Problem::new((0.0, 1.0), [1.0])
        .y0([0.0])
        .dydt(|_, u, _, dydt| dydt[0] = u[0])
        .stop_when(|_, u, _| u[0] - 10.0);
    std::thread::scope(|scope| {
        for rate in [1.0, 2.0] {
            let (grid, problem) = (&grid, &problem);
            scope.spawn(move || {
                let mut pbe = Pbe1::builder(grid.clone())
                    .source(Source::new(move |_, _, _| rate))
                    .build()
                    .unwrap();
                let solution = solve(&mut pbe, problem, Method::Bdf);
                assert_eq!(solution.grid(), grid);
                assert_close(solution.u(solution.len() - 1)[0], 1.0 + rate, 1e-6);
            });
        }
    });
}

/// Without given times, the solution has the initial time and all steps.
#[test]
fn times_of_the_steps() {
    let grid = Grid1::linear(0.0, 5.0, 20).unwrap();
    let u0 = exponential(&grid);
    let mut pbe = Pbe1::builder(grid)
        .growth(Growth::new(|_, _, _| 1.0).out_of_domain(OutOfDomain::Move))
        .build()
        .unwrap();
    for method in METHODS {
        let solution = solve(&mut pbe, &Problem::new((-1.0, 0.3), u0.clone()), method);
        assert_eq!(solution.u(0), u0);
        assert_eq!(solution.len(), solution.statistics().steps + 1);
        assert_eq!(solution.times()[0], -1.0);
        assert_eq!(*solution.times().last().unwrap(), 0.3);
        assert!(solution.times().windows(2).all(|t| t[0] < t[1]));
        assert!(!solution.is_empty());
        assert!(solution.statistics().rhs_evaluations > solution.statistics().steps);
    }
}

fn message(result: pbelib::Result<Solution>) -> String {
    result.unwrap_err().to_string()
}

/// Errors in any function end the integration, also if they happen later.
#[test]
fn errors_of_functions() {
    let grid = Grid1::linear(0.0, 1.0, 5).unwrap();
    // Not finite after t = 0.5
    let late = |t: f64| if t < 0.5 { 1.0 } else { f64::NAN };
    let always = |_: f64| f64::NAN;
    for method in METHODS {
        for f in [late as fn(f64) -> f64, always] {
            let mut pbe = Pbe1::builder(grid.clone())
                .growth(Growth::new(move |_, t, _| f(t)))
                .build()
                .unwrap();
            let problem = || Problem::new((0.0, 1.0), [1.0; 5]);
            let text = message(pbe.solve(&problem(), &options(method)));
            assert!(text.contains("growth rate"), "{text}");

            let mut pbe = Pbe1::builder(grid.clone())
                .growth(Growth::new(|_, _, _| 1.0))
                .build()
                .unwrap();
            let with_dydt = problem()
                .y0([1.0])
                .dydt(move |t, _, _, dydt| dydt[0] = f(t));
            let text = message(pbe.solve(&with_dydt, &options(method)));
            assert!(text.contains("dydt"), "{text}");
            let with_stop = problem().stop_when(move |t, _, _| f(t));
            let text = message(pbe.solve(&with_stop, &options(method)));
            assert!(text.contains("stop condition"), "{text}");
        }
    }
}

/// The density becomes infinite at t = 1, and the solver cannot continue.
#[test]
fn failure_of_the_solver() {
    let grid = Grid1::linear(0.0, 1.0, 1).unwrap();
    for method in METHODS {
        let mut pbe = Pbe1::builder(grid.clone())
            .source(Source::new(|_, _, y| y[0] * y[0]))
            .build()
            .unwrap();
        let problem = Problem::new((0.0, 2.0), [1.0])
            .y0([1.0])
            .dydt(|_, _, y, dydt| dydt[0] = y[0] * y[0]);
        match pbe.solve(&problem, &options(method)) {
            Err(Error::Integration { t, .. }) => assert_close(t, 1.0, 1e-3),
            Err(Error::NotFinite { .. }) => {}
            other => panic!("{other:?}"),
        }
        let few = options(method).max_steps(3);
        let text = message(pbe.solve(&problem, &few));
        assert!(text.contains("maximum number of steps"), "{text}");
    }
}

/// The number of steps is only limited by the option.
#[test]
fn many_steps() {
    let grid = Grid1::linear(0.0, 1.0, 1).unwrap();
    // Stiff: the explicit method needs steps of about 3e-4
    let mut pbe = Pbe1::builder(grid)
        .flow(Flow::new(|_, _| FlowState::new(1.0, 1e4, 1e4)).inlet(|_, _, _| 2.0))
        .build()
        .unwrap();
    let problem = Problem::new((0.0, 3.0), [1.0]);
    let explicit = solve(&mut pbe, &problem, Method::Tsit45);
    assert!(explicit.statistics().steps > 6000);
    let implicit = solve(&mut pbe, &problem, Method::Bdf);
    assert!(implicit.statistics().steps < 300);
    for solution in [explicit, implicit] {
        assert_close(solution.u(solution.len() - 1)[0], 2.0, 1e-5);
    }
}

#[test]
fn invalid_problems() {
    let grid = Grid1::linear(0.0, 1.0, 2).unwrap();
    let mut pbe = Pbe1::builder(grid)
        .growth(Growth::new(|_, _, _| 1.0))
        .build()
        .unwrap();
    let u0 = [1.0, 2.0];
    let nan = f64::NAN;
    for problem in [
        Problem::new((1.0, 1.0), u0),
        Problem::new((1.0, 0.0), u0),
        Problem::new((0.0, f64::INFINITY), u0),
        Problem::new((nan, 1.0), u0),
        Problem::new((0.0, 1.0), [1.0]),
        Problem::new((0.0, 1.0), [1.0, nan]),
        Problem::new((0.0, 1.0), u0).y0([nan]),
        Problem::new((0.0, 1.0), u0).dydt(|_, _, _, _| ()),
        Problem::new((0.0, 1.0), u0).times([0.5, 0.5]),
        Problem::new((0.0, 1.0), u0).times([-0.5, 0.5]),
        Problem::new((0.0, 1.0), u0).times([0.5, 1.5]),
        Problem::new((0.0, 1.0), u0).times([nan]),
    ] {
        assert!(
            pbe.solve(&problem, &Options::default()).is_err(),
            "{problem:?}"
        );
    }
    let problem = Problem::new((0.0, 1.0), u0).y0([1.0]);
    let default = Options::default;
    for options in [
        default().rtol(0.0),
        default().rtol(1.0),
        default().rtol(nan),
        default().max_steps(0),
        default().atol_u(0.0),
        default().atol_u(nan),
        default().atol_y([1.0, 1.0]),
        default().atol_y([-1.0]),
    ] {
        assert!(pbe.solve(&problem, &options).is_err(), "{options:?}");
    }

    // Without particles, there is no typical density
    let empty = Problem::new((0.0, 1.0), [0.0; 2]);
    let text = message(pbe.solve(&empty, &default()));
    assert!(text.contains("atol_u"), "{text}");
    for method in METHODS {
        let solution = pbe.solve(&empty, &options(method).atol_u(1e-6)).unwrap();
        assert_eq!(solution.u(solution.len() - 1), [0.0; 2]);
    }
}
