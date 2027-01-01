//! Tests of the source and flow terms, and of the whole equation: right-hand side and Jacobian.

mod common;

use common::{Random, assert_close, integrate, solve_linear};
use pbelib::function::Invariant;
use pbelib::terms::{
    Aggregation, Breakage, Daughters, Flow, FlowFunction, FlowState, Growth, OutOfDomain, Source,
};
use pbelib::{Error, Grid1, Pbe1, Pbe1Builder, kernels};

const NCELLS: usize = 30;

fn aggregation(rule: OutOfDomain) -> Aggregation {
    Aggregation::from_kernel(kernels::sum(1e-6)).out_of_domain(rule)
}

fn breakage(rule: OutOfDomain) -> Breakage {
    Breakage::new(|x, t, _| t * x, Daughters::uniform()).out_of_domain(rule)
}

/// The direction changes in the domain.
fn growth(order: usize, rule: OutOfDomain) -> Growth {
    Growth::new(|x, _, y| y[0] * (x / 15.0 + y[1]).cos())
        .nucleation(|_, y| 1e5 * y[0])
        .order(order)
        .out_of_domain(rule)
}

fn source() -> Source {
    Source::new(|x, t, y| 1e4 * t * y[0] * (-x).exp())
}

fn flow() -> Flow {
    Flow::new(|t, y| FlowState::new(y[0], 2.0 * t, 0.5)).inlet(|x, _, y| 1e6 * y[0] * (-x).exp())
}

fn rhs(pbe: &mut Pbe1, t: f64, u: &[f64], y: &[f64]) -> Vec<f64> {
    let mut dudt = vec![f64::NAN; u.len()];
    pbe.rhs(t, u, y, &mut dudt).unwrap();
    dudt
}

fn jacobian(pbe: &mut Pbe1, t: f64, u: &[f64], y: &[f64]) -> Vec<f64> {
    let mut jacobian = vec![f64::NAN; u.len() * u.len()];
    pbe.jacobian(t, u, y, &mut jacobian).unwrap();
    jacobian
}

/// Product of a matrix, stored by rows, and a vector.
fn product(a: &[f64], x: &[f64]) -> Vec<f64> {
    a.chunks(x.len())
        .map(|row| row.iter().zip(x).map(|(a, x)| a * x).sum())
        .collect()
}

#[track_caller]
fn assert_all_close(actual: &[f64], expected: &[f64], rtol: f64) {
    assert_eq!(actual.len(), expected.len());
    let largest = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!((a - e).abs() <= rtol * largest, "{i}: {a} != {e}");
    }
}

/// The right-hand side is the sum of the terms, also if some are given twice.
#[test]
fn sum_of_terms() {
    let mut random = Random(3);
    let grid = random.grid(1.0, NCELLS);
    let u = random.distribution(NCELLS);
    let (t, y) = (0.7, [1.5, 0.3]);
    let rule = OutOfDomain::Discard;
    let mut pbe = Pbe1::builder(grid.clone())
        .aggregation(aggregation(rule))
        .breakage(breakage(rule))
        .breakage(breakage(rule))
        .growth(growth(5, rule))
        .source(source())
        .flow(flow())
        .build()
        .unwrap();
    assert_eq!(pbe.grid(), &grid);

    let mut aggregation = aggregation(rule).on(&grid).unwrap();
    let mut breakage = breakage(rule).on(&grid).unwrap();
    let mut growth = growth(5, rule).on(&grid).unwrap();
    let mut source = source().on(&grid).unwrap();
    let mut flow = flow().on(&grid).unwrap();
    let a = aggregation.rates(t, &u, &y).unwrap();
    let b = breakage.rates(t, &u, &y).unwrap();
    let g = growth.rates(t, &u, &y).unwrap().net;
    let s = source.rate(t, &y).unwrap();
    let f = flow.rate(t, &u, &y).unwrap();
    let expected: Vec<f64> = (0..NCELLS)
        .map(|i| a.birth[i] - a.death[i] + 2.0 * (b.birth[i] - b.death[i]) + g[i] + s[i] + f[i])
        .collect();
    assert_all_close(&rhs(&mut pbe, t, &u, &y), &expected, 1e-14);

    let mut empty = Pbe1::builder(grid).build().unwrap();
    assert_eq!(rhs(&mut empty, t, &u, &y), [0.0; NCELLS]);
    assert!(jacobian(&mut empty, t, &u, &y).iter().all(|j| *j == 0.0));
}

/// Aggregation is quadratic in `u`, and breakage, growth and outflow are homogeneous of degree 1. By the
/// theorem of Euler, the product of the Jacobian and `u` is the rate times the degree. This is exact, for
/// any distribution, also with empty cells and values of very different magnitude.
#[test]
fn jacobian_of_homogeneous_terms() {
    let mut random = Random(4);
    let (t, y) = (0.7, [1.5, 0.3]);
    for case in 0..40 {
        let grid = random.grid(if case % 2 == 0 { 0.0 } else { 1.0 }, NCELLS);
        let mut u = random.distribution(NCELLS);
        if case % 4 > 1 {
            for u in &mut u {
                *u *= 1e-15_f64.powf(random.next());
            }
        }
        let builder = || Pbe1::builder(grid.clone());
        for rule in [OutOfDomain::Discard, OutOfDomain::Move] {
            let mut cases = vec![
                (2.0, builder().aggregation(aggregation(rule))),
                (1.0, builder().breakage(breakage(rule))),
                (
                    1.0,
                    builder().flow(Flow::new(|_, _| FlowState::new(2.0, 1.0, 3.0))),
                ),
            ];
            for order in [1, 3, 5] {
                for shift in [0.0, 1.5, 3.0, 4.5] {
                    let growth = Growth::new(move |x, _, _| (x / 15.0 + shift).cos());
                    let growth = growth.order(order).out_of_domain(rule);
                    cases.push((1.0, builder().growth(growth)));
                }
            }
            for (degree, builder) in cases {
                let mut pbe = builder.build().unwrap();
                let rates = rhs(&mut pbe, t, &u, &y);
                let expected: Vec<f64> = rates.iter().map(|r| degree * r).collect();
                let jacobian = jacobian(&mut pbe, t, &u, &y);
                assert_all_close(&product(&jacobian, &u), &expected, 1e-9);
            }
        }
    }
}

/// Comparison with central finite differences, for each column.
#[track_caller]
fn check_finite_differences(builder: Pbe1Builder, u: &[f64], rtol: f64) {
    let (t, y) = (0.7, [1.5, 0.3]);
    let n = u.len();
    let mut pbe = builder.build().unwrap();
    let exact = jacobian(&mut pbe, t, u, &y);
    for j in 0..n {
        let step = 1e-5 * u[j];
        let mut shifted = |sign: f64| {
            let mut u = u.to_vec();
            u[j] += sign * step;
            rhs(&mut pbe, t, &u, &y)
        };
        let (after, before) = (shifted(1.0), shifted(-1.0));
        let actual: Vec<f64> = (0..n).map(|i| exact[i * n + j]).collect();
        let expected: Vec<f64> = after
            .iter()
            .zip(before)
            .map(|(a, b)| (a - b) / (2.0 * step))
            .collect();
        assert_all_close(&actual, &expected, rtol);
    }
}

#[test]
fn jacobian_and_finite_differences() {
    let mut random = Random(5);
    for _ in 0..10 {
        let grid = random.grid(1.0, NCELLS);
        let u: Vec<f64> = (0..NCELLS).map(|_| 1e5 * (1.0 + random.next())).collect();
        for rule in [OutOfDomain::Discard, OutOfDomain::Move] {
            let builder = || Pbe1::builder(grid.clone());
            check_finite_differences(builder().aggregation(aggregation(rule)), &u, 1e-7);
            for order in [1, 3, 5] {
                check_finite_differences(builder().growth(growth(order, rule)), &u, 1e-5);
            }
            let all = builder()
                .aggregation(aggregation(rule))
                .breakage(breakage(rule))
                .growth(growth(5, rule))
                .source(source())
                .flow(flow());
            check_finite_differences(all, &u, 1e-5);
        }
    }
}

/// Mixed crystallizer in steady state, `u = B/g exp(-x/(g tau))`, by Newton's method. This is the
/// embedded mode with a nonlinear solver.
#[test]
fn steady_state_with_newton() {
    let (g, b, tau) = (0.5, 2.0, 2.0);
    let n = 100;
    let grid = Grid1::linear(0.0, 15.0, n).unwrap();
    let mut pbe = Pbe1::builder(grid.clone())
        .growth(Growth::new(move |_, _, _| g).nucleation(move |_, _| b))
        .flow(Flow::new(move |_, _| {
            FlowState::new(3.0, 3.0 / tau, 3.0 / tau)
        }))
        .build()
        .unwrap();
    let mut u = grid.cell_averages(|x| 3.0 / (1.0 + x)).unwrap();
    let mut norms = Vec::new();
    for _ in 0..30 {
        let residual = rhs(&mut pbe, 0.0, &u, &[]);
        norms.push(residual.iter().fold(0.0_f64, |m, r| m.max(r.abs())));
        if norms[norms.len() - 1] < 1e-12 {
            break;
        }
        let step = solve_linear(jacobian(&mut pbe, 0.0, &u, &[]), residual);
        for (u, step) in u.iter_mut().zip(step) {
            *u -= step;
        }
    }
    assert!(norms[norms.len() - 1] < 1e-12, "{norms:?}");
    let exact = grid
        .cell_averages(|x| b / g * (-x / (g * tau)).exp())
        .unwrap();
    assert_all_close(&u, &exact, 1e-3);
}

/// A stirred tank that is being filled, with the volume `y[0]`: the number of particles in the tank is
/// `N = V0 u0 + q u_in t`.
#[test]
fn filling_tank() {
    let grid = Grid1::linear(0.0, 1.0, 1).unwrap();
    let (q, v0, u0, inlet, tend) = (0.5, 2.0, 7.0, 3.0, 4.0);
    let mut pbe = Pbe1::builder(grid)
        .flow(Flow::new(move |_, y| FlowState::new(y[0], q, 0.0)).inlet(move |_, _, _| inlet))
        .build()
        .unwrap();
    // The environment is integrated together with u
    let state = integrate(vec![u0, v0], tend, 100, |state| {
        vec![rhs(&mut pbe, 0.0, &state[..1], &state[1..])[0], q]
    });
    let volume = v0 + q * tend;
    assert_close(state[1], volume, 1e-14);
    assert_close(state[0] * volume, v0 * u0 + q * inlet * tend, 1e-9);
}

#[test]
fn flows() {
    let grid = Grid1::linear(0.0, 1.0, 2).unwrap();
    let rate = |state: FlowState| {
        let mut term = Flow::new(move |_, _| state).on(&grid).unwrap();
        term.rate(0.0, &[1.0, 2.0], &[]).map(<[f64]>::to_vec)
    };
    // Only the inflow dilutes the particles, if the volume changes due to the flows
    assert_eq!(rate(FlowState::new(2.0, 1.0, 3.0)).unwrap(), [-0.5, -1.0]);
    // Constant volume
    let state = FlowState::new(2.0, 1.0, 3.0).volume_change(0.0);
    assert_eq!(rate(state).unwrap(), [-1.5, -3.0]);

    for (volume, inflow, outflow) in [
        (0.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, -1.0),
        (f64::NAN, 1.0, 1.0),
        (1.0, f64::INFINITY, 1.0),
    ] {
        assert!(rate(FlowState::new(volume, inflow, outflow)).is_err());
    }
}

/// The source is integrated over each cell.
#[test]
fn sources() {
    let grid = Grid1::geometric(0.0, 50.0, 1.2, 30).unwrap();
    let mut term = Source::new(|x, t, y| t * y[0] * (-x).exp())
        .on(&grid)
        .unwrap();
    for (t, y) in [(1.0, 2.0), (1.0, 3.0), (2.0, 3.0)] {
        let rate = term.rate(t, &[y]).unwrap();
        assert_close(grid.moment(rate, 0.0).unwrap(), t * y, 1e-6);
    }
    let mut term = Source::new(|x, _, _| 1.0 / (x - x)).on(&grid).unwrap();
    assert!(matches!(term.rate(0.0, &[]), Err(Error::NotFinite { .. })));
}

struct Failing;

impl FlowFunction for Failing {
    fn evaluate(&self, _: f64, _: &[f64]) -> pbelib::Result<FlowState> {
        Err(Error::Function("boom".into()))
    }
}

#[test]
fn errors() {
    let builder = || Pbe1::builder(Grid1::linear(-1.0, 1.0, 2).unwrap());
    let rule = OutOfDomain::Discard;
    assert!(builder().aggregation(aggregation(rule)).build().is_err());
    assert!(builder().flow(flow()).flow(flow()).build().is_err());
    let result = Pbe1::builder(Grid1::linear(0.0, 1.0, 2).unwrap())
        .aggregation(aggregation(rule))
        .breakage(breakage(rule).moment(3.0))
        .build();
    assert!(result.unwrap_err().to_string().contains("moment"));

    let mut pbe = builder()
        .flow(Flow::from_function(Failing))
        .build()
        .unwrap();
    let u = [0.0; 2];
    let length = |result| matches!(result, Err(Error::LengthMismatch { .. }));
    let function = |result| matches!(result, Err(Error::Function(_)));
    assert!(length(pbe.rhs(0.0, &[0.0], &[], &mut [0.0; 2])));
    assert!(length(pbe.rhs(0.0, &u, &[], &mut [0.0; 3])));
    assert!(length(pbe.jacobian(0.0, &[0.0], &[], &mut [0.0; 4])));
    assert!(length(pbe.jacobian(0.0, &u, &[], &mut [0.0; 2])));
    assert!(function(pbe.rhs(0.0, &u, &[], &mut [0.0; 2])));
    assert!(function(pbe.jacobian(0.0, &u, &[], &mut [0.0; 4])));
}

/// Frequencies and nucleation rates can be negative due to the errors of a solver, but not if they are
/// invariant.
#[test]
fn negative_frequencies() {
    let build = |factor: f64| {
        Pbe1::builder(Grid1::linear(0.0, 1.0, 4).unwrap())
            .aggregation(Aggregation::new(move |_, _, _, _| factor))
            .breakage(Breakage::new(move |_, _, _| factor, Daughters::uniform()))
            .growth(Growth::new(|_, _, _| 0.0).nucleation(move |_, _| factor))
            .build()
            .unwrap()
    };
    let u = [1.0; 4];
    let (mut dudt, mut jacobian) = ([1.0; 4], [1.0; 16]);
    build(-1.0).rhs(0.0, &u, &[], &mut dudt).unwrap();
    assert_eq!(dudt, [0.0; 4]);
    build(-1.0).jacobian(0.0, &u, &[], &mut jacobian).unwrap();
    assert_eq!(jacobian, [0.0; 16]);
    build(1.0).rhs(0.0, &u, &[], &mut dudt).unwrap();
    assert_ne!(dudt, [0.0; 4]);
}

/// Errors of functions that do not depend on `t` or `y` are found when the equation is built.
#[test]
fn invariant_functions_are_checked_early() {
    type Add = fn(Pbe1Builder, f64) -> Pbe1Builder;
    let terms: [(&str, bool, Add); 6] = [
        ("aggregation frequency", false, |b, v| {
            b.aggregation(Aggregation::from_kernel(pbelib::kernels::constant(v)))
        }),
        ("breakage frequency", false, |b, v| {
            let frequency = Invariant(move |_: f64| v);
            b.breakage(Breakage::from_function(frequency, Daughters::uniform()))
        }),
        ("growth rate", true, |b, v| {
            b.growth(Growth::from_function(Invariant(move |_: f64| v)))
        }),
        ("nucleation rate", false, |b, v| {
            let growth = Growth::new(|_, _, _| 1.0);
            b.growth(growth.nucleation_from_function(Invariant(move |_: f64| v)))
        }),
        ("source rate", true, |b, v| {
            b.source(Source::from_function(Invariant(move |_: f64| v)))
        }),
        ("inlet density", true, |b, v| {
            let flow = Flow::new(|_, _| FlowState::new(1.0, 1.0, 1.0));
            b.flow(flow.inlet_from_function(Invariant(move |_: f64| v)))
        }),
    ];
    for (name, can_be_negative, add) in terms {
        let build = |value| {
            let grid = Grid1::linear(0.0, 1.0, 4).unwrap();
            add(Pbe1::builder(grid), value).build()
        };
        assert!(build(1.0).is_ok(), "{name}");
        assert_eq!(build(-1.0).is_ok(), can_be_negative, "{name}");
        let error = build(f64::NAN).unwrap_err().to_string();
        assert!(error.contains(name), "{error}");
    }
}
