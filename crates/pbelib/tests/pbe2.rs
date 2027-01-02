//! Tests of the source and flow terms, and of the whole equation, with two internal coordinates: right-hand
//! side, losses and Jacobian.

mod common;

use common::{Random, assert_close};
use pbelib::function::Invariant;
use pbelib::terms::{
    Aggregation2, Breakage2, Daughters, Daughters2, Flow, Flow2, FlowFunction, FlowState, Growth,
    Growth2, OutOfDomain, Source, Source2,
};
use pbelib::{Error, Grid1, Grid2, Pbe1, Pbe2, Pbe2Builder, SparseMatrix, kernels};

const SHAPE: [usize; 2] = [7, 5];
const NCELLS: usize = SHAPE[0] * SHAPE[1];

fn aggregation(rule: OutOfDomain) -> Aggregation2 {
    Aggregation2::from_kernel(kernels::total(kernels::sum(1e-9))).out_of_domain(rule)
}

fn breakage(rule: OutOfDomain) -> Breakage2 {
    let daughters = Daughters2::same_composition(Daughters::uniform());
    Breakage2::new(|x1, x2, t, _| t * (x1 + 0.1 * x2), daughters).out_of_domain(rule)
}

/// The direction of both rates changes in the domain.
fn growth(order: usize, rule: OutOfDomain) -> Growth2 {
    Growth2::new(
        |x1, x2, _, y| y[0] * (x1 / 15.0 + x2 / 40.0 + y[1]).cos(),
        |x1, x2, _, y| y[1] * (x2 / 20.0 - x1 / 50.0).sin() + 0.1,
    )
    .nucleation(|_, y| 1e5 * y[0])
    .order(order)
    .out_of_domain(rule)
}

fn source() -> Source2 {
    Source2::new(|x1, x2, t, y| 1e4 * t * y[0] * (-x1 - 2.0 * x2).exp())
}

fn flow() -> Flow2 {
    Flow2::new(|t, y| FlowState::new(y[0], 2.0 * t, 0.5))
        .inlet(|x1, x2, _, y| 1e6 * y[0] * (-x1 - x2).exp())
}

fn grid(random: &mut Random, xmin: f64) -> Grid2 {
    Grid2::new(random.grid(xmin, SHAPE[0]), random.grid(xmin, SHAPE[1]))
}

fn rhs(pbe: &mut Pbe2, t: f64, u: &[f64], y: &[f64]) -> Vec<f64> {
    let mut dudt = vec![f64::NAN; u.len()];
    pbe.rhs(t, u, y, &mut dudt).unwrap();
    dudt
}

/// Product of a matrix and a vector.
fn product(a: &SparseMatrix, x: &[f64]) -> Vec<f64> {
    assert_eq!(a.size(), x.len());
    let mut product = vec![0.0; x.len()];
    for (x, column) in x.iter().zip(a.starts().windows(2)) {
        for k in column[0]..column[1] {
            product[a.rows()[k]] += a.values()[k] * x;
        }
    }
    product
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
    let grid = grid(&mut random, 1.0);
    let u = random.distribution(NCELLS);
    let (t, y) = (0.7, [1.5, 0.3]);
    let rule = OutOfDomain::Discard;
    let mut pbe = Pbe2::builder(grid.clone())
        .aggregation(aggregation(rule))
        .breakage(breakage(rule))
        .breakage(breakage(rule))
        .growth(growth(5, rule))
        .source(source())
        .flow(flow())
        .build()
        .unwrap();
    assert_eq!(pbe.grid(), &grid);
    let dudt = rhs(&mut pbe, t, &u, &y);

    let mut expected = vec![0.0; NCELLS];
    let mut add = |rates: &[f64], factor: f64| {
        for (sum, rate) in expected.iter_mut().zip(rates) {
            *sum += factor * rate;
        }
    };
    let mut term = aggregation(rule).on(&grid).unwrap();
    let rates = term.rates(t, &u, &y).unwrap();
    add(rates.birth, 1.0);
    add(rates.death, -1.0);
    let mut moments = rates.loss;
    let mut term = breakage(rule).on(&grid).unwrap();
    let rates = term.rates(t, &u, &y).unwrap();
    add(rates.birth, 2.0);
    add(rates.death, -2.0);
    for (moment, loss) in moments.iter_mut().zip(rates.loss) {
        *moment += 2.0 * loss;
    }
    add(
        growth(5, rule)
            .on(&grid)
            .unwrap()
            .rates(t, &u, &y)
            .unwrap()
            .net,
        1.0,
    );
    add(source().on(&grid).unwrap().rate(t, &y).unwrap(), 1.0);
    add(flow().on(&grid).unwrap().rate(t, &u, &y).unwrap(), 1.0);
    assert_all_close(&dudt, &expected, 1e-14);

    let losses = pbe.losses(t, &u, &y).unwrap();
    assert_close(losses.moments[0], moments[0], 1e-14);
    assert_close(losses.moments[1], moments[1], 1e-14);
}

/// Balances of both amounts, and of the number of particles, with everything that leaves the grid.
#[test]
fn balances() {
    let mut random = Random(4);
    for case in 0..10 {
        let grid = grid(&mut random, f64::from(case % 2));
        let u = random.distribution(NCELLS);
        let (t, y) = (0.7, [1.5, -0.3 + 0.1 * f64::from(case)]);
        for rule in [OutOfDomain::Discard, OutOfDomain::Move] {
            let mut pbe = Pbe2::builder(grid.clone())
                .aggregation(aggregation(rule))
                .breakage(breakage(rule))
                .build()
                .unwrap();
            let dudt = rhs(&mut pbe, t, &u, &y);
            let losses = pbe.losses(t, &u, &y).unwrap();
            let sizes: Vec<f64> = dudt.iter().map(|v| v.abs()).collect();
            for (orders, loss) in [[1.0, 0.0], [0.0, 1.0]].into_iter().zip(losses.moments) {
                let sum = grid.moment(&dudt, orders).unwrap() + loss;
                let scale = grid.moment(&sizes, orders).unwrap();
                assert!(sum.abs() < 1e-13 * scale, "{case}, {rule:?}: {sum}");
            }
            assert_eq!((losses.lower, losses.upper), ([0.0; 2], [0.0; 2]));

            let mut pbe = Pbe2::builder(grid.clone())
                .growth(growth(5, rule))
                .growth(growth(3, rule))
                .build()
                .unwrap();
            let dudt = rhs(&mut pbe, t, &u, &y);
            let losses = pbe.losses(t, &u, &y).unwrap();
            let nuclei = 2.0 * 1e5 * y[0];
            let left: f64 = losses.lower.iter().chain(&losses.upper).sum();
            let change = grid.moment(&dudt, [0.0, 0.0]).unwrap();
            let sizes: Vec<f64> = dudt.iter().map(|v| v.abs()).collect();
            let scale = nuclei + grid.moment(&sizes, [0.0, 0.0]).unwrap();
            assert!(
                (change - nuclei + left).abs() < 1e-13 * scale,
                "{case}, {rule:?}: {change} + {left} != {nuclei}"
            );
            assert_eq!(losses.moments, [0.0; 2]);
            if rule == OutOfDomain::Move {
                assert_eq!(left, 0.0);
            }
        }
    }
}

/// Each limit of the grid has its own number of lost particles.
#[test]
fn limits() {
    let grid = Grid2::new(
        Grid1::linear(1.0, 3.0, 4).unwrap(),
        Grid1::linear(1.0, 7.0, 3).unwrap(),
    );
    // Areas of 1, and a density that is different at all limits
    let u = [1.0, 2.0, 3.0, 0.0, 0.0, 4.0, 0.0, 0.0, 5.0, 6.0, 7.0, 8.0];
    let losses = |g1: f64, g2: f64| {
        let growth = Growth2::new(move |_, _, _, _| g1, move |_, _, _, _| g2).order(1);
        let mut pbe = Pbe2::builder(grid.clone()).growth(growth).build().unwrap();
        let losses = pbe.losses(0.0, &u, &[]).unwrap();
        (losses.lower, losses.upper)
    };
    // The cells have widths of 0.5 and 2
    assert_eq!(losses(1.0, 0.0), ([0.0, 0.0], [42.0, 0.0]));
    assert_eq!(losses(-1.0, 0.0), ([12.0, 0.0], [0.0, 0.0]));
    assert_eq!(losses(0.0, 1.0), ([0.0, 0.0], [0.0, 10.0]));
    assert_eq!(losses(0.0, -1.0), ([0.0, 3.5], [0.0, 0.0]));
}

/// If nothing depends on `x2`, the distribution of `x1` is the solution with one coordinate.
#[test]
fn one_coordinate() {
    let x1 = Grid1::geometric(0.0, 10.0, 1.1, 20).unwrap();
    let x2 = Grid1::linear(0.0, 4.0, 5).unwrap();
    let grid = Grid2::new(x1.clone(), x2);
    let (t, y) = (0.4, [0.8]);
    let u1 = x1.cell_averages(|x| x * (-x).exp()).unwrap();
    let u: Vec<f64> = u1.iter().flat_map(|u| [0.25 * u; 5]).collect();

    let rate = |x: f64, y: &[f64]| y[0] * (1.0 - x / 5.0);
    let state = |t: f64, y: &[f64]| FlowState::new(y[0], 0.5, 0.2).volume_change(t);
    let mut pbe1 = Pbe1::builder(x1)
        .growth(Growth::new(move |x, _, y| rate(x, y)))
        .source(Source::new(|x, t, _| t * (-x).exp()))
        .flow(Flow::new(state).inlet(|x, _, y| y[0] * (-2.0 * x).exp()))
        .build()
        .unwrap();
    let mut pbe2 = Pbe2::builder(grid)
        .growth(Growth2::new(move |x, _, _, y| rate(x, y), |_, _, _, _| 0.0))
        .source(Source2::new(|x, _, t, _| 0.25 * t * (-x).exp()))
        .flow(Flow2::new(state).inlet(|x, _, _, y| 0.25 * y[0] * (-2.0 * x).exp()))
        .build()
        .unwrap();
    let mut expected = vec![0.0; 20];
    pbe1.rhs(t, &u1, &y, &mut expected).unwrap();
    let expected: Vec<f64> = expected.iter().flat_map(|u| [0.25 * u; 5]).collect();
    assert_all_close(&rhs(&mut pbe2, t, &u, &y), &expected, 1e-13);
}

fn all_terms(grid: Grid2, order: usize, rule: OutOfDomain) -> Pbe2Builder {
    Pbe2::builder(grid)
        .breakage(breakage(rule))
        .growth(growth(order, rule))
        .source(source())
        .flow(flow())
}

/// Aggregation is quadratic in `u`, and breakage, growth and outflow are homogeneous of degree 1. By the
/// theorem of Euler, the product of the Jacobian and `u` is the rate times the degree. This is exact, for
/// any distribution, also with empty cells and values of very different magnitude.
#[test]
fn jacobian_of_homogeneous_terms() {
    let mut random = Random(5);
    let (t, y) = (0.7, [1.5, 0.3]);
    for case in 0..10 {
        let grid = grid(&mut random, f64::from(case % 2));
        let u = random.distribution(NCELLS);
        for rule in [OutOfDomain::Discard, OutOfDomain::Move] {
            let mut quadratic = Pbe2::builder(grid.clone())
                .aggregation(aggregation(rule))
                .build()
                .unwrap();
            let outflow = Flow2::new(|t, y| FlowState::new(y[0], 2.0 * t, 0.5));
            // Without nuclei, which are not proportional to `u`
            let growth = Growth2::new(
                |x1, x2, _, y| y[0] * (x1 / 15.0 + x2 / 40.0 + y[1]).cos(),
                |x1, x2, _, y| y[1] * (x2 / 20.0 - x1 / 50.0).sin() + 0.1,
            );
            let mut linear = Pbe2::builder(grid.clone())
                .breakage(breakage(rule))
                .growth(growth.out_of_domain(rule))
                .flow(outflow)
                .build()
                .unwrap();
            for (pbe, degree) in [(&mut quadratic, 2.0), (&mut linear, 1.0)] {
                let rates = rhs(pbe, t, &u, &y);
                let expected: Vec<f64> = rates.iter().map(|rate| degree * rate).collect();
                let jacobian = pbe.jacobian(t, &u, &y).unwrap();
                assert_all_close(&product(&jacobian, &u), &expected, 1e-11);
            }
        }
    }
}

/// Comparison with central finite differences, for each column.
#[test]
fn jacobian_and_finite_differences() {
    let (t, y) = (0.7, [1.5, 0.3]);
    let axis = |n| Grid1::geometric(0.0, 30.0, 1.2, n).unwrap();
    let grid = Grid2::new(axis(SHAPE[0]), axis(SHAPE[1]));
    let u: Vec<f64> = (0..NCELLS)
        .map(|k| 1e5 * (1.5 + (1.7 * k as f64).sin()))
        .collect();
    for rule in [OutOfDomain::Discard, OutOfDomain::Move] {
        let mut pbe = all_terms(grid.clone(), 5, rule)
            .aggregation(aggregation(rule))
            .build()
            .unwrap();
        let jacobian = pbe.jacobian(t, &u, &y).unwrap();
        for j in 0..NCELLS {
            let step = 1e-5 * u[j];
            let mut shifted = u.clone();
            shifted[j] = u[j] + step;
            let after = rhs(&mut pbe, t, &shifted, &y);
            shifted[j] = u[j] - step;
            let before = rhs(&mut pbe, t, &shifted, &y);
            let expected: Vec<f64> = (after.iter().zip(before))
                .map(|(after, before)| (after - before) / (2.0 * step))
                .collect();
            let mut unit = vec![0.0; NCELLS];
            unit[j] = 1.0;
            assert_all_close(&product(&jacobian, &unit), &expected, 1e-5);
        }
    }
}

/// The approximate Jacobian is exact without aggregation. With it, only the diagonal changes, by the
/// derivatives of the rate of death.
#[test]
fn approximate_jacobian() {
    let mut random = Random(6);
    let grid = grid(&mut random, 0.0);
    let (u, other) = (random.distribution(NCELLS), random.distribution(NCELLS));
    let (t, y) = (0.7, [1.5, 0.3]);
    let rule = OutOfDomain::Discard;
    let mut pbe = all_terms(grid.clone(), 5, rule).build().unwrap();
    let sparse = pbe.jacobian(t, &u, &y).unwrap();
    assert_eq!(pbe.approximate_jacobian(t, &u, &y).unwrap(), sparse);
    assert!(sparse.values().len() < NCELLS * NCELLS);

    let kernel = || kernels::total(Invariant(|_: f64, _: f64| 1e-9));
    let mut pbe = all_terms(grid.clone(), 5, rule)
        .aggregation(Aggregation2::from_kernel(kernel()))
        .build()
        .unwrap();
    let approximate = pbe.approximate_jacobian(t, &u, &y).unwrap();
    assert_eq!(approximate.starts(), sparse.starts());
    assert_eq!(approximate.rows(), sparse.rows());
    // The rate of death is K N u
    let number = grid.moment(&u, [0.0, 0.0]).unwrap();
    let difference = {
        let v = vec![1.0; NCELLS];
        let (a, b) = (product(&sparse, &v), product(&approximate, &v));
        a.iter().zip(b).map(|(a, b)| a - b).collect::<Vec<_>>()
    };
    let areas = grid.areas().iter().zip(&u);
    let expected: Vec<f64> = areas
        // Two particles of the same cell
        .map(|(area, u)| 1e-9 * (number + area * u))
        .collect();
    let size = sparse.values().iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (difference, expected) in difference.iter().zip(&expected) {
        assert!((difference - expected).abs() < 1e-14 * size + 1e-13 * expected);
    }
    assert_eq!(
        pbe.jacobian(t, &u, &y).unwrap().values().len(),
        NCELLS * NCELLS
    );

    // The structure does not depend on `u`, or on rates that are 0, and the rows are sorted
    for (t, y) in [(0.0, [1.5, 0.3]), (1.0, [1.0, 0.0])] {
        let matrix = pbe.approximate_jacobian(t, &other, &y).unwrap();
        assert_eq!(matrix.starts(), sparse.starts());
        assert_eq!(matrix.rows(), sparse.rows());
    }
    for column in sparse.starts().windows(2) {
        let rows = &sparse.rows()[column[0]..column[1]];
        assert!(rows.windows(2).all(|rows| rows[0] < rows[1]));
    }
}

/// Number of particles in a stirred tank: inflow, outflow, and dilution by other causes.
#[test]
fn flows() {
    let axis = Grid1::linear(0.0, 20.0, 20).unwrap();
    let grid = Grid2::new(axis.clone(), axis);
    let u = grid.cell_averages(|x1, x2| (-x1 - x2).exp()).unwrap();
    let density = |x1: f64, x2: f64, _: f64, _: &[f64]| 3.0 * (-x1 - x2).exp();
    let mut term = Flow2::new(|t, y| FlowState::new(y[0], t, 2.0).volume_change(0.5))
        .inlet(density)
        .on(&grid)
        .unwrap();
    let rate = term.rate(4.0, &u, &[10.0]).unwrap();
    // (q_in u_in - q_out u - u dV/dt)/V
    let expected: Vec<f64> = u
        .iter()
        .map(|u| (4.0 * 3.0 - 2.0 - 0.5) * u / 10.0)
        .collect();
    assert_all_close(rate, &expected, 1e-14);

    assert!(term.rate(0.0, &u[1..], &[1.0]).is_err());
    assert!(term.rate(0.0, &u, &[0.0]).is_err());
    assert!(term.rate(-1.0, &u, &[1.0]).is_err());
}

struct Failing;

impl FlowFunction for Failing {
    fn evaluate(&self, _t: f64, _y: &[f64]) -> pbelib::Result<FlowState> {
        Err(Error::Function("flow".into()))
    }
}

#[test]
fn errors() {
    let axis = Grid1::linear(0.0, 1.0, 3).unwrap();
    let builder = || Pbe2::builder(Grid2::new(axis.clone(), axis.clone()));
    let fragments = || Daughters2::same_composition(Daughters::equal(2));
    let aggregation = || Aggregation2::new(|_, _, _, _, _, _| 1.0);
    let breakage = |moments| Breakage2::new(|_, _, _, _| 1.0, fragments()).moments(moments);

    let different = builder()
        .aggregation(aggregation().moments([1.0, 3.0]))
        .breakage(breakage([1.0, 1.0]))
        .build();
    let message = different.unwrap_err().to_string();
    assert!(message.contains("[1.0, 3.0] and [1.0, 1.0]"), "{message}");
    let same = builder()
        .aggregation(aggregation().moments([1.0, 3.0]))
        .breakage(breakage([1.0, 3.0]))
        .build();
    assert!(same.is_ok());
    assert!(builder().flow(flow()).flow(flow()).build().is_err());
    assert!(
        builder()
            .growth(growth(2, OutOfDomain::Move))
            .build()
            .is_err()
    );
    let invalid = Source2::from_function(Invariant(|_: f64, _: f64| f64::NAN));
    assert!(builder().source(invalid).build().is_err());

    let mut pbe = builder().aggregation(aggregation()).build().unwrap();
    let mut out = [0.0; 9];
    assert!(pbe.rhs(0.0, &[1.0; 8], &[], &mut out).is_err());
    assert!(pbe.rhs(0.0, &[1.0; 9], &[], &mut out[1..]).is_err());
    assert!(pbe.losses(0.0, &[1.0; 8], &[]).is_err());
    assert!(pbe.jacobian(0.0, &[1.0; 8], &[]).is_err());
    assert!(pbe.approximate_jacobian(0.0, &[1.0; 10], &[]).is_err());

    let mut pbe = (builder().flow(Flow2::from_function(Failing)))
        .build()
        .unwrap();
    for error in [
        pbe.rhs(0.0, &[1.0; 9], &[], &mut out).unwrap_err(),
        pbe.jacobian(0.0, &[1.0; 9], &[]).unwrap_err(),
    ] {
        assert!(matches!(error, Error::Function(_)), "{error}");
    }
}

/// Without terms, nothing happens.
/// Threads change the time, but not a single bit of the results.
#[test]
fn threads() {
    let results = [1, 3].map(|threads| {
        let axis = Grid1::geometric(0.0, 10.0, 1.2, 12).unwrap();
        let grid = Grid2::new(axis.clone(), axis);
        let u = grid.cell_averages(|x1, x2| (-x1 - x2).exp()).unwrap();
        let mut pbe = all_terms(grid, 5, OutOfDomain::Discard)
            .threads(threads)
            .build()
            .unwrap();
        (
            rhs(&mut pbe, 1.0, &u, &[1.0, 1.0]),
            pbe.losses(1.0, &u, &[1.0, 1.0]).unwrap(),
        )
    });
    assert_eq!(results[0], results[1]);

    let axis = Grid1::linear(0.0, 1.0, 2).unwrap();
    let result = Pbe2::builder(Grid2::new(axis.clone(), axis))
        .threads(0)
        .build();
    assert!(matches!(
        result,
        Err(Error::InvalidArgument {
            name: "threads",
            ..
        })
    ));
}

#[test]
fn without_terms() {
    let axis = Grid1::linear(0.0, 1.0, 3).unwrap();
    let mut pbe = Pbe2::builder(Grid2::new(axis.clone(), axis))
        .build()
        .unwrap();
    assert_eq!(rhs(&mut pbe, 0.0, &[1.0; 9], &[]), [0.0; 9]);
    assert_eq!(
        pbe.jacobian(0.0, &[1.0; 9], &[]).unwrap().values(),
        [0.0; 9]
    );
}
