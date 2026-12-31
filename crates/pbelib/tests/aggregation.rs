//! Tests of aggregation: conservation laws and analytical solutions.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{Random, assert_close, integrate};
use pbelib::function::PairFunction;
use pbelib::terms::{Aggregation, OutOfDomain};
use pbelib::{Error, Grid1, kernels};

/// Number and conserved moment, in any domain and for any grid, moment and distribution.
#[test]
fn conservation() {
    let mut random = Random(1);
    for case in 0..50 {
        let grid = random.grid(if case % 2 == 0 { 0.0 } else { 1.0 }, 40);
        let mut u = random.distribution(40);
        for moment in [1.0 / 3.0, 1.0, 1.8, 3.0] {
            for rule in [OutOfDomain::Discard, OutOfDomain::Move] {
                let mut term = Aggregation::from_kernel(kernels::sum(1.0))
                    .moment(moment)
                    .out_of_domain(rule)
                    .on(&grid)
                    .unwrap();
                let rates = term.rates(0.0, &u, &[]).unwrap();
                let birth = grid.moment(rates.birth, moment).unwrap();
                let death = grid.moment(rates.death, moment).unwrap();
                assert_close(birth + rates.loss, death, 1e-13);
                assert_eq!(rates.loss > 0.0, rule == OutOfDomain::Discard);
            }
        }

        // If all new particles are below the last pivot, the number is conserved too
        let last = grid.centers()[39];
        for (u, x) in u.iter_mut().zip(grid.centers()) {
            if *x > last / 2.0 {
                *u = 0.0;
            }
        }
        if u.iter().any(|u| *u > 0.0) {
            let mut term = Aggregation::from_kernel(kernels::sum(1.0))
                .on(&grid)
                .unwrap();
            let rates = term.rates(0.0, &u, &[]).unwrap();
            let birth = grid.moment(rates.birth, 0.0).unwrap();
            let death = grid.moment(rates.death, 0.0).unwrap();
            assert_close(birth, death / 2.0, 1e-13);
            assert_eq!(rates.loss, 0.0);
        }
    }
}

/// Error 4 of pbepack: particles in the upper half of the last cell lost part of their mass.
#[test]
fn particles_at_the_end_of_the_grid() {
    // Pivots 0.5, 1.5 and 2.5; the pairs (0, 2) and (1, 1) form particles of 3, the end of the grid
    let grid = Grid1::linear(0.0, 3.0, 3).unwrap();
    let mut term = Aggregation::from_kernel(kernels::constant(1.0))
        .on(&grid)
        .unwrap();
    let rates = term.rates(0.0, &[0.0, 1.0, 0.0], &[]).unwrap();
    assert_eq!(rates.birth, [0.0, 0.0, 0.5 * 3.0 / 2.5]);
    assert_eq!(rates.death, [0.0, 1.0, 0.0]);
    assert_eq!(rates.loss, 0.0);

    // The pair (2, 2) forms a particle of 5
    let rates = term.rates(0.0, &[0.0, 0.0, 1.0], &[]).unwrap();
    assert_eq!(rates.birth, [0.0; 3]);
    assert_eq!(rates.loss, 0.5 * 5.0);
    let mut term = Aggregation::from_kernel(kernels::constant(1.0))
        .out_of_domain(OutOfDomain::Move)
        .on(&grid)
        .unwrap();
    let rates = term.rates(0.0, &[0.0, 0.0, 1.0], &[]).unwrap();
    assert_eq!((rates.birth, rates.loss), ([0.0, 0.0, 1.0].as_slice(), 0.0));
}

/// Solution at time `t` for `u(x, 0) = exp(-x)`.
fn solve(grid: &Grid1, kernel: impl PairFunction + 'static, t: f64) -> Vec<f64> {
    let mut term = Aggregation::from_kernel(kernel).on(grid).unwrap();
    let u0 = grid.cell_averages(|x| (-x).exp()).unwrap();
    integrate(u0, t, 100, |u| {
        let rates = term.rates(0.0, u, &[]).unwrap();
        rates
            .birth
            .iter()
            .zip(rates.death)
            .map(|(b, d)| b - d)
            .collect()
    })
}

/// Constant frequency: `u = 4/(t+2)^2 exp(-2x/(t+2))`.
#[test]
fn constant_frequency() {
    let t = 2.0;
    let mut errors = Vec::new();
    for ncells in [50, 100, 200] {
        let grid = Grid1::logarithmic(1e-4, 2e2, ncells).unwrap();
        let u = solve(&grid, kernels::constant(1.0), t);
        let n0 = grid
            .moment(&grid.cell_averages(|x| (-x).exp()).unwrap(), 0.0)
            .unwrap();
        assert_close(
            grid.moment(&u, 0.0).unwrap(),
            2.0 * n0 / (2.0 + n0 * t),
            1e-7,
        );

        let s = 2.0 / (t + 2.0);
        let exact = grid.cell_averages(|x| s * s * (-s * x).exp()).unwrap();
        let error = u
            .iter()
            .zip(&exact)
            .map(|(a, b)| (a - b).abs())
            .collect::<Vec<_>>();
        errors.push(grid.moment(&error, 0.0).unwrap());
    }
    // Second order
    assert!(errors[2] < 1e-3, "{errors:?}");
    assert!(
        errors[0] / errors[1] > 3.5 && errors[1] / errors[2] > 3.5,
        "{errors:?}"
    );
}

/// Sum frequency: `M0 = exp(-t)` and `M2 = 2 exp(2t)`.
#[test]
fn sum_frequency() {
    let t = 1.0;
    let grid = Grid1::logarithmic(1e-4, 1e3, 300).unwrap();
    let u0 = grid.cell_averages(|x| (-x).exp()).unwrap();
    let [n0, m1, m2] = [0.0, 1.0, 2.0].map(|k| grid.moment(&u0, k).unwrap());
    let u = solve(&grid, kernels::sum(1.0), t);
    assert_close(grid.moment(&u, 0.0).unwrap(), n0 * (-m1 * t).exp(), 1e-7);
    assert_close(grid.moment(&u, 1.0).unwrap(), m1, 1e-12);
    assert_close(
        grid.moment(&u, 2.0).unwrap(),
        m2 * (2.0 * m1 * t).exp(),
        1e-2,
    );
}

/// Product frequency, before gelation at `t = 1/2`: `M0 = 1 - t/2` and `M2 = 2/(1 - 2t)`.
#[test]
fn product_frequency() {
    let t = 0.25;
    let grid = Grid1::logarithmic(1e-4, 1e4, 400).unwrap();
    let u = solve(&grid, kernels::product(1.0), t);
    assert_close(grid.moment(&u, 0.0).unwrap(), 1.0 - t / 2.0, 1e-3);
    assert_close(grid.moment(&u, 2.0).unwrap(), 2.0 / (1.0 - 2.0 * t), 2e-2);
}

#[test]
fn frequency_is_evaluated_only_if_necessary() {
    let grid = Grid1::linear(0.0, 1.0, 5).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let mut term = Aggregation::new(move |_, _, t, y| {
        counter.fetch_add(1, Ordering::Relaxed);
        t + y[0]
    })
    .on(&grid)
    .unwrap();
    let mut birth = |t, u, y| term.rates(t, &[u; 5], &[y]).unwrap().birth[1];
    let first = birth(1.0, 1.0, 1.0);
    assert_close(birth(1.0, 2.0, 1.0), 4.0 * first, 1e-15);
    assert_eq!(calls.load(Ordering::Relaxed), 15);
    assert_close(birth(1.0, 1.0, 2.0), 1.5 * first, 1e-15);
    assert_close(birth(3.0, 1.0, 1.0), 2.0 * first, 1e-15);
    assert_eq!(calls.load(Ordering::Relaxed), 45);
}

#[test]
fn errors() {
    let grid = Grid1::linear(0.0, 1.0, 5).unwrap();
    let on = |definition: Aggregation| definition.on(&grid);
    assert!(on(Aggregation::new(|_, _, _, _| 1.0).moment(0.0)).is_err());
    let mut term = on(Aggregation::new(|_, _, t, _| 1.0 / t)).unwrap();
    assert!(matches!(
        term.rates(1.0, &[0.0; 4], &[]),
        Err(Error::LengthMismatch { name: "u", .. })
    ));
    assert!(matches!(
        term.rates(0.0, &[0.0; 5], &[]),
        Err(Error::NotFinite { .. })
    ));
    // The term can still be used
    assert!(term.rates(1.0, &[0.0; 5], &[]).is_ok());
}
