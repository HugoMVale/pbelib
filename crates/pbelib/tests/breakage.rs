//! Tests of breakage: conservation laws and analytical solutions.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{Random, assert_close, integrate};
use pbelib::function::Invariant;
use pbelib::terms::{Breakage, Daughters, OutOfDomain};
use pbelib::{Error, Grid1};

/// All types of fragments. The function is that of `uniform`, for any conserved moment.
fn all_daughters(moment: f64) -> [Daughters; 6] {
    [
        Daughters::new(move |x, xp, _, _| 2.0 * moment * x.powf(moment - 1.0) / xp.powf(moment)),
        Daughters::uniform(),
        Daughters::self_similar(|z| 12.0 * z * (1.0 - z)),
        Daughters::self_similar(|z| 1.5 / z.sqrt()),
        Daughters::equal(2),
        Daughters::discrete([(0.01, 10.0), (0.9, 1.0)]),
    ]
}

/// Conserved moment, for any grid, moment, fragments and distribution. Includes errors 1, 2 and 3 of
/// pbepack.
#[test]
fn conservation() {
    let mut random = Random(1);
    for case in 0..20 {
        let xmin = if case % 2 == 0 { 0.0 } else { 1.0 };
        let grid = random.grid(xmin, 40);
        let mut u = random.distribution(40);
        u[0] = 1e6;
        for moment in [1.0 / 3.0, 1.0, 1.8, 3.0] {
            for rule in [OutOfDomain::Discard, OutOfDomain::Move] {
                for daughters in all_daughters(moment) {
                    let name = format!("{daughters:?}, moment {moment}, xmin {xmin}");
                    let mut term = Breakage::new(|x, _, _| 1.0 + x, daughters)
                        .moment(moment)
                        .out_of_domain(rule)
                        .on(&grid)
                        .unwrap();
                    let rates = term.rates(0.0, &u, &[]).expect(&name);
                    let birth = grid.moment(rates.birth, moment).unwrap();
                    let death = grid.moment(rates.death, moment).unwrap();
                    assert_close(birth + rates.loss, death, 1e-13);
                    let discarded = xmin > 0.0 && rule == OutOfDomain::Discard;
                    // Discrete fragments can all be inside
                    if !discarded {
                        assert_eq!(rates.loss, 0.0, "{name}");
                    } else if !name.starts_with("Discrete") {
                        assert!(rates.loss > 0.0, "{name}");
                    }
                }
            }
        }
    }
}

/// Number of fragments of a particle, if all are above the first pivot.
#[test]
fn number_of_fragments() {
    let grid = Grid1::geometric(0.0, 10.0, 1.1, 50).unwrap();
    let mut u = vec![0.0; 50];
    u[45] = 1.0;
    for moment in [1.0, 3.0] {
        for (daughters, number) in [
            (Daughters::equal(2), 2.0),
            (Daughters::equal(3), 3.0),
            (Daughters::discrete([(0.2, 2.0), (0.6, 1.0)]), 3.0),
            // No fragments with less than 20% of the volume
            (
                Daughters::self_similar(|z| 2.0 * f64::from(z > 0.2 && z < 0.8) / 0.6),
                2.0,
            ),
        ] {
            let mut term = Breakage::new(|_, _, _| 1.0, daughters)
                .moment(moment)
                .on(&grid)
                .unwrap();
            let rates = term.rates(0.0, &u, &[]).unwrap();
            let ratio =
                grid.moment(rates.birth, 0.0).unwrap() / grid.moment(rates.death, 0.0).unwrap();
            // The jumps of the last distribution are not integrated exactly
            assert_close(ratio, number, 1e-2);
        }
    }
}

/// Error 1 of pbepack: the fragments of the first cell disappeared, and 35% of the mass with them.
#[test]
fn particles_of_the_first_cell() {
    let grid = Grid1::linear(0.0, 10.0, 50).unwrap();
    let mut term = Breakage::new(|_, _, _| 1.0, Daughters::uniform())
        .on(&grid)
        .unwrap();
    let u0 = grid.cell_averages(|x| (-x).exp()).unwrap();
    let mass = grid.moment(&u0, 1.0).unwrap();
    let u = integrate(u0, 5.0, 100, |u| net(&term.rates(0.0, u, &[]).unwrap()));
    assert_close(grid.moment(&u, 1.0).unwrap(), mass, 1e-12);
}

/// Error 3 of pbepack: fragments below the start of the grid disappeared silently.
#[test]
fn fragments_below_the_grid() {
    // Pivots 1.5, 2.5 and 3.5. A particle of 2.5 has 2/2.5 dx fragments between x and x + dx
    let grid = Grid1::linear(1.0, 4.0, 3).unwrap();
    let u = [0.0, 1.0, 0.0];
    let rates = |rule| {
        let mut term = Breakage::new(|_, _, _| 1.0, Daughters::uniform())
            .out_of_domain(rule)
            .on(&grid)
            .unwrap();
        let rates = term.rates(0.0, &u, &[]).unwrap();
        (rates.birth.to_vec(), rates.loss)
    };
    // Mass 0.4 below the grid, 0.5 between its start and the first pivot, and then 0.8 fragments
    // shared by both pivots
    let (birth, loss) = rates(OutOfDomain::Discard);
    assert_close(loss, 0.4, 1e-14);
    assert_close(birth[0], 0.5 / 1.5 + 0.4, 1e-14);
    assert_close(birth[1], 0.4, 1e-14);
    assert_eq!(birth[2], 0.0);

    let (birth, loss) = rates(OutOfDomain::Move);
    assert_eq!(loss, 0.0);
    assert_close(birth[0], 0.9 / 1.5 + 0.4, 1e-14);
}

fn net(rates: &pbelib::terms::Rates) -> Vec<f64> {
    let pairs = rates.birth.iter().zip(rates.death);
    pairs.map(|(b, d)| b - d).collect()
}

/// Mean absolute error for `b = v` and uniform fragments, where `v` is the volume and
/// `u(v, 0) = exp(-v)`: `u = (1+t)^2 exp(-(1+t) v)`. The internal coordinate is `v^(1/m)`.
fn error_of_solution(m: f64, ncells: usize, daughters: Daughters) -> f64 {
    let t = 2.0;
    let grid = Grid1::logarithmic(1e-6_f64.powf(1.0 / m), 40_f64.powf(1.0 / m), ncells).unwrap();
    let exact = |t: f64| {
        let s = 1.0 + t;
        grid.cell_averages(|x| m * x.powf(m - 1.0) * s * s * (-s * x.powf(m)).exp())
            .unwrap()
    };
    let mut term = Breakage::from_function(Invariant(move |x: f64| x.powf(m)), daughters)
        .moment(m)
        .on(&grid)
        .unwrap();
    let u = integrate(exact(0.0), t, 400, |u| {
        net(&term.rates(0.0, u, &[]).unwrap())
    });
    // Number of particles, with second order
    let rtol = 40.0 / (ncells * ncells) as f64;
    assert_close(grid.moment(&u, 0.0).unwrap(), 3.0, rtol);
    let error: Vec<_> = u.iter().zip(exact(t)).map(|(a, b)| (a - b).abs()).collect();
    grid.moment(&error, 0.0).unwrap()
}

#[test]
fn linear_frequency_and_uniform_fragments() {
    for m in [1.0, 3.0] {
        let errors = [50, 100, 200].map(|n| error_of_solution(m, n, Daughters::uniform()));
        // Second order
        assert!(errors[2] < 1e-2, "{errors:?}");
        assert!(
            errors[0] / errors[1] > 3.5 && errors[1] / errors[2] > 3.5,
            "{errors:?}"
        );
        // The same, with a function
        let [function, ..] = all_daughters(m);
        assert_close(error_of_solution(m, 100, function), errors[1], 1e-6);
    }
}

/// Equal fragments and `b = v`: the number of particles increases linearly, `M0 = 1 + t`.
#[test]
fn equal_fragments() {
    let grid = Grid1::logarithmic(1e-4, 40.0, 200).unwrap();
    let mut term = Breakage::from_function(Invariant(|x: f64| x), Daughters::equal(2))
        .on(&grid)
        .unwrap();
    let u0 = grid.cell_averages(|x| (-x).exp()).unwrap();
    let u = integrate(u0, 2.0, 400, |u| net(&term.rates(0.0, u, &[]).unwrap()));
    assert_close(grid.moment(&u, 0.0).unwrap(), 3.0, 1e-3);
}

/// Error 12 of pbepack: the fragment distribution was evaluated at every call.
#[test]
fn functions_are_evaluated_only_if_necessary() {
    let grid = Grid1::linear(0.0, 1.0, 5).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let invariant = Arc::new(AtomicUsize::new(0));
    let invariant_counter = Arc::clone(&invariant);
    let mut term = Breakage::new(
        |_, t, _| t,
        Daughters::new(move |x, xp, _, y| {
            counter.fetch_add(1, Ordering::Relaxed);
            (y[0] + 1.0) * x.powf(y[0] - 1.0) / xp.powf(y[0])
        }),
    )
    .on(&grid)
    .unwrap();
    let mut other = Breakage::new(
        |_, t, _| t,
        Daughters::invariant(move |_, xp| {
            invariant_counter.fetch_add(1, Ordering::Relaxed);
            2.0 / xp
        }),
    )
    .on(&grid)
    .unwrap();

    let mut birth = |t, u, y| term.rates(t, &[u; 5], &[y]).unwrap().birth[1];
    let first = birth(1.0, 1.0, 1.0);
    let once = calls.load(Ordering::Relaxed);
    assert_close(birth(1.0, 2.0, 1.0), 2.0 * first, 1e-14);
    assert_eq!(calls.load(Ordering::Relaxed), once);
    assert!(birth(1.0, 1.0, 2.0) < 0.99 * first);
    assert_eq!(calls.load(Ordering::Relaxed), 2 * once);
    assert_close(birth(1.0, 1.0, 1.0), first, 1e-14);

    for t in [1.0, 2.0, 3.0] {
        let rates = other.rates(t, &[1.0; 5], &[]).unwrap();
        assert_close(rates.birth[1], t * first, 1e-14);
        assert_eq!(invariant.load(Ordering::Relaxed), once);
    }
}

#[test]
fn errors() {
    let grid = Grid1::linear(0.0, 1.0, 5).unwrap();
    let breakage = |daughters| Breakage::new(|_, t, _| 1.0 / t, daughters);
    for daughters in [
        Daughters::equal(0),
        Daughters::equal(1),
        Daughters::discrete([]),
        Daughters::discrete([(0.5, 1.0)]),
        Daughters::discrete([(-0.5, 1.0), (0.75, 2.0)]),
        Daughters::discrete([(f64::NAN, 1.0)]),
        Daughters::self_similar(|_| 1.0),
        Daughters::self_similar(|_| f64::NAN),
    ] {
        let name = format!("{daughters:?}");
        assert!(breakage(daughters).on(&grid).is_err(), "{name}");
    }
    assert!(
        breakage(Daughters::uniform())
            .moment(-1.0)
            .on(&grid)
            .is_err()
    );

    let mut term = breakage(Daughters::uniform()).on(&grid).unwrap();
    assert!(matches!(
        term.rates(1.0, &[0.0; 4], &[]),
        Err(Error::LengthMismatch { name: "u", .. })
    ));
    assert!(matches!(
        term.rates(0.0, &[0.0; 5], &[]),
        Err(Error::NotFinite { .. })
    ));
    assert!(term.rates(1.0, &[0.0; 5], &[]).is_ok());
}

/// Distributions that do not conserve the moment are errors, but only for particles that break.
#[test]
fn wrong_distributions() {
    let grid = Grid1::linear(0.0, 1.0, 5).unwrap();
    let daughters = || Daughters::new(|_, xp, _, _| if xp > 0.4 { 2.0 / xp } else { f64::NAN });
    let mut term = Breakage::new(|_, _, _| 1.0, daughters()).on(&grid).unwrap();
    let error = term.rates(0.0, &[1.0; 5], &[]).unwrap_err();
    assert!(error.to_string().contains("daughters"), "{error}");

    let mut term = Breakage::new(|x, _, _| f64::from(x > 0.4), daughters())
        .on(&grid)
        .unwrap();
    let rates = term.rates(0.0, &[1.0; 5], &[]).unwrap();
    assert!(rates.birth.iter().all(|b| b.is_finite()));

    // Uniform in volume, but the conserved moment is that of a diameter
    let mut term = Breakage::new(|_, _, _| 1.0, Daughters::new(|_, xp, _, _| 2.0 / xp))
        .moment(3.0)
        .on(&grid)
        .unwrap();
    assert!(term.rates(0.0, &[1.0; 5], &[]).is_err());
}

/// Negative distributions, although the volume of the fragments is right.
#[test]
fn negative_distributions() {
    let grid = Grid1::linear(0.0, 1.0, 20).unwrap();
    let density = |z: f64| 2.0 + 40.0 * (z - 2.0 / 3.0);
    let on = |daughters| Breakage::from_function(Invariant(|_| 1.0), daughters).on(&grid);
    for daughters in [
        Daughters::self_similar(density),
        Daughters::invariant(move |x, xp| density(x / xp) / xp),
    ] {
        let error = on(daughters).unwrap_err().to_string();
        assert!(error.contains("negative"), "{error}");
    }

    // Negative values due to rounding are taken as 0
    let rounded = |z: f64| if z < 0.01 { -1e-12 } else { 2.0 };
    for daughters in [
        Daughters::self_similar(rounded),
        Daughters::invariant(move |x, xp| rounded(x / xp) / xp),
    ] {
        let mut term = on(daughters).unwrap();
        let rates = term.rates(0.0, &[1.0; 20], &[]).unwrap();
        assert!(rates.birth.iter().all(|b| *b >= 0.0));
    }

    // Two distributions, mixed according to a concentration that solvers can try below 0
    let mixed = Daughters::new(|x, xp, _, y| {
        let z = x / xp;
        (y[0] * 2.0 + (1.0 - y[0]) * 12.0 * z * (1.0 - z)) / xp
    });
    let mut term = on(mixed).unwrap();
    let birth = |rates: pbelib::terms::Rates| rates.birth.to_vec();
    let expected = birth(term.rates(0.0, &[1.0; 20], &[0.0]).unwrap());
    let actual = birth(term.rates(0.0, &[1.0; 20], &[-1e-3]).unwrap());
    for (a, e) in actual.iter().zip(&expected) {
        assert!(*a >= 0.0);
        assert!((a - e).abs() < 1e-2 * expected[0], "{a} != {e}");
    }
    // The volume without the negative values is wrong
    let wrong = Daughters::new(move |x, xp, _, _| density(x / xp) / xp);
    assert!(on(wrong).unwrap().rates(0.0, &[1.0; 20], &[]).is_err());
}

/// Functions that do not depend on `t` or `y` are checked when the term is prepared.
#[test]
fn invariant_functions_are_checked_early() {
    let grid = Grid1::linear(0.0, 1.0, 5).unwrap();
    let wrong = || Daughters::invariant(|_, xp| if xp > 0.4 { 2.0 / xp } else { 5.0 });
    let on = |breakage: Breakage| breakage.on(&grid);
    assert!(on(Breakage::from_function(Invariant(|_| 1.0), wrong())).is_err());
    // The particles with wrong fragments do not break
    let frequency = Invariant(|x: f64| f64::from(x > 0.4));
    assert!(on(Breakage::from_function(frequency, wrong())).is_ok());
    // It is not known yet if they break
    let mut term = on(Breakage::new(|_, _, y| y[0], wrong())).unwrap();
    assert!(term.rates(0.0, &[1.0; 5], &[1.0]).is_err());
    assert!(term.rates(0.0, &[1.0; 5], &[0.0]).is_ok());
}
