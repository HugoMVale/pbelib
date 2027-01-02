//! Tests of breakage with two internal coordinates: conservation laws and analytical solutions.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{Random, assert_close, integrate};
use pbelib::function::Invariant;
use pbelib::terms::{Breakage2, Daughters, Daughters2, OutOfDomain, Rates2};
use pbelib::{Axis, Error, Grid1, Grid2};

/// Two fragments with random and independent volumes of both components, for any conserved moments.
fn random_scission(moments: [f64; 2]) -> Daughters2 {
    let [m1, m2] = moments;
    let density = |m: f64, x: f64, xp: f64| m * x.powf(m - 1.0) / xp.powf(m);
    Daughters2::invariant(move |x1, x2, xp1, xp2| 2.0 * density(m1, x1, xp1) * density(m2, x2, xp2))
}

/// All types of fragments. The last one is a density.
fn all_daughters(moments: [f64; 2]) -> [Daughters2; 7] {
    [
        Daughters2::same_composition(Daughters::uniform()),
        Daughters2::same_composition(Daughters::self_similar(|z| 1.5 / z.sqrt())),
        Daughters2::same_composition(Daughters::equal(2)),
        Daughters2::discrete([(0.1, 0.4, 1.0), (0.9, 0.6, 1.0)]),
        Daughters2::discrete([(0.01, 0.05, 10.0), (0.9, 0.5, 1.0)]),
        Daughters2::discrete([(1.0, 0.0, 1.0), (0.0, 0.5, 2.0)]),
        random_scission(moments),
    ]
}

/// Both conserved moments, for any grid, moments, fragments and distribution.
#[test]
fn conservation() {
    let mut random = Random(1);
    for case in 0..12 {
        let at_start = [case % 2 == 0, case % 4 < 2];
        let xmin = at_start.map(|at_start| if at_start || case % 3 == 0 { 0.0 } else { 1.0 });
        let grid = Grid2::new(random.grid(xmin[0], 12), random.grid(xmin[1], 9))
            .pivots_at_start(at_start)
            .unwrap();
        let u = random.distribution(grid.ncells());
        for moments in [[1.0, 1.0], [3.0, 1.0 / 3.0], [1.8, 2.0]] {
            for rule in [OutOfDomain::Discard, OutOfDomain::Move] {
                for daughters in all_daughters(moments) {
                    let name = format!("{daughters:?}, {moments:?}, {xmin:?}, {at_start:?}");
                    // The density is infinite at 0 if a moment is below 1, so its integrals are not accurate
                    if name.starts_with("Function") && moments[1] < 0.5 {
                        continue;
                    }
                    // A density cannot describe the fragments of pure particles
                    let pure = f64::from(!name.starts_with("Function"));
                    let frequency = move |x1: f64, x2: f64| {
                        if x1 * x2 == 0.0 { pure } else { 1.0 + x1 + x2 }
                    };
                    let mut term = Breakage2::from_function(Invariant(frequency), daughters)
                        .moments(moments)
                        .out_of_domain(rule)
                        .on(&grid)
                        .expect(&name);
                    let rates = term.rates(0.0, &u, &[]).unwrap();
                    assert!(rates.birth.iter().all(|birth| *birth >= 0.0));
                    for axis in 0..2 {
                        let mut orders = [0.0; 2];
                        orders[axis] = moments[axis];
                        let birth = grid.moment(rates.birth, orders).unwrap();
                        let death = grid.moment(rates.death, orders).unwrap();
                        assert!(rates.loss[axis] >= 0.0);
                        assert_close(birth + rates.loss[axis], death, 1e-13);
                        // Pivots at 0 can represent all fragments
                        if at_start == [true, true] {
                            assert_eq!(rates.loss[axis], 0.0, "{name}");
                        }
                        // All fragments have the composition of a pivot, so some particles can represent them
                        if rule == OutOfDomain::Move && name.starts_with("Same") {
                            assert!(rates.loss[axis] <= 1e-13 * death, "{name}");
                        }
                    }
                }
            }
        }
    }
}

/// Number of fragments and product of the volumes, if all fragments are between pivots.
#[test]
fn number_of_fragments() {
    let axis = Grid1::geometric(0.0, 10.0, 1.2, 30).unwrap();
    let grid = Grid2::new(axis.clone(), axis);
    let mut u = vec![0.0; 900];
    u[28 * 30 + 27] = 1.0;
    for moments in [[1.0, 1.0], [3.0, 2.0]] {
        for (daughters, number, product) in [
            (
                Daughters2::same_composition(Daughters::equal(3)),
                3.0,
                1.0 / 3.0,
            ),
            (
                Daughters2::discrete([(0.1, 0.4, 1.0), (0.9, 0.6, 1.0)]),
                2.0,
                0.58,
            ),
            (
                Daughters2::discrete([(0.2, 0.3, 2.0), (0.6, 0.4, 1.0)]),
                3.0,
                0.36,
            ),
        ] {
            let mut term = Breakage2::new(|_, _, _, _| 1.0, daughters)
                .moments(moments)
                .on(&grid)
                .unwrap();
            let rates = term.rates(0.0, &u, &[]).unwrap();
            for (orders, expected) in [([0.0; 2], number), (moments, product)] {
                let moment = |u| grid.moment(u, orders).unwrap();
                assert_close(moment(rates.birth) / moment(rates.death), expected, 1e-12);
            }
        }
    }
}

/// Fragments below the first pivot are replaced by particles of their average composition.
#[test]
fn fragments_below_the_pivots() {
    // Pivots 1.5, 2.5, 3.5, and a particle (3.5, 2.5)
    let axis = Grid1::linear(1.0, 4.0, 3).unwrap();
    let grid = Grid2::new(axis.clone(), axis);
    let mut u = [0.0; 9];
    u[7] = 1.0;
    let rates = |rule, z: [f64; 2]| {
        let list = [(z[0], z[1], 1.0), (1.0 - z[0], 1.0 - z[1], 1.0)];
        let mut term = Breakage2::new(|_, _, _, _| 1.0, Daughters2::discrete(list))
            .out_of_domain(rule)
            .on(&grid)
            .unwrap();
        let rates = term.rates(0.0, &u, &[]).unwrap();
        (rates.birth.to_vec(), rates.loss)
    };
    // (1.2, 1.25) becomes 0.8 particles (1.5, 1.5625); (2.3, 1.25) becomes 5/6 particles (2.76, 1.5)
    let (birth, loss) = rates(OutOfDomain::Discard, [1.2 / 3.5, 0.5]);
    assert!(loss.iter().all(|loss| loss.abs() < 1e-15));
    let (first, second) = (0.8 * 0.0625, 0.74 * 5.0 / 6.0 + 0.8 * 0.9375);
    assert_close(birth[1], first, 1e-12);
    let second = second - 0.8 * 0.9375;
    assert_close(birth[3], second, 1e-12);
    assert_close(birth[0], 0.8 * 0.9375, 1e-12);
    assert_close(birth[6], 0.26 * 5.0 / 6.0, 1e-12);

    // (0.7, 1.25) is below the grid, and (2.8, 1.25) inside
    let (_, loss) = rates(OutOfDomain::Discard, [0.2, 0.5]);
    assert_close(loss[0], 0.7, 1e-12);
    assert_close(loss[1], 1.25, 1e-12);
    let (birth, loss) = rates(OutOfDomain::Move, [0.2, 0.5]);
    assert_eq!(loss, [0.0, 0.0]);
    assert!(birth.iter().sum::<f64>() > 1.0);
}

/// The fragments of a density below the first pivot do not become much larger than the original particle.
#[test]
fn size_of_small_fragments() {
    let axis = Grid1::logarithmic(1e-3, 1e3, 30).unwrap();
    let grid = Grid2::new(axis.clone(), axis);
    for parent in [1, 5, 10, 20] {
        let mut u = vec![0.0; 900];
        u[parent * 30 + 10] = 1.0;
        let mut term = Breakage2::new(|_, _, _, _| 1.0, random_scission([1.0, 1.0]))
            .on(&grid)
            .unwrap();
        let rates = term.rates(0.0, &u, &[]).unwrap();
        for (cell, birth) in rates.birth.iter().enumerate() {
            assert!(
                *birth == 0.0 || (cell / 30 <= parent + 2 && cell % 30 <= 12),
                "{parent} {cell}"
            );
        }
    }
}

fn net(rates: &Rates2) -> Vec<f64> {
    let pairs = rates.birth.iter().zip(rates.death);
    pairs.map(|(b, d)| b - d).collect()
}

/// Fragments with the same composition, and a frequency equal to the total mass `v`: the distribution of `v` is
/// the solution with one coordinate, and that of the composition does not change. For the initial
/// distribution `exp(-x1 - x2)`:
///
/// ```text
/// u = exp(-v (1 + t)) (v + 2 t (v + 1) + t^2 (v + 2)) / v
/// ```
#[test]
fn same_composition() {
    let t = 1.0;
    let exact =
        |t: f64, v: f64| (-v * (1.0 + t)).exp() * (v + 2.0 * t * (v + 1.0) + t * t * (v + 2.0)) / v;
    let mut errors = vec![];
    for ncells in [20, 40] {
        let axis = Grid1::logarithmic(1e-4, 20.0, ncells).unwrap();
        let grid = Grid2::new(axis.clone(), axis);
        let averages = |t| grid.cell_averages(|x1, x2| exact(t, x1 + x2)).unwrap();
        let daughters = Daughters2::same_composition(Daughters::uniform());
        let mut term = Breakage2::from_function(Invariant(|x1, x2| x1 + x2), daughters)
            .on(&grid)
            .unwrap();
        let u = integrate(averages(0.0), t, 200, |u| {
            net(&term.rates(0.0, u, &[]).unwrap())
        });
        let error: Vec<_> = u
            .iter()
            .zip(averages(t))
            .map(|(a, b)| (a - b).abs())
            .collect();
        errors.push(grid.moment(&error, [0.0, 0.0]).unwrap());
    }
    assert!(
        errors[1] < 0.07 && errors[0] / errors[1] > 3.0,
        "{errors:?}"
    );
}

/// Two fragments with independent amounts and a constant frequency: each moment of order `(k, l)` changes
/// with the rate `2 / ((k + 1) (l + 1)) - 1`.
#[test]
fn independent_amounts() {
    let t = 1.0;
    let mut errors = vec![];
    for ncells in [25, 50] {
        let axis = Grid1::logarithmic(1e-8, 20.0, ncells).unwrap();
        let grid = Grid2::new(axis.clone(), axis);
        let u0 = grid.cell_averages(|x1, x2| (-x1 - x2).exp()).unwrap();
        let mut term = Breakage2::from_function(Invariant(|_, _| 1.0), random_scission([1.0, 1.0]))
            .on(&grid)
            .unwrap();
        let u = integrate(u0.clone(), t, 20, |u| {
            net(&term.rates(0.0, u, &[]).unwrap())
        });
        let ratio = |orders: [f64; 2]| {
            let rate = 2.0 / ((orders[0] + 1.0) * (orders[1] + 1.0)) - 1.0;
            let [before, after] = [&u0, &u].map(|u| grid.moment(u, orders).unwrap());
            after / before / (rate * t).exp()
        };
        // The method conserves these, except for the few fragments below the grid
        for orders in [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]] {
            assert_close(ratio(orders), 1.0, 3e-4);
        }
        errors.push([ratio([2.0, 0.0]) - 1.0, ratio([2.0, 2.0]) - 1.0]);
    }
    for (coarse, fine) in errors[0].iter().zip(errors[1]) {
        assert!(fine.abs() < 0.03 && coarse / fine > 3.5, "{errors:?}");
    }
}

/// The components separate: the result has only pure particles, which do not change.
#[test]
fn separation() {
    let mut random = Random(2);
    let grid = Grid2::new(random.grid(0.0, 12), random.grid(0.0, 9))
        .pivots_at_start([true, true])
        .unwrap();
    let daughters = || Daughters2::discrete([(1.0, 0.0, 1.0), (0.0, 1.0, 1.0)]);
    let mut term = Breakage2::new(|_, _, _, _| 1.0, daughters())
        .on(&grid)
        .unwrap();
    let u = random.distribution(grid.ncells());
    let rates = term.rates(0.0, &u, &[]).unwrap();
    assert_eq!(rates.loss, [0.0, 0.0]);
    for (cell, (birth, death)) in rates.birth.iter().zip(rates.death).enumerate() {
        let pure = cell / 9 == 0 || cell % 9 == 0;
        assert!(pure || *birth == 0.0, "{cell}");
        assert_eq!(*death, if cell == 0 { 0.0 } else { u[cell] });
    }
    // The distribution of each component does not change, except for particles that have none of it
    for axis in [Axis::X1, Axis::X2] {
        let [birth, death] = [rates.birth, rates.death].map(|u| grid.marginal(u, axis).unwrap());
        for (birth, death) in birth.iter().zip(death).skip(1) {
            assert_close(*birth, death, 1e-13);
        }
    }

    // Without pivots at 0, there is no place for pure particles, and the losses show it
    let axis = Grid1::linear(0.0, 3.0, 3).unwrap();
    let grid = Grid2::new(axis.clone(), axis);
    let mut term = Breakage2::new(|_, _, _, _| 1.0, daughters())
        .on(&grid)
        .unwrap();
    let rates = term.rates(0.0, &[1.0; 9], &[]).unwrap();
    assert_eq!(rates.birth, [0.0; 9]);
    assert_close(rates.loss[0], 13.5, 1e-14);
}

/// The fragment distribution is not evaluated at every call, and a change of `y` changes the fragments.
#[test]
fn functions_are_evaluated_only_if_necessary() {
    let axis = |n| Grid1::linear(0.0, 1.0, n).unwrap();
    let grid = Grid2::new(axis(4), axis(3));
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    // Density (c + 1) z^(c - 1) for x1, where the number of fragments is (c + 1) / c, and that for x2 is
    // such that the sum of z2 is 1 too
    let daughters = Daughters2::new(move |x1, x2, xp1, xp2, _, y| {
        counter.fetch_add(1, Ordering::Relaxed);
        let (c, z1, z2) = (y[0], x1 / xp1, x2 / xp2);
        (c + 1.0) * z1.powf(c - 1.0) * z2.powf(c - 1.0) * c / (xp1 * xp2)
    });
    let mut term = Breakage2::new(|_, _, t, _| t, daughters).on(&grid).unwrap();
    let mut birth = |t, u, y| term.rates(t, &[u; 12], &[y]).unwrap().birth[1];
    let first = birth(1.0, 1.0, 1.0);
    let once = calls.load(Ordering::Relaxed);
    assert!(once > 0);
    assert_close(birth(1.0, 2.0, 1.0), 2.0 * first, 1e-14);
    assert_eq!(calls.load(Ordering::Relaxed), once);
    assert!((birth(1.0, 1.0, 2.0) / first - 1.0).abs() > 0.01);
    assert_eq!(calls.load(Ordering::Relaxed), 2 * once);
    assert_close(birth(1.0, 1.0, 1.0), first, 1e-14);
}

/// Most frequencies are not defined for particles without mass.
#[test]
fn particles_without_mass_do_not_break() {
    for n in [1, 4] {
        let axis = Grid1::linear(0.0, 4.0, n).unwrap();
        let grid = Grid2::new(axis.clone(), axis)
            .pivots_at_start([true, true])
            .unwrap();
        let daughters = Daughters2::same_composition(Daughters::equal(2));
        let mut term = Breakage2::from_function(Invariant(|x1, x2| 1.0 / (x1 + x2)), daughters)
            .on(&grid)
            .unwrap();
        let rates = term.rates(0.0, &vec![1.0; n * n], &[]).unwrap();
        assert_eq!((rates.birth[0], rates.death[0]), (0.0, 0.0));
        assert!(rates.death[1..].iter().all(|death| *death > 0.0));
    }
}

#[test]
fn errors() {
    let axis = Grid1::linear(0.0, 1.0, 4).unwrap();
    let grid = Grid2::new(axis.clone(), axis);
    let breakage = |daughters| Breakage2::new(|_, _, t, _| 1.0 / t, daughters);
    for daughters in [
        Daughters2::discrete([]),
        Daughters2::discrete([(1.0, 1.0, 1.0)]),
        Daughters2::discrete([(0.5, 0.5, 1.0)]),
        Daughters2::discrete([(0.5, 0.4, 2.0)]),
        Daughters2::discrete([(0.5, 0.5, 2.0), (0.0, 0.0, 1.0)]),
        Daughters2::discrete([(-0.5, 0.5, 1.0), (1.0, 0.5, 1.0), (0.5, 0.0, 1.0)]),
        Daughters2::discrete([(f64::NAN, 0.5, 2.0)]),
        Daughters2::same_composition(Daughters::equal(1)),
        Daughters2::same_composition(Daughters::self_similar(|_| 1.0)),
        Daughters2::same_composition(Daughters::self_similar(|z| 2.0 + 40.0 * (z - 2.0 / 3.0))),
        Daughters2::same_composition(Daughters::invariant(|_, xp| 2.0 / xp)),
    ] {
        let name = format!("{daughters:?}");
        assert!(breakage(daughters).on(&grid).is_err(), "{name}");
    }
    let daughters = || Daughters2::same_composition(Daughters::uniform());
    assert!(
        breakage(daughters())
            .moments([1.0, -1.0])
            .on(&grid)
            .is_err()
    );

    let mut term = breakage(daughters()).on(&grid).unwrap();
    assert!(matches!(
        term.rates(1.0, &[0.0; 4], &[]),
        Err(Error::LengthMismatch { name: "u", .. })
    ));
    assert!(matches!(
        term.rates(0.0, &[0.0; 16], &[]),
        Err(Error::NotFinite { .. })
    ));
    assert!(term.rates(1.0, &[0.0; 16], &[]).is_ok());
}

/// Densities that are wrong are errors, but only for particles that break.
#[test]
fn wrong_densities() {
    let axis = Grid1::linear(0.0, 1.0, 4).unwrap();
    let grid = Grid2::new(axis.clone(), axis);
    let error = |daughters| {
        let breakage = Breakage2::from_function(Invariant(|_, _| 1.0), daughters);
        breakage.on(&grid).unwrap_err().to_string()
    };
    // Right only for the first coordinate
    let wrong = || Daughters2::invariant(|_, x2, xp1, xp2| 2.0 * 2.0 * x2 / (xp1 * xp2 * xp2));
    assert!(error(wrong()).contains("times its volumes"));
    assert!(error(Daughters2::invariant(|_, _, _, _| f64::NAN)).contains("NaN"));
    let negative = |x1: f64, xp1: f64| (2.0 + 40.0 * (x1 / xp1 - 2.0 / 3.0)) / xp1;
    let negative = Daughters2::invariant(move |x1, _, xp1, xp2| negative(x1, xp1) / xp2);
    assert!(error(negative).contains("negative"));

    // It is not known yet if the particles break
    let mut term = Breakage2::new(|_, _, _, y| y[0], wrong())
        .on(&grid)
        .unwrap();
    assert!(term.rates(0.0, &[1.0; 16], &[1.0]).is_err());
    assert!(term.rates(0.0, &[1.0; 16], &[0.0]).is_ok());

    // Pure particles
    let grid = grid.pivots_at_start([true, true]).unwrap();
    let on = |frequency: fn(f64, f64) -> f64| {
        Breakage2::from_function(Invariant(frequency), random_scission([1.0, 1.0])).on(&grid)
    };
    assert!(on(|_, _| 1.0).unwrap_err().to_string().contains("pure"));
    assert!(on(|x1, x2| x1 * x2).is_ok());
}
