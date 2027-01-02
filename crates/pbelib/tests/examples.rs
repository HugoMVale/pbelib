//! The examples agree with the analytical solutions.

#![cfg(feature = "solver")]
#![allow(dead_code)] // The functions `main` are not used

use pbelib::{Grid1, Solution};

#[path = "../examples/aggregation.rs"]
mod aggregation;
#[path = "../examples/breakage.rs"]
mod breakage;
#[path = "../examples/crystallizer.rs"]
mod crystallizer;
#[path = "../examples/two_components.rs"]
mod two_components;

fn check(grid: &Grid1, solution: &Solution, exact: fn(f64, f64) -> f64) {
    for (i, &t) in solution.times().iter().enumerate() {
        let expected = grid.cell_averages(|v| exact(v, t)).unwrap();
        let error: Vec<f64> = solution
            .u(i)
            .iter()
            .zip(&expected)
            .map(|(u, expected)| (u - expected).abs())
            .collect();
        let total = grid.moment(&expected, 1.0).unwrap();
        assert!(grid.moment(&error, 1.0).unwrap() < 5e-3 * total, "t = {t}");
    }
}

#[test]
fn aggregation_is_exact() {
    let (grid, solution) = aggregation::solve().unwrap();
    check(&grid, &solution, aggregation::exact);
}

#[test]
fn breakage_is_exact() {
    let (grid, solution) = breakage::solve().unwrap();
    check(&grid, &solution, breakage::exact);
}

#[test]
fn crystallizer_reaches_the_steady_state() {
    let mut pbe = crystallizer::equation().unwrap();
    let solution = crystallizer::start_up(&mut pbe).unwrap();
    let last = solution.len() - 1;
    let (u, y) = (solution.u(last), solution.y(last));

    // The distribution is (B/G) exp(-L/G), so its third moment is 6 B G^3
    let balance = |s: f64| 1.0 - s - crystallizer::SHAPE * 6.0 * s.powi(6);
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..60 {
        let middle = f64::midpoint(low, high);
        if balance(middle) > 0.0 {
            low = middle;
        } else {
            high = middle;
        }
    }
    let s: f64 = low;
    assert!((y[0] / s - 1.0).abs() < 5e-4);
    let expected = pbe
        .grid()
        .cell_averages(|x| s.powi(2) * (-x / s).exp())
        .unwrap();
    for (u, exact) in u.iter().zip(&expected) {
        assert!((u - exact).abs() < 1e-3 * expected[0]);
    }
    assert!(crystallizer::largest_rate(&mut pbe, u, y).unwrap() < 1e-4);
}

#[test]
fn two_components_mix() {
    let (grid, solution) = two_components::solve([1.0; 3]).unwrap();
    let numbers = solution.moments([0.0, 0.0]).unwrap();
    for (i, number) in numbers.iter().enumerate() {
        let expected = two_components::exact(number / numbers[0]);
        let pure = two_components::pure_fraction(&grid, solution.u(i));
        assert!((pure / expected - 1.0).abs() < 1e-5, "{pure} != {expected}");
    }
    for orders in [[1.0, 0.0], [0.0, 1.0]] {
        let mass = solution.moments(orders).unwrap();
        assert!((mass[3] / mass[0] - 1.0).abs() < 1e-5);
    }
}
