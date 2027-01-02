//! Aggregation of particles with two components, A and B, which are pure at the start.
//!
//! Run with `cargo run --release --example two_components`.

use pbelib::terms::Aggregation2;
use pbelib::{Axis, Grid1, Grid2, Method, Options, Pbe2, Problem, Result, Solution, kernels};

/// Fraction of pure particles for a constant frequency, where `number` is the number of particles relative
/// to that at the start.
pub(crate) fn exact(number: f64) -> f64 {
    2.0 * number / (1.0 + number)
}

/// Fraction of the particles that have only one component.
pub(crate) fn pure_fraction(grid: &Grid2, u: &[f64]) -> f64 {
    let [_, n2] = grid.shape();
    let (mut pure, mut all) = (0.0, 0.0);
    for (k, (u, area)) in u.iter().zip(grid.areas()).enumerate() {
        all += u * area;
        // The first cells of both coordinates
        if k < n2 || k % n2 == 0 {
            pure += u * area;
        }
    }
    pure / all
}

/// Solve the equation with the probabilities that two particles AA, AB and BB stick together.
pub(crate) fn solve(probabilities: [f64; 3]) -> Result<(Grid2, Solution<Grid2>)> {
    // The first cells of both coordinates have their pivots at 0, for pure particles
    let mut edges = vec![0.0];
    edges.extend(Grid1::logarithmic(1e-2, 200.0, 40)?.edges());
    let axis = Grid1::from_edges(edges)?;
    let grid = Grid2::new(axis.clone(), axis).pivots_at_start([true, true])?;

    // At the start, half of the particles are pure A, and the others pure B
    let mut u0 = grid.pure_averages(Axis::X1, |a| 0.5 * (-a).exp())?;
    let pure_b = grid.pure_averages(Axis::X2, |b| 0.5 * (-b).exp())?;
    for (u, b) in u0.iter_mut().zip(pure_b) {
        *u += b;
    }
    // Particles in this cell would have no mass
    u0[0] = 0.0;

    let kernel = kernels::sticking(kernels::total(kernels::constant(1.0)), probabilities);
    let mut pbe = Pbe2::builder(grid.clone())
        .aggregation(Aggregation2::from_kernel(kernel))
        .build()?;
    let problem = Problem::new((0.0, 20.0), u0).times([0.0, 2.0, 6.0, 20.0]);
    let options = Options::default().method(Method::Tsit45);
    Ok((grid, pbe.solve(&problem, &options)?))
}

fn main() -> Result<()> {
    println!("If all collisions stick, the exact fraction of pure particles is");
    for number in [1.0, 0.5, 0.25, 0.1] {
        println!(
            "{:10.4} for {number} of the number of particles",
            exact(number)
        );
    }
    println!();
    for (name, probabilities) in [
        ("All collisions stick", [1.0, 1.0, 1.0]),
        ("A and B attract", [0.1, 1.0, 0.1]),
        ("A and B repel", [1.0, 0.1, 1.0]),
    ] {
        let (grid, solution) = solve(probabilities)?;
        let (numbers, mass) = (solution.moments([0.0, 0.0])?, solution.moments([1.0, 0.0])?);
        println!(
            "{name}\n{:>6} {:>10} {:>10} {:>10}",
            "time", "number", "mass of A", "pure"
        );
        for (i, t) in solution.times().iter().enumerate() {
            let pure = pure_fraction(&grid, solution.u(i));
            println!("{t:6.1} {:10.4} {:10.4} {pure:10.4}", numbers[i], mass[i]);
        }
        println!();
    }
    Ok(())
}
