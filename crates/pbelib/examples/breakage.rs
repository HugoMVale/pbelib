//! Breakage into two random fragments, compared with the analytical solution.
//!
//! Run with `cargo run --release --example breakage`.

use pbelib::function::Invariant;
use pbelib::terms::{Breakage, Daughters};
use pbelib::{Grid1, Options, Pbe1, Problem, Result, Solution};

/// Solution for a frequency equal to the volume, and uniform fragments.
pub(crate) fn exact(v: f64, t: f64) -> f64 {
    (1.0 + t).powi(2) * (-(1.0 + t) * v).exp()
}

/// Define and solve the equation.
pub(crate) fn solve() -> Result<(Grid1, Solution)> {
    // The fragments are small, so the grid is logarithmic
    let grid = Grid1::logarithmic(1e-4, 50.0, 100)?;
    let u0 = grid.cell_averages(|v| (-v).exp())?;
    // Large particles break faster. The frequency does not depend on time
    let frequency = Invariant(|v: f64| v);
    let mut pbe = Pbe1::builder(grid.clone())
        .breakage(Breakage::from_function(frequency, Daughters::uniform()))
        .build()?;

    let problem = Problem::new((0.0, 20.0), u0).times([0.0, 3.0, 20.0]);
    Ok((grid, pbe.solve(&problem, &Options::default())?))
}

fn main() -> Result<()> {
    let (grid, solution) = solve()?;
    for (i, &t) in solution.times().iter().enumerate() {
        println!("t = {t}\n{:>10} {:>12} {:>12}", "volume", "pbelib", "exact");
        for (v, u) in grid.centers().iter().zip(solution.u(i)).step_by(10) {
            println!("{v:10.2e} {u:12.4e} {:12.4e}", exact(*v, t));
        }
        println!();
    }
    println!("number of particles: {:.4?}", solution.moments(0.0)?);
    println!("total volume:        {:.4?}", solution.moments(1.0)?);
    Ok(())
}
