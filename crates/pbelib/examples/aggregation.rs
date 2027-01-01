//! Aggregation with a constant frequency, compared with the analytical solution.
//!
//! Run with `cargo run --release --example aggregation`.

use pbelib::terms::Aggregation;
use pbelib::{Grid1, Method, Options, Pbe1, Problem, Result, Solution, kernels};

/// Solution for a constant frequency of 1.
pub(crate) fn exact(v: f64, t: f64) -> f64 {
    let number = 2.0 / (2.0 + t);
    number.powi(2) * (-number * v).exp()
}

/// One particle per unit of volume of the system, with exponentially distributed volumes.
pub(crate) fn solve() -> Result<(Grid1, Solution)> {
    let grid = Grid1::geometric(0.0, 1000.0, 1.1, 100)?;
    let u0 = grid.cell_averages(|v| (-v).exp())?;
    let mut pbe = Pbe1::builder(grid.clone())
        .aggregation(Aggregation::from_kernel(kernels::constant(1.0)))
        .build()?;

    let problem = Problem::new((0.0, 50.0), u0).times([0.0, 5.0, 50.0]);
    // The problem is not stiff, so the explicit method is faster
    let options = Options::default().method(Method::Tsit45);
    Ok((grid, pbe.solve(&problem, &options)?))
}

fn main() -> Result<()> {
    let (grid, solution) = solve()?;
    for (i, &t) in solution.times().iter().enumerate() {
        println!("t = {t}\n{:>10} {:>12} {:>12}", "volume", "pbelib", "exact");
        for (v, u) in grid.centers().iter().zip(solution.u(i)).step_by(10) {
            println!("{v:10.3} {u:12.4e} {:12.4e}", exact(*v, t));
        }
        println!();
    }
    println!("number of particles: {:.4?}", solution.moments(0.0)?);
    println!("total volume:        {:.4?}", solution.moments(1.0)?);
    Ok(())
}
