//! Continuous crystallizer: start-up, until the steady state is reached.
//!
//! Run with `cargo run --release --example crystallizer`.

use pbelib::terms::{Flow, FlowState, Growth};
use pbelib::{Grid1, Options, Pbe1, Problem, Result, Solution};

// All quantities are dimensionless. The only environment variable is the supersaturation
/// Residence time.
const TAU: f64 = 1.0;
/// Supersaturation of the feed.
const FEED: f64 = 1.0;
/// The solute in a crystal of size L is `SHAPE * L^3`.
pub(crate) const SHAPE: f64 = 20.0;

/// Growth rate of the crystals.
fn growth_rate(s: f64) -> f64 {
    s
}

/// Nucleation rate, more sensitive to the supersaturation than growth.
fn nucleation_rate(s: f64) -> f64 {
    s.powi(3)
}

/// Balance of the solute: flow, and consumption by the growth of the crystals.
fn balance(grid: &Grid1, u: &[f64], s: f64) -> Result<f64> {
    let consumption = 3.0 * SHAPE * growth_rate(s) * grid.moment(u, 2.0)?;
    Ok((FEED - s) / TAU - consumption)
}

/// Growth and nucleation of crystals in a tank with inflow and outflow.
pub(crate) fn equation() -> Result<Pbe1> {
    let growth =
        Growth::new(|_size, _t, y| growth_rate(y[0])).nucleation(|_t, y| nucleation_rate(y[0]));
    Pbe1::builder(Grid1::linear(0.0, 12.0, 200)?)
        .growth(growth)
        .flow(Flow::new(|_t, _y| FlowState::new(TAU, 1.0, 1.0)))
        .build()
}

/// Standalone mode: start-up without crystals.
pub(crate) fn start_up(pbe: &mut Pbe1) -> Result<Solution> {
    let grid = pbe.grid().clone();
    let problem = Problem::new((0.0, 30.0), vec![0.0; grid.ncells()])
        .y0([FEED])
        .dydt(move |_t, u, y, dydt| {
            dydt[0] = balance(&grid, u, y[0]).expect("`u` has one value per cell");
        });
    pbe.solve(&problem, &Options::default())
}

/// Embedded mode: largest rate of change of a state, which is 0 in the steady state.
pub(crate) fn largest_rate(pbe: &mut Pbe1, u: &[f64], y: &[f64]) -> Result<f64> {
    let mut dudt = vec![0.0; u.len()];
    pbe.rhs(0.0, u, y, &mut dudt)?;
    let rate = balance(pbe.grid(), u, y[0])?;
    Ok(dudt
        .iter()
        .fold(rate.abs(), |max, rate| max.max(rate.abs())))
}

fn main() -> Result<()> {
    let mut pbe = equation()?;
    let solution = start_up(&mut pbe)?;

    println!("{:>8} {:>16} {:>10}", "time", "supersaturation", "crystals");
    let numbers = solution.moments(0.0)?;
    for i in (0..solution.len()).step_by(20) {
        let (t, s) = (solution.times()[i], solution.y(i)[0]);
        println!("{t:8.3} {s:16.4} {:10.4}", numbers[i]);
    }

    let last = solution.len() - 1;
    let rate = largest_rate(&mut pbe, solution.u(last), solution.y(last))?;
    println!("\nsteady supersaturation: {:.4}", solution.y(last)[0]);
    println!("largest rate of change: {rate:.1e}");
    Ok(())
}
