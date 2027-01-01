//! Cases of the gallery, with the parameters that the reader can change. Parameters are numbers; a
//! choice is given by its index.

use pbelib::function::Invariant;
use pbelib::terms::{Aggregation, Breakage, Daughters, Flow, FlowState, Growth};
use pbelib::{Grid1, Method, Options, Pbe1, Problem, Result, Solution, kernels};

/// Number of intervals of time that are shown.
const FRAMES: u32 = 120;
/// Solute in a crystal of size L is `SHAPE * L^3`.
const SHAPE: f64 = 20.0;

/// Solution of a case.
pub struct Case {
    pub grid: Grid1,
    pub solution: Solution,
    /// See [`Output::exact`](crate::Output::exact).
    pub exact: Vec<f64>,
}

fn times(end: f64) -> Vec<f64> {
    (0..=FRAMES)
        // In this order, the last one is exactly `end`
        .map(|i| end * (f64::from(i) / f64::from(FRAMES)))
        .collect()
}

fn options(method: Method) -> Options {
    Options::default().method(method)
}

/// Cell averages of an analytical solution, for all times.
fn averages(grid: &Grid1, end: f64, exact: impl Fn(f64, f64) -> f64) -> Result<Vec<f64>> {
    let mut all = Vec::new();
    for t in times(end) {
        all.extend(grid.cell_averages(|x| exact(x, t))?);
    }
    Ok(all)
}

/// The number of cells is chosen with a slider, so it is a small positive integer.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn integer(value: f64) -> usize {
    value.round() as usize
}

/// Aggregation with a constant frequency (0), or those of shear flow (1) and the sum (2).
pub fn aggregation(kernel: f64, cells: f64) -> Result<Case> {
    let grid = Grid1::logarithmic(1e-2, 1e5, integer(cells))?;
    let (term, end) = match integer(kernel) {
        0 => (Aggregation::from_kernel(kernels::constant(1.0)), 40.0),
        1 => (Aggregation::from_kernel(kernels::shear(1.0)), 0.8),
        _ => (Aggregation::from_kernel(kernels::sum(1.0)), 3.0),
    };
    let exact = if integer(kernel) == 0 {
        averages(&grid, end, |v, t| {
            let number = 2.0 / (2.0 + t);
            number.powi(2) * (-number * v).exp()
        })?
    } else {
        Vec::new()
    };
    let u0 = grid.cell_averages(|v| (-v).exp())?;
    let mut pbe = Pbe1::builder(grid.clone()).aggregation(term).build()?;
    let problem = Problem::new((0.0, end), u0).times(times(end));
    let solution = pbe.solve(&problem, &options(Method::Tsit45))?;
    Ok(Case {
        grid,
        solution,
        exact,
    })
}

/// Breakage with the frequency `v^exponent`, into random fragments (0), halves (1), or by erosion (2).
pub fn breakage(fragments: f64, exponent: f64) -> Result<Case> {
    let grid = Grid1::logarithmic(1e-4, 20.0, 100)?;
    let daughters = match integer(fragments) {
        0 => Daughters::uniform(),
        1 => Daughters::equal(2),
        _ => Daughters::discrete([(0.01, 1.0), (0.99, 1.0)]),
    };
    // The volume of the particles is about t^(-1/exponent)
    let end = 20_f64.powf(exponent);
    let exact = if integer(fragments) == 0 && (exponent - 1.0).abs() < 1e-9 {
        averages(&grid, end, |v, t| {
            (1.0 + t).powi(2) * (-(1.0 + t) * v).exp()
        })?
    } else {
        Vec::new()
    };
    let u0 = grid.cell_averages(|v| (-v).exp())?;
    let frequency = Invariant(move |v: f64| v.powf(exponent));
    let mut pbe = Pbe1::builder(grid.clone())
        .breakage(Breakage::from_function(frequency, daughters))
        .build()?;
    let problem = Problem::new((0.0, end), u0).times(times(end));
    let solution = pbe.solve(&problem, &options(Method::Bdf))?;
    Ok(Case {
        grid,
        solution,
        exact,
    })
}

/// Aggregation with the frequency 1 and breakage with the frequency `breakage * v`, for particles with a
/// total volume of 1 and the given mean volume.
pub fn equilibrium(breakage: f64, mean: f64) -> Result<Case> {
    let grid = Grid1::logarithmic(1e-3, 300.0, 100)?;
    let density = 2.0 * breakage;
    let exact = grid.cell_averages(|v| density * (-density.sqrt() * v).exp())?;
    let u0 = grid.cell_averages(|v| (-v / mean).exp() / mean.powi(2))?;
    let frequency = Invariant(move |v: f64| breakage * v);
    let mut pbe = Pbe1::builder(grid.clone())
        .aggregation(Aggregation::from_kernel(kernels::constant(1.0)))
        .breakage(Breakage::from_function(frequency, Daughters::uniform()))
        .build()?;
    // The number of particles N follows dN/dt = breakage - N^2/2
    let end = 8.0 / density.sqrt();
    let problem = Problem::new((0.0, end), u0).times(times(end));
    let solution = pbe.solve(&problem, &options(Method::Bdf))?;
    Ok(Case {
        grid,
        solution,
        exact,
    })
}

/// Growth of a rectangle and a narrow peak with the rate 1, by the method of the given order.
pub fn growth(order: f64, cells: f64) -> Result<Case> {
    let grid = Grid1::linear(0.0, 10.0, integer(cells))?;
    let initial = |x: f64| {
        let rectangle = if x > 0.5 && x < 1.5 { 1.0 } else { 0.0 };
        rectangle + (-((x - 2.5) / 0.15).powi(2)).exp()
    };
    let end = 5.0;
    let exact = averages(&grid, end, |x, t| initial(x - t))?;
    let u0 = grid.cell_averages(initial)?;
    let mut pbe = Pbe1::builder(grid.clone())
        .growth(Growth::from_function(Invariant(|_x: f64| 1.0)).order(integer(order)))
        .build()?;
    let problem = Problem::new((0.0, end), u0).times(times(end));
    let solution = pbe.solve(&problem, &options(Method::Tsit45))?;
    Ok(Case {
        grid,
        solution,
        exact,
    })
}

/// Crystals that grow with the rate `S` and nucleate with the rate `S^order`, where `S` is the
/// supersaturation.
fn crystals(order: f64) -> Growth {
    // Solvers try slightly negative values
    Growth::new(|_size, _t, y| y[0]).nucleation(move |_t, y| y[0].max(0.0).powf(order))
}

/// Batch crystallizer. The mass of the seeds is relative to the solute that can crystallize.
pub fn seeded_batch(seeds: f64, order: f64) -> Result<Case> {
    let grid = Grid1::linear(0.0, 1.6, 160)?;
    let mut u0 = grid.cell_averages(|x| (-((x - 0.2) / 0.03).powi(2)).exp())?;
    let factor = seeds / (SHAPE * grid.moment(&u0, 3.0)?);
    for u in &mut u0 {
        *u *= factor;
    }

    let mut pbe = Pbe1::builder(grid.clone())
        .growth(crystals(order))
        .build()?;
    let end = 2.0;
    let moments = grid.clone();
    let problem = Problem::new((0.0, end), u0)
        .times(times(end))
        .y0([1.0])
        .dydt(move |_t, u, y, dydt| {
            let m2 = moments.moment(u, 2.0).unwrap_or(f64::NAN);
            dydt[0] = -3.0 * SHAPE * y[0] * m2;
        });
    let solution = pbe.solve(&problem, &options(Method::Tsit45))?;
    Ok(Case {
        grid,
        solution,
        exact: Vec::new(),
    })
}

/// Continuous crystallizer with the residence time `tau`.
pub fn crystallizer(tau: f64, order: f64) -> Result<Case> {
    let grid = Grid1::linear(0.0, 6.0 * tau, 150)?;
    let s = steady_supersaturation(tau, order);
    let exact = grid.cell_averages(|x| s.powf(order - 1.0) * (-x / (s * tau)).exp())?;

    let mut pbe = Pbe1::builder(grid.clone())
        .growth(crystals(order))
        .flow(Flow::new(move |_t, _y| FlowState::new(tau, 1.0, 1.0)))
        .build()?;
    let end = 20.0 * tau;
    let moments = grid.clone();
    let problem = Problem::new((0.0, end), vec![0.0; grid.ncells()])
        .times(times(end))
        .y0([1.0])
        .dydt(move |_t, u, y, dydt| {
            let m2 = moments.moment(u, 2.0).unwrap_or(f64::NAN);
            dydt[0] = (1.0 - y[0]) / tau - 3.0 * SHAPE * y[0] * m2;
        });
    let solution = pbe.solve(&problem, &options(Method::Tsit45))?;
    Ok(Case {
        grid,
        solution,
        exact,
    })
}

/// The distribution is `(B/G) exp(-L / (G tau))`, so the solute in the crystals is
/// `SHAPE * 6 B G^3 tau^4`. With that in the solution, it is equal to the feed.
fn steady_supersaturation(tau: f64, order: f64) -> f64 {
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..60 {
        let s = f64::midpoint(low, high);
        if s + SHAPE * 6.0 * s.powf(order + 3.0) * tau.powi(4) < 1.0 {
            low = s;
        } else {
            high = s;
        }
    }
    low
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Error at the end, relative to the analytical solution: that of the moment of the given order.
    fn error(case: &Case, order: f64) -> f64 {
        let last = case.solution.u(case.solution.len() - 1);
        let exact = &case.exact[case.exact.len() - last.len()..];
        let difference: Vec<f64> = last.iter().zip(exact).map(|(u, e)| (u - e).abs()).collect();
        case.grid.moment(&difference, order).unwrap() / case.grid.moment(exact, order).unwrap()
    }

    /// Nothing relevant leaves the grid, and the moment stays the same.
    fn check_conservation(case: &Case, order: f64, tolerance: f64) {
        let moments = case.solution.moments(order).unwrap();
        for moment in &moments {
            assert!((moment / moments[0] - 1.0).abs() < tolerance, "{moments:?}");
        }
    }

    #[test]
    fn aggregation_conserves_volume() {
        for kernel in [0.0, 1.0, 2.0] {
            // The tail is too long on coarse grids, and reaches the end of the grid
            for (cells, tolerance) in [(30.0, 2e-2), (60.0, 1e-3), (120.0, 1e-3)] {
                check_conservation(&aggregation(kernel, cells).unwrap(), 1.0, tolerance);
            }
        }
        assert!(error(&aggregation(0.0, 120.0).unwrap(), 1.0) < 1e-2);
    }

    #[test]
    fn breakage_conserves_volume() {
        for fragments in [0.0, 1.0, 2.0] {
            for exponent in [0.5, 1.0, 2.0] {
                check_conservation(&breakage(fragments, exponent).unwrap(), 1.0, 1e-3);
            }
        }
        assert!(error(&breakage(0.0, 1.0).unwrap(), 1.0) < 1e-2);
    }

    #[test]
    fn equilibrium_is_reached() {
        for rate in [0.05, 0.5, 5.0] {
            for mean in [0.1, 1.0, 10.0] {
                let case = equilibrium(rate, mean).unwrap();
                check_conservation(&case, 1.0, 1e-3);
                assert!(error(&case, 1.0) < 1e-2, "{rate} {mean}");
            }
        }
    }

    #[test]
    fn growth_is_better_with_high_order() {
        for cells in [50.0, 200.0, 300.0] {
            let errors = [1.0, 3.0, 5.0].map(|order| {
                let case = growth(order, cells).unwrap();
                // Order 1 smears the peaks, up to the end of the grid
                check_conservation(&case, 0.0, if cells < 100.0 { 2e-2 } else { 1e-3 });
                error(&case, 0.0)
            });
            assert!(errors[0] > errors[1] && errors[1] > errors[2], "{errors:?}");
        }
    }

    #[test]
    fn seeded_batch_conserves_the_solute() {
        for seeds in [0.001, 0.01, 0.2] {
            for order in [1.0, 3.0, 6.0] {
                let case = seeded_batch(seeds, order).unwrap();
                let crystals = case.solution.moments(3.0).unwrap();
                for (i, m3) in crystals.iter().enumerate() {
                    let total = case.solution.y(i)[0] + SHAPE * m3;
                    assert!(
                        (total / (1.0 + seeds) - 1.0).abs() < 5e-3,
                        "{seeds} {order}"
                    );
                }
            }
        }
    }

    #[test]
    fn crystallizer_reaches_the_steady_state() {
        for tau in [0.5, 1.0, 2.0] {
            for order in [1.0, 3.0, 6.0] {
                let case = crystallizer(tau, order).unwrap();
                let s = case.solution.y(case.solution.len() - 1)[0];
                let exact = steady_supersaturation(tau, order);
                let errors = (s / exact - 1.0, error(&case, 0.0));
                assert!(
                    errors.0.abs() < 2e-2 && errors.1 < 5e-2,
                    "{tau} {order} {errors:?}"
                );
            }
        }
    }

    #[test]
    fn wrong_cases_are_errors() {
        assert!(crate::compute("aggregation", &[0.0]).is_err());
        assert!(crate::compute("unknown", &[]).is_err());
    }
}
