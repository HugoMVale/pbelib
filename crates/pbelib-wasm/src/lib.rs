//! Calculations of the interactive gallery, called from `docs/_static/gallery.js`.
//!
//! The cases are ordinary Rust functions, in the module [`cases`]. Here, they are only converted for
//! JavaScript.

mod cases;

use pbelib::{Error, Result};
use wasm_bindgen::prelude::*;

/// Result of a case, for all times.
#[wasm_bindgen]
pub struct Output {
    times: Vec<f64>,
    edges: Vec<f64>,
    u: Vec<f64>,
    y: Vec<f64>,
    exact: Vec<f64>,
}

#[wasm_bindgen]
impl Output {
    /// Times of the solution.
    #[must_use]
    #[wasm_bindgen(getter)]
    pub fn times(&self) -> Vec<f64> {
        self.times.clone()
    }

    /// Edges of the cells of the grid.
    #[must_use]
    #[wasm_bindgen(getter)]
    pub fn edges(&self) -> Vec<f64> {
        self.edges.clone()
    }

    /// Cell averages of the number density, for one time after the other.
    #[must_use]
    #[wasm_bindgen(getter)]
    pub fn u(&self) -> Vec<f64> {
        self.u.clone()
    }

    /// Environment variable for each time; empty if there is none.
    #[must_use]
    #[wasm_bindgen(getter)]
    pub fn y(&self) -> Vec<f64> {
        self.y.clone()
    }

    /// Analytical solution as cell averages: for all times like `u`, for one time if it is the final
    /// state, or empty if it is not known.
    #[must_use]
    #[wasm_bindgen(getter)]
    pub fn exact(&self) -> Vec<f64> {
        self.exact.clone()
    }
}

/// Compute a case of the gallery.
///
/// # Errors
///
/// If there is no such case, or if it cannot be computed with these parameters.
#[wasm_bindgen]
pub fn run(case: &str, parameters: &[f64]) -> std::result::Result<Output, String> {
    compute(case, parameters).map_err(|error| error.to_string())
}

fn compute(case: &str, parameters: &[f64]) -> Result<Output> {
    let case = match (case, parameters) {
        ("aggregation", &[kernel, cells]) => cases::aggregation(kernel, cells),
        ("breakage", &[fragments, exponent]) => cases::breakage(fragments, exponent),
        ("equilibrium", &[breakage, mean]) => cases::equilibrium(breakage, mean),
        ("growth", &[order, cells]) => cases::growth(order, cells),
        ("seeded_batch", &[seeds, order]) => cases::seeded_batch(seeds, order),
        ("crystallizer", &[tau, order]) => cases::crystallizer(tau, order),
        _ => {
            let reason = format!("no case `{case}` with {} parameters", parameters.len());
            return Err(Error::Function(reason.into()));
        }
    }?;
    let solution = &case.solution;
    let all = 0..solution.len();
    Ok(Output {
        times: solution.times().to_vec(),
        edges: case.grid.edges().to_vec(),
        u: all.clone().flat_map(|i| solution.u(i).to_vec()).collect(),
        y: all.flat_map(|i| solution.y(i).to_vec()).collect(),
        exact: case.exact,
    })
}
