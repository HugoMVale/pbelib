// The example needs the solver, so it is not tested without it
#![cfg_attr(
    any(feature = "solver", not(doctest)),
    doc = include_str!("../README.md")
)]
#![forbid(unsafe_code)]
// docs.rs shows which items need a feature
#![cfg_attr(docsrs, feature(doc_cfg))]

mod error;
pub mod function;
mod grid;
mod grid2;
#[cfg(feature = "solver")]
pub mod guide;
pub mod kernels;
mod pbe;
mod quadrature;
mod scalar;
#[cfg(feature = "solver")]
mod solve;
pub mod terms;
mod weno;

pub use error::{Error, Result};
#[cfg(feature = "solver")]
pub use grid::Grid;
pub use grid::Grid1;
pub use grid2::{Axis, Grid2};
pub use pbe::{Pbe1, Pbe1Builder};
#[cfg(feature = "solver")]
pub use solve::{
    EnvironmentFunction, Method, Options, Problem, Solution, Statistics, StopFunction, StopReason,
};

/// Version of the library.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
