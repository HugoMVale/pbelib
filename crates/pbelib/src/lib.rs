#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod error;
pub mod function;
mod grid;
pub mod kernels;
mod pbe;
mod quadrature;
mod scalar;
#[cfg(feature = "solver")]
mod solve;
pub mod terms;
mod weno;

pub use error::{Error, Result};
pub use grid::Grid1;
pub use pbe::{Pbe1, Pbe1Builder};
#[cfg(feature = "solver")]
pub use solve::{
    EnvironmentFunction, Method, Options, Problem, Solution, Statistics, StopFunction, StopReason,
};

/// Version of the library.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
