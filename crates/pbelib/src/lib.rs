#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

mod error;
pub mod function;
mod grid;
pub mod kernels;
mod pbe;
mod quadrature;
mod scalar;
pub mod terms;
mod weno;

pub use error::{Error, Result};
pub use grid::Grid1;
pub use pbe::{Pbe1, Pbe1Builder};

/// Version of the library.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
