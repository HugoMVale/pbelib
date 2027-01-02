# Changelog

## Unreleased

- Rust: `Grid2`, a grid for two internal coordinates. The equation follows.
- Rust, breaking: one trait `Function<N>` replaces `RateFunction` (`N = 1`) and `PairFunction` (`N = 2`). The values of
  the internal coordinate are given to `evaluate` as an array of slices.
- Rust, breaking: `Solution` is generic over the grid. `Solution` without parameters is still that of `Pbe1`.
- Python, breaking: the arguments of the functions in `kernels` are called `x` and `xp`, not `x1` and `x2`.

## 0.1.0

First version.

- Population balance equations with one internal coordinate: aggregation, breakage, growth, nucleation,
  sources, inflow and outflow.
- Standalone mode (`solve`), with variables of the environment and a stop condition; embedded mode
  (`rhs`, `jacobian`) for other solvers.
- Rust library, and Python package with the same functions. Each has its own user guide.
