# Changelog

## Unreleased

- Rust: `Grid2`, a grid for two internal coordinates, and `Aggregation2`, aggregation by the method of
  [Vale and McKenna (2005)](https://doi.org/10.1021/ie050179s).
- Rust: `Breakage2`, breakage with fragments of the same composition, given fragments, or any density.
- Rust: `Growth2`, growth in both coordinates with WENO reconstruction, and nucleation.
- Rust: `Pbe2`, the equation with two internal coordinates: `rhs`, `losses`, a sparse `jacobian`, and `solve`. Sources and
  flows are `Source2` and `Flow2`.
- Rust: kernels for two coordinates, `kernels::total` and `kernels::sticking`.
- Python: the same for two internal coordinates, with `Grid2`, `Pbe2`, `Solution2`, `Losses2`, `Aggregation2`, `Breakage2`,
  `Daughters2`, `Growth2`, `Source2`, `Flow2`, `kernels.total` and `kernels.sticking`. The number density has the shape
  `(n1, n2)`, and `jacobian` and `approximate_jacobian` give sparse matrices of SciPy.
- `Pbe2` can use several threads for aggregation, with the option `threads`. The results do not depend on it.
- Documentation: both guides, the theory, the gallery and the benchmarks include two internal coordinates.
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
