# Changelog

## 0.2.0

Population balance equations with two internal coordinates, such as the masses of two components, or the length and the
width of crystals. Results with one coordinate do not change.

New, in Rust and Python:

- `Grid2` and `Pbe2`, with both modes, `solve` and `rhs`. The Jacobian is sparse: `jacobian` is exact, and
  `approximate_jacobian` is for implicit solvers. In Python, both need SciPy.
- `Aggregation2`, by the method of [Vale and McKenna (2005)](https://doi.org/10.1021/ie050179s). It conserves the amounts of both
  components, and pure particles can stay exactly pure.
- `Breakage2`, with fragments of the same composition, given fragments, or any density, see `Daughters2`.
- `Growth2`, with WENO reconstruction in both coordinates, and nucleation.
- `Source2` and `Flow2`.
- Aggregation frequencies for two coordinates: `kernels.total` and `kernels.sticking`.
- `Pbe2` can use several threads for aggregation, with the option `threads`. The results do not depend on it.
- The guides, the theory, the gallery and the benchmarks include two coordinates.

Breaking changes in Rust:

- One trait `Function<N>` replaces `RateFunction`, which is now `Function<1>`, and `PairFunction`, now `Function<2>`. The
  method `evaluate` receives the values of the internal coordinate as an array of slices: `x: [&[f64]; N]`.
- `Solution` is generic over the grid. Without parameters, it is still that of `Pbe1`.

Breaking change in Python:

- The arguments of the frequencies in `kernels` are called `x` and `xp`, not `x1` and `x2`. This only matters if they are given by name.

Other changes:

- Python: `Pbe1` has a clear error if its grid is not a `Grid1`.
- Rust: the feature `solver` has the new direct dependencies `faer` and `diffsol-la`. Without it, there are still no dependencies.

## 0.1.0

First version.

- Population balance equations with one internal coordinate: aggregation, breakage, growth, nucleation,
  sources, inflow and outflow.
- Standalone mode (`solve`), with variables of the environment and a stop condition; embedded mode
  (`rhs`, `jacobian`) for other solvers.
- Rust library, and Python package with the same functions. Each has its own user guide.
