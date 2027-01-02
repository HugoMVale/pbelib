# Implementation plan

This file is the single place where progress is tracked. The design is in [design.md](design.md).

**Current state:** version 0.1.0 is published. Version 0.2.0, which adds
[two internal coordinates](design.md#two-internal-coordinates) (milestones M13 to M21), is finished and merged, but not published yet.
An audit of the whole project (M22, M23) comes before the publication. Then, Hugo starts the workflow *Release*.

## How it works

- One milestone is one branch and one pull request, reviewed by Hugo before the next one starts. M0 is
  the exception: the repository was empty, so it went directly to `main`.
- Boxes are ticked in the same pull request that does the work.
- A milestone is finished only when its **Done when** condition holds and CI is green.
- Changes to the design are made in `design.md` in the same pull request, and listed in the
  [decision log](#decision-log).
- M2, M3 and M4 are independent, but are done one after the other, as Hugo prefers. The same applies to M17, which
  does not need M15 and M16, and could be done at the same time in another git worktree.
- One milestone is normally one session, which starts with "Do milestone Mxx of `specs/PLAN.md`". If it is too large,
  divide it here (M15a, M15b) instead of leaving it half done.
- Before the pull request, run all checks of `AGENTS.md` and a code review. In the same pull request, add
  *Notes* to the milestone with what the next ones need to know: differences from the design, measured values, open questions.

| Milestone | Depends on | Status |
|:--|:--|:--|
| M0 Setup | | done |
| M1 Foundations | M0 | done |
| M2 Aggregation | M1 | done |
| M3 Breakage | M1 | done |
| M4 Growth | M1 | done |
| M5 Embedded mode | M2, M3, M4 | done |
| M6 Standalone mode | M5 | done |
| M7 Python | M6 | done |
| M8 Documentation | M7 | done |
| M9 Release 0.1 | M8, and M12 to publish | done |
| M10 Rust documentation | M9 | done |
| M11 Gallery | M10 | done |
| M12 Interactive gallery | M11 | done |
| M13 Design for two coordinates | M12 | done |
| M14 Foundations for two coordinates | M13 | done |
| M15 Aggregation in 2D | M14 | done |
| M16 Breakage in 2D | M15 | done |
| M17 Growth in 2D | M14 | done |
| M18 Equation in 2D | M15, M16, M17 | done |
| M19 Python for 2D | M18 | done |
| M20 Documentation for 2D | M19 | done |
| M20b Threads for aggregation in 2D | M20 | done |
| M21 Release 0.2.0 | M20b, and M23 to publish | merged, to be published |
| M22 Audit: corrections | M20b | done |
| M23 Audit: less duplication | M22 | |

The numbers of errors refer to the [table in the design](design.md#errors-found-in-pbepack).

## M0 Setup

- [x] Study pbepack, list its errors, write the design and this plan
- [x] Workspace with the Rust library and the Python bindings
- [x] Rustfmt, Clippy, cargo-deny, Ruff, Pyrefly, pre-push hooks
- [x] CI: lint, tests, coverage, wheels, documentation; Dependabot
- [x] Hugo: GitHub Pages turned on

**Done when** an empty crate and an empty wheel pass CI.

## M1 Foundations

- [x] Pull request in pbepack: use HR-WENO 0.2.0 (`grid%spacing`, tag `v0.2.0`, check `status`)
- [x] Reference data from pbepack, and the script that generates it
- [x] Prototype: diffsol with a Python function that raises an exception; confirm or change the solver
- [x] `Grid1`: linear, bilinear, logarithmic, geometric, and from edges
- [x] Quadrature over cells, moments, error type
- [x] Traits for the functions of the user: one value or a whole array at a time, and errors

**Done when** pbepack passes its tests with HR-WENO 0.2.0, the grids match HR-WENO, and the choice of
the solver is confirmed or changed.

## M2 Aggregation

- [x] Fixed pivot term with binary search, cached matrix and out-of-domain rule
- [x] Built-in kernels
- [x] Analytical solutions: constant, sum and product kernels
- [x] Comparison with pbepack

**Done when** the moments are conserved to rounding, and error 4 has a test.

## M3 Breakage

- [x] Fixed pivot term with Gauss-Legendre quadrature, normalization, cached matrix, out-of-domain rule
- [x] Continuous and discrete fragment distributions
- [x] Analytical solution: linear rate and uniform fragments
- [x] Comparison with pbepack

**Done when** errors 1, 2, 3 and 12 have tests.

## M4 Growth

- [x] WENO reconstruction, ported from HR-WENO 0.2.0, with scaled `eps`
- [x] Upwind fluxes, boundary conditions, nucleation at the lower boundary
- [x] Comparison with HR-WENO on uniform and non-uniform grids

**Done when** the order is 5 on smooth data, and errors 5, 6 and 7 have tests.

## M5 Embedded mode

- [x] Source and flow terms
- [x] `Pbe1`, its builder, and `rhs`
- [x] `jacobian`

**Done when** the sum of the terms is `rhs`, the Jacobian matches finite differences, and error 8 has a
test.

## M6 Standalone mode

- [x] `solve` with the stiff and the explicit method, and separate tolerances for `u` and `y`
- [x] Coupling with `y`
- [x] Stop condition
- [x] Solution object, with moments and losses out of the domain

**Done when** the analytical solutions are reproduced, and errors 9, 11 and 13 have tests.

## M7 Python

- [x] Bindings of grids, terms, built-in kernels and both modes
- [x] Vectorized functions of the user, and their exceptions
- [x] Type hints and NumPy-style docstrings

**Done when** the results are those of Rust, and `solve_ivp` and `root` of SciPy work with `rhs`.

## M8 Documentation

- [x] User guide and theory
- [x] Examples: aggregation, breakage, crystallizer
- [x] Benchmarks
- [x] Deploy the site automatically

**Done when** the examples are tested and the site builds without warnings.

## M9 Release 0.1

- [x] Review of the whole code
- [x] Release workflow: wheels, crates.io, PyPI; started by hand
- [x] Audit of the whole library, and corrections (#15 to #18)
- [x] Hugo: workflow *Release* without *publish*, green for the commit to publish
- [x] Hugo: first version of the crate published by hand from that commit, then trusted publishing on crates.io
- [x] Hugo: trusted publishing on PyPI (pending publisher)
- [x] Hugo: workflow *Release* started with *publish*; it publishes on PyPI and creates the release on GitHub

**Done when** Hugo approves, and the package is published.

## M10 Rust documentation

- [x] Prototype: pbelib with `solver` in WebAssembly, for M12
- [x] User guide for Rust, in rustdoc
- [x] Site for both languages, with the rustdoc of `main`
- [x] One command that builds the site and checks the links between its parts

**Done when** a Rust user can go from the home page to a solved equation without reading Python, and all
code in both guides is tested.

## M11 Gallery

- [x] Pages with figures and code: aggregation, breakage, both together, growth of sharp peaks, seeded batch
  crystallizer, continuous crystallizer
- [x] Index with a drawing of each process
- [x] Rust examples: aggregation, breakage, continuous crystallizer

**Done when** all 6 cases are on the site, and every script and example is tested.

## M12 Interactive gallery

- [x] Crate `pbelib-wasm`, with one function per case; not published
- [x] Interactive figures with parameters, time and a drawing of the particles; static figures as fallback
- [x] Test in a browser, in CI

**Done when** all 6 cases work on the deployed site, and the browser test passes in CI.

## M13 Design for two coordinates

- [x] Design, approved choices and milestones
- [x] Prototype of the solver: dense, sparse and explicit
- [x] Hugo: review of the design

**Done when** Hugo approves the design, including the solver.

## M14 Foundations for two coordinates

Files: `function.rs`, `solve.rs`, `kernels.rs`, all 1D terms, the bindings, `pbelib-wasm`; new `grid2.rs`.

- [x] Benchmarks of 1D before the changes, for the comparison
- [x] `Function<N>` instead of `RateFunction` and `PairFunction`, with `Pointwise` and `Invariant` for N = 1, 2 and 4
- [x] Notation `a(x, xp, t, y)` in the code and documentation of 1D
- [x] Private trait for the equation in `solve.rs`; `Solution` generic over the grid
- [x] `Grid2`: averages, moments, marginal distributions, pure particles, pivots at 0

**Done when** all tests of 1D pass with the same results, and its benchmarks are not slower.

**Notes**

- The results of 1D are the same as those of 0.1.0 in every bit, for `rhs`, `jacobian`, `losses` and `solve` with all terms.
  The times are the same within 2%, or shorter.
- `Grid2` has the pivots of each axis (`pivots`), which M15 needs, and the enumeration `Axis` for functions of one coordinate.
- `Solution<G>` needs the public trait `Grid`, which only our grids can implement, and only exists with the feature `solver`.
  M18 implements it for `Grid2`, with `Losses2`.
- M18: `Equation::add_jacobian` still has a dense matrix as argument, and `System` still gives the product of the Jacobian with a
  vector to `diffsol`. Both have to change for the sparse matrix.
- M18: `Averages` in `terms/mod.rs` is only for 1D. `Grid2::average_points` has what it needs for 2D.

## M15 Aggregation in 2D

Files: `terms/mod.rs` (pivots), `kernels.rs`; new `terms/pivots2.rs`, `terms/aggregation2.rs`, `tests/aggregation2.rs`.

- [x] Distribution over the pivots, with the rules for all limits, the corner and the losses; also used by M16
- [x] `Aggregation2`, with one table for each axis, and the functions evaluated in blocks
- [x] Derivatives: exact, and only the death rate
- [x] Kernels `total` and `sticking`
- [x] Solutions of Gelbard and Seinfeld; kernels of the total mass against 1D; pure particles

**Done when** Table 1 of the paper is reproduced, and both amounts are conserved to rounding on random grids.

**Notes**

- Errors of the moments for case study 1, in %, with 30, 40 and 50 cells per axis: (2, 0) 13.4, 7.3, 4.4 (Table 1: 13.1, 7.2, 4.3);
  (3, 0) 47.1, 23.9, 13.9 (45.6, 23.5, 13.7); (2, 1) 13.4, 7.3, 4.4 (13.3, 7.3, 4.4). The paper does not give the limits of the
  grids. Those of `x1` are from its figures, and those of `x2` are 5 times larger, as the mean mass.
- Time of `rates`: 8 ms for 40x40 cells and 94 ms for 80x80, on a logarithmic grid. With `OutOfDomain::Move` on a linear grid it is 5 to
  6 times longer, because half of the pairs are above the last pivots, and their distribution is not stored.
- M16: `Pivots2::assign` gives the cells and weights of a fragment. It returns `None` for what is lost, also with
  `OutOfDomain::Move`, if no particle of the same composition is between the pivots. Aggregation never has this case.
- M18: `add_jacobian` gives the derivatives to a closure, with two rows after the cells for the losses. `death_derivatives` is the
  approximation for `solve`. Both are marked as not used yet; remove these marks (`expect(dead_code)`).

## M16 Breakage in 2D

Files: `terms/breakage.rs` (shared quadrature); new `terms/breakage2.rs`, `tests/breakage2.rs`.

- [x] `Daughters2` with the three definitions, stored as sparse columns
- [x] Correction for both amounts, and its limit of 5%
- [x] `Breakage2` and its derivatives
- [x] Total mass against the 1D solution; composition; splitting into pure components

**Done when** both amounts are conserved to rounding for the three definitions on random grids.

**Notes**

- Time for 40x40 and 80x80 cells. `rates`: 0.12 and 1.1 ms with the same composition, and 0.9 and 20 ms with a density. Preparation
  with a density: 0.34 and 4 s, and the same at each time if it depends on `t` or `y`.
- A density needs a grid without pure particles that break: its value is not defined for them. If the density is infinite at 0, as for
  `x^(-2/3)`, the quadrature can be wrong by more than 5%, which is an error.
- `Pivots2::assign` is for particles above the first pivots, and `assign_small` for the sum of the fragments below them.
- M18: `add_jacobian` gives the derivatives to a closure, as in `Aggregation2`; they are exact, and sparse unless the fragments are a
  density. M18 also has to check that aggregation and breakage conserve the same moments.

## M17 Growth in 2D

Files: `terms/growth.rs` (shared fluxes of a line); new `terms/growth2.rs`, `tests/growth2.rs`.

- [x] Fluxes of one line of cells, used by 1D and 2D
- [x] `Growth2`, nucleation in the corner cell, limits and losses
- [x] Derivatives
- [x] Measured order for separable and for other rates; is a correction for the edges worth it?

**Done when** the orders are measured and documented, and the results of 1D do not change.

**Notes**

- Errors relative to the number of particles, for a smooth peak. The correction takes into account that the rate and the density both
  vary along an edge.

  | Case | Cells per axis | Error | Order | Error with the correction |
  |:--|--:|--:|--:|--:|
  | Constant rates, uniform grid | 40, 80, 160 | 5.0e-3, 2.3e-4, 8.1e-6 | 4.4, 4.8 | the same |
  | `g1 = x1 x2 / 25`, uniform grid | 40, 80, 160 | 3.2e-3, 3.6e-4, 8.5e-5 | 3.1, 2.1 | 3.0e-3, 1.3e-4, 4.5e-6 |
  | `g1 = x1 x2 / 4`, logarithmic grid | 40, 80 | 6.0e-3, 1.0e-3 | 2.5 | 3.8e-3, 1.8e-4 |

- The correction is not used: for the usual numbers of cells it gains little, the errors of aggregation are much larger, and it needs
  a limiter and more elements in the Jacobian. It can be added later without a change of the interface.
- The results of 1D are the same in every bit, for `rhs` and `jacobian`.
- `Stored<N>` in `terms/mod.rs` now also works for functions of two coordinates.
- M18: the particles that leave the grid are in the first and last edges of `GrowthRates2::fluxes`, where nucleation is not included.
  `add_jacobian` gives their derivatives to a second closure.

## M18 Equation in 2D

Files: `solve.rs`; new `solve/`, `sparse.rs`, `pbe2.rs`, `terms/source2.rs`, `terms/flow2.rs`, `tests/pbe2.rs`, `tests/solve2.rs`. If it is too large:
M18a without `solve`, M18b with `solve`.

- [x] `Source2` and `Flow2`
- [x] `Pbe2`: `rhs`, `losses`, sparse `jacobian`
- [x] `solve`: operator with its own sparsity, sparse LU, Schur complement for the environment and the losses
- [x] Tests of the solver with strong coupling to the environment, and with the Brownian kernel (Newton's method with the
  approximate Jacobian)

**Done when** the exact solutions are reproduced with both modes.

**Notes**

- Times of `solve`, for `rtol = 1e-6`, one thread, and exponential initial distributions. The grid is logarithmic, except where it says
  *equal cells*.

  | Case | BDF, 40x40 | Tsit45, 40x40 | BDF, 80x80 | Tsit45, 80x80 |
  |:--|--:|--:|--:|--:|
  | Aggregation (98%), constant kernel | 2.9 s | 3.2 s | | |
  | Aggregation (98%), Brownian kernel | 2.9 s | 3.5 s | | |
  | Breakage, same composition | 0.17 s | | 1.5 s | |
  | Breakage, invariant density | 3.7 s | too stiff | | |
  | Aggregation and breakage | 1.9 s | | | |
  | Growth and nucleation, equal cells | 0.65 s | 0.12 s | 4.5 s | 0.49 s |
  | Growth of order 1, and nucleation | 0.31 s | | | |
  | Growth of order 3, and nucleation | 7.0 s | | | |
  | Growth of order 5, and nucleation | more than 20 s | too stiff | | |

- M20: growth on logarithmic grids with very small cells needs many steps, because of the limiter. 1D has the same problem (4000 steps for 80
  cells). The guides should recommend a lower order or cells that are not so small.
- M20: a density of the fragments that does not depend on time should be `invariant`, because it is computed again for each time otherwise
  (0.23 s for 40x40 cells).
- M19: `SparseMatrix` has the three arrays of `csc_array`. `Solution<Grid2>::moments` has two orders, and the names of `Losses2` are
  `moments`, `lower` and `upper`, with two values each.
- The results of `solve` in 1D are the same in every bit. 1D also uses our own operator now, so the Jacobian is no longer given by
  products with unit vectors.

## M19 Python for 2D

Files: `crates/pbelib-python/src/`; new `python/pbelib/_grid2.py`, `_terms2.py`, `_pbe2.py`, and tests.

- [x] Bindings, type hints and docstrings of all types
- [x] Shapes `(n1, n2)` and flat vectors; sparse Jacobian

**Done when** the results are those of Rust, and `solve_ivp` of SciPy works with `rhs` and `jacobian`.

**Notes**

- `_solver.py` has what `Pbe1` and `Pbe2` share: conversion of the arguments and results of `solve`, and the pool of native objects.
- The functions `dydt` and `stop` receive `u` with the shape `(n1, n2)`. The functions of the terms receive vectors.
- The coordinates of `marginal` and `pure_averages` are `"x1"` and `"x2"`, because a number could be taken for the axis of NumPy that is
  summed.
- `Solution2` is the solution for `Pbe2`. Rust has `Solution<Grid2>`.
- Giving a kernel or `Daughters` for one coordinate to a term for two is an error that says what to use instead.
- M20: SciPy is still not a dependency. The guide should say that the Jacobians of `Pbe2` need it.
- M20: as in 1D, `rhs` does not allow other Python threads to run meanwhile, but `solve` does.

## M20 Documentation for 2D

- [x] Both guides, and the theory with the limitations
- [x] Gallery: aggregation of two components, and crystals with two sizes; static figures
- [x] Benchmarks for 2D
- [x] Decision of Hugo about threads: an option, before the release (M20b)

**Done when** all examples are tested, and the site builds without warnings.

**Notes**

- Threads: a prototype (not merged) divided the sum over pairs of cells with `std::thread::scope`, without new dependencies. Milliseconds
  per evaluation, on 6 cores:

  | Cells | 1 thread | 2 | 4 | 6 |
  |:--|--:|--:|--:|--:|
  | 20x20 | 0.83 | 0.68 | 0.51 | 0.53 |
  | 40x40 | 14.3 | 7.7 | 4.3 | 3.2 |
  | 60x60 | 29.5 | 17.2 | 10.1 | 7.8 |
  | 80x80 | 142 | 76 | 41 | 31 |

  Proposal: an option of the equation with the number of threads, 1 by default, so that nothing changes for users who already run
  several calculations at the same time. The last digits of the results would depend on the number of threads (M20b avoids this).
- `benchmarks/run.py 2` runs only the part for two coordinates. Before, calls of more than 50 ms always had the same time `t`, so the
  functions were not evaluated again; no published number was affected.
- M21: the guide and `docs/rust.rst` have `version = "0.1"` in the example for `Cargo.toml` (corrected in M21).

## M20b Threads for aggregation in 2D

- [x] `Pbe2Builder::threads`, and `threads` of `Pbe2` in Python; 1 by default
- [x] The results do not depend on the number of threads
- [x] Guides and benchmarks

**Done when** the results are the same in every bit for any number of threads, and aggregation is faster.

**Notes**

- The sum over pairs of cells is always divided into at most 32 parts, which are added in the same order. The threads take the parts one
  after the other, so they have similar work. They are created for each evaluation, and if the system refuses, the others do the work.
- The functions of the user and the Jacobians use one thread.
- With one thread, aggregation is 2 to 6% slower than before the option was added. Parts have at least 4096 pairs of cells, so that small grids are not slower.

## M21 Release 0.2.0

- [x] Review of all code for two coordinates
- [x] Changelog with all breaking changes; version
- [ ] Hugo: workflow *Release*, see [RELEASE.md](RELEASE.md)

**Done when** Hugo approves, and the version is published.

**Notes**

- The results in 1D (`rhs`, `jacobian`, `losses` and `solve` with all terms) are the same in every bit as those of the package 0.1.0 from PyPI.
- About 49,000 random problems in 2D, with random grids, pivots at 0, moments and rules: both amounts or the number of particles are
  conserved to rounding including losses, exchanging the coordinates gives the same result, and the Jacobian is that of finite differences.
  The Jacobian was compared for aggregation and breakage only; that of growth is checked by the tests of M17.

## M22 Audit: corrections

- [x] Review of all code, tests, documentation, examples, benchmarks and CI
- [x] Correct wrong statements and comments
- [x] `Pbe1` in Python has a clear error if its grid is not a `Grid1`
- [x] Remove tests that add no value, and share the helpers of the tests

**Done when** all corrections are merged.

**Notes**

- No errors were found in the numerical methods.
- The test of Ctrl-C never ended if the tests were started in the background by a script, because such processes ignore the signal.

## M23 Audit: less duplication

- [ ] Use `Stored` for all functions that are evaluated at given points, and one type for the nucleation rate
- [ ] One place for the order of the losses, for the names of the kernels, and for small helpers
- [ ] Measure the time of the finite differences of `dydt`

**Done when** the results and the speed are the same as before.

## Decision log

| Date | Decision |
|:--|:--|
| 2026-12-31 | The modes are called *standalone* and *embedded* |
| 2026-12-31 | One internal coordinate now; names leave room for two |
| 2026-12-31 | Publish on crates.io and PyPI, only after explicit approval |
| 2026-12-31 | HR-WENO 0.2.0 is the reference for growth; 0.1.0 has errors on non-uniform grids. pbepack is adapted to it |
| 2026-12-31 | Solver: `diffsol` is confirmed by a prototype (see the design) |
| 2026-12-31 | The minimum Rust version is 1.90, because of the dependencies of `diffsol` |
| 2026-12-31 | Functions of the user are evaluated for whole arrays; `Pointwise` converts a closure for one value |
| 2026-12-31 | Between the last pivot and the end of the grid, aggregation conserves the moment, not the number |
| 2026-12-31 | `Invariant` marks functions that do not depend on `t` or `y`; they are evaluated only once |
| 2026-12-31 | The conserved moment can be fractional |
| 2026-12-31 | The site is deployed by hand until M8, and the release workflow is written in M9 |
| 2026-12-31 | Fragments that do not have the volume of the original particle, within 5%, are an error; smaller differences are corrected |
| 2026-12-31 | Fragments can also be defined by volume fractions (`Daughters::self_similar`, `discrete`), which do not depend on the internal coordinate |
| 2026-12-31 | WENO: `eps` is relative to the mean square of each stencil, not to the largest value of the grid |
| 2026-12-31 | WENO: next to the limits of the grid, only stencils inside the grid are used, with a limiter. HR-WENO extends the function with a constant, which gives order 1 there |
| 2026-12-31 | Growth uses the same out-of-domain rule: particles that reach a limit leave (default) or stay in the nearest cell |
| 2026-12-31 | Nuclei enter the first cell for any growth rate, also zero or negative |
| 2026-12-31 | The Jacobian of growth is computed by forward automatic differentiation, not finite differences, because `u` can have very different magnitudes. No dependency is needed |
| 2026-12-31 | One function gives the volume and all flow rates (`FlowState`); the volume can be one of the variables `y` |
| 2026-12-31 | A `Pbe1` can have several terms of the same type, except flow. Aggregation and breakage must conserve the same moment |
| 2026-12-31 | Fragment distributions that do not depend on `t` or `y` (`Daughters::invariant`) are checked in `build`, if the breakage frequency does not depend on them either |
| 2026-12-31 | The feature `solver` is enabled by default. Without it, the Rust library has no dependencies |
| 2026-12-31 | The solver uses a time from 0 to 1, because `diffsol` has absolute limits for the steps |
| 2026-12-31 | The default absolute tolerance is different for each cell, based on the first four moments |
| 2026-12-31 | The losses are integrated together with `u`, so the balances are exact to rounding |
| 2026-12-31 | Python: the terms are objects that are given to `Pbe1`. Each function can be a number, a vectorized function, or `Invariant(f)` |
| 2026-12-31 | Python: the module `_core` receives only functions that return arrays with the right shape; the checks and their messages are in the package |
| 2026-12-31 | Python: the examples in docstrings are tested |
| 2026-12-31 | The name stays `pbelib`; `pbesol` is a well-known density functional |
| 2026-12-31 | The figures of the documentation are drawn by the scripts in `examples/` when the site is built, and the tests compare the scripts with analytical solutions |
| 2027-01-01 | Negative frequencies and nucleation rates are taken as 0, because solvers try slightly negative concentrations. If the function is invariant, they are an error |
| 2027-01-01 | Python: an equation can be used by several threads, and by the functions given to its own `solve`. Another native object is created if the first is in use |
| 2027-01-01 | The first version of the crate is published by hand, because crates.io requires it. Later ones, and all versions on PyPI, are published by the release workflow |
| 2027-01-01 | The guide for Rust is in rustdoc, not on the site, so that docs.rs has it for each version and `cargo test` runs its examples |
| 2027-01-01 | The gallery is interactive, with pbelib in WebAssembly. Prototype: `diffsol` works without changes, the results are those of the native library to rounding, the module has 136 kB compressed, and typical cases with 100 cells take 2 to 35 ms |
| 2027-01-01 | Version 0.1.0 is published after M12, because docs.rs shows the documentation that is in each version |
| 2027-01-01 | The first version of the crate is published only after the release workflow, without *publish*, is green for the same commit, because a published version cannot be changed |
| 2027-01-01 | Stop condition: a function that has been 0 since the initial time does not stop the integration. Python: a Boolean is an error |
| 2027-01-01 | Negative values of a fragment distribution are an error if it is invariant, and otherwise taken as 0, as for frequencies |
| 2027-01-01 | The smallest step of the solver is relative to the time reached, not to the whole time, so long integrations work |
| 2027-01-01 | No option for the largest step yet; the guides explain how to divide the integration at sudden changes |
| 2027-01-01 | The comparisons with pbepack and HR-WENO, their data and the Fortran program are removed. They were useful during the development; analytical solutions and conservation laws now cover the same code |
| 2027-01-01 | All functions that do not depend on `t` or `y` are evaluated in `build`, so that errors are found early. Before, this was only done for breakage |
| 2027-01-01 | Rust: the functions of `Problem` must be `Send + Sync`, as those of the terms. Adding this after the release would break code of the users |
| 2027-01-02 | Version 0.1.0 is published |
| 2027-01-02 | Two internal coordinates, in version 0.2.0: two amounts that add up. Mass and composition are not coordinates |
| 2027-01-02 | Aggregation in 2D is the method of FixedPivot2D between the pivots. Above the last pivot, particles are scaled with the same composition, so no mass is lost. A pivot at 0 is optional |
| 2027-01-02 | Breakage in 2D has three definitions of fragments: same composition, discrete, and a density |
| 2027-01-02 | Growth in 2D uses WENO along rows and columns, without splitting. The order is 2 if a rate depends on the other coordinate; a correction is added only if the measurements justify it |
| 2027-01-02 | The types for two coordinates have the suffix 2; one trait `Function<N>` is used for all functions |
| 2027-01-02 | 2D: BDF with the sparse LU of `faer`, a Jacobian without the birth by aggregation, and a Schur complement for the environment and the losses. Prototype: dense matrices need 8 s per factorization for 40x40 cells |
| 2027-01-02 | Breakage in 2D: the fragments of a particle below the first pivots are taken together, not one by one, because single ones could become much larger than the original particle |
| 2027-01-02 | Growth in 2D: no correction for the variation along the edges, because the measurements of M17 do not justify it |
| 2027-01-02 | 2D: the exact Jacobian and the approximate one are two functions, `jacobian` and `approximate_jacobian`. The exact one is full with aggregation |
| 2027-01-02 | 2D: our own linear solver calls `faer` directly, which becomes a dependency of the feature `solver`, because the one of `diffsol` panics for matrices that cannot be factorized |
| 2027-01-02 | 2D: with BDF, aggregation conserves both amounts within the tolerance, not to rounding, because its Jacobian is approximate |
| 2027-01-02 | Python for 2D: coordinates are selected by the names "x1" and "x2", not by a number, and the solution has its own class `Solution2` |
| 2027-01-02 | 2D: aggregation can use several threads, 1 by default. The division of the sum is fixed, so the results are the same for any number of threads |
