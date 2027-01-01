# Implementation plan

This file is the single place where progress is tracked. The design is in [design.md](design.md).

**Current state:** all code and documentation of version 0.1 is merged, and the site is deployed, but nothing is
published yet. The remaining steps of [M9](#m9-release-01) are Hugo's, see [RELEASE.md](RELEASE.md).

## How it works

- One milestone is one branch and one pull request, reviewed by Hugo before the next one starts. M0 is
  the exception: the repository was empty, so it went directly to `main`.
- Boxes are ticked in the same pull request that does the work.
- A milestone is finished only when its **Done when** condition holds and CI is green.
- Changes to the design are made in `design.md` in the same pull request, and listed in the
  [decision log](#decision-log).
- M2, M3 and M4 are independent, but are done one after the other, as Hugo prefers.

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
| M9 Release 0.1 | M8, and M12 to publish | merged, not published |
| M10 Rust documentation | M9 | done |
| M11 Gallery | M10 | done |
| M12 Interactive gallery | M11 | done |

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
- [x] Corrections after the [audit](AUDIT-0.1.0.md), findings 1 to 8 and 10 to 13
- [ ] Hugo: workflow *Release* without *publish*, green for the commit to publish
- [ ] Hugo: first version of the crate published by hand from that commit, then trusted publishing on crates.io
- [ ] Hugo: trusted publishing on PyPI (pending publisher)
- [ ] Hugo: workflow *Release* started with *publish*; it publishes on PyPI and creates the release on GitHub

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
