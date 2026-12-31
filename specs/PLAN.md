# Implementation plan

This file is the single place where progress is tracked. The design is in [design.md](design.md).

**Current state:** M0 is being finished. Next: M1.

## How it works

- One milestone is one branch and one pull request, reviewed by Hugo before the next one starts. M0 is
  the exception: the repository was empty, so it went directly to `main`.
- Boxes are ticked in the same pull request that does the work.
- A milestone is finished only when its **Done when** condition holds and CI is green.
- Changes to the design are made in `design.md` in the same pull request, and listed in the
  [decision log](#decision-log).
- M2, M3 and M4 touch different files, so they can be done at the same time, in separate worktrees.

| Milestone | Depends on | Status |
|:--|:--|:--|
| M0 Setup | | in progress |
| M1 Foundations | M0 | |
| M2 Aggregation | M1 | |
| M3 Breakage | M1 | |
| M4 Growth | M1 | |
| M5 Embedded mode | M2, M3, M4 | |
| M6 Standalone mode | M5 | |
| M7 Python | M6 | |
| M8 Documentation | M7 | |
| M9 Release 0.1 | M8 | |

The numbers of errors refer to the [table in the design](design.md#errors-found-in-pbepack).

## M0 Setup

- [x] Study pbepack, list its errors, write the design and this plan
- [x] Workspace with the Rust library and the Python bindings
- [x] Rustfmt, Clippy, cargo-deny, Ruff, Pyrefly, pre-push hooks
- [x] CI: lint, tests, coverage, wheels, documentation; Dependabot
- [ ] Hugo: secret `CODECOV_TOKEN`, and GitHub Pages turned on (source: GitHub Actions)

**Done when** an empty crate and an empty wheel pass CI.

## M1 Foundations

- [ ] Pull request in pbepack: use HR-WENO 0.2.0 (`grid%spacing`, tag `v0.2.0`, check `status`)
- [ ] Reference data from pbepack, and the script that generates it
- [ ] Prototype: diffsol with a Python function that raises an exception; confirm or change the solver
- [ ] `Grid1`: linear, bilinear, logarithmic, geometric, and from edges
- [ ] Quadrature over cells, moments, error type
- [ ] Traits for the functions of the user: one value or a whole array at a time, and errors

**Done when** pbepack passes its tests with HR-WENO 0.2.0, the grids match HR-WENO, and the choice of
the solver is confirmed or changed.

## M2 Aggregation

- [ ] Fixed pivot term with binary search, cached matrix and out-of-domain rule
- [ ] Built-in kernels
- [ ] Analytical solutions: constant and sum kernels
- [ ] Comparison with pbepack

**Done when** the moments are conserved to rounding, and errors 3 and 4 have tests.

## M3 Breakage

- [ ] Fixed pivot term with Gauss-Legendre quadrature, normalization, cached matrix, out-of-domain rule
- [ ] Continuous and discrete fragment distributions
- [ ] Analytical solution: linear rate and uniform fragments
- [ ] Comparison with pbepack

**Done when** errors 1, 2, 3 and 12 have tests.

## M4 Growth

- [ ] WENO reconstruction, ported from HR-WENO 0.2.0, with scaled `eps`
- [ ] Upwind fluxes, boundary conditions, nucleation at the lower boundary
- [ ] Comparison with HR-WENO on uniform and non-uniform grids

**Done when** the order is 5 on smooth data, and errors 5, 6 and 7 have tests.

## M5 Embedded mode

- [ ] Source and flow terms
- [ ] `Pbe1`, its builder, and `rhs`
- [ ] `jacobian`

**Done when** the sum of the terms is `rhs`, the Jacobian matches finite differences, and error 8 has a
test.

## M6 Standalone mode

- [ ] `solve` with the stiff and the explicit method, and separate tolerances for `u` and `y`
- [ ] Coupling with `y`
- [ ] Stop condition
- [ ] Solution object, with moments and losses out of the domain

**Done when** the analytical solutions are reproduced, and errors 9, 11 and 13 have tests.

## M7 Python

- [ ] Bindings of grids, terms, built-in kernels and both modes
- [ ] Vectorized functions of the user, and their exceptions
- [ ] Type hints and NumPy-style docstrings

**Done when** the results are those of Rust, and `solve_ivp` and `root` of SciPy work with `rhs`.

## M8 Documentation

- [ ] User guide and theory
- [ ] Examples: aggregation, breakage, crystallizer
- [ ] Benchmarks
- [ ] Deploy the site automatically

**Done when** the examples are tested and the site builds without warnings.

## M9 Release 0.1

- [ ] Independent review of the whole code
- [ ] Release workflow: wheels, crates.io, PyPI; started by hand
- [ ] Hugo: trusted publishing on PyPI and crates.io

**Done when** Hugo approves, and the package is published.

## Decision log

| Date | Decision |
|:--|:--|
| 2026-12-31 | The modes are called *standalone* and *embedded* |
| 2026-12-31 | One internal coordinate now; names leave room for two |
| 2026-12-31 | Publish on crates.io and PyPI, only after explicit approval |
| 2026-12-31 | HR-WENO 0.2.0 is the reference for growth; 0.1.0 has errors on non-uniform grids. pbepack is adapted to it |
| 2026-12-31 | The site is deployed by hand until M8, and the release workflow is written in M9 |
