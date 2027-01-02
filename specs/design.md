# Design

This file describes what pbelib does and why. The progress is tracked in [PLAN.md](PLAN.md). If the
work departs from the design, this file is updated in the same pull request.

## Scope

- Population balance equations with one or two internal coordinates, and any combination of aggregation,
  breakage, growth, sources, inflow and outflow.
- **Standalone mode**: `pbe.solve(...)` integrates the equations up to a time or condition.
- **Embedded mode**: `pbe.rhs(...)` returns the right-hand side, for any external ODE or nonlinear
  solver.
- Version 0.1 has one internal coordinate, and version 0.2 adds two. The sections up to *Main choices* describe what is
  common and the case of one coordinate; the differences for two are in
  [Two internal coordinates](#two-internal-coordinates).

## Equation

$$
\frac{\partial u}{\partial t} = -\frac{\partial (g u)}{\partial x}
+ \dot u_\mathrm{aggregation} + \dot u_\mathrm{breakage} + s
+ \frac{q_\mathrm{in} u_\mathrm{in} - q_\mathrm{out} u}{V} - \frac{u}{V} \frac{dV}{dt}
$$

where $u(x,t)$ is the number density, and $g$ and $s$ are the rates of growth and of the source. All
functions of the user can depend on the time $t$ and on a vector $y$ of environment variables.

## Repository

```
Cargo.toml                workspace
crates/pbelib/            Rust library, no unsafe code
  src/: grid (with moments), quadrature, scalar, function, error, weno, kernels, pbe,
        solve, solve/{bordered, equations}, sparse, guide (user guide, guide.md),
        terms/{aggregation, breakage, growth, source, flow}
        for two coordinates: grid2, pbe2,
        terms/{aggregation2, breakage2, growth2, source2, flow2, pivots2}
crates/pbelib-python/     PyO3 bindings (module pbelib._core), not on crates.io
crates/pbelib-wasm/       calculations of the interactive gallery, not on crates.io
python/pbelib/            Python API: docstrings, type hints, py.typed
examples/                 Python scripts of the gallery; those for Rust are in crates/pbelib/examples/
benchmarks/               run.py writes the tables of the documentation
docs/                     site: Python guide and API, theory, gallery, benchmarks; build.py
tests/{python,browser}/   specs/{design.md, PLAN.md, RELEASE.md}
```

## Interface

```rust
let grid = Grid1::geometric(0.0, 20.0, 1.03, 200)?;
let mut pbe = Pbe1::builder(grid)
    .aggregation(Aggregation::new(|x, xp, t, y| 1.0))
    .breakage(Breakage::new(|x, t, y| x, Daughters::uniform()))
    .growth(Growth::new(|x, t, y| y[0]))
    .build()?;
pbe.rhs(t, &u, &y, &mut dudt)?;           // embedded
let problem = Problem::new((0.0, 10.0), u0).y0([1.0]).dydt(|t, u, y, dydt| ...);
let sol = pbe.solve(&problem, &Options::default())?; // standalone
```

```python
pbe = pbelib.Pbe1(grid, aggregation=..., breakage=..., growth=..., source=..., flow=...)
sol = pbe.solve((0, 10), u0, y0=y0, dydt=f, t_eval=t)  # standalone
solve_ivp(pbe.rhs, (0, 10), u0, jac=pbe.jacobian, method="BDF")  # embedded
```

## Main choices

- **State**: `u` is the vector of cell averages; `y` is the vector of environment variables (concentrations, temperature, volume).
- **Functions** receive `t` and `y`. In Python they are vectorized: one call with NumPy arrays instead of one call per pair of cells. Common kernels are built in, and need no Python calls. Instead of a function, a number is also accepted.
- **Caching**: the aggregation and breakage matrices depend on `(t, y)` but not on `u`. They are recomputed only if `t` or `y` changes, and never if the function is `Invariant`, i.e. depends only on the internal coordinate.
- **Aggregation**: pairs are assigned to cells by binary search, O(n² log n) instead of O(n³).
- **Out-of-domain rule**, the same for aggregation and breakage: inside the domain, the chosen moment is always conserved. Between the first or last pivot and the limit of the grid, this means that the number is not conserved. Outside, particles are discarded (default) or moved to the nearest cell. The rate of loss can be queried, and `solve` reports the total.
- **Breakage**: continuous fragment distributions, given as `d(x, x')`, `d(x, x', t, y)` or as a function of the volume fraction `z`, and discrete ones such as splitting into two equal halves. Here, volume means the conserved quantity `x^m`.
  - Each point of the quadrature is a fragment that is distributed over two pivots like a new particle in aggregation, so the same code applies the out-of-domain rule. The intervals end at the pivots, and are at most 1/8 of the original particle.
  - The normalization would hide a wrong distribution, so a correction above 5% is an error. In tests with normal distributions, standard deviations down to 2% of the volume were accepted.
  - Fragments of the first cell return to it, so breakage has no effect there, except for losses below the grid.
- **Growth**: upwind fluxes with WENO reconstruction of order 1, 3 or 5 (default). Particles that reach a limit of the grid follow the out-of-domain rule: they leave (default), or stay in the nearest cell.
  - `eps` is 1e-6 times the mean square of the values of each stencil. In a test with two rectangles of heights 1e15 and 1e3, a value based on the maximum of the grid gave oscillations of more than 10 times the height of the small one; with the local value they were below 0.1%.
  - Next to the limits, a function that is constant beyond the grid would reduce the order to 1. For a crystallizer with 200 uniform cells, this gave an error of 5e-3. With only the stencils inside the grid it is 1e-5. Because these stencils alone cannot avoid discontinuities, a TVD limiter is applied in those cells. It uses the density of the nuclei, `B/g`, at the lower limit.
  - Order 5 still has overshoots of 1% to 4% for peaks of only a few cells.
- **Source**: a rate `s(x, t, y)`. Nucleation at the lower limit of the grid is part of growth, as a rate `B(t, y)`.
- **Flow**: one function of `(t, y)` gives the volume and the flow rates, and another one the inlet distribution; `dV/dt = q_in - q_out` by default.
- **Several terms** of the same type are allowed, except flow, and their rates are added. All aggregation and breakage terms must conserve the same moment.
- **Jacobian**: `pbe.jacobian(t, u, y)`, also useful for external solvers. It is exact for all terms.
  - Aggregation, breakage and flow are quadratic or linear in `u`, so their derivatives are simple.
  - Growth uses forward automatic differentiation, with a small number type of our own. The same generic code gives the values and the derivatives. Finite differences would need a step for each cell, which is difficult if `u` is 1e15 in one cell and 0 in the next.
  - The derivatives with respect to `y` depend on functions of the user, so `solve` computes them by finite differences.
  - It costs about 2 to 6 times as much as `rhs`.
- **Solver**: [`diffsol`](https://github.com/martinjrobins/diffsol) (MIT, no C or Fortran by default): BDF for stiff problems and explicit Tsit45. It is behind an optional feature and does not appear in our API, so it can be replaced. Its functions cannot return errors, so we save the error and check it after each step.
  - Tested with a prototype (aggregation with 100 and 300 cells, frequency given by a Python function, BDF, ESDIRK and explicit methods). Exceptions of the Python function reach the caller unchanged, also in the first evaluation; NaN ends with an error; the stop condition works; the mass is conserved to rounding.
  - The explicit method was 6 to 19 times faster than BDF for pure aggregation, which is not stiff. The choice of the method matters, and must be documented.
  - It brings about 100 other crates and needs Rust 1.90.
  - The time of the solver goes from 0 to 1, because `diffsol` has absolute values for the first step and the smallest one. Otherwise, the result would depend on the unit of time. Its absolute limit for the smallest step is not used, because a long integration can begin with very small steps. Instead, a step must advance the time by more than its rounding error.
  - There is no largest step, so short events can be missed. The guides explain how to divide the integration. An option can come later.
  - There is one relative tolerance, and separate absolute tolerances for `u` and `y`. The default for `u` is different for each cell: the density for which the cell has a fraction `rtol/1000` of the initial moments of order 0 to 3. One value for all cells would ignore the large particles, which are few but can have most of the mass.
  - The losses out of the domain are part of the state, with exact derivatives, but do not affect the steps. The balances of the conserved moment, and of the number of particles for growth, are therefore exact to rounding.
  - The derivatives of the environment, and those with respect to `y`, are computed by finite differences.
  - Both methods were compared for 100 cells and `rtol = 1e-6`. Tsit45 was 2 to 15 times faster for aggregation, breakage and growth on usual grids. BDF was needed for growth on a logarithmic grid, and for very fast breakage. BDF is the default, because it always works.
- **Negative rates**: near the end of a reagent, solvers try slightly negative concentrations. Negative frequencies and nucleation rates are taken as 0 instead of an error, which would end the integration. For an `Invariant` function there is no such reason, so they are an error. The same applies to fragment distributions, where negative values below 1e-9 of the largest one are attributed to rounding.
- **Stop condition**: `solve` can stop at a time or when a user function of `(t, u, y)` changes sign. While the function has been 0 since the initial time, it has no sign, and the integration continues. `diffsol` would stop, and does not check the final time in a step with a root, so such roots are avoided instead of ignored. In Python, a Boolean is an error, because it never changes sign.
- **Errors**: `Result` everywhere in Rust, no panics; exceptions in Python, including those raised in the user's own functions. `solve` can be interrupted with Ctrl-C, and other Python threads can run meanwhile.

## Two internal coordinates

The coordinates `x1` and `x2` are two amounts that add up in aggregation, such as the masses of two components, or the
volume and the surface. Without aggregation and breakage, they can also be two sizes, such as the length and the width of
crystals. Each has its own conserved power `x^m`, as in 1D. Mass and composition are not supported as
coordinates; the composition can be computed afterwards from the two masses.

$$
\frac{\partial u}{\partial t} = -\frac{\partial (g_1 u)}{\partial x_1} -\frac{\partial (g_2 u)}{\partial x_2}
+ \dot u_\mathrm{aggregation} + \dot u_\mathrm{breakage} + s
+ \frac{q_\mathrm{in} u_\mathrm{in} - q_\mathrm{out} u}{V} - \frac{u}{V} \frac{dV}{dt}
$$

```rust
let grid = Grid2::new(Grid1::logarithmic(1e-3, 1e4, 40)?, Grid1::logarithmic(1e-2, 1e4, 40)?);
let mut pbe = Pbe2::builder(grid)
    .aggregation(Aggregation2::new(|x1, x2, xp1, xp2, t, y| 1.0))
    .breakage(Breakage2::new(|x1, x2, t, y| x1 + x2, Daughters2::same_composition(Daughters::uniform())))
    .growth(Growth2::new(|x1, x2, t, y| y[0], |x1, x2, t, y| y[0] * x2))
    .build()?;
```

```python
pbe = pbelib.Pbe2(
    grid, aggregation=..., breakage=..., growth=..., source=..., flow=..., threads=1
)
sol = pbe.solve((0, 10), u0, y0=y0, dydt=f, t_eval=t)
```

### Shared code

- **Functions**: one trait, `Function<const N: usize>` with `evaluate(&self, x: [&[f64]; N], t, y, out)`, replaces
  `RateFunction` and `PairFunction`. N is the number of arguments that are coordinates: 1 or 2 in 1D, 2 or 4 in 2D.
- **Solver**: the code of `solve` uses the equation through the private trait `Equation`, and `Solution<G>` is generic over the
  grid. `Solution` without parameter is that of 1D.
- **Growth**: the calculation of the fluxes of one line of cells is the same for 1D and 2D.
- **Names**: the public types for two coordinates have the suffix 2, in both languages. One generic type was rejected,
  because `Aggregation::new(closure)` would be ambiguous in Rust.
- **Notation**: `x1, x2` are coordinates, and `y` stays the environment. A second particle is `xp` in 1D, and `xp1, xp2` in
  2D. The frequency `a(x1, x2, t, y)` of 1D therefore becomes `a(x, xp, t, y)`.

### Grid

- `Grid2` has one `Grid1` for each axis. `u[i, j]` is stored with `x2` running fastest. In Python, it has the shape
  `(n1, n2)`; `rhs` also accepts a flat vector, for SciPy, and returns the shape that it received.
- Pivots are the centers of the cells. Optionally, the first pivot of an axis that starts at 0 is at 0
  (`pivots_at_start`), as in the "Dirac + geometric" mesh of FixedPivot2D. Pure particles then stay exactly pure.
- It computes cell averages, moments of order `(k1, k2)`, marginal distributions, and averages for a distribution of pure
  particles.

### Distribution over the pivots

It is the same for aggregation and breakage.

- **Between pivots**: the extended fixed pivot method of Vale and McKenna (2005, doi:10.1021/ie050179s, eq. 4). Four
  pivots receive the particle, and its number, both amounts and their product are conserved. The weights are products of
  one factor for each axis.
- **Above the last pivots**: one particle `(x1, x2)` becomes `s = max(x1/last1, x2/last2)` particles of the same
  composition, `(x1/s, x2/s)`, which are between pivots. Both amounts are conserved, but not the number, as in 1D.
  FixedPivot2D has a second, fictitious pivot at the limit instead, and loses mass: of a particle (9.5, 3), with the last pivot
  at 8 and the limit at 10, only (2, 0.75) remain.
- **Below the first pivots**, which is only possible in breakage: all fragments of a particle that are below the first pivot
  of the same coordinates are taken together, and replaced by particles with their average composition at this pivot. Both
  amounts are conserved. One by one, a fragment with very little of `x1` would become a few particles with
  much more of `x2` than the original particle.
- **Out of domain**: outside the grid, particles are discarded or moved by the same scaling. If no scaling leads to the
  pivots, the particle is out of the domain too. The losses of both amounts are always the exact difference of the balance.
- **Corner at (0, 0)**, if both axes have a pivot at 0: it has no mass, and many frequencies are infinite there. Particles
  of this cell do not aggregate or break. A fragment that would go partly to it is shared by `(X1, 0)` and `(0, X2)`, which
  conserves both amounts, but not the number.

### Terms

- **Aggregation**: two small tables, one for each axis, give the indices and weights. For each pair of cells only the
  frequency is stored: 10 MB for 40x40 cells, and 400 MB for 100x100. The coordinates are given to the function in
  blocks. Too little memory is an error. Kernels: `total(kernel)` applies any 1D kernel to `x1 + x2`, and `sticking` has the
  probability of eq. 15 of the paper.
- **Breakage**: three definitions of the fragments.
  - `same_composition`: fragments with the composition of the particle, given by any 1D definition that depends on the volume
    fraction. The quadrature is along a line, so it is cheap.
  - `discrete`: a list of `(z1, z2, number)`, which can also split a particle into its pure components.
  - `new`, `invariant`: a density `d(x1, x2, xp1, xp2, t, y)`. It needs about 17 million evaluations for 40x40 cells, and 200 million for 80x80. It cannot
    describe pure particles, so they must not break.
  - The numbers are multiplied by `a + b (z1 - z2)`, with `a` and `b` such that both amounts are exact. As in 1D, a
    correction above 5% is an error.
- **Growth**: one rate for each coordinate, both functions of `(x1, x2, t, y)`. The fluxes of all rows and columns are added in one
  evaluation, without splitting, so `rhs` is exact in time. The rate is averaged over each edge. The order is 5 if `g1`
  depends only on `x1` and `g2` only on `x2`, and otherwise 2 on fine grids (measured in M17). A correction for the variation of the
  rate and the density along an edge restores order 5, but it is not used: for 40 cells per axis it reduces the errors by 0 to
  40%, and it needs a limiter and more elements in the Jacobian. Nuclei enter the corner cell. If the widths of adjacent cells differ by a
  factor of 1.7, and nuclei form a line that is narrower than the cells, order 5 amplifies rounding errors (M18): a symmetric
  problem loses its symmetry, with any time integration. This does not happen for factors up to 1.57, or with order 3.
- **Source and flow**: as in 1D, with 5x5 points for the averages.

### Integration in time

The choices are based on a prototype in Rust (M13; first order growth, constant kernel, `rtol = 1e-6`, one thread). Its times, in
seconds, are below. Those of the final code are in the notes of M18 in the plan, and in `docs/benchmarks.rst`.

| Case | BDF, sparse, 40x40 | Tsit45, 40x40 | BDF, sparse, 80x80 | Tsit45, 80x80 |
|:--|--:|--:|--:|--:|
| Growth and nucleation, logarithmic grid | 0.23 | too stiff | 2.3 | too stiff |
| Breakage | 0.19 | 0.19 | 1.1 | 3.4 |
| Aggregation (98%) | 1.4 | 1.1 | more than 8 | more than 8 |
| Aggregation and breakage | 1.6 | more than 8 | more than 8 | more than 8 |
| All | 4.1 | not run | more than 8 | more than 8 |

- **Dense matrices are not possible**: one factorization takes about 8 s for 40x40 cells, with nalgebra and with faer. For
  2D, BDF uses the sparse LU of `faer`, which is already a dependency of `diffsol`. 1D keeps the dense one.
- **Approximate Jacobian in `solve`**: aggregation would fill the matrix, so only its death rate is included, on the diagonal.
  This does not change the solution, only the convergence of Newton's method. With 20x20 cells, the steps were the
  same as with the exact matrix, within 4%. The Brownian kernel with sizes from 1e-4 to 1e3 converges as well as the constant one (M18).
  However, both amounts are then conserved only within the tolerance (relative error 1e-9 to 1e-8 for `rtol = 1e-6`), and not to
  rounding as with Tsit45. Breakage and growth are exact, so they still conserve to rounding.
- **Growth** keeps its exact derivatives. Those of first order would make the matrix smaller, but the limiter then needs 10 times more steps.
- **Environment and losses**: they give dense rows and columns. A single one made growth 20 times slower for 40x40 cells, and both
  growth and breakage impossible for 80x80. Only the block of `u` is factorized, and the others are solved with its Schur
  complement; then the times are close to those of the table. Tests with strong coupling in both directions have an exact solution.
- **Linear solver**: our own (`solve/bordered.rs`), for the trait of `diffsol-la`. It calls `faer` directly, because the one of `diffsol`
  panics if the matrix is singular or not finite, which happens after an error in a function of the user. It always uses the supernodal
  factorization, which is up to 5 times faster than the automatic choice. `faer` and `diffsol-la` are therefore direct
  dependencies; their versions must be those of `diffsol`.
- **Structure of the matrix**: our own operator gives it to `diffsol`, for 1D and 2D. The default of `diffsol` needs several dense matrices to find it.
  The positions are found by the same code as the values, at the initial time. They do not depend on the values, except for a density of
  the fragments that changes with time, where all smaller cells are included. A fragment outside of this structure only makes the
  Jacobian less accurate.
- **Default absolute tolerance**: as in 1D, from the moments of order 0 to 3 of each coordinate. Mixed moments are not used: if almost all
  particles are pure, a trace of mixed ones would define the tolerance. Moments of a number of particles below the rounding error are ignored.
- **Default**: BDF, as in 1D. For aggregation alone, both methods need about the same time (M18).
- For many cells, almost all the time is spent in the sum over pairs of cells: about 10 ms per evaluation for 40x40, and 120 ms for
  80x80, with one thread. Several threads are an option of `Pbe2`, 1 by default (M20b). The sum is divided into the same parts for any
  number of threads, so the results are the same in every bit. Threads are from the standard library, without new dependencies.
- **`Pbe2::jacobian`**, for other solvers, is exact and in compressed columns. With aggregation, all elements exist.
  `approximate_jacobian` is the one of `solve`, and always sparse. In Python, both are a `scipy.sparse.csc_array`; SciPy is only needed for
  these functions.
- **Python**: `dydt` and `stop` receive `u` with the shape of the grid. The result of `solve` is a `Solution2`, where `u` has the shape
  `(len(t), n1, n2)`.

### Verification

- **Constant kernel**: the two solutions of Gelbard and Seinfeld (1978), eqs. B1 and B10 of the paper, and their moments.
  A replica of the method gave errors of the moment (2, 0) of 13.4%, 7.3% and 4.4% for 30, 40 and 50 cells per axis, and Table 1
  of the paper has 13.1%, 7.2% and 4.3%. The moments must be divided by their initial numerical values.
- **Other kernels**: if the frequency depends on the total mass, the distribution of `x1 + x2` is the solution in 1D.
- **Breakage**: with the composition of the particle, the distribution of `x1 + x2` is the solution in 1D, and the composition does
  not change.
- **Growth**: translation for constant rates, and products of 1D solutions if the rates are separable.
- **Properties**, on random grids: balances with losses, Jacobian against finite differences, exchange of the axes,
  and pure particles that stay pure.

## Tooling

- Rust: edition 2024, a declared minimum version, rustfmt, clippy with warnings as errors, `cargo-deny`, `cargo llvm-cov`.
- Python: at least 3.12, `uv`, maturin (one abi3 wheel per platform), Ruff, Pyrefly, pytest, pre-push hooks, as in `homotopylib`.
- CI: `test.yml` (Rust on Linux, macOS and Windows; Python lowest and highest versions; coverage), `docs.yml` (site on GitHub Pages), `release.yml` (wheels, crates.io, PyPI; started by hand).
- Documentation: each language has a guide in its own style, tested by its own tools. That for Python is on the site (Sphinx, doctest), and that for Rust in rustdoc (`pbelib::guide`, `cargo test`), so docs.rs has it for each version. Theory, gallery and benchmarks are shared; all cases of the gallery have code for Python, and the basic ones also for Rust. The site also has the rustdoc of `main`, below `rust/`.
- Interactive gallery: `pbelib-wasm` has one function per case with one coordinate, and returns the solution for all times. `gallery.js` draws it, so moving in time needs no calculation. A change of a parameter takes 1 to 55 ms, so no Web Worker is needed. Without the module, the pages have the static figures only. The cases with two coordinates always have static figures. The module is built with the site, and is not committed.
- MIT licence, `AGENTS.md`, `CHANGELOG.md`, `CITATION.cff`, Dependabot.

## Errors found in pbepack

The starting point of pbelib was pbepack, an older package in Fortran, with HR-WENO for the growth term. This list
is kept because it explains several choices above.

*Tested* = reproduced with a small Python replica of the algorithm. *Read* = found by reading the code.

| # | Problem | Evidence | Fix |
|:--|:--|:--|:--|
| 1 | Breakage loses mass: particles in the first cell break, but their fragments are dropped (the loop starts at `k = 2`) | Tested: 35% of the mass lost (b = 1, 50 linear cells, t = 5) | Include the first cell |
| 2 | Fragment integrals use one Simpson step per cell, so mass is not conserved if the distribution is steep or `moment = 3` | Tested: errors of 2% to 12% in small cells | Gauss-Legendre quadrature, then normalization to the exact moment |
| 3 | If the grid starts above 0, fragments below it vanish silently | Tested: 63% to 91% of the mass of a parent in the first 3 cells (log grid) | Explicit out-of-domain rule (see Design) |
| 4 | Aggregation: same at the upper end. Particles above the last cell vanish, and those in its upper half keep only part of their mass | Read | Same rule |
| 5 | Growth: the flux at the right boundary is copied from the previous cell edge. With negative growth, particles enter from outside | Tested | Upwind flux at both boundaries, no inflow by default |
| 6 | Growth: the left boundary is always closed. With negative growth, particles pile up in the first cell instead of leaving | Tested | Same; closed boundary as an option |
| 7 | The WENO constant `eps = 1e-6` is absolute, but `u` can have any magnitude | Tested: 18% overshoot if `u` is about 1e-6, none if about 1 | Scale `eps` with the local magnitude of `u` |
| 8 | Flow is never initialized, so its arguments are silently ignored. Machine epsilon is also added to the volume | Read | Connect; error if the volume is not positive |
| 9 | If `y0` is given without `ydotfnc`, the derivative of `y` is uninitialized memory | Read | Constant `y` |
| 10 | `name//"-agg"` is evaluated even if `name` is absent, and the grid is kept as a pointer to an argument that may no longer exist | Read | Not possible in Rust |
| 11 | The derivative of `y` cannot depend on `u`, so mass balances (e.g. supersaturation) cannot be coupled | Read | `dy/dt = f(t, y, u)` |
| 12 | `update_d` does nothing: the fragment distribution is recomputed at every call | Read | Cached matrix |
| 13 | Default absolute tolerance is 1e-15 for both `u` and `y`, whatever their units | Read | Separate tolerances; default for `u` scaled with `u0` |
| 14 | The documentation has the wrong sign for growth, and the wrong WENO order: 2(k-1) instead of 2k-1 | Read | Correct |
| 15 | It uses `grid%scale`, renamed to `spacing` in HR-WENO 0.2.0, so it should no longer compile | Read | Adapt pbepack to HR-WENO 0.2.0 |
| 16 | Growth on non-uniform grids used wrong WENO constants at the left cell boundaries (error of HR-WENO 0.1.0) | HR-WENO changelog | Port HR-WENO 0.2.0, never the old version |

Limitations of the methods that stay, and are documented in `docs/theory.rst`: the fixed pivot method overestimates the tail of the distribution on coarse grids; WENO loses order on irregular grids, and to a smaller extent next to the limits of the grid.

## Verification

- **Analytical solutions**: aggregation with constant and sum kernels; breakage with a linear rate and uniform fragments; constant and linear growth; steady state of a mixed crystallizer (exponential distribution), solved with both modes.
- **Properties**, on random grids and distributions: conservation of the chosen moment, `rhs` of growth proportional to `u`, no particles entering from outside.
- **Convergence**: the error decreases at the expected order when the grid is refined.
- **No stored results**: during the development, the results were also compared with those of pbepack and HR-WENO 0.2.0. These tests were removed once the solutions and properties above covered the same code.
- **Commands**: `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `uv run pytest`, `uv run ruff check .`, `uv run pyrefly check`, and the documentation build.
