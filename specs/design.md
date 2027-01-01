# Design

This file describes what pbelib does and why. The progress is tracked in [PLAN.md](PLAN.md). If the
work departs from the design, this file is updated in the same pull request.

pbelib is the successor of [pbepack](https://github.com/HugoMVale/pbepack). It keeps the numerical
methods, corrects the errors listed below, and has a new structure.

## Scope

- Population balance equations with one internal coordinate, and any combination of aggregation,
  breakage, growth, sources, inflow and outflow.
- **Standalone mode**: `pbe.solve(...)` integrates the equations up to a time or condition.
- **Embedded mode**: `pbe.rhs(...)` returns the right-hand side, for any external ODE or nonlinear
  solver.
- Two internal coordinates may come later. The names leave room for them (`Grid1`, `Pbe1`), but there
  are no generic abstractions for them yet.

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
  src/: grid (with moments), quadrature, scalar, function, error, weno, kernels, pbe, solve,
        terms/{aggregation, breakage, growth, source, flow}
crates/pbelib-python/     PyO3 bindings (module pbelib._core), not on crates.io
crates/pbelib-wasm/       calculations of the interactive gallery, not on crates.io
python/pbelib/            Python API: docstrings, type hints, py.typed
scripts/reference/        Fortran program that generates the reference data of the tests
examples/                 Python scripts of the gallery; those for Rust are in crates/pbelib/examples/
benchmarks/               run.py writes the tables of the documentation
docs/                     site: Python guide and API, theory, gallery, benchmarks; build.py
tests/{python,browser}/   specs/{design.md, PLAN.md}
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

- **State**: `u` is the vector of cell averages, as in pbepack; `y` is the vector of environment variables (concentrations, temperature, volume).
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
  - Next to the limits, HR-WENO takes the function to be constant beyond the grid, which reduces the order to 1. For a crystallizer with 200 uniform cells, this gave an error of 5e-3. With only the stencils inside the grid it is 1e-5. Because these stencils alone cannot avoid discontinuities, a TVD limiter is applied in those cells. It uses the density of the nuclei, `B/g`, at the lower limit.
  - Order 5 still has overshoots of 1% to 4% for peaks of only a few cells.
- **Source**: a rate `s(x, t, y)`. Nucleation at the lower limit of the grid is part of growth, as a rate `B(t, y)`.
- **Flow**: one function of `(t, y)` gives the volume and the flow rates, and another one the inlet distribution; `dV/dt = q_in - q_out` by default.
- **Several terms** of the same type are allowed, except flow, and their rates are added. All aggregation and breakage terms must conserve the same moment.
- **Jacobian**: `pbe.jacobian(t, u, y)`, also useful for external solvers. It is exact for all terms.
  - Aggregation, breakage and flow are quadratic or linear in `u`, so their derivatives are simple.
  - Growth uses forward automatic differentiation, with a small number type of our own. The same generic code gives the values and the derivatives. Finite differences would need a step for each cell, which is difficult if `u` is 1e15 in one cell and 0 in the next.
  - The derivatives with respect to `y` depend on functions of the user, so M6 will need finite differences for them.
  - It costs about 4 to 6 times as much as `rhs`.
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

## Tooling

- Rust: edition 2024, a declared minimum version, rustfmt, clippy with warnings as errors, `cargo-deny`, `cargo llvm-cov`.
- Python: at least 3.12, `uv`, maturin (one abi3 wheel per platform), Ruff, Pyrefly, pytest, pre-push hooks, as in `homotopylib`.
- CI: `test.yml` (Rust on Linux, macOS and Windows; Python lowest and highest versions; coverage), `docs.yml` (site on GitHub Pages), `release.yml` (wheels, crates.io, PyPI; started by hand).
- Documentation: each language has a guide in its own style, tested by its own tools. That for Python is on the site (Sphinx, doctest), and that for Rust in rustdoc (`pbelib::guide`, `cargo test`), so docs.rs has it for each version. Theory, gallery and benchmarks are shared; all cases of the gallery have code for Python, and the basic ones also for Rust. The site also has the rustdoc of `main`, below `rust/`.
- Interactive gallery: `pbelib-wasm` has one function per case, and returns the solution for all times. `gallery.js` draws it, so moving in time needs no calculation. A change of a parameter takes 1 to 55 ms, so no Web Worker is needed. Without the module, the pages have the static figures only. The module is built with the site, and is not committed.
- MIT licence, `AGENTS.md`, `CHANGELOG.md`, `CITATION.cff`, Dependabot.

## Errors found in pbepack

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

Limitations of the methods that stay, and will be documented: the fixed pivot method overestimates the tail of the distribution on coarse grids; WENO loses order on irregular grids, and to a smaller extent next to the limits of the grid.

## Verification

- **Analytical solutions**: aggregation with constant and sum kernels; breakage with a linear rate and uniform fragments; constant and linear growth; steady state of a mixed crystallizer (exponential distribution), solved with both modes.
- **Properties**, on random grids and distributions: conservation of the chosen moment, `rhs` of growth proportional to `u`, no particles entering from outside.
- **Convergence**: the error decreases at the expected order when the grid is refined.
- **Comparison with pbepack**: reference data generated once, in the mamba environment `fortran`, with the fixed pbepack and HR-WENO 0.2.0; compared only where pbelib does not correct an error of pbepack. For growth, this means interior cells and the reconstruction of HR-WENO, which is available only in the tests. WENO on non-uniform grids is also compared directly with HR-WENO 0.2.0.
- **Commands**: `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `uv run pytest`, `uv run ruff check .`, `uv run pyrefly check`, and the documentation build.
