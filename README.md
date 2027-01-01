# pbelib

[![Test](https://github.com/HugoMVale/pbelib/actions/workflows/test.yml/badge.svg)](https://github.com/HugoMVale/pbelib/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/HugoMVale/pbelib/graph/badge.svg)](https://codecov.io/gh/HugoMVale/pbelib)

Population balance equations, for Rust and Python: aggregation, breakage, growth, sources, inflow and
outflow, with one internal coordinate (e.g. particle volume or diameter). The library is written in Rust, and
can be used in two modes:

- **Standalone**: pbelib integrates the equations, from an initial distribution to a given time or
  condition.
- **Embedded**: pbelib only computes the right-hand side of the equations, for the ODE or nonlinear
  solver of your choice.

The interface can still change until version 1.0.

**Documentation:** [site](https://hugomvale.github.io/pbelib/) ·
[Python guide](https://hugomvale.github.io/pbelib/python/guide.html) ·
[Rust guide](https://hugomvale.github.io/pbelib/rust/pbelib/guide/)

## Python

```sh
pip install pbelib   # Python 3.12 or newer
```

```python
import numpy as np
import pbelib
from scipy.integrate import solve_ivp

grid = pbelib.Grid1.logarithmic(1e-4, 100, 100)
u0 = grid.cell_averages(lambda x: np.exp(-x))
pbe = pbelib.Pbe1(
    grid,
    aggregation=pbelib.Aggregation(pbelib.kernels.sum(0.5)),
    breakage=pbelib.Breakage(lambda x, t, y: 0.1 * x, pbelib.Daughters.uniform()),
)

# Standalone: integrate the equation
solution = pbe.solve((0, 1), u0)
numbers = solution.moment(0)

# Embedded: give the right-hand side to another solver
result = solve_ivp(pbe.rhs, (0, 1), u0, method="BDF", jac=pbe.jacobian)
```

## Rust

```sh
cargo add pbelib     # Rust 1.90 or newer
```

```rust
use pbelib::terms::{Aggregation, Breakage, Daughters};
use pbelib::{Grid1, Options, Pbe1, Problem, kernels};

fn main() -> pbelib::Result<()> {
    let grid = Grid1::logarithmic(1e-4, 100.0, 100)?;
    let u0 = grid.cell_averages(|x| (-x).exp())?;
    let mut pbe = Pbe1::builder(grid)
        .aggregation(Aggregation::from_kernel(kernels::sum(0.5)))
        .breakage(Breakage::new(|x, _t, _y| 0.1 * x, Daughters::uniform()))
        .build()?;

    // Standalone: integrate the equation
    let solution = pbe.solve(&Problem::new((0.0, 1.0), u0.clone()), &Options::default())?;
    println!("Number of particles: {:?}", solution.moments(0.0)?);

    // Embedded: compute the right-hand side, for any other solver
    let mut dudt = vec![0.0; u0.len()];
    pbe.rhs(0.0, &u0, &[], &mut dudt)?;
    Ok(())
}
```

## Methods

- Aggregation and breakage: fixed pivot method of
  [Kumar & Ramkrishna (1996)](https://doi.org/10.1016/0009-2509%2896%2988489-2).
- Growth: finite volumes with WENO reconstruction, as in
  [HR-WENO](https://github.com/HugoMVale/HR-WENO).

The library is the successor of [pbepack](https://github.com/HugoMVale/pbepack), written in Fortran.
The [design](https://github.com/HugoMVale/pbelib/blob/main/specs/design.md) lists the errors of pbepack that are corrected here.

## License

MIT
