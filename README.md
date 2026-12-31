# pbelib

[![Test](https://github.com/HugoMVale/pbelib/actions/workflows/test.yml/badge.svg)](https://github.com/HugoMVale/pbelib/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/HugoMVale/pbelib/graph/badge.svg)](https://codecov.io/gh/HugoMVale/pbelib)

Population balance equations in Rust, with Python bindings. See the
[documentation](https://hugomvale.github.io/pbelib/).

```sh
pip install pbelib   # Python 3.12 or newer
cargo add pbelib     # Rust 1.90 or newer
```

The interface can still change until version 1.0.

pbelib solves equations with one internal coordinate (e.g. particle volume or diameter) and any
combination of aggregation, breakage, growth, sources, inflow and outflow. It can be used in two
modes:

- **Standalone**: pbelib integrates the equations, from an initial distribution to a given time or
  condition.
- **Embedded**: pbelib only computes the right-hand side of the equations, for the ODE or nonlinear
  solver of your choice.

```python
import numpy as np
import pbelib
from scipy.integrate import solve_ivp

grid = pbelib.Grid1.logarithmic(1e-4, 50, 100)
u0 = grid.cell_averages(lambda x: np.exp(-x))
breakage = pbelib.Breakage(lambda x, t, y: x, pbelib.Daughters.uniform())
pbe = pbelib.Pbe1(grid, breakage=breakage)

solution = pbe.solve((0, 2), u0)  # standalone
result = solve_ivp(pbe.rhs, (0, 2), u0, method="BDF", jac=pbe.jacobian)  # embedded
```

The same is possible [in Rust](https://github.com/HugoMVale/pbelib/blob/main/crates/pbelib/README.md).

## Methods

- Aggregation and breakage: fixed pivot method of
  [Kumar & Ramkrishna (1996)](https://doi.org/10.1016/0009-2509%2896%2988489-2).
- Growth: finite volumes with WENO reconstruction, as in
  [HR-WENO](https://github.com/HugoMVale/HR-WENO).

The library is the successor of [pbepack](https://github.com/HugoMVale/pbepack), written in Fortran.
The [design](https://github.com/HugoMVale/pbelib/blob/main/specs/design.md) lists the errors of pbepack that are corrected here.

## License

MIT
