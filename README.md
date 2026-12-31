# pbelib

[![Test](https://github.com/HugoMVale/pbelib/actions/workflows/test.yml/badge.svg)](https://github.com/HugoMVale/pbelib/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/HugoMVale/pbelib/graph/badge.svg)](https://codecov.io/gh/HugoMVale/pbelib)

Population balance equations in Rust, with Python bindings.

> **Status:** in development, not ready for use. The [plan](specs/PLAN.md) shows the progress.

pbelib will solve equations with one internal coordinate (e.g. particle volume or diameter) and any
combination of aggregation, breakage, growth, sources, inflow and outflow. It can be used in two
modes:

- **Standalone**: pbelib integrates the equations, from an initial distribution to a given time or
  condition.
- **Embedded**: pbelib only computes the right-hand side of the equations, for the ODE or nonlinear
  solver of your choice.

## Methods

- Aggregation and breakage: fixed pivot method of
  [Kumar & Ramkrishna (1996)](https://doi.org/10.1016/0009-2509%2896%2988489-2).
- Growth: finite volumes with WENO reconstruction, as in
  [HR-WENO](https://github.com/HugoMVale/HR-WENO).

The library is the successor of [pbepack](https://github.com/HugoMVale/pbepack), written in Fortran.
The [design](specs/design.md) lists the errors of pbepack that are corrected here.

## License

MIT
