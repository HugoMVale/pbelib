# Changelog

## 0.1.0

First version.

- Population balance equations with one internal coordinate: aggregation, breakage, growth, nucleation,
  sources, inflow and outflow.
- Standalone mode (`solve`), with variables of the environment and a stop condition; embedded mode
  (`rhs`, `jacobian`) for other solvers.
- Rust library, and Python package with the same functions. Each has its own user guide.
