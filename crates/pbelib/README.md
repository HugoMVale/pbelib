# pbelib

Population balance equations in Rust: aggregation, breakage, growth, sources and flow.

> **Status:** in development, not ready for use. See the
> [plan](https://github.com/HugoMVale/pbelib/blob/main/specs/PLAN.md).

There are also [Python bindings](https://github.com/HugoMVale/pbelib).

## Features

- `solver` (default): integration in time with `Pbe1::solve`. To use only the right-hand side and the
  Jacobian with another solver, disable the default features; then there are no dependencies.
