# pbelib

Population balance equations in Rust: aggregation, breakage, growth, sources and flow, with one or two internal
coordinates.

The interface can still change until version 1.0.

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

## Documentation

- [User guide](https://docs.rs/pbelib/latest/pbelib/guide/): grids, terms, closures, and both modes.
- [Gallery](https://hugomvale.github.io/pbelib/gallery/): cases with figures and code.
- [Theory](https://hugomvale.github.io/pbelib/theory.html) and
  [benchmarks](https://hugomvale.github.io/pbelib/benchmarks.html), on the site of the library.
- [Python package](https://hugomvale.github.io/pbelib/python/), with the same functions.

## Features

- `solver` (default): integration in time with `Pbe1::solve`. To use only the right-hand side and the
  Jacobian with another solver, disable the default features; then there are no dependencies.
