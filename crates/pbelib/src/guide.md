User guide.

A calculation has three steps: create a [`Grid1`], add terms to a [`Pbe1`], and then either let the library
integrate the equation ([standalone mode](#standalone-mode)) or compute its right-hand side for another solver
([embedded mode](#embedded-mode)).

The equations and the numerical methods are described in the
[theory](https://hugomvale.github.io/pbelib/theory.html), on the site of the library. It also has a
[gallery](https://hugomvale.github.io/pbelib/gallery/) with complete examples.

# Grid and number density

The domain of the internal coordinate `x` (volume, diameter, ...) is divided into cells. Choose the grid according
to the problem:

| Constructor | Use |
|:--|:--|
| [`Grid1::linear`] | Growth. The method is most accurate for cells of equal width |
| [`Grid1::logarithmic`] | Aggregation and breakage, where sizes differ by orders of magnitude |
| [`Grid1::geometric`] | The same, for grids that begin at 0 |
| [`Grid1::bilinear`] | Two linear parts, to have small cells where they are needed |
| [`Grid1::from_edges`] | Any other grid |

The state `u` is a slice with the *average number density* over each cell. [`Grid1::cell_averages`] computes it from
a closure, and [`Grid1::moment`] gives its moments, such as the number of particles (order 0) or, if `x` is a volume,
their total volume (order 1):

```
use pbelib::Grid1;

let grid = Grid1::logarithmic(1e-4, 100.0, 100)?;
let u0 = grid.cell_averages(|x| (-x).exp())?;
assert!((grid.moment(&u0, 0.0)? - 1.0).abs() < 1e-3);
# Ok::<(), pbelib::Error>(())
```

If the initial distribution has discontinuities, use a grid with edges there.

# Terms

The terms are in the module [`terms`](crate::terms). They are given to the builder of the equation:

```
use pbelib::terms::{Aggregation, Breakage, Daughters};
use pbelib::{Grid1, Pbe1, kernels};

let grid = Grid1::logarithmic(1e-4, 100.0, 100)?;
let pbe = Pbe1::builder(grid)
    .aggregation(Aggregation::from_kernel(kernels::sum(0.5)))
    .breakage(Breakage::new(|x, _t, _y| 0.1 * x, Daughters::uniform()))
    .build()?;
# Ok::<(), pbelib::Error>(())
```

The builder takes the grid. It is still available as [`Pbe1::grid`]; clone it if a closure needs it too.

The other terms are [`Growth`] (with nucleation), [`Source`] and [`Flow`]. The methods of the builder can be called
several times, except for the flow; the rates are added.

If `x` is a diameter, call `.moment(3.0)` on aggregation and breakage. This is the order of the moment that these
processes conserve.

## Closures

The frequencies and rates are closures. They receive the internal coordinate, the time `t`, and a slice `y` with the
variables of the environment, such as concentrations or temperature. Use `move` to give them parameters:

```
use pbelib::terms::Growth;

let (rate, order) = (0.2, 1.5);
let growth = Growth::new(move |_x, _t, y| rate * y[0].max(0.0).powf(order));
```

Here, `max` is needed because solvers try slightly negative concentrations when one goes to 0, and a fractional power
of them is NaN. Negative frequencies and nucleation rates are taken as 0 by the library.

The closures must be `Send + Sync + 'static`, so an equation can be moved to another thread. This is also true for those
of [`Problem`].

## Functions that do not depend on time or environment

The library evaluates a closure again each time that `t` or `y` changes. For aggregation, this means every pair of
cells. If the function depends only on the internal coordinate, wrap it in [`Invariant`], and it is evaluated only
once, when the equation is built. The functions of [`kernels`](crate::kernels) already do this.

```
use pbelib::function::Invariant;
use pbelib::terms::{Aggregation, Breakage, Daughters};

let aggregation = Aggregation::from_kernel(Invariant(|x: f64, xp: f64| (x * xp).sqrt()));
let breakage = Breakage::from_function(Invariant(|x: f64| x.powi(2)), Daughters::equal(2));
```

## Functions for whole arrays, and functions that fail

Each term also has a constructor for the trait [`Function<N>`](crate::function::Function), such as
[`Growth::from_function`]. `N` is the number of values of the internal coordinate that the function needs: 1, or 2 for the
aggregation frequency and the distribution of fragments. Implement the trait if

- the function is faster for many values at once, for example because a part does not depend on `x`;
- it can fail. The error reaches the caller as [`Error::Function`].

```
use pbelib::function::Function;
use pbelib::terms::Growth;
use pbelib::{Error, Grid1, Pbe1, Result};

/// Growth rate with a temperature that must be in the range of the correlation.
struct Arrhenius;

impl Function<1> for Arrhenius {
    fn evaluate(&self, _x: [&[f64]; 1], _t: f64, y: &[f64], out: &mut [f64]) -> Result<()> {
        let temperature = y[0];
        if !(273.0..373.0).contains(&temperature) {
            return Err(Error::Function(format!("no data for {temperature} K").into()));
        }
        // Computed once, not once per cell
        out.fill(1e6 * (-5000.0 / temperature).exp());
        Ok(())
    }
}

let grid = Grid1::linear(0.0, 1.0, 50)?;
let mut pbe = Pbe1::builder(grid).growth(Growth::from_function(Arrhenius)).build()?;
let (u, mut dudt) = ([1.0; 50], [0.0; 50]);
assert!(pbe.rhs(0.0, &u, &[300.0], &mut dudt).is_ok());
assert!(matches!(pbe.rhs(0.0, &u, &[500.0], &mut dudt), Err(Error::Function(_))));
# Ok::<(), pbelib::Error>(())
```

## Fragments

[`Daughters`] defines the fragments of breakage. Most constructors use the fraction `z` of the volume of the original
particle, so they do not depend on whether `x` is a volume or a diameter. Alternatively, [`Daughters::invariant`]
takes the number density `d(x, x')` of the fragments `x` of a particle `x'`:

```
use pbelib::terms::Daughters;

let halves = Daughters::equal(2);
let erosion = Daughters::discrete([(0.01, 1.0), (0.99, 1.0)]);
let parabolic = Daughters::self_similar(|z| 12.0 * z * (1.0 - z));
let uniform = Daughters::invariant(|_x, parent| 2.0 / parent);
```

The fragments must have the same total volume as the original particle. A difference of more than 5% is an error,
and so are negative values of a distribution that does not depend on `t` or `y`.

## Particles outside the grid

Aggregation can form particles that are larger than the grid, breakage can form smaller ones, and growth can move
particles through both limits. By default, they leave the domain, and [`Solution::losses`] or [`Pbe1::losses`] report
how much was lost. If it is not negligible, use a larger grid. With [`OutOfDomain::Move`], the particles are kept in
the nearest cell instead.

# Standalone mode

[`Pbe1::solve`] integrates a [`Problem`], with the method and tolerances of [`Options`]. This needs the feature
`solver`, which is enabled by default.

```
use pbelib::terms::Aggregation;
use pbelib::{Grid1, Method, Options, Pbe1, Problem, kernels};

let grid = Grid1::logarithmic(1e-4, 100.0, 100)?;
let u0 = grid.cell_averages(|x| (-x).exp())?;
let mut pbe = Pbe1::builder(grid)
    .aggregation(Aggregation::from_kernel(kernels::constant(1.0)))
    .build()?;

let problem = Problem::new((0.0, 10.0), u0).times([0.0, 1.0, 10.0]);
let options = Options::default().method(Method::Tsit45).rtol(1e-8);
let solution = pbe.solve(&problem, &options)?;

// The number of particles is 2 / (2 + t)
let numbers = solution.moments(0.0)?;
for (t, number) in solution.times().iter().zip(&numbers) {
    assert!((number - 2.0 / (2.0 + t)).abs() < 1e-3);
}
// Less than 0.001% of the volume left the grid
assert!(solution.losses()[2].moment < 1e-5);
# Ok::<(), pbelib::Error>(())
```

Without [`Problem::times`], the solution has all steps of the solver.

## Variables of the environment

Their initial values are given by [`Problem::y0`]. They are constant, unless [`Problem::dydt`] gives their
derivatives, which can depend on `u`. Here, growing particles consume a solute, and the integration stops when half
of it is gone:

```
use pbelib::terms::Growth;
use pbelib::{Grid1, Options, Pbe1, Problem, StopReason};

let grid = Grid1::linear(0.0, 10.0, 100)?;
let u0 = grid.cell_averages(|x| x * (-2.0 * x).exp())?;
let mut pbe = Pbe1::builder(grid.clone())
    .growth(Growth::new(|_x, _t, y| y[0]))
    .build()?;

let problem = Problem::new((0.0, 10.0), u0)
    .y0([1.0])
    .dydt(move |_t, u, y, dydt| {
        dydt[0] = -y[0] * grid.moment(u, 0.0).expect("`u` has one value per cell");
    })
    .stop_when(|_t, _u, y| y[0] - 0.5);
let solution = pbe.solve(&problem, &Options::default())?;

assert_eq!(solution.stop_reason(), StopReason::Condition);
let last = solution.len() - 1;
assert!((solution.y(last)[0] - 0.5).abs() < 1e-3);
# Ok::<(), pbelib::Error>(())
```

The closure of [`Problem::stop_when`] must return a number that changes sign, such as `t - 5.0`. It can be 0 at the
beginning. As long as it stays 0, the integration continues.

To return an error instead of a panic, implement [`EnvironmentFunction`] or [`StopFunction`], and use
[`Problem::dydt_from_function`] or [`Problem::stop_when_function`].

If the volume of the system changes, it is usually one of these variables, and is also given to [`Flow`].

## Sudden changes

The solver chooses its steps according to how fast the solution changes, so it can step over an event that is short
compared with the whole time, without an error. [`Problem::times`] does not prevent this, because it does not change
the steps. If a rate is switched on or off at known times, divide the integration there. A variable of the
environment can be the switch:

```
use pbelib::terms::Source;
use pbelib::{Grid1, Options, Pbe1, Problem};

let grid = Grid1::linear(0.0, 10.0, 100)?;
let mut pbe = Pbe1::builder(grid.clone())
    .source(Source::new(|x, _t, y| y[0] * (-x).exp()))
    .build()?;

// The source is active only for 50 < t < 51
let mut u = grid.cell_averages(|x| (-x).exp())?;
for (start, end, active) in [(0.0, 50.0, 0.0), (50.0, 51.0, 1.0), (51.0, 100.0, 0.0)] {
    let solution = pbe.solve(&Problem::new((start, end), u).y0([active]), &Options::default())?;
    u = solution.u(solution.len() - 1).to_vec();
}
assert!((grid.moment(&u, 0.0)? - 2.0).abs() < 1e-3);
# Ok::<(), pbelib::Error>(())
```

The losses in each [`Solution`] are those of its part.

## Choice of the method

- [`Method::Bdf`] (default) works for all problems, also for stiff ones, where some cells change much faster than the
  whole distribution. This is common for growth on grids with very small cells, and for fast breakage of large
  particles.
- [`Method::Tsit45`] is often several times faster if the problem is not stiff, which is usual for aggregation, and
  for growth on linear grids. For stiff problems, it needs very many steps.

If in doubt, try both, and compare [`Solution::statistics`] and the time they take. Measure in release mode: without
optimization, the library is many times slower.

# Embedded mode

[`Pbe1::rhs`] and [`Pbe1::jacobian`] work with the slices of any solver. They write to a buffer of the caller, so a
time step needs no allocation for the results. They take `&mut self`, because the equation keeps the values of the
closures for the last `t` and `y`; for parallel calculations, build one equation per thread.

For example, this is the classical Runge-Kutta method, for the number density and one concentration together:

```
use pbelib::terms::Growth;
use pbelib::{Grid1, Pbe1, Result};

let grid = Grid1::linear(0.0, 10.0, 100)?;
let n = grid.ncells();
let mut state = grid.cell_averages(|x| x * (-2.0 * x).exp())?;
state.push(1.0);
let mut pbe = Pbe1::builder(grid.clone())
    .growth(Growth::new(|_x, _t, y| y[0]))
    .build()?;

// The state has `u`, followed by `y`
let mut rhs = |t: f64, state: &[f64], out: &mut [f64]| -> Result<()> {
    let (u, y) = state.split_at(n);
    let (dudt, dydt) = out.split_at_mut(n);
    dydt[0] = -y[0] * grid.moment(u, 0.0)?;
    pbe.rhs(t, u, y, dudt)
};

let dt = 0.01;
let (mut k, mut stage, mut next) = (vec![0.0; n + 1], state.clone(), state.clone());
for step in 0..100 {
    let t = f64::from(step) * dt;
    for (c, weight) in [(0.0, 1.0), (0.5, 2.0), (0.5, 2.0), (1.0, 1.0)] {
        for ((stage, state), k) in stage.iter_mut().zip(&state).zip(&k) {
            *stage = state + c * dt * k;
        }
        rhs(t + c * dt, &stage, &mut k)?;
        for (next, k) in next.iter_mut().zip(&k) {
            *next += weight * dt / 6.0 * k;
        }
    }
    state.copy_from_slice(&next);
}
// The number of particles stays 1/4
assert!((state[n] - (-0.25_f64).exp()).abs() < 1e-6);
# Ok::<(), pbelib::Error>(())
```

The Jacobian has the derivatives with respect to `u`, stored by rows: that of `dudt[i]` with respect to `u[j]` is
`out[i * n + j]`. Libraries that store matrices by columns, such as nalgebra, need the transpose.

If this is the only mode you need, disable the default features. The library then has no dependencies:

```toml
[dependencies]
pbelib = { version = "0.2", default-features = false }
```

# Two internal coordinates

Some particles need two properties, such as the masses of two components, or the length and the width of a crystal. The
types for this have the suffix 2, and are used in the same way. A [`Grid2`] has a [`Grid1`] for each coordinate. The cell
`(i, j)` has the index `i * n2 + j` in `u`, where `n2` is the number of cells of `x2`:

```
use pbelib::terms::{Aggregation2, Breakage2, Daughters, Daughters2};
use pbelib::{Grid1, Grid2, Options, Pbe2, Problem, kernels};

let axis = Grid1::geometric(0.0, 50.0, 1.3, 20)?;
let grid = Grid2::new(axis.clone(), axis);
let u0 = grid.cell_averages(|x1, x2| (-x1 - x2).exp())?;

let halves = Daughters2::same_composition(Daughters::equal(2));
let mut pbe = Pbe2::builder(grid)
    .aggregation(Aggregation2::from_kernel(kernels::total(kernels::constant(1.0))))
    .breakage(Breakage2::new(|x1, x2, _t, _y| 0.1 * (x1 + x2), halves))
    .build()?;
let solution = pbe.solve(&Problem::new((0.0, 1.0), u0), &Options::default())?;

// A moment has one order for each coordinate. The amount of `x1` is conserved
let (mass, last) = (solution.moments([1.0, 0.0])?, solution.len() - 1);
let total = mass[last] + solution.losses()[last].moments[0];
assert!((total / mass[0] - 1.0).abs() < 1e-6);
# Ok::<(), pbelib::Error>(())
```

- **Aggregation and breakage** conserve both coordinates, so these must be amounts that add up. Use the masses of two
  components, not the mass and the composition. Other conserved moments are possible with `.moments([m1, m2])`.
- **Aggregation frequencies:** closures have the arguments `(x1, x2, xp1, xp2, t, y)`. [`kernels::total`] applies any
  frequency for one coordinate to `x1 + x2`, and [`kernels::sticking`] multiplies it by a probability that depends on
  the compositions.
- **Fragments:** [`Daughters2::same_composition`] uses the definitions of [`Daughters`]. [`Daughters2::discrete`] has a
  list of `(z1, z2, number)`, which can also separate the components. A density is the most general form, but the slowest. Use
  [`Daughters2::invariant`] for it if possible; otherwise it is evaluated again for each time.
- **Growth:** [`Growth2`] has one rate for each coordinate. Nuclei enter the first cell of both.

## Pure particles

Particles with only one of two components are at the limit of the domain. With [`Grid2::pivots_at_start`], the first cells
of a coordinate represent particles that have exactly nothing of it. Begin with a small cell, and continue with a
logarithmic grid:

```
use pbelib::{Axis, Grid1, Grid2};

let mut edges = vec![0.0];
edges.extend(Grid1::logarithmic(1e-2, 50.0, 20)?.edges());
let axis = Grid1::from_edges(edges)?;
let grid = Grid2::new(axis.clone(), axis).pivots_at_start([true, true])?;
let mut u0 = grid.pure_averages(Axis::X1, |x1| (-x1).exp())?;
// Particles in this cell would have no mass
u0[0] = 0.0;
assert_eq!(grid.moment(&u0, [0.0, 1.0])?, 0.0);
# Ok::<(), pbelib::Error>(())
```

Particles without any mass do not aggregate or break, but they are counted, so it is better to remove them. The
[gallery](https://hugomvale.github.io/pbelib/gallery/two_components.html) has a complete example.

## Number of cells and method

- The time of aggregation is proportional to the square of the total number of cells. With 40x40 cells, a solution takes
  about one second; with 80x80, more than 10 times longer. Start with 20x20 cells.
- [`Pbe2Builder::threads`] uses several cores of the processor for aggregation. The results are the same. Do not use it if
  you already solve many equations at the same time.
- For aggregation, and for growth on grids with equal cells, try [`Method::Tsit45`]. It also conserves the amounts to
  rounding, whereas [`Method::Bdf`] conserves them within the tolerance.
- Growth on logarithmic grids with very small cells needs many steps. Use larger cells, or order 1, which is less accurate
  but much faster.
- If there is nucleation, the widths of adjacent cells should differ by less than a factor of 1.5.

## Jacobian

[`Pbe2::jacobian`] gives a [`SparseMatrix`] in compressed columns. With aggregation, almost all its elements are different
from 0. For implicit solvers, use [`Pbe2::approximate_jacobian`], which is always sparse. It is the one of
[`Pbe2::solve`].

# Accuracy

There are two independent errors, and the largest one decides:

- that of the integration in time, controlled by [`Options::rtol`], [`Options::atol_u`] and [`Options::atol_y`];
- that of the grid, which is usually larger. To estimate it, repeat the calculation with twice as many cells. The
  [benchmarks](https://hugomvale.github.io/pbelib/benchmarks.html) show typical values.

[`Daughters`]: crate::terms::Daughters
[`Daughters::invariant`]: crate::terms::Daughters::invariant
[`Daughters2::discrete`]: crate::terms::Daughters2::discrete
[`Daughters2::invariant`]: crate::terms::Daughters2::invariant
[`Daughters2::same_composition`]: crate::terms::Daughters2::same_composition
[`EnvironmentFunction`]: crate::EnvironmentFunction
[`Error::Function`]: crate::Error::Function
[`Flow`]: crate::terms::Flow
[`Grid1`]: crate::Grid1
[`Grid1::bilinear`]: crate::Grid1::bilinear
[`Grid1::cell_averages`]: crate::Grid1::cell_averages
[`Grid1::from_edges`]: crate::Grid1::from_edges
[`Grid1::geometric`]: crate::Grid1::geometric
[`Grid1::linear`]: crate::Grid1::linear
[`Grid1::logarithmic`]: crate::Grid1::logarithmic
[`Grid1::moment`]: crate::Grid1::moment
[`Grid2`]: crate::Grid2
[`Grid2::pivots_at_start`]: crate::Grid2::pivots_at_start
[`Growth`]: crate::terms::Growth
[`Growth2`]: crate::terms::Growth2
[`Growth::from_function`]: crate::terms::Growth::from_function
[`Invariant`]: crate::function::Invariant
[`kernels::sticking`]: crate::kernels::sticking
[`kernels::total`]: crate::kernels::total
[`Method::Bdf`]: crate::Method::Bdf
[`Method::Tsit45`]: crate::Method::Tsit45
[`Options`]: crate::Options
[`Options::atol_u`]: crate::Options::atol_u
[`Options::atol_y`]: crate::Options::atol_y
[`Options::rtol`]: crate::Options::rtol
[`OutOfDomain::Move`]: crate::terms::OutOfDomain::Move
[`Pbe1`]: crate::Pbe1
[`Pbe1::grid`]: crate::Pbe1::grid
[`Pbe1::jacobian`]: crate::Pbe1::jacobian
[`Pbe1::losses`]: crate::Pbe1::losses
[`Pbe1::rhs`]: crate::Pbe1::rhs
[`Pbe1::solve`]: crate::Pbe1::solve
[`Pbe2::approximate_jacobian`]: crate::Pbe2::approximate_jacobian
[`Pbe2::jacobian`]: crate::Pbe2::jacobian
[`Pbe2::solve`]: crate::Pbe2::solve
[`Pbe2Builder::threads`]: crate::Pbe2Builder::threads
[`Problem`]: crate::Problem
[`Problem::dydt`]: crate::Problem::dydt
[`Problem::dydt_from_function`]: crate::Problem::dydt_from_function
[`Problem::stop_when`]: crate::Problem::stop_when
[`Problem::stop_when_function`]: crate::Problem::stop_when_function
[`Problem::times`]: crate::Problem::times
[`Problem::y0`]: crate::Problem::y0
[`Solution`]: crate::Solution
[`Solution::losses`]: crate::Solution::losses
[`Solution::statistics`]: crate::Solution::statistics
[`Source`]: crate::terms::Source
[`SparseMatrix`]: crate::SparseMatrix
[`StopFunction`]: crate::StopFunction
