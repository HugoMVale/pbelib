//! Python bindings of `pbelib`. Users import the package `pbelib`, not this module.
//!
//! This module only converts data. The functions of the user are prepared by the Python package: they
//! receive arrays, and always return contiguous arrays of `float64` with the right shape.

// PyO3 extracts arrays by value
#![allow(clippy::needless_pass_by_value)]

mod functions;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use functions::{
    Call, Daughters, Daughters2, Environment, FlowRates, PairSpec, PairSpec2, RateSpec, Stop,
};
use pbelib::Axis;
use pbelib::terms::{
    Aggregation, Breakage, Breakage2, Flow, Flow2, Growth, Growth2, Losses2, OutOfDomain, Source,
    Source2,
};

pyo3::create_exception!(
    pbelib,
    IntegrationError,
    PyRuntimeError,
    "The integration in time failed."
);

type Array<'py> = Bound<'py, PyArray1<f64>>;
type Values<'py> = PyReadonlyArray1<'py, f64>;

/// Convert an error. Exceptions of the functions of the user are not changed.
fn to_python(error: pbelib::Error) -> PyErr {
    match error {
        pbelib::Error::Function(source) => match source.downcast::<PyErr>() {
            Ok(error) => *error,
            Err(source) => PyRuntimeError::new_err(source.to_string()),
        },
        pbelib::Error::Integration { .. } => IntegrationError::new_err(error.to_string()),
        error => PyValueError::new_err(error.to_string()),
    }
}

/// Convert an error of `solve`, where the times have another name in Python.
fn solve_error(error: pbelib::Error) -> PyErr {
    const TIMES: &str = "t_eval";
    to_python(match error {
        pbelib::Error::InvalidArgument {
            name: "times",
            reason,
        } => pbelib::Error::InvalidArgument {
            name: TIMES,
            reason,
        },
        pbelib::Error::NotFinite {
            name: "times",
            index,
        } => pbelib::Error::NotFinite { name: TIMES, index },
        error => error,
    })
}

/// Convert a number that must be positive. Negative numbers become 0, which the library rejects too.
fn count(number: i64) -> usize {
    usize::try_from(number).unwrap_or(0)
}

fn rule(keep: bool) -> OutOfDomain {
    if keep {
        OutOfDomain::Move
    } else {
        OutOfDomain::Discard
    }
}

#[pyclass(frozen)]
struct Grid1(pbelib::Grid1);

#[pymethods]
impl Grid1 {
    #[staticmethod]
    fn from_edges(edges: Values) -> PyResult<Self> {
        let grid = pbelib::Grid1::from_edges(edges.as_slice()?);
        grid.map(Self).map_err(to_python)
    }

    #[staticmethod]
    fn linear(xmin: f64, xmax: f64, ncells: i64) -> PyResult<Self> {
        let grid = pbelib::Grid1::linear(xmin, xmax, count(ncells));
        grid.map(Self).map_err(to_python)
    }

    #[staticmethod]
    fn bilinear(xmin: f64, xcross: f64, xmax: f64, ncells: [i64; 2]) -> PyResult<Self> {
        let grid = pbelib::Grid1::bilinear(xmin, xcross, xmax, ncells.map(count));
        grid.map(Self).map_err(to_python)
    }

    #[staticmethod]
    fn logarithmic(xmin: f64, xmax: f64, ncells: i64) -> PyResult<Self> {
        let grid = pbelib::Grid1::logarithmic(xmin, xmax, count(ncells));
        grid.map(Self).map_err(to_python)
    }

    #[staticmethod]
    fn geometric(xmin: f64, xmax: f64, ratio: f64, ncells: i64) -> PyResult<Self> {
        let grid = pbelib::Grid1::geometric(xmin, xmax, ratio, count(ncells));
        grid.map(Self).map_err(to_python)
    }

    fn edges<'py>(&self, py: Python<'py>) -> Array<'py> {
        PyArray1::from_slice(py, self.0.edges())
    }

    fn centers<'py>(&self, py: Python<'py>) -> Array<'py> {
        PyArray1::from_slice(py, self.0.centers())
    }

    fn widths<'py>(&self, py: Python<'py>) -> Array<'py> {
        PyArray1::from_slice(py, self.0.widths())
    }

    fn cell_averages<'py>(&self, py: Python<'py>, function: RateSpec) -> PyResult<Array<'py>> {
        let averages = self.0.cell_averages_from_function(&Call::from(function));
        Ok(averages.map_err(to_python)?.into_pyarray(py))
    }

    fn moment(&self, u: Values, order: f64) -> PyResult<f64> {
        self.0.moment(u.as_slice()?, order).map_err(to_python)
    }
}

/// Times, `u`, `y` and losses (by rows), whether the condition was met, and the statistics.
type SolutionData<'py> = (
    Array<'py>,
    Array<'py>,
    Array<'py>,
    Array<'py>,
    bool,
    [usize; 3],
);

#[pyclass]
struct Pbe1(pbelib::Pbe1);

#[pymethods]
impl Pbe1 {
    #[new]
    fn new(
        grid: &Grid1,
        aggregation: Vec<(PairSpec, f64, bool)>,
        breakage: Vec<(RateSpec, Daughters, f64, bool)>,
        growth: Vec<(RateSpec, Option<RateSpec>, i64, bool)>,
        source: Vec<RateSpec>,
        flow: Option<(Py<PyAny>, Option<RateSpec>)>,
    ) -> PyResult<Self> {
        let mut builder = pbelib::Pbe1::builder(grid.0.clone());
        for (frequency, moment, keep) in aggregation {
            let term = frequency.aggregation()?;
            builder =
                builder.aggregation(Aggregation::out_of_domain(term.moment(moment), rule(keep)));
        }
        for (frequency, daughters, moment, keep) in breakage {
            let term = Breakage::from_function(Call::from(frequency), daughters.into());
            builder = builder.breakage(term.moment(moment).out_of_domain(rule(keep)));
        }
        for (rate, nucleation, order, keep) in growth {
            let mut term = Growth::from_function(Call::from(rate))
                .order(count(order))
                .out_of_domain(rule(keep));
            if let Some(nucleation) = nucleation {
                term = term.nucleation_from_function(Call::from(nucleation));
            }
            builder = builder.growth(term);
        }
        for rate in source {
            builder = builder.source(Source::from_function(Call::from(rate)));
        }
        if let Some((rates, inlet)) = flow {
            let mut term = Flow::from_function(FlowRates(rates));
            if let Some(inlet) = inlet {
                term = term.inlet_from_function(Call::from(inlet));
            }
            builder = builder.flow(term);
        }
        builder.build().map(Self).map_err(to_python)
    }

    fn rhs<'py>(&mut self, py: Python<'py>, t: f64, u: Values, y: Values) -> PyResult<Array<'py>> {
        let mut dudt = vec![0.0; self.0.grid().ncells()];
        self.0
            .rhs(t, u.as_slice()?, y.as_slice()?, &mut dudt)
            .map_err(to_python)?;
        Ok(dudt.into_pyarray(py))
    }

    /// By rows.
    fn jacobian<'py>(
        &mut self,
        py: Python<'py>,
        t: f64,
        u: Values,
        y: Values,
    ) -> PyResult<Array<'py>> {
        let mut jacobian = vec![0.0; self.0.grid().ncells().pow(2)];
        self.0
            .jacobian(t, u.as_slice()?, y.as_slice()?, &mut jacobian)
            .map_err(to_python)?;
        Ok(jacobian.into_pyarray(py))
    }

    fn losses(&mut self, t: f64, u: Values, y: Values) -> PyResult<[f64; 3]> {
        let losses = self.0.losses(t, u.as_slice()?, y.as_slice()?);
        let losses = losses.map_err(to_python)?;
        Ok([losses.moment, losses.lower, losses.upper])
    }

    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        arguments: &SolveArguments,
    ) -> PyResult<SolutionData<'py>> {
        let SolveArguments { problem, options } = arguments;
        let pbe = &mut self.0;
        // Other threads can run, except while a function of the user is called
        let solution = py.detach(move || pbe.solve(problem, options));
        let solution = solution.map_err(solve_error)?;
        Ok(solution_data(py, &solution, |loss| {
            [loss.moment, loss.lower, loss.upper]
        }))
    }
}

/// Problem and options for `solve`. They are the same for both equations, and a class of its own keeps the
/// names of the arguments in the errors of their conversion.
#[pyclass(frozen)]
struct SolveArguments {
    problem: pbelib::Problem,
    options: pbelib::Options,
}

#[pymethods]
impl SolveArguments {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        tspan: (f64, f64),
        u0: Values,
        y0: Values,
        dydt: Option<Py<PyAny>>,
        t_eval: Option<Values>,
        stop: Option<Py<PyAny>>,
        explicit: bool,
        rtol: f64,
        atol_u: Option<f64>,
        atol_y: Option<Values>,
        max_steps: i64,
    ) -> PyResult<Self> {
        // The function to stop is called at every step, also without a condition, to detect Ctrl-C
        let mut problem = pbelib::Problem::new(tspan, u0.as_slice()?)
            .y0(y0.as_slice()?)
            .stop_when_function(Stop(stop));
        if let Some(dydt) = dydt {
            problem = problem.dydt_from_function(Environment(dydt));
        }
        if let Some(times) = t_eval {
            problem = problem.times(times.as_slice()?);
        }

        let method = if explicit {
            pbelib::Method::Tsit45
        } else {
            pbelib::Method::Bdf
        };
        let mut options = pbelib::Options::default()
            .method(method)
            .rtol(rtol)
            .max_steps(count(max_steps));
        if let Some(atol) = atol_u {
            options = options.atol_u(atol);
        }
        if let Some(atol) = atol_y {
            options = options.atol_y(atol.as_slice()?);
        }
        Ok(Self { problem, options })
    }
}

/// Convert a solution, where `values` gives all values of the losses.
fn solution_data<'py, G: pbelib::Grid, const N: usize>(
    py: Python<'py>,
    solution: &pbelib::Solution<G>,
    values: impl Fn(&G::Losses) -> [f64; N],
) -> SolutionData<'py> {
    let (mut u, mut y) = (Vec::new(), Vec::new());
    for i in 0..solution.len() {
        u.extend(solution.u(i));
        y.extend(solution.y(i));
    }
    let losses: Vec<f64> = solution.losses().iter().flat_map(values).collect();
    let statistics = solution.statistics();
    (
        PyArray1::from_slice(py, solution.times()),
        u.into_pyarray(py),
        y.into_pyarray(py),
        losses.into_pyarray(py),
        solution.stop_reason() == pbelib::StopReason::Condition,
        [
            statistics.steps,
            statistics.rhs_evaluations,
            statistics.jacobian_evaluations,
        ],
    )
}

fn axis(second: bool) -> Axis {
    if second { Axis::X2 } else { Axis::X1 }
}

/// Grid for two coordinates. All values of the cells are in one vector.
#[pyclass(frozen)]
struct Grid2(pbelib::Grid2);

#[pymethods]
impl Grid2 {
    #[new]
    fn new(x1: &Grid1, x2: &Grid1, pivots_at_start: [bool; 2]) -> PyResult<Self> {
        let grid = pbelib::Grid2::new(x1.0.clone(), x2.0.clone());
        let grid = grid.pivots_at_start(pivots_at_start);
        grid.map(Self).map_err(to_python)
    }

    fn pivots<'py>(&self, py: Python<'py>) -> [Array<'py>; 2] {
        self.0.pivots().map(|x| PyArray1::from_slice(py, x))
    }

    fn areas<'py>(&self, py: Python<'py>) -> Array<'py> {
        PyArray1::from_slice(py, self.0.areas())
    }

    fn cell_averages<'py>(&self, py: Python<'py>, function: RateSpec) -> PyResult<Array<'py>> {
        let averages = self.0.cell_averages_from_function(&Call::from(function));
        Ok(averages.map_err(to_python)?.into_pyarray(py))
    }

    fn pure_averages<'py>(
        &self,
        py: Python<'py>,
        second: bool,
        function: RateSpec,
    ) -> PyResult<Array<'py>> {
        let function = Call::from(function);
        let averages = (self.0).pure_averages_from_function(axis(second), &function);
        Ok(averages.map_err(to_python)?.into_pyarray(py))
    }

    fn marginal<'py>(&self, py: Python<'py>, u: Values, second: bool) -> PyResult<Array<'py>> {
        let marginal = self.0.marginal(u.as_slice()?, axis(second));
        Ok(marginal.map_err(to_python)?.into_pyarray(py))
    }

    fn moment(&self, u: Values, orders: [f64; 2]) -> PyResult<f64> {
        self.0.moment(u.as_slice()?, orders).map_err(to_python)
    }
}

/// Values, rows, and starts of the columns of a sparse matrix.
type SparseData<'py> = (
    Array<'py>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
);

fn losses2(losses: &Losses2) -> [f64; 6] {
    let ([m1, m2], [l1, l2], [u1, u2]) = (losses.moments, losses.lower, losses.upper);
    [m1, m2, l1, l2, u1, u2]
}

#[pyclass]
struct Pbe2(pbelib::Pbe2);

#[pymethods]
impl Pbe2 {
    #[new]
    fn new(
        grid: &Grid2,
        aggregation: Vec<(PairSpec2, [f64; 2], bool)>,
        breakage: Vec<(RateSpec, Daughters2, [f64; 2], bool)>,
        growth: Vec<(RateSpec, RateSpec, Option<RateSpec>, i64, bool)>,
        source: Vec<RateSpec>,
        flow: Option<(Py<PyAny>, Option<RateSpec>)>,
        threads: i64,
    ) -> PyResult<Self> {
        let mut builder = pbelib::Pbe2::builder(grid.0.clone()).threads(count(threads));
        for (frequency, moments, keep) in aggregation {
            let term = frequency.aggregation()?;
            builder = builder.aggregation(term.moments(moments).out_of_domain(rule(keep)));
        }
        for (frequency, daughters, moments, keep) in breakage {
            let term = Breakage2::from_function(Call::from(frequency), daughters.into());
            builder = builder.breakage(term.moments(moments).out_of_domain(rule(keep)));
        }
        for (rate1, rate2, nucleation, order, keep) in growth {
            let mut term = Growth2::from_functions(Call::from(rate1), Call::from(rate2))
                .order(count(order))
                .out_of_domain(rule(keep));
            if let Some(nucleation) = nucleation {
                term = term.nucleation_from_function(Call::from(nucleation));
            }
            builder = builder.growth(term);
        }
        for rate in source {
            builder = builder.source(Source2::from_function(Call::from(rate)));
        }
        if let Some((rates, inlet)) = flow {
            let mut term = Flow2::from_function(FlowRates(rates));
            if let Some(inlet) = inlet {
                term = term.inlet_from_function(Call::from(inlet));
            }
            builder = builder.flow(term);
        }
        builder.build().map(Self).map_err(to_python)
    }

    fn rhs<'py>(&mut self, py: Python<'py>, t: f64, u: Values, y: Values) -> PyResult<Array<'py>> {
        let mut dudt = vec![0.0; self.0.grid().ncells()];
        self.0
            .rhs(t, u.as_slice()?, y.as_slice()?, &mut dudt)
            .map_err(to_python)?;
        Ok(dudt.into_pyarray(py))
    }

    fn jacobian<'py>(
        &mut self,
        py: Python<'py>,
        t: f64,
        u: Values,
        y: Values,
        approximate: bool,
    ) -> PyResult<SparseData<'py>> {
        let (u, y) = (u.as_slice()?, y.as_slice()?);
        let matrix = if approximate {
            self.0.approximate_jacobian(t, u, y)
        } else {
            self.0.jacobian(t, u, y)
        };
        let matrix = matrix.map_err(to_python)?;
        // SciPy only accepts signed integers
        let indices = |indices: &[usize]| -> PyResult<_> {
            let indices: Result<Vec<_>, _> = indices.iter().map(|i| i64::try_from(*i)).collect();
            Ok(indices?.into_pyarray(py))
        };
        Ok((
            PyArray1::from_slice(py, matrix.values()),
            indices(matrix.rows())?,
            indices(matrix.starts())?,
        ))
    }

    fn losses(&mut self, t: f64, u: Values, y: Values) -> PyResult<[f64; 6]> {
        let losses = self.0.losses(t, u.as_slice()?, y.as_slice()?);
        Ok(losses2(&losses.map_err(to_python)?))
    }

    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        arguments: &SolveArguments,
    ) -> PyResult<SolutionData<'py>> {
        let SolveArguments { problem, options } = arguments;
        let pbe = &mut self.0;
        let solution = py.detach(move || pbe.solve(problem, options));
        Ok(solution_data(py, &solution.map_err(solve_error)?, losses2))
    }
}

/// Native part of `pbelib`.
#[pymodule]
mod _core {
    use pyo3::prelude::*;

    #[pymodule_export]
    use super::{Grid1, Grid2, IntegrationError, Pbe1, Pbe2, SolveArguments};

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", pbelib::VERSION)
    }
}
