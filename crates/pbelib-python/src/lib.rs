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

use functions::{Call, Daughters, Environment, FlowRates, PairSpec, RateSpec, Stop};
use pbelib::terms::{Aggregation, Breakage, Flow, Growth, OutOfDomain, Source};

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

    #[allow(clippy::too_many_arguments)] // They are keyword arguments of the Python function
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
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
    ) -> PyResult<SolutionData<'py>> {
        let (u0, y0) = (u0.as_slice()?.to_vec(), y0.as_slice()?.to_vec());
        let times = t_eval
            .map(|t| t.as_slice().map(<[f64]>::to_vec))
            .transpose()?;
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

        let pbe = &mut self.0;
        // Other threads can run, except while a function of the user is called
        let solution = py.detach(move || {
            // This function is called at every step, also without a condition, to detect Ctrl-C
            let mut problem = pbelib::Problem::new(tspan, u0)
                .y0(y0)
                .stop_when_function(Stop(stop));
            if let Some(dydt) = dydt {
                problem = problem.dydt_from_function(Environment(dydt));
            }
            if let Some(times) = times {
                problem = problem.times(times);
            }
            pbe.solve(&problem, &options)
        });
        let solution = solution.map_err(solve_error)?;

        let (mut u, mut y) = (Vec::new(), Vec::new());
        for i in 0..solution.len() {
            u.extend(solution.u(i));
            y.extend(solution.y(i));
        }
        let losses: Vec<f64> = solution
            .losses()
            .iter()
            .flat_map(|loss| [loss.moment, loss.lower, loss.upper])
            .collect();
        let statistics = solution.statistics();
        Ok((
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
        ))
    }
}

/// Native part of `pbelib`.
#[pymodule]
mod _core {
    use pyo3::prelude::*;

    #[pymodule_export]
    use super::{Grid1, IntegrationError, Pbe1};

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", pbelib::VERSION)
    }
}
