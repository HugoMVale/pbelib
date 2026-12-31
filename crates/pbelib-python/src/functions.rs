//! Functions of the user.

use numpy::{PyArray1, PyReadonlyArray1};
use pbelib::function::{PairFunction, RateFunction};
use pbelib::kernels;
use pbelib::terms::{Aggregation, FlowFunction, FlowState};
use pbelib::{EnvironmentFunction, Error, StopFunction};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

type Result<T> = std::result::Result<T, Error>;

/// Call Python code. Exceptions are kept in the error, see `to_python`.
fn call<T>(f: impl FnOnce(Python<'_>) -> PyResult<T>) -> Result<T> {
    Python::attach(f).map_err(|error| Error::Function(Box::new(error)))
}

/// Call a function, and copy its results to `out`.
fn call_array<'py>(
    function: &Py<PyAny>,
    arguments: impl FnOnce(Python<'py>) -> PyResult<Bound<'py, PyTuple>>,
    py: Python<'py>,
    out: &mut [f64],
) -> PyResult<()> {
    let result = function.bind(py).call1(arguments(py)?)?;
    let values: PyReadonlyArray1<f64> = result.extract()?;
    let values = values.as_slice()?;
    if values.len() != out.len() {
        return Err(PyValueError::new_err("unexpected number of values"));
    }
    out.copy_from_slice(values);
    Ok(())
}

/// Function, and whether it does not depend on `t` or `y`. It always receives them.
pub type RateSpec = (Py<PyAny>, bool);

/// Function `f(x, t, y)` or `f(x1, x2, t, y)`.
pub struct Call {
    function: Py<PyAny>,
    invariant: bool,
}

impl From<RateSpec> for Call {
    fn from((function, invariant): RateSpec) -> Self {
        Self {
            function,
            invariant,
        }
    }
}

impl RateFunction for Call {
    fn evaluate(&self, x: &[f64], t: f64, y: &[f64], out: &mut [f64]) -> Result<()> {
        call(|py| {
            let (x, y) = (PyArray1::from_slice(py, x), PyArray1::from_slice(py, y));
            call_array(&self.function, |py| (x, t, y).into_pyobject(py), py, out)
        })
    }

    fn is_invariant(&self) -> bool {
        self.invariant
    }
}

impl PairFunction for Call {
    fn evaluate(&self, x1: &[f64], x2: &[f64], t: f64, y: &[f64], out: &mut [f64]) -> Result<()> {
        call(|py| {
            let [x1, x2, y] = [x1, x2, y].map(|v| PyArray1::from_slice(py, v));
            call_array(
                &self.function,
                |py| (x1, x2, t, y).into_pyobject(py),
                py,
                out,
            )
        })
    }

    fn is_invariant(&self) -> bool {
        self.invariant
    }
}

/// Aggregation frequency.
#[derive(FromPyObject)]
pub enum PairSpec {
    /// Name and coefficient of a built-in kernel.
    Kernel(String, f64),
    Function(Py<PyAny>, bool),
}

impl PairSpec {
    pub fn aggregation(self) -> PyResult<Aggregation> {
        let (name, a) = match self {
            Self::Kernel(name, coefficient) => (name, coefficient),
            Self::Function(function, invariant) => {
                return Ok(Aggregation::from_kernel(Call {
                    function,
                    invariant,
                }));
            }
        };
        Ok(match name.as_str() {
            "constant" => Aggregation::from_kernel(kernels::constant(a)),
            "sum" => Aggregation::from_kernel(kernels::sum(a)),
            "product" => Aggregation::from_kernel(kernels::product(a)),
            "brownian" => Aggregation::from_kernel(kernels::brownian(a)),
            "shear" => Aggregation::from_kernel(kernels::shear(a)),
            _ => return Err(PyValueError::new_err(format!("unknown kernel '{name}'"))),
        })
    }
}

/// Fragments of breakage.
#[derive(FromPyObject)]
pub enum Daughters {
    /// Volume fractions and numbers.
    Discrete(Vec<(f64, f64)>),
    /// Function of the volume fraction.
    SelfSimilar((Py<PyAny>,)),
    Function(Py<PyAny>, bool),
}

impl From<Daughters> for pbelib::terms::Daughters {
    fn from(daughters: Daughters) -> Self {
        match daughters {
            Daughters::Discrete(fragments) => Self::discrete(fragments),
            Daughters::SelfSimilar((function,)) => {
                Self::self_similar_from_function(Call::from((function, true)))
            }
            Daughters::Function(function, invariant) => {
                Self::from_function(Call::from((function, invariant)))
            }
        }
    }
}

/// Function `f(t, y)` for the volume, the flow rates, and the change of volume or None.
pub struct FlowRates(pub Py<PyAny>);

impl FlowFunction for FlowRates {
    fn evaluate(&self, t: f64, y: &[f64]) -> Result<FlowState> {
        call(|py| {
            let result = self.0.bind(py).call1((t, PyArray1::from_slice(py, y)))?;
            let (volume, inflow, outflow, change): (f64, f64, f64, Option<f64>) =
                result.extract()?;
            let state = FlowState::new(volume, inflow, outflow);
            Ok(match change {
                Some(change) => state.volume_change(change),
                None => state,
            })
        })
    }
}

/// Function `f(t, u, y)` for the derivatives of the environment.
pub struct Environment(pub Py<PyAny>);

impl EnvironmentFunction for Environment {
    fn evaluate(&self, t: f64, u: &[f64], y: &[f64], dydt: &mut [f64]) -> Result<()> {
        call(|py| {
            let (u, y) = (PyArray1::from_slice(py, u), PyArray1::from_slice(py, y));
            call_array(&self.0, |py| (t, u, y).into_pyobject(py), py, dydt)
        })
    }
}

/// Function `f(t, u, y)` that stops the integration, if there is one. It also raises
/// `KeyboardInterrupt`.
pub struct Stop(pub Option<Py<PyAny>>);

impl StopFunction for Stop {
    fn evaluate(&self, t: f64, u: &[f64], y: &[f64]) -> Result<f64> {
        call(|py| {
            py.check_signals()?;
            let Some(function) = &self.0 else {
                return Ok(1.0);
            };
            let (u, y) = (PyArray1::from_slice(py, u), PyArray1::from_slice(py, y));
            function.bind(py).call1((t, u, y))?.extract()
        })
    }
}
