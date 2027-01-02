//! Functions of the user.

use numpy::{PyArray1, PyReadonlyArray1};
use pbelib::function::Function;
use pbelib::kernels;
use pbelib::terms::{Aggregation, Aggregation2, FlowFunction, FlowState};
use pbelib::{EnvironmentFunction, Error, StopFunction};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyTuple};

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

/// Function `f(x, t, y)` or `f(x, xp, t, y)`, or the same with two coordinates for each particle.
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

impl<const N: usize> Function<N> for Call {
    fn evaluate(&self, x: [&[f64]; N], t: f64, y: &[f64], out: &mut [f64]) -> Result<()> {
        call(|py| {
            let arguments = |py| {
                let array = |values| PyArray1::from_slice(py, values).into_any();
                let time = PyFloat::new(py, t).into_any();
                PyTuple::new(
                    py,
                    x.map(array)
                        .into_iter()
                        .chain([time, array(y)])
                        .collect::<Vec<_>>(),
                )
            };
            call_array(&self.function, arguments, py, out)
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

/// Aggregation frequency for two coordinates.
#[derive(FromPyObject)]
pub enum PairSpec2 {
    /// Name and coefficient of a built-in kernel for the total `x1 + x2`, and sticking probabilities.
    Kernel(String, f64, Option<[f64; 3]>),
    Function(Py<PyAny>, bool),
}

impl PairSpec2 {
    pub fn aggregation(self) -> PyResult<Aggregation2> {
        fn term(
            kernel: impl Function<2> + 'static,
            probabilities: Option<[f64; 3]>,
        ) -> Aggregation2 {
            let kernel = kernels::total(kernel);
            match probabilities {
                Some(probabilities) => {
                    Aggregation2::from_kernel(kernels::sticking(kernel, probabilities))
                }
                None => Aggregation2::from_kernel(kernel),
            }
        }
        let (name, a, sticking) = match self {
            Self::Kernel(name, coefficient, sticking) => (name, coefficient, sticking),
            Self::Function(function, invariant) => {
                return Ok(Aggregation2::from_kernel(Call {
                    function,
                    invariant,
                }));
            }
        };
        Ok(match name.as_str() {
            "constant" => term(kernels::constant(a), sticking),
            "sum" => term(kernels::sum(a), sticking),
            "product" => term(kernels::product(a), sticking),
            "brownian" => term(kernels::brownian(a), sticking),
            "shear" => term(kernels::shear(a), sticking),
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

/// Fragments of breakage for two coordinates.
#[derive(FromPyObject)]
pub enum Daughters2 {
    /// Fragments with the composition of the original particle.
    SameComposition((Daughters,)),
    /// Fractions of both volumes, and numbers.
    Discrete(Vec<(f64, f64, f64)>),
    Function(Py<PyAny>, bool),
}

impl From<Daughters2> for pbelib::terms::Daughters2 {
    fn from(daughters: Daughters2) -> Self {
        match daughters {
            Daughters2::SameComposition((daughters,)) => Self::same_composition(daughters.into()),
            Daughters2::Discrete(fragments) => Self::discrete(fragments),
            Daughters2::Function(function, invariant) => {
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
