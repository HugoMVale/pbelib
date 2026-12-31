//! Python bindings of `pbelib`. Users import the package `pbelib`, not this module.

use pyo3::prelude::*;

/// Native part of `pbelib`.
#[pymodule]
mod _core {
    use pyo3::prelude::*;

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("__version__", pbelib::VERSION)
    }
}
