"""Tests of the examples in the documentation."""

import doctest
import importlib
import runpy
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import brentq

ROOT = Path(__file__).parents[2]


@pytest.mark.parametrize("name", ["_functions", "_grid", "_pbe", "_terms", "kernels"])
def test_docstrings(name: str):
    """The examples give the results that they show."""
    result = doctest.testmod(importlib.import_module(f"pbelib.{name}"))
    assert result.failed == 0
    assert result.attempted > 0 or name == "kernels"


def test_guide():
    """The examples of the user guide give the results that they show."""
    result = doctest.testfile(
        str(ROOT / "docs/guide.rst"),
        module_relative=False,
        optionflags=doctest.ELLIPSIS,
        encoding="utf-8",
    )
    assert result.failed == 0
    assert result.attempted > 0


def run(name: str) -> dict[str, Any]:
    """Run a script of the examples, and return its variables."""
    # Matplotlib warns that it cannot show the figure, and old versions about dependencies
    with warnings.catch_warnings(action="ignore"):
        import matplotlib.pyplot as plt

        plt.switch_backend("agg")
        variables = runpy.run_path(str(ROOT / "examples" / f"{name}.py"))
    plt.close("all")
    return variables


@pytest.mark.parametrize("name", ["aggregation", "breakage"])
def test_analytical_solutions(name: str):
    """The scripts agree with the analytical solutions that they show."""
    variables = run(name)
    grid, solution, exact = (variables[key] for key in ("grid", "solution", "exact"))
    for t, u in zip(solution.t, solution.u, strict=True):
        expected = grid.cell_averages(lambda x, t=t: exact(x, t))
        error = grid.moment(np.abs(u - expected), 1)
        assert error < 5e-3 * grid.moment(expected, 1)


def test_crystallizer():
    """Both modes find the analytical steady state."""
    variables = run("crystallizer")
    # The solute in the crystals is SHAPE * M3, where M3 = 6 * nucleation * growth**3
    exact: Any = brentq(lambda s: 1 - s - variables["SHAPE"] * 6 * s**6, 0, 1)
    grid = variables["grid"]
    u = exact**2 * grid.cell_averages(lambda x: np.exp(-x / exact))
    for state in (
        variables["steady"].x,
        np.append(variables["solution"].u[-1], variables["solution"].y[-1]),
    ):
        assert_allclose(state[-1], exact, rtol=5e-4)
        assert_allclose(state[:-1], u, atol=1e-3 * u[0])
