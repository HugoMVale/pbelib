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


@pytest.mark.parametrize(
    "name",
    [
        "_functions",
        "_grid",
        "_grid2",
        "_pbe",
        "_pbe2",
        "_terms",
        "_terms2",
        "kernels",
    ],
)
def test_docstrings(name: str):
    """The examples give the results that they show."""
    result = doctest.testmod(importlib.import_module(f"pbelib.{name}"))
    assert result.failed == 0
    assert result.attempted > 0


def test_guide():
    """The examples of the user guide give the results that they show."""
    result = doctest.testfile(
        str(ROOT / "docs/python/guide.rst"),
        module_relative=False,
        optionflags=doctest.ELLIPSIS,
        encoding="utf-8",
    )
    assert result.failed == 0
    assert result.attempted > 0


def code(path: str, language: str) -> str:
    """First example in a language in a Markdown file."""
    text = (ROOT / path).read_text(encoding="utf-8")
    return text.split(f"```{language}\n", 1)[1].split("```", 1)[0]


def test_readme_python():
    """The Python example of the README works, and both modes agree."""
    variables: dict[str, Any] = {}
    exec(code("README.md", "python"), variables)
    grid, solution, result = (variables[key] for key in ("grid", "solution", "result"))
    assert result.success
    assert_allclose(grid.moment(result.y[:, -1], 0), solution.moment(0)[-1], rtol=1e-2)


def test_readme_rust():
    """The Rust example is that of the crate, which is tested by `cargo test`."""
    example = code("README.md", "rust")
    assert example == code("crates/pbelib/README.md", "rust")
    # Only rustdoc hides these lines, not crates.io or GitHub
    assert not any(line.startswith("# ") for line in example.splitlines())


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


@pytest.mark.parametrize("name", ["aggregation", "breakage"])
def test_variants(name: str):
    """The other distributions have the same mean volume, and no particles are lost."""
    for solution in run(name)["final"].values():
        assert solution.stop_reason == "condition"
        number, volume = (solution.moment(order)[-1] for order in (0, 1))
        assert_allclose(number, {"aggregation": 0.1, "breakage": 5}[name], rtol=1e-4)
        assert_allclose(volume, solution.moment(1)[0], rtol=1e-5)


def test_equilibrium():
    """Both initial distributions lead to the analytical equilibrium."""
    variables = run("equilibrium")
    grid = variables["grid"]
    exact = grid.cell_averages(variables["equilibrium"])
    for solution in variables["solutions"].values():
        assert grid.moment(np.abs(solution.u[-1] - exact), 1) < 5e-3


def test_growth():
    """The number of particles is constant, and the error is much smaller with order 5."""
    variables = run("growth")
    grid, time = variables["grid"], variables["TIME"]
    exact = grid.cell_averages(lambda x: variables["exact"](x, time))
    errors = {}
    for order, solution in variables["solutions"].items():
        assert_allclose(solution.moment(0)[-1], grid.moment(exact, 0), rtol=1e-2)
        errors[order] = grid.moment(np.abs(solution.u[-1] - exact), 0)
        assert np.all(solution.u > -0.01) and np.all(solution.u < 1.01)
    assert errors[5] < 0.25 * errors[1]


def test_seeded_batch():
    """The solute is conserved, and seeds reduce the number of new crystals."""
    variables = run("seeded_batch")
    nuclei = []
    for mass, solution in variables["solutions"].items():
        solute = solution.y[:, 0] + variables["SHAPE"] * solution.moment(3)
        assert_allclose(solute, 1 + mass, rtol=1e-3)
        number = solution.moment(0)
        nuclei.append(number[-1] - number[0])
    assert nuclei == sorted(nuclei, reverse=True)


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
