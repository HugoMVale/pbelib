"""Tests of the examples in the documentation of the functions."""

import doctest
import importlib

import pytest


@pytest.mark.parametrize("name", ["_functions", "_grid", "_pbe", "_terms", "kernels"])
def test_docstrings(name: str):
    """The examples give the results that they show."""
    result = doctest.testmod(importlib.import_module(f"pbelib.{name}"))
    assert result.failed == 0
    assert result.attempted > 0 or name == "kernels"
