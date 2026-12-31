"""Tests of the installed package."""

from importlib.metadata import version

import pbelib


def test_version():
    """The native module and the metadata of the package have the same version."""
    assert pbelib.__version__ == version("pbelib")
