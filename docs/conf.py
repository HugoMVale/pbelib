"""Configuration of Sphinx."""

import pbelib

project = "pbelib"
author = "Hugo Vale"
copyright = f"2026, {author}"  # noqa: A001
version = release = pbelib.__version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.extlinks",
    "sphinx.ext.mathjax",
    "numpydoc",
]
exclude_patterns = ["_build"]

default_role = "py:obj"
autodoc_typehints = "none"
numpydoc_show_class_members = False
extlinks = {"doi": ("https://doi.org/%s", "doi:%s")}

html_theme = "pydata_sphinx_theme"
html_title = "pbelib"
html_baseurl = "https://hugomvale.github.io/pbelib/"
html_theme_options = {"github_url": "https://github.com/HugoMVale/pbelib"}
