"""Configuration of Sphinx."""

import pbelib

project = "pbelib"
author = "Hugo Vale"
copyright = f"2026, {author}"  # noqa: A001
version = release = pbelib.__version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "matplotlib.sphinxext.plot_directive",
    "numpydoc",
    "sphinx_design",
]
exclude_patterns = ["_build"]

default_role = "py:obj"
autodoc_typehints = "none"
numpydoc_show_class_members = False
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
}
extlinks = {"doi": ("https://doi.org/%s", "doi:%s")}

plot_formats = [("svg", 100)]
plot_html_show_formats = False
plot_html_show_source_link = False
plot_rcparams = {
    "axes.spines.right": False,
    "axes.spines.top": False,
    "figure.figsize": (6.4, 4),
    "legend.frameon": False,
    "lines.linewidth": 2,
    "lines.markersize": 5,
}
plot_apply_rcparams = True

html_static_path = ["_static"]
html_css_files = ["gallery.css"]
html_theme = "pydata_sphinx_theme"
html_title = "pbelib"
html_baseurl = "https://hugomvale.github.io/pbelib/"
html_theme_options = {
    "github_url": "https://github.com/HugoMVale/pbelib",
    "show_toc_level": 2,
    # The pages of the gallery are short, and need the space for code
    "secondary_sidebar_items": {
        "*": ["page-toc", "sourcelink"],
        "python/*": ["page-toc", "sourcelink"],
        "gallery/*": [],
    },
}
# These pages have no others below them
html_sidebars = {
    "**": ["sidebar-nav-bs"],
    "rust": [],
    "theory": [],
    "benchmarks": [],
}
