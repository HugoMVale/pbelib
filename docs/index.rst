pbelib
======

Population balance equations (PBEs) in Rust, with Python bindings.

A PBE describes how the distribution of a property of particles, such as their volume or diameter,
changes in time. pbelib solves PBEs with one such property, and any combination of aggregation,
breakage, growth, nucleation, sources, inflow and outflow. It can be used in two modes:

- **Standalone:** `Pbe1.solve <pbelib.Pbe1.solve>` integrates the equation, up to a given time or
  condition. Variables of the environment, such as concentrations, can be solved together with it.
- **Embedded:** `Pbe1.rhs <pbelib.Pbe1.rhs>` and `Pbe1.jacobian <pbelib.Pbe1.jacobian>` give the
  right-hand side and its derivatives, for the ODE or nonlinear solver of your choice.

.. plot:: ../examples/aggregation.py

   Aggregation of particles, see :doc:`examples/aggregation`.

.. note::

   The library is in development. It is not on PyPI or crates.io yet, and its interface can still
   change.

Installation
------------

Python 3.12 or newer is required and, until the first release, also
`Rust <https://rust-lang.org/tools/install/>`_:

.. code-block:: sh

   pip install git+https://github.com/HugoMVale/pbelib

.. toctree::
   :maxdepth: 2
   :hidden:

   guide
   examples/index
   theory
   benchmarks
   api
