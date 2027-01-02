pbelib
======

Population balance equations (PBEs), for Rust and Python.

A PBE describes how the distribution of a property of particles, such as their volume or diameter,
changes in time. pbelib solves PBEs with one or two such properties, and any combination of aggregation,
breakage, growth, nucleation, sources, inflow and outflow. It can be used in two modes:

- **Standalone:** pbelib integrates the equation, up to a given time or condition. Variables of the
  environment, such as concentrations, can be solved together with it.
- **Embedded:** pbelib gives the right-hand side and its derivatives, for the ODE or nonlinear solver of
  your choice.

The library is written in Rust. The Python package has the same functions, and works with NumPy arrays.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Python
      :link: python/guide
      :link-type: doc

      .. code-block:: sh

         pip install pbelib

      User guide and API, for Python 3.12 or newer

   .. grid-item-card:: Rust
      :link: rust
      :link-type: doc

      .. code-block:: sh

         cargo add pbelib

      First steps, user guide and API, for Rust 1.90 or newer

The interface can still change until version 1.0.

.. plot:: ../examples/aggregation.py

   Aggregation of particles. The :doc:`gallery/index` has this and other cases.

Example
-------

Particles aggregate and break at the same time:

.. tab-set::
   :sync-group: language

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../README.md
         :language: python
         :start-after: ```python
         :end-before: ```

   .. tab-item:: Rust
      :sync: rust

      .. literalinclude:: ../README.md
         :language: rust
         :start-after: ```rust
         :end-before: ```

.. toctree::
   :maxdepth: 2
   :hidden:

   python/index
   rust
   gallery/index
   theory
   benchmarks
