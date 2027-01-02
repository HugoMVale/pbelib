Rust
====

Add the library to a project, with Rust 1.90 or newer:

.. code-block:: sh

   cargo add pbelib

This is a first example. The operator ``?`` needs a function that returns a result, for example
``fn main() -> pbelib::Result<()>``. Run it with ``cargo run --release``, which is many times faster than
without optimization:

.. literalinclude:: ../README.md
   :language: rust
   :start-after: ```rust
   :end-before: ```

Documentation
-------------

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: User guide
      :link: rust/pbelib/guide/index.html

      Grids, terms, closures and traits, errors, and both modes.

   .. grid-item-card:: API reference
      :link: rust/pbelib/index.html

      All types and functions, with examples.

Both are for the current state of the repository. Those of each published version are on
`docs.rs <https://docs.rs/pbelib>`_. The :doc:`theory` is the same for Rust and Python.

Complete examples are in the :doc:`gallery/index`: aggregation, breakage, a continuous
crystallizer, and aggregation of two components.

Features
--------

``solver`` (default)
   Integration in time, with ``Pbe1::solve``. If you only need the right-hand side and the Jacobian, for
   another solver, disable the default features. Then the library has no dependencies:

   .. code-block:: toml

      [dependencies]
      pbelib = { version = "0.1", default-features = false }
