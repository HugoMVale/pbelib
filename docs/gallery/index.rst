Gallery
=======

What population balance equations describe, and how to solve them. On the pages with one
internal coordinate, you can change the parameters and see the particles evolve; the calculations are made by pbelib in
your browser. The code is given in Python, and for
some cases also in Rust.

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: Aggregation
      :link: aggregation
      :link-type: doc

      .. plot:: gallery/cards.py aggregation
         :alt: Drawing of the process

      Particles merge, and their number decreases.

   .. grid-item-card:: Breakage
      :link: breakage
      :link-type: doc

      .. plot:: gallery/cards.py breakage
         :alt: Drawing of the process

      Random fragments, two halves, or erosion.

   .. grid-item-card:: Aggregation and breakage
      :link: equilibrium
      :link-type: doc

      .. plot:: gallery/cards.py equilibrium
         :alt: Drawing of the process

      Both processes reach an equilibrium, from any start.

   .. grid-item-card:: Growth of sharp peaks
      :link: growth
      :link-type: doc

      .. plot:: gallery/cards.py growth
         :alt: Drawing of the process

      Why the order of the method matters.

   .. grid-item-card:: Seeded batch crystallizer
      :link: seeded_batch
      :link-type: doc

      .. plot:: gallery/cards.py seeded_batch
         :alt: Drawing of the process

      Seeds compete with new crystals for the solute.

   .. grid-item-card:: Continuous crystallizer
      :link: crystallizer
      :link-type: doc

      .. plot:: gallery/cards.py crystallizer
         :alt: Drawing of the process

      Start-up, and the steady state of a tank with flow.

   .. grid-item-card:: Aggregation of two components
      :link: two_components
      :link-type: doc

      .. plot:: gallery/cards.py two_components
         :alt: Drawing of the process

      Two internal coordinates: how fast pure particles mix.

   .. grid-item-card:: Shape of crystals
      :link: crystal_shape
      :link-type: doc

      .. plot:: gallery/cards.py crystal_shape
         :alt: Drawing of the process

      Two internal coordinates: needles or compact crystals.

The scripts are in the `repository <https://github.com/HugoMVale/pbelib>`_: those for Python in ``examples``, which
need Matplotlib and one of them SciPy, and those for Rust in ``crates/pbelib/examples``. Run the latter with
``cargo run --release --example aggregation``, for example.

.. toctree::
   :maxdepth: 1
   :hidden:

   aggregation
   breakage
   equilibrium
   growth
   seeded_batch
   crystallizer
   two_components
   crystal_shape
