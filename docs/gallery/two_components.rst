Aggregation of two components
=============================

Powders of two materials are mixed by letting their particles aggregate. At the start, half of the particles are pure A,
and the others pure B. How many particles are still pure when the mean mass has increased 10 times?

The mass is not enough to describe these particles. They have two internal coordinates, the masses of A and B, and
both are conserved. The frequency of collisions is constant, and two particles stick together with a probability that
depends on their compositions (Vale and McKenna, 2005, :doi:`10.1021/ie050179s`).

If all collisions stick, the fraction of pure particles is

.. math::

   f = \frac{2 n}{1 + n}

where :math:`n` is the number of particles, relative to that at the start.

What to notice
--------------

.. plot:: ../examples/two_components.py

- The maps show the mass of the mixed particles, for intervals of the logarithm of both masses. In all cases, 10% of the number
  of particles is left.
- If A and B attract each other, almost all particles have similar amounts of both. If they repel, there are mostly pure particles,
  and mixed ones with very different compositions.
- Even if all collisions stick, 18% of the particles are still pure.
- The first pivots of both coordinates are at 0. Therefore, a pure particle stays exactly pure when it meets another of the
  same component.

Code
----

.. tab-set::
   :sync-group: language

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../examples/two_components.py
         :language: python

   .. tab-item:: Rust
      :sync: rust

      .. literalinclude:: ../../crates/pbelib/examples/two_components.rs
         :language: rust
