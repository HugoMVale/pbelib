Aggregation
===========

Particles collide and stay together. Their number decreases, but their total volume does not change. Examples are
the coagulation of aerosols and colloids, and the coalescence of drops.

With a constant frequency :math:`a = 1` and an exponential distribution of the volumes at the start,
:math:`u(v, 0) = e^{-v}`, the analytical solution is

.. math::

   u(v, t) = N^2 e^{-N v}, \qquad N = \frac{2}{2 + t}

.. raw:: html

   <div class="pbe-demo" data-case="aggregation"></div>
   <script type="module" src="../_static/gallery.js"></script>

What to notice
--------------

.. plot:: ../examples/aggregation.py

- The curves show the mass for each interval of :math:`\log v`, so equal areas are equal masses. The distribution
  moves to larger volumes, and the area stays the same.
- On the right, all distributions have 10% of the initial number of particles, and so the same mean volume. If large
  particles collide more often, as with the frequencies for shear flow and the sum, they grow at the expense of the
  others, and the distribution becomes wider.
- The volumes increase by orders of magnitude, so each cell is 10% wider than the previous one.
- The problem is not stiff, and the explicit method is faster.

Code
----

.. tab-set::
   :sync-group: language

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../examples/aggregation.py
         :language: python

   .. tab-item:: Rust
      :sync: rust

      .. literalinclude:: ../../crates/pbelib/examples/aggregation.rs
         :language: rust
