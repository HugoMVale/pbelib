Breakage
========

Particles break into smaller ones. Their number increases, but their total volume does not change. Examples are
milling, and drops in a stirred tank.

If the frequency is proportional to the volume, :math:`b = v`, and the volumes of the two fragments are random, the
distribution :math:`u(v, 0) = e^{-v}` becomes

.. math::

   u(v, t) = (1 + t)^2 e^{-(1 + t) v}

.. raw:: html

   <div class="pbe-demo" data-case="breakage"></div>
   <script type="module" src="../_static/gallery.js"></script>

What to notice
--------------

.. plot:: ../examples/breakage.py

- Large particles disappear first, because they break more often. Therefore, breakage becomes slower with time.
- On the right, all distributions have 5 times the initial number of particles, and so the same mean volume, but
  the fragments are different. Two halves give the narrowest distribution. Erosion removes small fragments from
  particles that stay large, which gives two peaks.
- The frequency depends only on the volume. It is marked as invariant, so it is evaluated only once.

Code
----

.. tab-set::
   :sync-group: language

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../examples/breakage.py
         :language: python

   .. tab-item:: Rust
      :sync: rust

      .. literalinclude:: ../../crates/pbelib/examples/breakage.rs
         :language: rust
