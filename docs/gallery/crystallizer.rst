Continuous crystallizer
=======================

A supersaturated solution flows through a well-mixed tank with the residence time :math:`\tau`. Crystals
nucleate with the rate :math:`B = S^3`, grow with the rate :math:`G = S`, and leave with the outflow. Here,
:math:`S` is the supersaturation, a variable of the environment. The growth of the crystals consumes it:

.. math::

   \frac{dS}{dt} = \frac{S_\mathrm{feed} - S}{\tau} - 3 k G M_2

where :math:`k L^3` is the solute in a crystal of size :math:`L`, and :math:`M_2` is the second moment of
the distribution.

In the steady state, the distribution is exponential:

.. math::

   u(L) = \frac{B}{G} e^{-L / (G \tau)}

.. raw:: html

   <div class="pbe-demo" data-case="crystallizer"></div>
   <script type="module" src="../_static/gallery.js"></script>

What to notice
--------------

.. plot:: ../examples/crystallizer.py

- At first there are no crystals, so the supersaturation is high, and many nuclei are formed. As they grow, the
  supersaturation falls below its final value, and recovers when these crystals have left.
- The example uses both modes: the start-up is integrated by pbelib (standalone). In Python, the steady state is also
  found directly, by solving :math:`du/dt = 0` with SciPy (embedded). In Rust, the right-hand side confirms that the
  final state does not change.

Code
----

.. tab-set::
   :sync-group: language

   .. tab-item:: Python
      :sync: python

      .. literalinclude:: ../../examples/crystallizer.py
         :language: python

   .. tab-item:: Rust
      :sync: rust

      .. literalinclude:: ../../crates/pbelib/examples/crystallizer.rs
         :language: rust
