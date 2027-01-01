Growth of sharp peaks
=====================

If all particles grow at the same rate, the distribution moves to larger sizes without changing its shape. This is
simple to describe, but difficult to compute: numerical methods tend to smear sharp edges, or to create oscillations
next to them.

The example moves a rectangle and a narrow peak, with methods of order 1 and 5 on the same grid of 200 cells.

.. raw:: html

   <div class="pbe-demo" data-case="growth"></div>
   <script type="module" src="../_static/gallery.js"></script>

What to notice
--------------

.. plot:: ../examples/growth.py

- With order 1, the peaks are smeared, and even join. This looks like particles with different growth rates, but is only
  an error of the method.
- Order 5, which is the default, keeps both peaks apart, with practically no oscillations. The narrow peak has only
  about 5 cells in its upper half, and still loses some of its height. With more cells, this error decreases fast.
- The number of particles is the same with both orders.

Code
----

.. literalinclude:: ../../examples/growth.py
   :language: python
