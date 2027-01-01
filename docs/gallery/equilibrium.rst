Aggregation and breakage
========================

In a stirred tank, drops coalesce and break at the same time. Small drops mostly coalesce and large ones mostly
break, until both rates are equal.

For a constant aggregation frequency :math:`a`, a breakage frequency :math:`b = \beta v`, random fragments and a
total volume of 1, the distribution in equilibrium is

.. math::

   u(v) = c \, e^{-\sqrt{c} \, v}, \qquad c = \frac{2 \beta}{a}

.. raw:: html

   <div class="pbe-demo" data-case="equilibrium"></div>
   <script type="module" src="../_static/gallery.js"></script>

What to notice
--------------

.. plot:: ../examples/equilibrium.py

- The equilibrium does not depend on the initial distribution. Here, one starts with 10 times more particles than
  in the equilibrium, and the other with 10 times less.
- Only the ratio of the frequencies matters for the distribution. If both are doubled, it is reached in half the time.

Code
----

.. literalinclude:: ../../examples/equilibrium.py
   :language: python
