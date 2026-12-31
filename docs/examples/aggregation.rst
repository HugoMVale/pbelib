Aggregation
===========

Particles aggregate with a constant frequency :math:`a = 1`, from an exponential distribution of their
volumes, :math:`u(v, 0) = e^{-v}`. The analytical solution is

.. math::

   u(v, t) = N^2 e^{-N v}, \qquad N = \frac{2}{2 + t}

The volumes increase by orders of magnitude, so the width of the cells increases too, by 10% from one to
the next. The problem is not stiff, and the explicit method is faster.

.. plot:: ../examples/aggregation.py
   :include-source:
