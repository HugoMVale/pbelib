Breakage
========

Particles break into two fragments, and all volumes of the fragments have the same probability. The frequency
is proportional to the volume, :math:`b = v`. From :math:`u(v, 0) = e^{-v}`, the analytical solution is

.. math::

   u(v, t) = (1 + t)^2 e^{-(1 + t) v}

.. plot:: ../examples/breakage.py
   :include-source:
