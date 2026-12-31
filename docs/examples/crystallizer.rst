Continuous crystallizer
=======================

A supersaturated solution flows through a well-mixed tank with the residence time :math:`\tau`. Crystals
nucleate with the rate :math:`B = S^3`, grow with the rate :math:`G = S`, and leave with the outflow. Here,
:math:`S` is the supersaturation, a variable of the environment. The growth of the crystals consumes it:

.. math::

   \frac{dS}{dt} = \frac{S_\mathrm{feed} - S}{\tau} - 3 k G M_2

where :math:`k L^3` is the solute in a crystal of size :math:`L`, and :math:`M_2` is the second moment of
the distribution.

The example uses both modes: `~pbelib.Pbe1.solve` for the start-up, and `scipy.optimize.root` with
`~pbelib.Pbe1.rhs` to find the steady state directly. In the steady state, the distribution is exponential:

.. math::

   u(L) = \frac{B}{G} e^{-L / (G \tau)}

.. plot:: ../examples/crystallizer.py
   :include-source:

At first there are no crystals, so the supersaturation is high, and many nuclei are formed. As they grow, the
supersaturation falls below its final value, and recovers when these crystals have left.
