Shape of crystals
=================

The shape of crystals matters for filtration and for the flow of the product. It depends on how fast each of their faces
grows. Two sizes describe a simple shape: the length :math:`L` and the width :math:`W`.

Here, seeds grow in a batch crystallizer, and no new crystals are formed. At a low supersaturation :math:`S`, both sizes grow at the
same rate, but that of the length increases faster with the supersaturation:

.. math::

   \frac{dL}{dt} = 0.2 \, S (1 + 5 S), \qquad \frac{dW}{dt} = 0.2 \, S

A crystal has the solute :math:`k L W^2`. With a feed :math:`q`, the balance of the solute is

.. math::

   \frac{dS}{dt} = q - k \left( \frac{dL}{dt} M_{0,2} + 2 \frac{dW}{dt} M_{1,1} \right)

where :math:`M_{i,j}` is the moment of order :math:`i` of the length and :math:`j` of the width.

What to notice
--------------

.. plot:: ../examples/crystal_shape.py

- The amount of solute is the same in both cases. If all of it is present at the start, the supersaturation is high, and the seeds
  become needles, 3 times longer than wide. With a slow feed, they stay compact.
- The dotted line is the shape of a cube. The lines around each distribution are at 10%, 50% and 90% of its maximum.
- All crystals grow at the same rates, so the distribution moves without changing its shape.
- The cells are equal and the problem is not stiff, so the explicit method is faster.

Code
----

.. literalinclude:: ../../examples/crystal_shape.py
   :language: python
