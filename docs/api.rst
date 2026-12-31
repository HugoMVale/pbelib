API reference
=============

.. currentmodule:: pbelib

Every function of the internal coordinate can be given as a number, a function of ``(x, t, y)`` that
works with arrays, or an :class:`Invariant` function.

Grid
----

.. autoclass:: Grid1
   :members:

Equation and solution
---------------------

.. autoclass:: Pbe1
   :members:

.. autoclass:: Solution
   :members: moment

.. autoclass:: Losses
   :members: moment, lower, upper

.. autoclass:: Statistics
   :members: steps, rhs_evaluations, jacobian_evaluations

.. autoexception:: IntegrationError

Terms
-----

.. autoclass:: Aggregation

.. autoclass:: Breakage

.. autoclass:: Daughters()
   :members:

.. autoclass:: Growth

.. autoclass:: Source

.. autoclass:: Flow

.. autoclass:: Invariant

Aggregation frequencies
-----------------------

.. automodule:: pbelib.kernels
   :members:
   :special-members: __call__
