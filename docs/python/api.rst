API reference
=============

.. currentmodule:: pbelib

Every function of the internal coordinate can be given as a number, a function of ``(x, t, y)`` that
works with arrays, or an :class:`Invariant` function. Classes with the suffix 2 are for two internal coordinates,
and their functions receive ``(x1, x2, t, y)``.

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

Two internal coordinates
------------------------

.. autoclass:: Grid2
   :members:

.. autoclass:: Pbe2
   :members:

.. autoclass:: Solution2
   :members: moment

.. autoclass:: Losses2
   :members: moments, lower, upper

.. autoclass:: Aggregation2

.. autoclass:: Breakage2

.. autoclass:: Daughters2()
   :members:

.. autoclass:: Growth2

.. autoclass:: Source2

.. autoclass:: Flow2

Aggregation frequencies
-----------------------

.. automodule:: pbelib.kernels
   :members:
   :special-members: __call__
