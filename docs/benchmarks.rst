Benchmarks
==========

.. currentmodule:: pbelib

The times are those of calls from Python, and were measured with one thread on an Intel Core i5-8400 (2017). To repeat the measurements, run
``benchmarks/run.py`` in the repository.

Accuracy of the grid
--------------------

These are the errors of the number density, compared with analytical solutions: the mean of the absolute
error, weighted with `x`. The grids are logarithmic over 7 orders of magnitude for aggregation and
breakage, and linear for growth of a smooth peak.

.. csv-table::
   :file: ../benchmarks/convergence.csv
   :header-rows: 1

With twice as many cells, the error is 4 times smaller for aggregation and breakage (second order), and for
growth it is up to 30 times smaller.

Time of a call
--------------

The time of a call from Python, in microseconds. Each call has a different time `t`, so the functions that are not
invariant are evaluated every time.

Right-hand side, `Pbe1.rhs`:

.. csv-table::
   :file: ../benchmarks/rhs.csv
   :header-rows: 1

`Pbe1.jacobian`:

.. csv-table::
   :file: ../benchmarks/jacobian.csv
   :header-rows: 1

- The time of aggregation and breakage is proportional to the square of the number of cells, and that of
  growth to the number of cells. The Jacobian always has :math:`n^2` elements.
- A vectorized Python function makes aggregation up to twice as slow as a built-in kernel.

Comparison with the solvers of SciPy
------------------------------------

The time of a complete solution with 100 cells, for a relative tolerance of 1e-6 and an absolute tolerance of
1e-9. All solvers use the same right-hand side, and the implicit ones the same Jacobian. The error is that of the
integration in time.

.. csv-table::
   :file: ../benchmarks/solvers.csv
   :header-rows: 1

- No solver is the best for all problems. The explicit method ``tsit45`` is the fastest for aggregation and
  growth, but not for breakage, which is stiff here.
- ``bdf`` is much faster than the method of the same name in SciPy, and comparable to LSODA. The latter
  detects stiffness, and is a good choice for the embedded mode.
- The solvers interpret the tolerances differently, so times should be compared together with the errors.

Two internal coordinates
------------------------

Errors of the number density, compared with analytical solutions, and weighted with `x1`. The grids are logarithmic over 3 to 4
orders of magnitude for aggregation and breakage, and linear for growth.

.. csv-table::
   :file: ../benchmarks/convergence_2d.csv
   :header-rows: 1

Time of a call of `Pbe2.rhs`, in milliseconds:

.. csv-table::
   :file: ../benchmarks/rhs_2d.csv
   :header-rows: 1

Time of a call of `Pbe2.approximate_jacobian`, in milliseconds:

.. csv-table::
   :file: ../benchmarks/approximate_jacobian_2d.csv
   :header-rows: 1

Time of a call of `Pbe2.rhs` for aggregation with a built-in kernel, in milliseconds, for several values of the option
`threads`. The processor has 6 cores; all other measurements use one thread.

.. csv-table::
   :file: ../benchmarks/threads_2d.csv
   :header-rows: 1

Time of a complete solution with 40x40 cells, in seconds, with the same tolerances as above. The implicit method of SciPy
uses `Pbe2.approximate_jacobian`.

.. csv-table::
   :file: ../benchmarks/solvers_2d.csv
   :header-rows: 1

- Aggregation needs most of the time. The number of pairs of cells is proportional to the square of the total number of cells. With
  twice as many cells for each coordinate, there are 16 times more pairs, and a call takes about 11 times longer in these
  measurements. Start with a coarse grid.
- For aggregation, the explicit method is faster here; for breakage the implicit one.
