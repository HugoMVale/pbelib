Seeded batch crystallizer
=========================

A batch crystallizer starts with a supersaturated solution and some small crystals, the seeds. The solute is
consumed by the growth of the seeds, and by new crystals that nucleate. Nucleation is usually unwanted, because it gives
a product with many small crystals.

Here, the growth rate is equal to the supersaturation :math:`S`, and the nucleation rate to :math:`S^3`. The balance of
the solute is

.. math::

   \frac{dS}{dt} = -3 k G M_2

where :math:`k L^3` is the solute in a crystal of size :math:`L`, and :math:`M_2` is the second moment of the
distribution.

.. raw:: html

   <div class="pbe-demo" data-case="seeded_batch"></div>
   <script type="module" src="../_static/gallery.js"></script>

What to notice
--------------

.. plot:: ../examples/seeded_batch.py

- With many seeds, their surface is large enough to consume the solute quickly. The supersaturation falls before many
  crystals nucleate, and the product has one narrow peak.
- With few seeds, most of the product comes from nucleation. The seeds become larger, but they are only a small part
  of the mass.
- The supersaturation and the distribution are solved together. The sum of the solute in the solution and in the crystals
  stays the same.

Code
----

.. literalinclude:: ../../examples/seeded_batch.py
   :language: python
