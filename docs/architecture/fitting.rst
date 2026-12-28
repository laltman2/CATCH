Fitting
=======

CATCH ends with the starts.  A fit of the Lorenz-Mie theory to the hologram
is what turns a start into a measurement, and is done by a fitter that is not
part of CATCH: pylorenzmie here, and any other (such as HoloPy) would do.  A
start is by design close enough for a fit to lock on, and the fit refines it.

:class:`~CATCH.CATCHapp.CATCHapp` offers the hand-off as a convenience:
``analyze(fit=True)`` (or ``CATCHapp(...)(image, fit=True)``) fits each
particle from every one of its starts and chooses the result.  It needs
pylorenzmie (``pip install ".[fit]"`` in a checkout of CATCH), which is
imported only when a fit is made.

The steps
---------
1. **Crop.**  Each particle is fitted in a square around its center, of
   twice the radius of the 10th bright ring of its best start
   (:meth:`CATCH.CATCHapp.CATCHapp.sides`), and at least 101 pixels.  The
   fringes beyond that ring carry little about the particle and much about its
   neighbors, the background and aberrations.  The fit uses a random subset
   of 4,000 pixels of the crop (``npixels``), and leaves out the saturated
   pixels.
2. **Fit from every start.**  The :class:`~CATCH.lib.fitter.Fitter` fits the
   crop once from each of the starts (3 to 5, more with ``explore``), in as
   many processes as ``nprocs``.  Each fit is a bounded least-squares fit,
   first with a plain loss to reach the basin and then with the robust Cauchy
   loss, which refines it without the pull of outliers such as the fringes of
   a neighbor.  The bounds keep the radius, index and height positive and the
   center within 15 pixels of where it began, and keep the index on the side of
   the medium's where it began.  A fit that fails gives ``nan`` and a warning,
   and is a result like any other.
3. **Choose.**  :func:`CATCH.lib.selection.select` picks the reported fit
   among those of the starts and reports how well the data constrain it.

Choosing among fits
-------------------
A large sphere far from the focal plane often has several fits of nearly the
same quality: spheres of different size and index whose holograms are nearly
the same.  The chosen fit is

* with no prior, the best fit (lowest reduced chi-squared) with ``n_p`` up to
  1.8, unless a fit of higher index is better by more than 5%, since real
  data rarely tell two such solutions apart better than that and most samples
  are in the standard range (flagged ``'high index'``); and
* with a prior range for the sample, the best fit with ``n_p`` inside it
  (to within 0.02), or, if none is, the best fit, flagged
  ``'outside prior'``.

The result has the fitted ``x_fit``, ``y_fit``, ``z_fit``, ``a_fit``,
``n_fit`` and ``redchi``, a ``flag`` (also ``'no fit'`` if every fit failed),
and a measure of the ambiguity: ``nsolutions``, the number of distinct
solutions (radii more than 5 nm apart) whose reduced chi-squared is within
0.5% of the chosen one's, their spreads in ``a_p``, ``n_p`` and ``z_p``, and
the best other solution (``alt_a``, ``alt_n``, ``alt_redchi``).

The ambiguity is a lower bound.  It counts only the solutions that the starts
found, so a sample with many near-degenerate minima, such as polystyrene
spheres of 3 um far from the focal plane, can look unambiguous when it is not.
A result with ``nsolutions`` above 1 says that the data do not fix the size
of the particle, whatever the fit reports.

Using a fitter of your own
--------------------------
The starts are the interface: the ``starts`` column of the output holds
``(z_p, a_p, n_p)`` for each particle, best first, in the units of the camera
(:doc:`units`), together with the center and the side of the box.  Anything
that fits a Lorenz-Mie model can begin there.
