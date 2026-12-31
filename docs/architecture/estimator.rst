The Estimator
=============

An :class:`~CATCH.Estimator.Estimator` takes a frame and the centers of the
particles in it, and returns for each particle a list of *starts*: values of
the height ``z_p``, the radius ``a_p`` and the refractive index ``n_p`` that
are close enough to the truth for a fit of the Lorenz-Mie theory to lock on.
The best start comes first, with its ``misfit`` and the signal-to-noise ratio
``snr`` of the hologram.  The centers are those of the Localizer, or any the
user has (:doc:`localizer`).

.. figure:: ../images/estimator.svg
   :alt: Steps of the Estimator: measure the radial profile, a network
         proposes 64 candidates, each is checked against the profile with the
         Lorenz-Mie theory, and the best are the starts.
   :align: center
   :width: 100%

   The steps of the Estimator.  Only the ProfileNet is learned.

The steps
---------
1. **Profile.**  The :class:`~CATCH.lib.profiles.Profiler` takes the median
   of the pixels on 640 rings around the center, at radii from 2 to 1,280
   pixels of the reference instrument (:doc:`../conventions`), sampling each
   ring in 2,048 directions at the nearest pixel.  The nearest pixel, with no
   interpolation, keeps the noise of the camera unsmoothed, and the median
   is robust against the fringes of neighbors.  Pixels outside the frame and
   pixels marked as saturated are left out, and a ring with fewer than 8
   samples is not measured.  A hologram is symmetric about its center, so
   its profile carries what depends on ``z_p``, ``a_p`` and ``n_p``.  If the
   instrument has a spherical aberration, a small network reads the
   height from the profile, and the profile is measured again on rings that
   undo the aberration at that height (:ref:`units-spherical`).
   A program that measures the profiles itself hands them to
   :meth:`~CATCH.Estimator.Estimator.estimate_profiles`, and the rest is the
   same.
2. **ProfileNet.**  A network (:class:`~CATCH.lib.networks.ProfileNet`)
   reads the profile and proposes 64 candidates for the three properties.
   It is trained so that the candidates spread over the *near-degenerate*
   solutions, different spheres with nearly the same profile, and does not
   choose among them.
3. **Check.**  Each candidate is checked against the measured profile.  The
   :class:`~CATCH.lib.lorenzmie.RadialModel` computes the profile of a sphere
   with the Lorenz-Mie theory, for all the candidates of all the particles at
   once, on a GPU if there is one, at every fourth radius.  The *misfit* is
   the mean over the measured radii of ``log(1 + (residual / scale)**2)``,
   where the scale is the noise of the median of each ring.  The logarithm
   keeps a few bad rings from deciding.  A candidate whose sphere would come
   within 0.2 radii of the focal plane, or that lies beyond the limits of the
   fits, is not checked.
4. **Rank.**  The best 3 candidates by misfit are starts, and so are the best
   2 of the rest whose ``n_p`` lies in the *preferred range*: up to 1.8 unless
   the user gives a prior for the sample.  If no candidate falls in the range,
   a scan of ``a_p`` and ``n_p`` at the height of the best candidate provides
   starts there.  Everything is then converted to the instrument of the
   camera (:mod:`CATCH.lib.instruments`).

The network proposes and the theory disposes: the network narrows the search
from all spheres to a few dozen, and the Lorenz-Mie model, which is exact,
ranks them against the data.  The best start by misfit is often not the right
one for a large sphere far from the focal plane, because many spheres of
different size and index make nearly the same hologram (the size-index
degeneracy).  The starts keep the alternatives, and a fit
(``CATCHapp.analyze(fit=True)``) decides among them.

The network
-----------

.. figure:: ../images/profilenet.svg
   :alt: Layers of the ProfileNet: a one-dimensional convolutional network
         that halves the length of the profile five times, then two linear
         layers that give 64 candidates.
   :align: center
   :width: 100%

   The layers of the :class:`~CATCH.lib.networks.ProfileNet`.  The height of
   a slab stands for the number of radii, its thickness for the channels.

The input has four channels over the 640 radii: the deviation of the profile
from the background at three scales, the last growing with the radius, and
the mask of the radii that were measured.  Residual blocks of
one-dimensional convolutions, the second of each pair dilated, are separated
by convolutions of stride 2 that halve the length and grow the channels, down
to 20 radii and 192 channels.  Two linear layers turn the 3,840 values into 64
candidates.  Each candidate is three numbers, the logarithms of ``z_p``,
``a_p`` and ``n_p - n_m`` in a fixed scaling, and a logit that the Estimator
does not use, because it ranks by the misfit against the data.

The network is trained on synthetic profiles of spheres, to which the noise,
neighbors and edges that a measurement adds are applied, and half of them as a
camera that saturates records them (:doc:`../training`).  Its loss lets only
the best candidate of each example learn, so that the other candidates are
free to cover other solutions.
