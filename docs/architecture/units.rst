Units and instruments
=====================

The networks were trained for one microscope, the *reference instrument*
(:data:`CATCH.lib.instruments.REFERENCE`): a wavelength of 0.447 um in a
medium of index 1.34, and 0.048 um per pixel.  CATCH serves other
microscopes by converting between their units and the reference's at the
boundary of the networks, and nowhere else.

.. figure:: ../images/units.svg
   :alt: The frame of the camera is resized to the pixel of the reference
         instrument for the networks, and their estimates are converted back
         to the units of the camera.
   :align: center
   :width: 100%

   The conversion at the boundary of CATCH.

Why the conversion works
------------------------
In a hologram measured in pixels, an instrument matters only through the size
of its pixel in wavelengths of the medium, ``magnification / lambda`` with
``lambda = wavelength / n_m``.  The particle matters only through its radius
``a_p / lambda``, its height ``z_p * magnification / lambda`` and its index
relative to the medium, ``n_p / n_m``.  Two instruments with the same pixel
in wavelengths therefore make the same picture of the same particle, scaled
in size and index.

The instrument
--------------
A microscope is described by these numbers, given as a mapping to
:class:`~CATCH.CATCHapp.CATCHapp` or to the Estimator:

``wavelength``
   of the light in vacuum [um].
``magnification``
   the size of a camera pixel in the sample plane [um per pixel], whatever
   the name suggests.
``n_m``
   the refractive index of the medium.
``spherical``
   the spherical aberration, in wavelengths of the light in vacuum.
   Optional, and 0 if it is not given (:ref:`units-spherical`).

.. code-block:: python

   from CATCH import CATCHapp

   instrument = dict(wavelength=0.640, magnification=0.1732, n_m=1.332)
   app = CATCHapp(instrument=instrument)

With no instrument, the reference is assumed.

What is converted
-----------------
The *scale* is the size of a camera pixel in reference pixels
(:func:`CATCH.lib.instruments.pixel_ratio`, ``CATCHapp.scale``).  It is used in
four places:

* The Localizer resizes a frame whose scale is outside the range of the
  network (1 to 2.5) into it, and takes the centers back to the pixels of the
  camera (:doc:`localizer`).
* The Profiler places its rings at the radii of the reference divided by the
  scale, so that a ring of the profile is the same physical radius in every
  instrument (:doc:`estimator`).
* A prior range of ``n_p`` for the sample (``nrange``) is rescaled from the
  medium of the camera to that of the reference, so that the preferred range
  is one of the index relative to the medium.
* The starts are converted to the camera by
  :func:`~CATCH.lib.instruments.from_reference`: ``z_p`` is divided by the
  scale, ``a_p`` is multiplied by the ratio of the wavelengths in the medium,
  and ``n_p`` is multiplied by ``n_m / n_m(reference)``.

.. _units-spherical:

Spherical aberration
--------------------
An objective that looks through a coverslip into water has a spherical
aberration unless its correction collar, if it has one, compensates for it.
The aberration moves the rings of a hologram, and the networks, which were
trained on ideal holograms, then report a height, a size and an index that
are shifted.  If the coefficient of the microscope is known, give it with the
instrument:

.. code-block:: python

   instrument = dict(wavelength=0.640, magnification=0.1732, n_m=1.332,
                     spherical=1.0)
   app = CATCHapp(instrument=instrument)

The Profiler then measures each ring where the aberration has moved it to, so
that the networks see the profile of an ideal microscope
(:mod:`CATCH.lib.aberration`).  How far a ring moves depends on the height of
the particle, which a small network
(:class:`~CATCH.lib.networks.HeightNet`) reads from the uncorrected profile.
The network serves every instrument, because the aberration matters only
through ``spherical * n_m**4`` when lengths are in wavelengths of the medium.
It was trained for coefficients within 4 of zero in the medium of the
reference, and larger ones are refused.  The fits of ``fit=True`` use the same coefficient, and do not
adjust it.

The coefficient is that of the ``Distorted`` model of pylorenzmie, with its
sign and unit.  The setting needs pylorenzmie (the ``fit`` extra).  CATCH does
not measure the coefficient: fit a few well isolated particles with
pylorenzmie's ``DistortedLorenzMie`` and take one value for the instrument.
The coefficient changes with the objective and its collar.  The box of a
particle and its ``snr`` are computed as if there were no aberration, and the
ONNX file (:doc:`../export`) does not have the correction.
:ref:`evaluation-spherical` has the errors with and without it.

A worked example
----------------
The microscope of the group's flow experiments records at 640 nm, with
0.1732 um per pixel, in water.  The index of water at 640 nm is 1.332
(1.331 to 1.332 in the data of Hale, Daimon and Kedenburg, as compiled in the
refractiveindex.info database), against 1.340 at the 447 nm of the reference,
which is where the reference's 1.34 comes from.  Relative to the reference:

============================================  =====
Pixel in reference pixels (the scale)         2.505
Wavelength in the medium, camera / reference  1.440
============================================  =====

so a particle that the reference instrument sees with ``a_p`` = 1 um is
1.44 um in this one, and the sizes that the networks were trained for become

====================================  ============  =============
..                                    reference     this camera
====================================  ============  =============
Radius ``a_p`` [um]                   0.2 to 5.5    0.29 to 7.9
Height [um] (not ``z_p``)             5 to 320      7.2 to 461
Height ``z_p`` [camera pixels]        104 to 6,670  42 to 2,660
====================================  ============  =============

The index relative to the medium is kept, so an ``n_p`` of 1.50 in the
reference is 1.491 in this water, and the standard limit of 1.8 is 1.789.  The
scale of 2.505 is at the limit of the 2.5 that the networks were trained on:
the Localizer resizes the frame by 0.2%, and the outer fringes of a large
hologram are sampled barely twice per period.  This is the edge of what the
shipped networks are meant for, and results on such an instrument are to be
checked (:doc:`../evaluation`).

Limits
------
The conversion is exact for the Lorenz-Mie theory of an ideal sphere.  It
does not describe aberrations (a spherical one can be corrected,
:ref:`units-spherical`), the noise and the response of a camera, or the
dispersion of the refractive indexes of the particle and the medium, which
differ between 447 nm and 640 nm.  A particle may also fall outside the
sizes and heights that the networks were trained for once it is converted.
