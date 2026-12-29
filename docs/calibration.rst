Measure the spherical aberration
================================

A microscope with spherical aberration records rings that are not where the
theory of an ideal microscope puts them, and the estimates are off by several
percent unless the instrument has its ``spherical``
(:ref:`units-spherical`).  The calibrator measures this coefficient from
ordinary holograms.  It analyzes them with several values, and finds the one
with which the Lorenz-Mie theory describes all the particles best.  Do it once
for a microscope, an objective and a setting of its collar.

It needs pylorenzmie (the ``fit`` extra):

.. code-block:: sh

   python -m CATCH.customization.calibrate frames/*.png \
       --instrument 0.640 0.173 1.34

The instrument is the wavelength [um], the size of a pixel [um] and the index
of the medium.  The files are images or, if OpenCV is installed, videos, from
each of which ``--frames`` frames (10) are taken.  ``--background`` is an image
of the background and ``--dark`` is what the camera records without light.
Without a background, the median of a video is used, or the median of the
pixels of each image.

The same from Python, with normalized frames:

.. code-block:: python

   from CATCH import CATCHapp
   from CATCH.customization.calibrate import Calibrator

   app = CATCHapp()
   result = Calibrator(app)(frames)
   print(result)
   if not result.problem:
       app.instrument['spherical'] = result.spherical

Which holograms to use
----------------------
* **Several frames, and tens of particles.**  One frame of a few particles can
  be off by a wavelength or more.
* **Particles near the focal plane.**  The aberration moves their rings the
  most, and hardly moves those of a distant particle.  A mix of heights is
  best.
* **A clean background.**  The size of the particles does not have to be known.

When to trust the result
------------------------
``result.problem`` says why a result is doubtful: too few particles (those
that stand too little out of the noise are left out), a minimum
at the end of the range (then the value is only a bound), or a misfit that
hardly depends on the aberration.  In the last case, something else, such as
speckle or errors of the background, is larger than the effect of the
aberration.  Plot ``result.curve``: a good calibration has a sharp minimum.

The uncertainty comes from the scatter of the particles.  It does not count
an error that they share.  An error of 10% in the size of a pixel moves the
result by about half a wavelength.  :ref:`evaluation-calibration` has the
errors on simulated and on recorded holograms.

.. automodule:: CATCH.customization.calibrate
   :members: Calibrator, read, flatten, grayscale, minimum, interpolate
   :special-members: __call__

.. autoclass:: CATCH.customization.calibrate.Calibration
