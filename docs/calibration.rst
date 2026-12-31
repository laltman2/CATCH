Measure the spherical aberration
================================

A microscope with spherical aberration records rings that are not where the
theory of an ideal microscope puts them, and the estimates are off by several
percent unless the instrument has its ``spherical``
(:ref:`units-spherical`).  The calibrator measures this coefficient from
ordinary holograms.  It fits the aberration to each particle, together with
the properties of the particle, and finds the value on which they agree.  Do
it once
for a microscope, an objective and a setting of its collar.

It needs pylorenzmie 4.2 (the ``fit`` extra):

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
   result = Calibrator(app)(frames)      # workers=8 is faster
   print(result)
   if not result.problem:
       app.instrument['spherical'] = result.spherical

For a video of a flow, the analyzer can do this itself
(:ref:`video-spherical`).

Which holograms to use
----------------------
* **Several frames, and tens of particles.**  One frame of a few particles is
  usually enough for an ideal hologram, but not for a recorded one.
* **Particles near the focal plane.**  The aberration moves their rings the
  most, and hardly moves those of a distant particle.  A mix of heights is
  best.
* **A clean background.**  The size of the particles does not have to be known.

When to trust the result
------------------------
``result.problem`` says why a result is doubtful: too few particles determine
the aberration, it is larger than CATCH corrects, or the particles disagree by
more than half a wavelength.  In the last case the microscope has another
defect, the background has errors, or the particles are not spheres.  The
value may still describe the microscope better than none.
``result.particles`` has the value that each particle prefers and how well it
determines it (``error``): look at a histogram of those with a small error.

The uncertainty comes from the scatter of the particles.  It does not count an
error that they share.  An error of 10% in the size of a pixel moves the result
by up to a third of a wavelength.  :ref:`evaluation-calibration` has the errors
on simulated and on recorded holograms.

.. automodule:: CATCH.customization.calibrate
   :members: Calibrator, descend, weighted_median, read, flatten, grayscale
   :special-members: __call__

.. autoclass:: CATCH.customization.calibrate.Calibration
