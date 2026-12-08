Architecture
============

CATCH is two machine-learning components, a Localizer and an Estimator,
that turn a hologram into the information a fit needs to start.  This page
describes them at the highest level and fixes the vocabulary the rest of the
documentation uses.

.. figure:: ../images/architecture.svg
   :alt: Block diagram: a hologram frame enters the Localizer, whose centers
         go to the Estimator, whose ranked starts can go to an external
         fitter.  The two form CATCH, with an instrument interface at its
         boundary, inside the CATCHapp pipeline.
   :align: center
   :width: 100%

   The components of CATCH (solid) and what lies around them (dashed).

The components
--------------
A :class:`~CATCH.Localizer.Localizer` takes a normalized frame and returns
the center of every hologram in it, with a confidence.  A network
predicts a heatmap of centers; the position of each peak is then refined from
the symmetry of the hologram.

An :class:`~CATCH.Estimator.Estimator` takes the frame and one center at a
time and returns a ranked list of *starts*: values of the axial position
``z_p``, radius ``a_p`` and refractive index ``n_p`` that are close enough
to the truth for a fit of the Lorenz-Mie theory to lock on.  A network
proposes candidates from the hologram's radial profile, and each candidate is
checked against that profile with a Lorenz-Mie model before it is ranked.
The check is physics, not learning, and it is what lets the Estimator
reject a network's confident mistakes.

Both networks are trained on synthetic holograms (:doc:`../training`) and
evaluated on simulated scenes and on real frames (:doc:`../evaluation`).

The boundary
------------
CATCH ends at the starts.  What it returns is where the particles are and
what to try first; it does not return fitted values.

The *instrument interface* sits on the boundary.  The networks work in
the pixels of a reference instrument (:data:`CATCH.lib.instruments.REFERENCE`),
and a hologram depends on the instrument only through the size of a pixel in
wavelengths of the medium.  Frames are converted to the reference on the
way in and the estimates are converted back, so that everything a user passes
or receives is in the units of the camera (:doc:`../conventions`).

The *fitter* is outside CATCH.  Any fitter that accepts a starting point can
use the starts; we use pylorenzmie, and holopy would serve as well.
:class:`~CATCH.CATCHapp.CATCHapp` runs the Localizer and the Estimator on a
frame and, with ``fit=True``, passes the starts to pylorenzmie and chooses
among the fits.  That option is a convenience: it needs the ``fit`` extra,
and nothing in the Localizer or the Estimator depends on it.

Vocabulary
----------
CATCH
    The Localizer and the Estimator.
Localizer
    The component that finds the centers of the holograms in a frame.
Estimator
    The component that proposes starts for one particle.
start
    A set of ``z_p``, ``a_p`` and ``n_p`` from which a fit is begun.  The
    Estimator returns several for each particle, ranked.
reference instrument
    The instrument whose pixels the networks use, fixed by a wavelength of
    0.447 um in a medium of index 1.34 and a pixel of 0.048 um.
CATCHapp
    The pipeline that runs a frame through CATCH and, if asked, hands the
    starts to a fitter.
fitter
    Software that refines a start by fitting the Lorenz-Mie theory to the
    hologram.  Not part of CATCH.

Pages
-----
.. toctree::
   :maxdepth: 1

   localizer
   estimator
   units
   fitting
