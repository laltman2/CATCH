Conventions
===========

Images
------
The models expect a *normalized* hologram: the recorded image divided by
the background, with a background of 1.  The median of a hologram is its
background, so a frame whose median is not near 1 (an 8-bit image with a
background of 100, as a normalized hologram is often stored, or a 12-bit one
with a background of 1000) is divided by its median.  If the camera has a
black level (dark count), subtract it from the image and from the background
before dividing (:doc:`quickstart`).

The pixels that are NaN or infinite, such as the ones where a division by a
background of zero was made, are not data: they are left out of the profiles
and of the fits, and counted in ``saturated`` with the pixels of the camera
that are at its limit.  An array of three dimensions whose last axis is 3 or
4 is one color image (its first channel is used); any other is a stack of
images.

Units
-----
Lengths are in micrometers, except coordinates in an image and the axial
position ``z_p``, which are in pixels of the camera.  ``z_p`` is positive:
the particles are above the focal plane.

The networks work in pixels of a *reference instrument* (a wavelength of
0.447 um in water, n_m = 1.34, and 0.048 um per pixel;
:data:`CATCH.lib.instruments.REFERENCE`).  A hologram depends on the instrument
only through the size of a pixel in wavelengths of the medium, so CATCH
converts between the two (:mod:`CATCH.lib.instruments`): the index relative to
the medium is what is kept, and the standard range of the index (up to 1.8
in water) is a range of the relative index.

Ranges
------
The shipped networks were trained on spheres of radius 0.2 to 5.5 um, index
1.38 to 2.5 and height 5 to 320 um (at the reference wavelength), on frames
with pixels of 1 to 2.5 reference pixels, noise of 1.5 to 7% (1.5 to 6% for
the profiles of the Estimator), overlapping
holograms, particles at the edges, and imperfect normalization.  They are
most reliable for *standard* particles: heights of 10 um or more, index up
to 1.8, at least 100 pixels from an edge and 150 pixels from a neighbor.

Models
------
A model is a directory that holds ``weights.pt`` and
``configuration.json``: ``models/localizer/<name>`` for the Localizer
(the threshold of the detections, the guard of the centers, the range of
scales) and ``models/estimator/<name>`` for the Estimator (the reference
instrument, the number of starts, the standard range of the index, the
range of scales), and ``models/height/<name>`` for the network that an
instrument with spherical aberration needs (the largest aberration).  The
training commands write models in this form.
