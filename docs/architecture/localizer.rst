The Localizer
=============

A :class:`~CATCH.Localizer.Localizer` finds the holograms of particles in a
frame and returns, for each, the center ``x_p``, ``y_p`` [pixels] and a
``confidence``.  It does not measure the size or the height of a particle:
that is the Estimator's work (:doc:`../conventions`).

.. figure:: ../images/localizer.svg
   :alt: Steps of the Localizer: prepare the frame, the DetectorNet predicts
         a heatmap with offsets, peaks above a threshold are the detections,
         and each center is polished with the symmetry of the hologram.
   :align: center
   :width: 100%

   The steps of the Localizer.  Only the DetectorNet is learned.  Below, a
   frame and the heatmap that the DetectorNet makes of it (the square root
   of the score, with the peaks enlarged to be visible): each hologram is
   one bright cell.

The steps
---------
1. **Prepare.**  A frame whose median is not near 1 is divided by it, and the
   pixels that are not finite are set to 1.  A frame whose pixel is outside
   the range of scales that the network was trained on (1 to 2.5 pixels of the
   reference instrument, :doc:`../conventions`) is resized into it.
2. **DetectorNet.**  A network (:class:`~CATCH.lib.networks.DetectorNet`)
   predicts, for each cell of 4 by 4 pixels, a score that a center falls in
   the cell and the position of the center inside it.
3. **Peaks.**  The score is the sigmoid of the network's logit.  Its local
   maxima over 5 by 5 cells that are at least the ``threshold`` (0.35), up
   to the strongest 40, are the detections.  The position of each is the
   cell plus its offset, times 4 pixels, and is taken back to the
   coordinates of the original frame.
4. **Polish.**  The hologram of a sphere is symmetric under inversion about
   its center.  The peak of the masked autocorrelation of the hologram in a
   window of 256 pixels (:func:`~CATCH.Localizer.symmetry_center`) gives that
   center more precisely than the cell and offset do for most particles.  It
   strays for the large holograms of particles far above the focal plane, so
   it is used only if it lies within the ``guard`` (1 pixel) of the
   detector's center.

Images of the same shape go through steps 1 to 3 together, and on a GPU the
network runs in half precision, which gives the same detections in half the
time.  :meth:`~CATCH.Localizer.Localizer.detect` stops after step 3, and
:func:`~CATCH.Localizer.polish` is step 4 for one particle, so that a program
that reads a video can polish the centers in other processes.

A heatmap with offsets
----------------------
The DetectorNet follows CenterNet (Zhou, Wang and Krähenbühl, *Objects as
Points*, arXiv:1904.07850), which finds objects as points.  Instead of
proposing boxes and classifying them, the network predicts for every cell of
a grid the probability that the center of an object lies in it, the
*heatmap*, and a correction, the *offset*, that places the center inside the
cell more finely than the grid does.  Peaks of the heatmap are the
detections, and no box has to be matched or merged.

This suits holograms.  A hologram is symmetric about a well-defined point,
its center, while its extent runs from a few tens of pixels to more than a
thousand and has no sharp edge, so a box would be a poor description of it.
The size of a particle is not needed here, because the Estimator finds it
from the radial profile.  The network therefore has the two outputs of a
center-finder only:

* the *logit* of a center in each cell, trained against a Gaussian peak (a
  standard deviation of 1.5 cells) at each true center with the focal loss of
  CenterNet, which weighs the cells near a center less than the empty cells far
  from one; and
* the *offset*, two numbers between 0 and 1 for the position inside the cell,
  trained with an L1 loss in the cells that hold a center.

CATCH differs from the original in its network, which is smaller and made
for this task (below), and in having no output for the size of an object.
It is trained only on synthetic frames, with holograms of many sizes, heights
and faintnesses, imperfect normalization and the pixel of a random
instrument (:doc:`../training`).

The network
-----------

.. figure:: ../images/detectornet.svg
   :alt: Layers of the DetectorNet: an encoder that halves the resolution five
         times, a decoder that returns to cells of 4 pixels with skip
         connections, and two convolutional heads.
   :align: center
   :width: 100%

   The layers of the :class:`~CATCH.lib.networks.DetectorNet`.  The front face
   of a slab stands for the spatial size, its thickness for the number of
   channels.

The network is fully convolutional, so it takes a frame of any size (padded
to a multiple of 32 pixels).  Its input has three channels: the deviation
of the frame from its background, and the distances of each pixel to the
nearest vertical and horizontal edges of the frame, which tell the network
that a hologram near an edge is cut off.

The encoder halves the resolution five times, to cells of 32 pixels, while the
channels grow from 24 to 160.  Its blocks are residual and use depthwise
convolutions, which cost little.  The deepest blocks are dilated, so that
the network sees the whole of a large hologram: the rings of a particle far
from the focal plane reach hundreds of pixels from its center, and the
network has to place the center from them.

The decoder returns to cells of 4 pixels in three steps.  Each takes the
coarser features, upsamples them, and adds the features of the encoder at the
finer resolution (a skip connection), so that the coarse context that finds
the hologram is combined with the fine detail that places its center.  Two
small heads of one block and a 1 by 1 convolution produce the logits and the
offsets.
