Use without PyTorch (ONNX)
==========================

CATCH can be written to one ONNX file that takes a normalized frame and
returns the particles in it.  The file runs in OpenCV 5 or in ONNX Runtime, so
a program that uses it needs neither PyTorch nor CATCH.  OpenCV 4 cannot read
it.

**It is less accurate than CATCH.**  It finds the same particles, at the same
centers, but it leaves out the check of the candidates against the Lorenz-Mie
theory, and returns the candidate that the network prefers
(:ref:`evaluation-onnx`).  Use it to follow particles live and to size them
roughly.  Use :class:`~CATCH.CATCHapp.CATCHapp` for the properties of a
particle, for the starts of a fit, and to know whether to trust a particle
(``snr``, ``quality``).

Write the file
--------------
Writing the file needs the ``onnx`` extra (``pip install ".[onnx]"`` in a
checkout of CATCH).  A file is for one shape of the frame and one instrument:

.. code-block:: sh

   python -m CATCH.customization.export catch.onnx --shape 1024 1280 \
       --instrument 0.447 0.048 1.34

The instrument is the wavelength [um], the size of a pixel [um] and the index
of the medium (:doc:`architecture/units`), and its pixel has to be in the range
of the networks.  ``--count`` is the number of rows of the output, the most
particles that can be found in a frame (40): more are lost without a warning.
Most of the time goes into measuring that many profiles, whether or not there
are particles, so a smaller number makes a faster file.
``--lmodel`` and ``--emodel`` take models of your own (:doc:`training`).  The
same from Python:

.. code-block:: python

   from CATCH.customization.export import export

   export('catch.onnx', shape=(1024, 1280))

Use the file
------------
This program needs only NumPy and OpenCV 5:

.. code-block:: python

   import cv2
   import numpy as np

   net = cv2.dnn.readNetFromONNX('catch.onnx')

   frame = cv2.imread('docs/images/test_image_large.png',
                      cv2.IMREAD_GRAYSCALE)
   image = frame.astype(np.float32) / np.median(frame)

   net.setInput(image[None, None])
   particles = net.forward()
   for x_p, y_p, confidence, z_p, a_p, n_p in particles:
       if confidence > 0.35:
           print(f'({x_p:.1f}, {y_p:.1f}): {a_p:.2f} um, index {n_p:.3f}')

* The input is one frame of ``float32``, of shape (1, 1, rows, columns),
  **divided by its background**, so that the background is 1.  The example
  hologram has a uniform background, for which its median serves; for a camera,
  divide by an image of the background: ``(frame - dark) / (background -
  dark)``.
* The output always has ``count`` rows, in order of the confidence.  Those
  below the threshold of the Localizer, 0.35 for the shipped models, are not
  particles.
* The columns have the names and the units of the results of ``CATCHapp``:
  ``z_p`` is in pixels of the camera and ``a_p`` in micrometers.
* Pixels that the camera saturated count as they are, and so do pixels that are
  not finite: replace those before.  ``CATCHapp`` leaves both out.

The metadata of the file have the columns, the threshold, the shape and the
instrument.

.. automodule:: CATCH.customization.export
   :members: export, Pipeline, as_2d, COLUMNS, ANGLES, COUNT
   :exclude-members: forward
