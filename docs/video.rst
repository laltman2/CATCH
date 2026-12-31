Characterize the particles in a video
=====================================

A flow carries particles through the field of view, and each of them is
recorded a few times.  One command takes the video and the microscope, and
gives the size and the refractive index of every particle:

.. code-block:: sh

   pip install "catch-python[video]"
   python -m CATCH.video flow.avi results --instrument 0.447 0.120 1.34 \
       --dark 30

The instrument is the wavelength [um], the size of a pixel [um] and the index
of the medium.  ``--dark`` is the gray level that the camera records without
light.  Give it: a wrong level changes the contrast of the holograms, and with
it every size.  Reading a video needs `FFmpeg <https://ffmpeg.org>`_.

The same from Python, where the video can also be an array of ``uint8`` with
the shape (frames, rows, columns):

.. code-block:: python

   from CATCH.video import FlowAnalyzer, write

   if __name__ == '__main__':          # it starts other processes
       analyzer = FlowAnalyzer(
           dict(wavelength=0.447, magnification=0.120, n_m=1.34), dark=30)
       results = analyzer.analyze('flow.avi')
       print(results.particles)
       write(results, 'results')

What it does
------------
1. **Background.**  Each frame is divided by the median of the frames around
   it, or by that of the whole video if the particles are too slow to leave
   their places in that time.
2. **Detection.**  The Localizer finds the particles in every frame.
3. **Estimates.**  Each pixel is given to the nearest particle, and the average
   over rings of the pixels of a particle is its profile, from which the
   Estimator proposes starts.
4. **Tracks.**  The detections of one particle are linked.  Something that
   stays in its place, such as dirt, is not fitted.
5. **Fits.**  A particle is fitted in up to five frames, away from the edges and
   from neighbors if possible, with all its pixels.  The solutions in the
   frames have to be of the same kind.  A particle that was seen once is
   fitted too.
6. **Checks.**  The frames of a particle test the errors, and the rings test
   the microscope.

The results
-----------
``report.md`` has the checks, the warnings and a figure.  ``particles.csv`` has
one row for each particle:

================== ==========================================================
``status``         ``ok``; ``single``, good but seen once; ``doubtful``;
                   ``faint``, too weak to characterize, and perhaps not a
                   particle; ``no fit``
``a_p``, ``n_p``   radius [um] and refractive index
``da_p``, ``dn_p`` their errors, multiplied by as much as the frames of the
                   particles disagree
``sd_a``, ``sd_n`` their standard deviations among the frames
``disagreement``   mean square of the differences among the frames, in units
                   of the errors
``z_p``            height [pixels]
``signal``         signal-to-noise ratio of the hologram
``noise``          what the fit leaves in a pixel [background]
``unexplained``    share of the power of the center of the hologram that the
                   fit leaves
``flags``          why a particle is not ``ok``, and what else to know
``alternatives``   other solutions, and how much worse they are
``detections``     frames in which it was seen; ``frames``, in which it was
                   fitted; ``first``, the first of those
================== ==========================================================

The flags ``ambiguous`` (a solution that differs by a wavelength of delay is
nearly as good), ``limit`` (the solution is at the end of the range) and
``misfit`` (the fit leaves too much) make a particle ``doubtful``.  ``edge``,
``neighbor`` and ``varies`` do not.

``fits.csv`` has a row for each fit in each frame, and ``detections.csv`` one for
each detection.

.. _video-two-pass:

Particles that overlap
----------------------
The rings of a hologram reach farther than the distance between the particles
of most samples.  The pixels nearest to a neighbor are left out of a fit, but
the outer rings of the neighbor are still in the others, and change the size by
up to a few percent.  ``--two-pass`` fits all the particles, subtracts from each
image the holograms of the neighbors that it has found, with their interference,
and fits again:

.. code-block:: sh

   python -m CATCH.video flow.avi results --instrument 0.447 0.120 1.34 \
       --dark 30 --two-pass

It takes longer, and more of the particles can be characterized
(:ref:`evaluation-videos`).  It can be combined with ``--spherical``.  From
Python it is :class:`~CATCH.video.TwoPassFlowAnalyzer.TwoPassFlowAnalyzer`, and
for an aberrated microscope a class that inherits from both:

.. code-block:: python

   from CATCH.video import AberratedFlowAnalyzer, TwoPassFlowAnalyzer

   class MyAnalyzer(TwoPassFlowAnalyzer, AberratedFlowAnalyzer):
       pass

.. _video-spherical:

A microscope with spherical aberration
--------------------------------------
Spherical aberration moves the rings, and the sizes are then wrong by several
percent or more, often without a sign in the report but many ``doubtful``
particles.  Add ``--spherical``:

.. code-block:: sh

   python -m CATCH.video flow.avi results --instrument 0.447 0.120 1.34 \
       --dark 30 --spherical

The aberration is measured from the particles of the video
(:doc:`calibration`), and the starts and the fits use it.  With
``--spherical 1.5`` the given value is used, for a microscope that has been
measured.  From Python:

.. code-block:: python

   from CATCH.video import AberratedFlowAnalyzer

   if __name__ == '__main__':
       analyzer = AberratedFlowAnalyzer(
           dict(wavelength=0.447, magnification=0.120, n_m=1.34), dark=30)
       results = analyzer.analyze('flow.avi')
       print(analyzer.calibration)

The instrument can have a ``spherical``, which is then used.  If the
measurement is doubtful, the report says so and why.  The accuracy is in
:ref:`evaluation-calibration`.

.. _video-subclass:

A microscope that is not ideal
------------------------------
:class:`~CATCH.video.FlowAnalyzer.FlowAnalyzer` assumes an ideal microscope.
It reports what does not agree with that and corrects nothing.  The report
tells what to look for:

* **The contrast of the rings, or the fitted radius, changes along the flow.**
  A particle does not change as it crosses the image, so the microscope does.
* **The outer rings are weaker than the inner ones.**  The motion during the
  exposure or the aperture of the objective can do this.
* **The frames of a particle disagree** by much more than their errors.

A correction belongs in a subclass, which overrides one of the hooks and
names what it does in ``corrections``, for the report:

* ``characterize()``: what to learn about the microscope from the video, before
  the analysis;
* ``optimizer()``: how the microscope records the hologram of a sphere;
* ``normalize()``: the images from the gray levels;
* ``background()``: the background of a whole video;
* ``estimate()``: the starts of the fits;
* ``fit()``: the fits of all the particles.

This one describes a microscope whose rings have less contrast than those of
an ideal one, by a factor that has been measured:

.. code-block:: python

   from pylorenzmie.analysis import RadialOptimizer
   from CATCH.video import FlowAnalyzer

   class WeakRings(RadialOptimizer):
       def record(self, field, dx, dy, z_p):
           return 1 + 0.9 * (super().record(field, dx, dy, z_p) - 1)

   class MyMicroscope(FlowAnalyzer):
       corrections = ('rings with 90% of the contrast',)

       def optimizer(self):
           return WeakRings(super().optimizer().model, radius=self.radius)

The classes have to be in a file that the other processes can import.

Limits
------
* The particles move along the rows or the columns of the camera.
* The sample has spheres, or particles whose holograms are like those of a
  sphere: the results are then those of the *effective* sphere.
* CATCH proposes starts for radii up to 5 um, and the fits end at 8 um.
