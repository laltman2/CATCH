# CATCH: decisions

Choices that have been made, with the reason for each, the measurements behind
it and, where there is one, what would reopen it. What changed for users is in
[CHANGELOG.md](CHANGELOG.md). *Lock on* means that the fitted radius is within
5 nm of the truth.

## Fits

- **The crop reaches the 10th bright ring, and a fit uses 4,000 pixels**
  (2026-11-21). On the 717 particles of the `dev` set, fits from five starts
  lock on for 77.4% with 10 rings, 69.7% with 20 and 70.7% with 30. With 8,000
  pixels it is 80.6% (10 rings) and 78.5% (20 rings). In simulation the gain
  comes from the density of the pixels. On 235 real isolated particles, 10
  rings gave fewer ambiguous solutions than 20 even at the same density, except
  for 3 um polystyrene, where nothing changed. For 1 um polystyrene and 3 um
  silica they also agreed better with the streaming analysis. More pixels fit
  better but take longer, so `npixels` is left to the user.
- **An index above 1.8 must earn its place** (2026-11-19). Without a prior, a
  fit of higher index is reported only if its reduced chi-squared is more than
  5% lower. Real data rarely tell the two apart better than that, and most
  samples are in the standard range. A known material is better served by
  `nrange`.
- **Fitting is optional and outside CATCH.** CATCH ends at the starts, so any
  fitter can use them, and pylorenzmie (GPL) is not a dependency of an MIT
  package.

## Saturation

- **Saturated pixels are given as a mask, not a level** (2026-11-21). After
  division by a background that is not uniform, they are not all at one level.
  With a background that varies by 25% to either side, fits lock on for 73% of
  the particles with the mask, 65% with a level of 2.55 and 55% without
  masking.
- **The shipped Estimator is trained for one camera limit, 2.55** (2026-11-21).
  A model trained for limits from 1.33 to 4 gains about 10 points at limits of
  1.3 and 1.15, but loses 6 at 2.55, the usual exposure. Reopen for a camera
  that is run with a brighter background.
- **`'saturated'` starts at 5% of the box, and `'low snr'` below 100.** The
  starts get unreliable past 5%, although fits tolerate 40%. Below a ratio of
  100, the radius is within 1% for at most 16% of the particles.

## Models

- **The best start is ranked by the theory, not by the network.** The network's
  own scores are not used, because the misfit to the measured profile can
  reject its confident mistakes.
- **The defaults of 3.0 were chosen in two steps.** The first ones (crops of 20
  rings, an Estimator that was not yet trained for saturation) locked on for
  52.9% of the 1,381 particles of the frozen test set from the best start, and
  for 56, 46 and 29% at radii of 3, 4 and 5 um. The released ones reach 67.8%,
  and 64, 77 and 78%.

## Spherical aberration

- **The aberration is undone in the profile, before the network** (2026-12-28).
  The networks stay trained on ideal holograms. A linear correction of the
  results mends the height (16.8% to 2.9% at a coefficient of 2) but hardly
  the radius (4.3% to 3.1%), probably because the estimate jumps between
  near-degenerate solutions; moving the rings gives 1.0%. Reopen if an
  artifact that does not move the rings has to be corrected.
- **A network reads the height that places the rings** (2026-12-28). The first
  version took the height from the Estimator and repeated up to three times.
  On 100 simulated frames (272 particles), one pass with the network has the
  radius within 3% for 72, 77, 69 and 61% at -4, -2, 2 and 4, where three
  passes had 51, 66, 62 and 51%, and the true height 75, 76, 68 and 63%. A
  frame with 25 particles takes 155 ms, and took 423.
- **The network does not correct the results** (2026-12-28). One that maps
  `z_p`, `a_p`, `n_p` and the coefficient to corrected values leaves a radius
  error of 1.8% at a coefficient near 2, against 0.5% with one pass, and does
  no better on its own training examples: the three numbers do not tell when
  the estimate has jumped to another solution.
- **The coefficient is given to the Estimator, not estimated with each
  particle** (2026-12-28). With a coefficient of 1 or 3 where it is 2, the
  radius is off by 1.8 to 2.5%, less than with no correction (4.3%).
- **A separate step measures the coefficient, from all the particles**
  (2026-12-29, `customization/calibrate.py`). It belongs to the microscope, so it
  needs no network of its own.
- **Each particle is fitted with its own coefficient, and the result is their
  weighted median** (2026-12-31). The first version scanned the coefficient with
  the Estimator and took the minimum of the mean misfit. It was off by up to 0.10
  in simulation, where the fits are off by up to 0.025, and on oil droplets it
  went to the end of the range or missed the value of silica spheres by up to
  1.6 (now 0.3 to 0.7). A free coefficient in an ordinary fit stays where it
  starts, because the height makes up for it: the fit has to go along the
  valley, from several starts. Without the weights, faint and distant particles,
  which hardly depend on the coefficient, spoil the scatter (4.6 and not 0.6
  on a recorded video).
- **The aberration of the 3 um flow videos is open** (2026-12-28). Fits of 48
  particles with one shared coefficient prefer 2 to 3, by 4 to 5% of the cost
  and for every particle, but then find a radius of 1.60 um or more where
  the nominal one is 1.5 um. The certified size of the spheres would decide.

## Videos

- **What takes a video is an analyzer, and a video has no class of its own**
  (2026-12-31). A particle crosses many frames, so its results do not belong to
  a frame, and the frames of a long video do not fit in memory. A list-like
  interface to the file would add nothing.
- **The analyzer assumes an ideal microscope, and corrections are subclasses**
  (2026-12-31). Corrections that were tuned to one recording did not carry over
  to the next. The core is judged on ideal scenes and reports what does not
  agree with an ideal microscope.
- **The fit uses all the pixels, averaged in small sectors**
  (pylorenzmie's `RadialOptimizer`, 2026-12-31). It takes 0.11 s where a fit of
  the same pixels one by one takes 2.9 s, with the same precision.
- **The starts come from the shipped Estimator, with profiles that average all
  the pixels** (2026-12-31). On ideal scenes a fit from them reaches what a fit
  from the truth reaches for 97% of the particles at 0.120 um per pixel and 95%
  at 0.048. Averages directly on the rings of the network are needed: with
  profiles interpolated from rings of one pixel it was 69% for large particles.
- **A wrong height does not cut a track** (2026-12-31). The height of a
  detection is an estimate that is sometimes quite wrong. When it could veto a
  link, a simulated particle in a slow flow (0.5 to 3 pixels per frame, 3% wrong
  heights) was cut into 3 or 4 tracks, and now it is one, without a wrong link.
  A recorded video of a crowded, slow flow has 193 tracks and not 444. The
  results do not depend on how much a wrong height counts, from 3 to 5 of the 6
  that end a link.

- **The second pass is a subclass, and not the default** (2026-12-31).
  `TwoPassFlowAnalyzer` subtracts the fitted holograms of the neighbors, with
  their interference, and fits again. In all eight simulated flows more of the
  particles are trusted and right (57 to 80% in the crowded one, 86 to 97% in
  the usual one), for 1.4 to 2 times the time. Two recorded videos gain little:
  219 to 221 of 564 droplets are `ok`, and 19 to 27 of 131 silica spheres, whose
  images depart from the ideal in other ways. The pixels nearest to a neighbor
  are used again after the subtraction: when they stayed cut out, fewer
  particles were characterized (77 and not 79% in the crowded flow). A third
  pass gave 84% there and was not adopted, because it takes as long again;
  `passes` sets it.
- **The aberrated analyzer and the calibrator are one measurement**
  (2026-12-31). `AberratedFlowAnalyzer` gives frames of its video to the
  `Calibrator`. With the measured value 96 to 98% of simulated particles have a
  radius within 1%, as with the true one; without a correction 3 to 6%.

## ONNX file

- **The file leaves out the Lorenz-Mie check** (2026-12-28). It keeps the
  networks in a form that OpenCV runs without PyTorch, and the coefficients of
  the theory are not simple to write in ONNX. The cost is in
  `docs/evaluation.rst`. Reopen if a program without PyTorch needs starts for
  fits.
- **The file measures medians and refines the centers** (2026-12-28). With
  neither, 46% of 267 particles had a radius within 1%; with a linear fit of
  the asymmetry and medians, 71%. A median over 512 directions does slightly
  worse than one over 1,024, and 2,048 do no better.
- **The centers are refined over 128 rings, without a limit** (2026-12-28).
  Fewer rings (24 to 64), or a return to the center of the detector when it
  moves by more than 1 pixel as in the Localizer, are no better on simulated
  scenes, and on crowded videos of 3 um silica they agree less with the fits
  (0.50 to 0.83 pixels, against 0.48; 0.76 without refinement, 0.35 for
  CATCH).
- **The file has 40 rows by default** (2026-12-28), as the Localizer. Those
  videos have up to 31 particles in a frame, and particles beyond the number
  of rows are lost silently. The cost is time: 0.5 s for a frame with 40 rows
  and 0.2 s with 10, in OpenCV on an Apple M1 Pro.
- **The older exporter of PyTorch writes it** (2026-12-28). The newer one
  (`dynamo=True`) crashed the interpreter on this network with torch 2.16.
  Reopen when PyTorch removes the older one.
- **The file needs OpenCV 5** (2026-12-28). OpenCV 4.14 stops at the first
  operation of the detector that clips a constant.
