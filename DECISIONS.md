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
