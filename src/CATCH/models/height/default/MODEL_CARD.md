# Model card: height `default`

| | |
|---|---|
| Used by | `CATCH.Estimator.Estimator`, for an instrument with `spherical` |
| Version | CATCH 3.0.0 |
| Weights | `weights.pt`, 1,684,209 bytes, SHA-256 `832b46f98c4e3d38b87b1657d19fbbef8ebe198dc2e728992d13bc2545d1c0ef` |
| Network | `CATCH.lib.networks.HeightNet`, 418,049 parameters |
| License | MIT, as the package |

## What it does

It reads the radial profile of a hologram that a microscope with spherical
aberration made, and the coefficient of the aberration, and gives the height
`z_p` of the particle.  The Estimator uses the height only to find how far the
aberration moved each ring (`CATCH.lib.aberration`), measures the profile
again on the moved rings, and goes on as for an ideal microscope.  It is not
loaded for an instrument without `spherical`.

## Intended use

Spheres and pixels as for the Estimator, and aberrations within 4 wavelengths
of zero (times `(1.34 / n_m)**4` in a medium of index `n_m`); the Estimator
refuses larger ones.

## Training data

Synthetic only: the spheres, the pixels (1 to 2.5 reference pixels), the noise,
the neighbors, the edges and the saturated profiles of the Estimator (see its
card), with the profiles of pylorenzmie's `Distorted` for aberrations drawn
uniformly from -4 to 4 wavelengths.  No real image was used for training.

## Training

16,000 steps of 512 profiles, about 45 minutes on an Apple M1 Pro:
`python -m CATCH.customization.training.height OUT --steps 16000`.  The run
was given the `library.npz` of an earlier run of
`CATCH.customization.training.estimator` with the same defaults, which the
command otherwise makes itself.

## Evaluation

On 100 simulated frames (272 particles, those near edges and neighbors
included; pixels of 1 and 2.5 reference pixels), the best start of the
Estimator has a radius within 3% of the truth for this share of the particles,
with the height from the network and with the true height:

| Aberration | Network | True height |
|---|---|---|
| -4 | 72% | 75% |
| -2 | 77% | 76% |
| +2 | 69% | 68% |
| +4 | 61% | 63% |

Without aberration it is 79%.  `docs/evaluation.rst` has more.

## Known limitations

* The aberration is that of the `Distorted` model, in training and in
  evaluation.  No sample of known size has tested it with a real microscope.
* The coefficient has to be known; `CATCH.customization.calibrate` measures it.
* Positive aberrations with a coarse pixel are harder, also with the true
  height: 54% (network) and 61% (true height) at +4 with 2.5 reference pixels.

## Citation

See `CITATION.cff`.
