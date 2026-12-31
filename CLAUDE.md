# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with
code in this repository.

## Overview

CATCH (Characterizing And Tracking Colloids Holographically) finds colloidal
particles in in-line holographic microscopy images and proposes starts for
Lorenz-Mie fits of `z_p`, `a_p`, `n_p` good enough to lock on. Version 3: a
heatmap **Localizer** (CenterNet-style, with sub-cell offsets) and a profile
**Estimator** (radial profile -> 64 network candidates -> each checked against
the profile with a batched GPU Lorenz-Mie model -> ranked starts);
`CATCHapp.analyze(fit=True)` also fits from every start (pylorenzmie) and
chooses with `selection.select`. Networks work in pixels of a reference
instrument (0.447 um, 0.048 um/px, n_m 1.34) and are meant for instruments
whose pixel is 1-2.5 reference pixels (`lib.instruments.pixel_ratio`; tested on
simulated scenes of a few instruments and on real frames of two, so the claim
for other instruments is open). Trained on synthetic data.

`pyproject.toml` holds the packaging, ruff, pytest, coverage and pyright
settings; extras are `fit` (pylorenzmie), `train` (pylorenzmie), `video`, `onnx`,
`dev` and `docs`. Tests are in `tests/` (run `python -m pytest --cov`), CI is
`.github/workflows/test.yml` (ruff, actionlint, pyright, Sphinx, tests on
Python 3.11-3.14 on Linux, a job that installs the wheel and uses it from
outside the checkout, and a job with the lowest versions of the dependencies,
whose pins `tests/test_packaging.py` compares with the lower bounds in
`pyproject.toml`) and `macos.yml` (the tests on macOS, for which a release does
not wait), and the documentation is in `docs/`. CATCH 2 (YOLOv5 Localizer, crop
Estimator) was removed in 3.0; its baseline numbers are in
`benchmarks/catch-2.0.0`.

`DECISIONS.md` has the choices that have been made and the measurements behind
them: read it before reopening one, and add to it when a choice is settled.
Measurements, dates and history do not belong in a guide of `docs/`
(`docs/evaluation.rst`, which reports the performance, is the exception).

## Package layout

The package is `src/CATCH` (a `src` layout: `pip install -e ".[dev,train]"`
makes `CATCH` importable, the checkout can have any name, and the tests run
against the installed package). The repository root holds the project: `docs/`,
`tests/`, `tutorials/`, `benchmarks/`, `devel/`. Scripts are run as modules,
e.g. `python -m CATCH.CATCHapp` (runs `example()` on
`docs/images/test_image_large.png`, so only from a checkout). `CATCH` exports
the classes `CATCHapp`, `Localizer` and `Estimator`, which shadow their modules
as attributes: get a module with `importlib.import_module('CATCH.Localizer')`
(the tests do). The paths below are relative to `src/CATCH`.

## Architecture

- `CATCHapp.py` — `CATCHapp(lmodel, emodel, instrument, device, nprocs,
  compile, rings=10, npixels=4000)`: `analyze(images, fit=False, nrange=None,
  explore=0, noise=None, saturation=None)` returns one row per particle:
  `label, confidence, x_p, y_p, bbox, edge, saturated, snr, quality, z_p, a_p,
  n_p, framenum, misfit, starts` (+ `selection.COLUMNS` with `fit=True`).
  `bbox` and the crops of the fits are squares of twice the radius of the
  `rings`-th (default 10) bright ring of the best start (CATCH 2 used about 9;
  fewer rings make fits less sensitive to background errors, aberrations and
  neighbors, see the CHANGELOG); the fit uses a random subset of `npixels`
  pixels of its crop; `z_p` in camera pixels. Images: normalized to a
  background of 1; a frame whose median is not near 1 is divided by its median;
  pixels that are not finite are left out.
- `Localizer.py` — `Localizer(model, device)`: `networks.DetectorNet` peaks
  above `threshold`, then `symmetry_center` (masked FFT autocorrelation, 256
  px) kept only within `guard` (1 px) of the detector's center; frames outside
  the trained `scales` are resized. Images of one shape are batched, and the
  network is in half precision on a GPU; `detect` and `polish` are the two steps
  for programs that run them in different processes. Also `normalize`,
  `default_device`,
  `model_directory` (a model is a name in `cfg_<kind>/` or a directory path).
- `Estimator.py` — `Estimator(model, device, compile)`: `profiles.Profiler`
  (polar sampling, nearest pixel, nanmedian) -> `networks.ProfileNet`
  candidates -> `misfits` (robust, every 4th radius, `lorenzmie.RadialModel`)
  -> top 3 + best 2 in the preferred `n_p` range (standard <= 1.8, or a prior
  `nrange`; a scan of `a_p` x `n_p` supplies them if none; `explore` adds
  distinct-`a_p` starts). `estimate_profiles(measure, count, ...)` does the same
  with profiles that the caller measures on the radii it is asked for. Outputs
  in the camera's units via
  `instruments.from_reference`.
- `lib/` — the internals: `networks.py` (both networks), `profiles.py`,
  `resample.py` (`resize`: `cv2.resize` `INTER_AREA` and `INTER_CUBIC` in
  torch, for the Localizer), `lorenzmie.py` (Mie coefficients vectorized in
  numpy, radial field in torch, one `torch.compile`d step per partial wave,
  phase factored out; float64 except on MPS; ported from pylorenzmie with its
  author's permission for MIT use; the coefficients are right where the size
  parameter is a multiple of pi, as pylorenzmie's are since 3.16.2: the upward
  recurrence of D3 is direct (`D3 = 1/(n/x - D3) - n/x`) and
  `psi[1] = sin(x)/x - cos(x)`, because the product that gave D3 and the
  cotangent of the downward recurrence divide by `sin(x)`; a test checks them
  against scipy and for smoothness at 3, 5 and 10 pi), `selection.py` (the
  choice among fits and the ambiguity, a lower bound), `fitter.py` (pylorenzmie
  fits from starts; `evaluation.fitting` re-exports `fit`, `fit_particle`),
  `instruments.py` (conversion between instruments, `REFERENCE`) and
  `aberration.py` (`aberrated_radii`: the rings moved by an optional
  `spherical` of the instrument, with pylorenzmie's `Distorted`; the
  Estimator gets the height that places them from `networks.HeightNet`, loaded
  only then; the fits keep the coefficient, and the ONNX export refuses it;
  `AberratedModel`: the profiles that an aberrated microscope records, for the
  training of the HeightNet).
  Shapes are
  padded to fixed chunks so compiled kernels are not rebuilt.
- `models/localizer/`, `models/estimator/`, `models/height/` — the trained
  models:
  `<name>/weights.pt` + `configuration.json` (the default is `default`; it
  records `weights_sha256`, which a test checks, which `training` records for a
  run's weights, and which `Localizer` and `Estimator` verify at load
  (`Localizer.verify_weights`; a configuration without it, as in a run in
  progress, is not checked) + `MODEL_CARD.md` for the shipped one (what it
  does, its data and training, its evaluation and limits; update it, and the
  hash in both places, when the weights change; the cards are in the repository
  and not in the docs).
- `customization/` — adapting CATCH to an instrument; the package holds
  `training/` and `evaluation/`, which a user of the shipped models never
  imports (`import CATCH` loads neither; a test checks). They are run as
  `python -m` commands.
- `customization/training/` — `frames.py` (synthetic frames at a per-frame
  pixel scale, log-uniform heights, faint particles, imperfect normalization),
  `localizer.py`, `estimator.py` and `height.py` (`python -m
  CATCH.customization.training.localizer|estimator|height OUT --steps N [--init
  default]`; write a model directory, resume from `state.pt`, log
  `eval.jsonl`), `synth.py` (`Distribution`, `Renderer`, `sample_particles`,
  `FORBIDDEN_SEEDS`). Set `PYLORENZMIE_BACKEND=torch` to render on a GPU.
- `customization/evaluation/` — the scene harness (`scene_run.py`): pipelines
  `truth`, `oracle` (`estimator_on_truth`, the Estimator at true centers;
  `--estimator analytic|de` uses `crops_on_truth` with the pylorenzmie
  references), `catch` (`CATCHapp`), `recorded` (`detect_images.py` output);
  fits from the estimate (`--starts`, `--grid`, `--loss`, `--scan`), lock-on =
  radius within 5 nm. That is as precise as a fit of one noisy scene can be
  only at low noise: the error of the fitted radius is about 0.2 times the
  noise (0.009 um at noise 0.05, 0.002 um at 0.01, measured 2026-12-20), so a
  test of a fit of one scene uses low noise (`tests/test_other_instrument.py`:
  radius 1.05 um, noise 0.01) and a rate over many particles is the measure of
  the pipeline. `sets.py` defines `dev` and the frozen `test` set (compare
  finished versions only; `sets.verify` is a test). `paired.py`, `centers.py`,
  `scan.py`, `matching.py`, `cases.py`, `extent.py` (`feature_extent`: the 20th
  zero crossing, about 10 bright rings, of a hologram). `flows.py` simulates
  videos and scores the `FlowAnalyzer` on them (recall, precision, tracks, and
  whether what it trusts is right). Baselines in `benchmarks/`.
- `customization/calibrate.py` — `Calibrator(app)(images)` (`python -m
  CATCH.customization.calibrate FILES --instrument W M N`): the `spherical` of
  a microscope from all the particles: each is fitted with its own aberration
  (`descend`, along the valley where the height makes up for it, from five
  starts of the Estimator), and the result is their median, weighted by how
  well each determines it; `problem` says why a result is doubtful. Needs
  pylorenzmie 4.2 (`RadialOptimizer`).
- `customization/options.py` — the command-line options that mean the same in
  several commands (`--instrument`); those of the training commands are in
  `training/common.py`.  `evaluation/detect_images.py` keeps a copy because it
  runs with older versions of CATCH.  An option that shares only its name stays
  in its command.
- `customization/export.py` — `export(path, shape, instrument, count)` (`python
  -m CATCH.customization.export`, the `onnx` extra): both networks, the peaks,
  a refinement of the centers and the radial profiles as one ONNX graph that
  OpenCV runs; no Lorenz-Mie check, no resizing, no saturation mask. Tests run
  the file if OpenCV or ONNX Runtime is installed, as in CI.
- `video/` — `FlowAnalyzer(instrument, dark).analyze(video)` and `python -m
  CATCH.video VIDEO OUT --instrument W M N`: the particles of a flow (the
  `video` extra: numba, matplotlib, pylorenzmie 4.2 for `RadialOptimizer`;
  FFmpeg; `import CATCH` does not load it, a test checks). It assumes an ideal
  microscope and corrects nothing: a correction goes in a subclass that
  overrides a hook (`characterize`, `optimizer`, `normalize`, `background`,
  `estimate`, `fit`) and names it in `corrections`. `AberratedFlowAnalyzer`
  (`--spherical [VALUE]`) is the first: it measures the aberration of the video
  with the `Calibrator` if the instrument has none. `TwoPassFlowAnalyzer`
  (`--two-pass`) overrides `fit`: it subtracts the fitted neighbors and fits
  again; a class can inherit from both. An *analyzer* takes a video
  and gives what is resolved in time or averaged over a trajectory; there is no
  class for the video itself. `background.py` (moving median), `profiles.py`
  (each pixel to the nearest particle; averages directly on the rings of the
  network),
  `linking.py`, `fitting.py` (one particle in several views, all on the same
  kind of solution; `ring_contrast`), `reading.py`, `report.py`. The network
  runs in the main process while others polish centers and measure profiles;
  they are a `ProcessPoolExecutor`, because a `Pool` whose processes cannot
  start hangs.
- `docs/images/` — example holograms. Media files live only under `docs/`.
- `tutorials/` — the notebook `tutorials/Using_CATCH.ipynb`, written for CATCH
  3 and run with its outputs saved (rerun it when the output of `CATCHapp`
  changes); not part of the library API.
- `docs/` — Sphinx sources (`conf.py` mocks torch and pylorenzmie; built with
  warnings as errors).
- `devel/` — git-ignored research scripts and runs (the experiments behind
  3.0).

## Style and quality standards

CATCH follows the conventions of the other Grier-group projects (QVideo,
pylorenzmie; their `CLAUDE.md` files are the reference). Apply them to new
and modified code; do not reformat untouched code as a side effect.

- Single quotes for strings, including docstrings.
- Maximum line length is 79 characters (PEP 8).
- American English spelling everywhere: *color*, *normalize*, *center*,
  *gray*, *behavior*.
- NumPy-style docstrings (`Parameters`, `Returns`, `Raises`, `Notes`), with
  default values and units in `Parameters`. Lengths are in micrometers
  except pixel coordinates.
- `snake_case` for attributes (CATCH has no Qt classes, so the QVideo
  camelCase rule does not apply). Type-annotate public signatures.
- Linting is `ruff check .` with the rules of the group: the `[tool.ruff]`
  block is written by `~/python/tools/sync_ruff.py`, so change it there and
  never in `pyproject.toml` alone.  Fix findings rather than silencing them; a
  class-level list or dict is a tuple or a `ClassVar`. Scratch directories
  named `devel/` are git-ignored and never committed.
- Tests use `unittest` run by `pytest`, with `tests/` as `testpaths`. Always
  mock hardware and heavy models (trained weights: use
  `tests/random_models.py`; the exceptions are `tests/test_shipped_models.py`,
  which loads the shipped weights and analyzes the example hologram, to catch a
  bad weights file, and `tests/test_docs.py`, which runs the Python examples of
  the README and of `docs/` as they are printed), mark `if __name__ ==
  '__main__':` guards `# pragma: no cover`, and keep test data under
  `tests/data/`. The group's coverage floor is 95%, set just below the measured
  value so that regressions are visible.
- Media files (PNG, JPG, GIF, AVI, MP4) belong only under `docs/`.
- Version lives in one place, `version` in `pyproject.toml`.
  `CATCH.__version__` reads it through `importlib.metadata` (`'unknown'` in
  an uninstalled checkout) and `docs/conf.py` reads the file, because the
  documentation is built without installing CATCH.  Do not duplicate it
  elsewhere.  After changing it, refresh the editable install
  (`pip install -e . --no-deps`), which is what `importlib.metadata`
  serves.  `CITATION.cff` carries the version of the last release:
  `update-citation.yml` writes it and the date when a tag is pushed, so
  never edit them by hand (a test checks only that the cited version is not
  ahead of `pyproject.toml`).
- Dependencies have lower bounds only, never upper caps (those are for
  the user's environment to decide): `numpy>=1.26` and `pandas>=2.1` as in
  pylorenzmie, which the `fit` and `train` extras install anyway,
  `pillow>=10` (as pylorenzmie), `torch>=2.4`.  The code uses only
  `pandas.DataFrame/concat`, `PIL.Image` to read and write the example and
  harness images, and the plain numpy and torch API; the bounds are the
  group's, and the CI job `minimum` tests them.  CATCH
  does not depend on OpenCV: `lib/resample.py` resizes with torch.
- Pyright (pinned in CI) checks the library and the tests; fix findings
  rather than silencing them.

Releasing: the distribution is `catch-python` (import name `CATCH`); a tag
`vX.Y.Z` pushed after CI is green on `master` runs `publish.yml` (waits for the
Tests workflow, trusted publishing to PyPI, GitHub release) and
`update-citation.yml`; the steps are in `CONTRIBUTING.md`. Nothing is published
until the PyPI project has a trusted publisher.
