'''Fits of one particle in several images

A particle that is seen several times is fitted in each of the images, and the
solutions have to be of the same kind: spheres that delay the light by a
different number of wavelengths can have nearly the same hologram, and what
one image cannot decide, all of them together often can.
'''
from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from pylorenzmie.analysis.RadialOptimizer import (
    RadialOptimizer, Solution, distinct)

#: solutions that are compared in all the images
KEPT = 5
#: solutions that differ by less than this in the radius [um] and in the
#: refractive index are the same
SAME = .012, .02
#: fewest pixels of a part of the hologram that is judged by itself
FEWEST = 200


class View(NamedTuple):
    '''A particle in an image

    Attributes
    ----------
    image : numpy.ndarray
        Normalized hologram, ``nan`` where it is not that of the particle
        (:func:`CATCH.video.profiles.isolate`).
    x_p, y_p : float
        Center [pixels].
    starts : list of tuple
        ``z_p`` [pixels], ``a_p`` [um] and ``n_p``.
    rank : float
        How clearly the particle is seen: the solutions are looked for in
        the clearest views.
    '''
    image: np.ndarray
    x_p: float
    y_p: float
    starts: Sequence[tuple[float, float, float]]
    rank: float


@dataclass
class Fit:
    '''The fit of one view

    Attributes
    ----------
    values : numpy.ndarray
        ``x_p``, ``y_p``, ``z_p`` [pixels], ``a_p`` [um] and ``n_p``.
    covariance : numpy.ndarray
        Of the values, shape (5, 5).
    noise : float
        Root-mean-square of what the fit leaves in a pixel [background].
    signal : float
        Signal-to-noise ratio of the hologram.
    unexplained, error : float
        Share of the power of the center of the hologram that the fit
        leaves, and its standard error.
    '''
    values: np.ndarray
    covariance: np.ndarray
    noise: float
    signal: float
    unexplained: float
    error: float


@dataclass
class Alternative:
    '''Another solution for the same particle

    Attributes
    ----------
    z_p, a_p, n_p : float
        Medians over the views.
    sigmas : float
        How much worse it is than the best solution, in standard errors.
    waves : float
        How many wavelengths more it delays the light.
    '''
    z_p: float
    a_p: float
    n_p: float
    sigmas: float
    waves: float


@dataclass
class Fits:
    '''The solution for a particle

    Attributes
    ----------
    views : list of Fit
        One for each view.
    alternatives : list of Alternative
        Other solutions, best first.
    '''
    views: list[Fit]
    alternatives: list[Alternative] = field(default_factory=list)

    @property
    def ambiguous(self) -> bool:
        '''Another solution, which differs by whole wavelengths, is nearly
        as good'''
        return any(a.sigmas < 3. and abs(a.waves) > .5
                   for a in self.alternatives)


def fit_views(optimizer: RadialOptimizer,
              views: Sequence[View]) -> Fits | None:
    '''Fit a particle in all its views

    Parameters
    ----------
    optimizer : pylorenzmie.analysis.RadialOptimizer
        Describes the microscope.
    views : sequence of View
        The particle in different images.

    Returns
    -------
    fits : Fits | None
        None if there is no solution.

    Raises
    ------
    ValueError
        If a view has too few pixels.
    '''
    fitters = [copy(optimizer).load(v.image, v.x_p, v.y_p) for v in views]
    clearest = np.argsort([-v.rank for v in views])
    found: list[Solution] = []
    for k in clearest[:2 if len(views) > 2 else 1]:
        solutions = fitters[k].search(views[k].starts)
        found.extend(Solution(s.values, s.cost - solutions[0].cost)
                     for s in solutions)
    branches = []
    for start in distinct(found, .04, .03)[:KEPT]:
        solutions = []
        for fitter, view in zip(fitters, views, strict=True):
            profile = fitter.fit_profile(start.values, 8)
            solutions.append(fitter.fit(
                [view.x_p, view.y_p, *profile.values], 5))
        branches.append(solutions)
    if not branches:
        return None
    branches.sort(key=lambda b: sum(s.cost for s in b))
    alternatives = _compare(fitters, branches)
    return Fits([_finish(f, s.values)
                 for f, s in zip(fitters, branches[0], strict=True)],
                alternatives)


def _compare(fitters: list[RadialOptimizer], branches: list[list[Solution]]
             ) -> list[Alternative]:
    '''How much worse the other solutions are than the first, from the
    scatter of the difference among the parts of the holograms'''
    instrument = fitters[0].model.instrument

    def typical(solutions: list[Solution]) -> np.ndarray:
        return np.median([s.values for s in solutions], axis=0)

    def delay(values: np.ndarray) -> float:
        return (2. * values[3] * (values[4] - instrument.n_m)
                / instrument.wavelength)

    def left(fitter: RadialOptimizer, values: np.ndarray) -> np.ndarray:
        *_, data, count = fitter.data
        return count * (data - fitter.hologram(values)) ** 2

    best = typical(branches[0])
    others = [b for b in branches[1:]
              if (abs(typical(b)[3] - best[3]) >= SAME[0]
                  or abs(typical(b)[4] - best[4]) >= SAME[1])]
    if not others:
        return []
    reference = [(left(f, s.values), f.patches(s.values),
                  f.noise(s.values) ** 2)
                 for f, s in zip(fitters, branches[0], strict=True)]
    result = []
    for branch in others:
        parts = []
        for f, s, (power, where, variance) in zip(fitters, branch, reference,
                                                  strict=True):
            excess = np.bincount(where, left(f, s.values) - power, 24)
            parts.append(excess[np.bincount(where, minlength=24) > 20]
                         / variance)
        d = np.concatenate(parts)
        error = np.sqrt(((d - d.mean()) ** 2).sum() * len(d) / (len(d) - 1))
        values = typical(branch)
        result.append(Alternative(
            z_p=float(values[2]), a_p=float(values[3]), n_p=float(values[4]),
            sigmas=float(d.sum() / error),
            waves=float(delay(values) - delay(best))))
    return result


def _finish(fitter: RadialOptimizer, values: np.ndarray) -> Fit:
    values = fitter.refine(values).values
    covariance, noise = fitter.uncertainty(values)
    *_, count = fitter.data
    power = np.sum(count * (fitter.hologram(values) - 1.) ** 2)
    unexplained, error = _unexplained(fitter, values, noise)
    return Fit(values, covariance, noise, float(np.sqrt(power)) / noise,
               unexplained, error)


def _unexplained(fitter: RadialOptimizer, values: np.ndarray,
                 noise: float) -> tuple[float, float]:
    '''Share of the power of the center of the hologram that a fit leaves

    What the fit leaves far from the center is subtracted: the noise, and
    what neighbors and the background leave everywhere.  The standard error is
    from the scatter among the directions.
    '''
    *_, data, count = fitter.data
    model = fitter.hologram(values)
    where = fitter.patches(values)

    def zones(v: np.ndarray) -> np.ndarray:
        return np.bincount(where, v, 24).reshape(3, 8)

    n = zones(count)
    # the variance of the pixels inside the averages is only noise, and an
    # average has that of a pixel over their number
    square = count * (data - model) ** 2
    pixels = count.sum()
    variance = ((noise ** 2 * pixels - square.sum())
                / max(pixels - len(count), 1.))
    left = zones(square - variance)
    power = zones(count * (model - 1.) ** 2)
    good = n > FEWEST
    if good[0].sum() < 4 or good[2].sum() < 4:
        return np.nan, np.nan
    scale = power[0][good[0]].sum() / n[0][good[0]].sum()
    center, rim = (left[i][good[i]] / n[i][good[i]] / scale for i in (0, 2))
    return (float(center.mean() - rim.mean()),
            float(np.sqrt(center.var(ddof=1) / len(center)
                          + rim.var(ddof=1) / len(rim))))


class Mean(NamedTuple):
    '''What the views of a particle say together

    Attributes
    ----------
    values, errors, scatter : numpy.ndarray
        ``a_p`` and ``n_p``: their weighted means, the errors of those, and
        the standard deviations among the views (``nan`` for one view).
    disagreement : float
        Mean square of the differences among the views in units of their
        errors, near 1 if the errors are right; ``nan`` for one view.
    '''
    values: np.ndarray
    errors: np.ndarray
    scatter: np.ndarray
    disagreement: float


def combine(views: Sequence[Fit], scale: float = 1.) -> Mean:
    '''The radius and the refractive index from all the views

    Parameters
    ----------
    views : sequence of Fit
        Fits of the same particle.
    scale : float
        Factor for the errors of the views.  Default: 1

    Returns
    -------
    mean : Mean
    '''
    x = np.array([v.values[3:] for v in views])
    # no view is better than 1 nm and 0.0001
    least = np.diag([1e-6, 1e-8])
    weights = [np.linalg.inv((v.covariance[3:, 3:] + least) * scale ** 2)
               for v in views]
    covariance = np.linalg.inv(sum(weights))
    values = covariance @ sum(w @ row
                              for w, row in zip(weights, x, strict=True))
    errors = np.sqrt(np.diag(covariance))
    if len(views) == 1:
        return Mean(values, errors, np.full(2, np.nan), np.nan)
    chi2 = sum((row - values) @ w @ (row - values)
               for w, row in zip(weights, x, strict=True))
    return Mean(values, errors, x.std(axis=0, ddof=1),
                float(chi2 / (2 * (len(views) - 1))))


def ring_contrast(optimizer: RadialOptimizer, image: np.ndarray,
                  values: Sequence[float] | np.ndarray
                  ) -> tuple[float, float]:
    '''How the contrast of the rings compares with that of a sphere

    An ideal microscope records the rings with the contrast that the theory
    gives them.  The radius and the refractive index are given, and the
    position is adjusted.

    Parameters
    ----------
    optimizer : pylorenzmie.analysis.RadialOptimizer
        Describes the microscope.
    image : numpy.ndarray
        As in :class:`View`.
    values : sequence of float
        ``x_p``, ``y_p``, ``z_p``, ``a_p`` and ``n_p``.

    Returns
    -------
    contrast : float
        Of all the rings, relative to the sphere: 0 if they are equal.
    outer : float
        Contrast of the outer rings, at angles whose sine is above 0.2, less
        that of the inner ones, below 0.14; ``nan`` if the hologram does not
        have both.
    '''
    values = np.array(values, float)
    fitter = copy(optimizer).load(image, values[0], values[1])
    x, y, _, count = fitter.data
    weight = np.sqrt(count)
    contrast, outer = np.nan, np.nan
    for _ in range(4):
        left, slopes = fitter.linearize(values)
        rings = fitter.hologram(values) - 1.
        r = np.hypot(x - values[0], y - values[1])
        sine = r / np.hypot(r, values[2])
        inner, rim = sine < .14, sine >= .2
        common = [*slopes[:3], np.ones(len(left))]

        def solve(*parts: np.ndarray, others: list = common,
                  data: np.ndarray = left) -> np.ndarray:
            matrix = np.array([*parts, *others]) * weight
            return np.linalg.lstsq(matrix.T, data * weight, rcond=None)[0]

        whole = solve(rings)
        zones = solve(rings * inner, rings * ~(inner | rim), rings * rim)
        contrast, outer = whole[0], zones[2] - zones[0]
        if min(count[inner].sum(), count[rim].sum()) < .025 * count.sum():
            outer = np.nan
        values[:3] += np.clip(whole[1:4], -5., 5.)
    return float(contrast), float(outer)
