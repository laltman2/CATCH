'''The analyzer for particles whose holograms overlap

The rings of a hologram reach much farther than the distance between the
particles of most samples.  :class:`~CATCH.video.FlowAnalyzer.FlowAnalyzer`
leaves out the pixels that are nearest to a neighbor, but the outer rings of
the neighbor are still in the others.  When all the particles have been
fitted, their holograms are known, and those of the neighbors can be
subtracted:

1. a particle that was not fitted in a frame of interest is placed in it;
2. the holograms of all the particles are subtracted from each frame,
   together with the interference among them;
3. each particle is added to what is left, and is fitted again.
'''
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from copy import copy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from CATCH.video.FlowAnalyzer import (
    FlowAnalyzer, Movie, _centers, _isolated, _shared)
from CATCH.video.fitting import Fits, View, fit_views

logger = logging.getLogger(__name__)

#: rows of an image from which the holograms are subtracted together: with
#: large arrays the processes wait for the memory
ROWS = 16
#: a particle is placed no farther than this from where it was detected
#: [pixels]
SHIFT = 3.

#: what can go wrong in a fit
_ERRORS = ArithmeticError, ValueError, np.linalg.LinAlgError


class TwoPassFlowAnalyzer(FlowAnalyzer):
    '''Characterizes particles in a video, and subtracts their neighbors

    It is a :class:`~CATCH.video.FlowAnalyzer.FlowAnalyzer` that fits the
    particles again.

    Attributes
    ----------
    passes : int
        Number of times that the particles are fitted, with the first.
        Default: 2
    '''

    passes = 2

    def fit(self, movie: Movie, detections: pd.DataFrame,
            plan: Mapping[int, Sequence[int]]) -> dict[int, Fits | str]:
        '''Fits of all the particles, without their neighbors

        Parameters
        ----------
        movie, detections, plan
            As for :meth:`CATCH.video.FlowAnalyzer.FlowAnalyzer.fit`.

        Returns
        -------
        fits : dict
            Likewise.
        '''
        fits = super().fit(movie, detections, plan)
        for _ in range(1, self.passes):
            fits = self._again(movie, detections, plan, fits)
        return fits

    def _again(self, movie: Movie, p: pd.DataFrame,
               plan: Mapping[int, Sequence[int]],
               fits: dict[int, Fits | str]) -> dict[int, Fits | str]:
        '''Another pass; a particle that has no neighbors, or that cannot be
        fitted without them, keeps its fits'''
        near = 2. * self.radius * self.unit
        neighbor = p.neighbor.to_numpy()
        crowded = [k for k, fit in fits.items() if not isinstance(fit, str)
                   and (neighbor[plan[k]] < near).any()]
        if not crowded:
            return fits
        centers = _centers(p)
        frames = sorted({centers[i][0] for k in crowded for i in plan[k]})
        when = p.framenum.to_numpy()
        spheres = self._place(movie, p, plan, fits, centers,
                              np.flatnonzero(np.isin(when, frames)))
        path = Path(f'{movie.images.filename}.left')
        np.memmap(path, np.float16, 'w+', shape=movie.images.shape)
        list(movie.pool.map(_subtract, [
            (path, f, [spheres[i] for i in np.flatnonzero(when == f).tolist()
                       if i in spheres]) for f in frames]))
        tasks = [(path, [(centers[i][0], spheres[i], float(p.snr[i]))
                         for i in plan[k]]) for k in crowded]
        again = zip(crowded, movie.pool.map(_fit_alone, tasks), strict=True)
        result = fits | {k: new for k, new in again if new is not None}
        logger.info('fitted again without their neighbors: %d particles',
                    len(crowded))
        return result

    def _place(self, movie: Movie, p: pd.DataFrame,
               plan: Mapping[int, Sequence[int]],
               fits: dict[int, Fits | str], centers: dict[int, Any],
               rows: np.ndarray) -> dict[int, np.ndarray]:
        '''``x_p``, ``y_p``, ``z_p``, ``a_p`` and ``n_p`` for the detections
        of some rows: from the fits, or fitted from what is known of the
        particle; without those that this cannot find'''
        spheres, typical = {}, {}
        for k, fit in fits.items():
            if not isinstance(fit, str):
                own = [v.values for v in fit.views]
                spheres.update(zip(plan[k], own, strict=True))
                typical[k] = np.median(own, axis=0)[2:]
        others = [int(i) for i in rows if i not in spheres]
        tasks = [(*centers[i], typical.get(p.track[i], p.starts[i][0]))
                 for i in others]
        placed = movie.pool.map(_locate, tasks, chunksize=2)
        spheres.update((i, v) for i, v in zip(others, placed, strict=True)
                       if v is not None)
        return spheres


# In the processes

def _locate(task: tuple[int, int, np.ndarray, Sequence[float]]
            ) -> np.ndarray | None:
    '''A fit of a particle in a frame, from a sphere that is nearly right'''
    frame, k, centers, start = task
    try:
        optimizer = copy(_shared['optimizer']).load(
            _isolated(frame, k, centers), *centers[k])
        profile = optimizer.fit_profile(start, 6)
        values = optimizer.fit([*centers[k], *profile.values], 4).values
    except _ERRORS:
        return None
    shift = np.hypot(*(values[:2] - centers[k]))
    return values if shift < SHIFT else None


def _subtract(task: tuple[Path, int, list[np.ndarray]]) -> None:
    '''Writes the image of a frame less the holograms of its particles'''
    path, frame, spheres = task
    images, optimizer = _shared['images'], _shared['optimizer']
    reach = _shared['radius']
    left = np.memmap(path, np.float16, 'r+', shape=images.shape)
    _, height, width = images.shape
    fields = [optimizer.field(v[2:], reach) for v in spheres]
    for top in range(0, height, ROWS):
        y = np.arange(top, min(top + ROWS, height), dtype=float)
        total = np.zeros((3, len(y), width), complex)
        # what a hologram has besides the intensity of the scattered light
        rest = np.zeros((len(y), width))
        for (x_p, y_p, z_p, *_), field in zip(spheres, fields, strict=True):
            away = max(y[0] - y_p, y_p - y[-1], 0.)
            if away >= reach:
                continue
            half = (reach ** 2 - away ** 2) ** .5
            x = np.arange(max(int(x_p - half), 0),
                          min(int(x_p + half) + 1, width), dtype=float)
            if not len(x):
                continue
            dx = np.tile(x - x_p, len(y))
            dy = np.repeat(y - y_p, len(x))
            e = field(dx, dy)
            image = optimizer.record(e, dx, dy, z_p) - 1. - _intensity(e)
            where = slice(int(x[0]), int(x[-1]) + 1)
            total[:, :, where] += e.reshape(3, len(y), len(x))
            rest[:, where] += image.reshape(len(y), len(x))
        rows = slice(top, top + len(y))
        left[frame, rows] = images[frame, rows] - rest - _intensity(total)


def _intensity(field: Any) -> np.ndarray:
    return (field.real ** 2 + field.imag ** 2).sum(axis=0)


def _fit_alone(task: tuple[Path, list[tuple[int, np.ndarray, float]]]
               ) -> Fits | None:
    '''The fits of a particle that is added to what is left of the images'''
    path, rows = task
    optimizer, radius = _shared['optimizer'], _shared['radius']
    left = np.memmap(path, np.float16, 'r', shape=_shared['images'].shape)
    views = []
    try:
        for frame, values, rank in rows:
            x_p, y_p, z_p, *_ = values
            image = np.full(left.shape[1:], np.nan, np.float32)
            window = tuple(slice(max(int(c - radius) - 2, 0),
                                 max(int(c + radius) + 3, 0))
                           for c in (y_p, x_p))
            image[window] = left[frame][window]
            y, x = np.nonzero(np.isfinite(image))
            dx, dy = x - x_p, y - y_p
            field = optimizer.field(values[2:], 1.5 * radius)
            image[y, x] += optimizer.record(field(dx, dy), dx, dy, z_p) - 1.
            views.append(View(image, x_p, y_p, [tuple(values[2:])], rank))
        return fit_views(optimizer, views)
    except _ERRORS:
        return None
