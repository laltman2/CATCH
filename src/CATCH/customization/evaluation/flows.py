'''The video analyzer on simulated flows whose particles are known

Every particle of a flow has its own size, index, height and speed.  The
microscope is ideal, or has a spherical aberration; the camera has a dark
level, 8 bits and an uneven light.  The benchmark asks what a user would:

* are the particles found, and is what is found a particle?
* is each particle followed as one?
* are its radius and index right, and does the analyzer know when they are
  not?

.. code-block:: sh

   python -m CATCH.customization.evaluation.flows OUT --flows usual fast

Needs the ``video`` extra.
'''
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import time
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from CATCH.customization.evaluation.matching import match
from CATCH.customization.evaluation.scenes import render

logger = logging.getLogger(__name__)

#: gray levels: of the light, and of the camera without it
LIGHT, DARK = 100., 10.
#: holograms reach this far [wavelengths in vacuum]
REACH = 112.8
#: a detection is of a particle that is no farther [wavelengths in vacuum]
GATE = 2.
#: a characterization is right within these: relative radius, and index
RIGHT = .01, .003
#: and near enough for a fit of the whole image to finish within these
CLOSE = .05, .02

BLUE = dict(wavelength=.447, magnification=.120, n_m=1.34)
FINE = dict(wavelength=.447, magnification=.048, n_m=1.34)
RED = dict(wavelength=.640, magnification=.1732, n_m=1.34)


@dataclass(frozen=True)
class Flow:
    '''A flow between two walls, which carries particles along y

    Attributes
    ----------
    instrument : dict
        ``wavelength``, ``magnification``, ``n_m`` and perhaps ``spherical``.
    density : float
        Particles in an image, about.
    speed : float
        Largest, midway between the walls [pixels per frame].
    frames : int
        Length of the video.
    radii, indexes, heights : tuple of float
        Ranges of the particles: the radius [um] is uniform in its
        logarithm, the index and the height [um] are uniform.
    noise : float
        Standard deviation of the noise [background].
    shape : tuple of int
        Rows and columns of an image.
    seed : int
        Of the random numbers.
    '''
    instrument: Mapping[str, float] = field(default_factory=lambda: BLUE)
    density: float = 8.
    speed: float = 100.
    frames: int = 120
    radii: tuple[float, float] = (.3, 4.)
    indexes: tuple[float, float] = (1.38, 1.6)
    heights: tuple[float, float] = (20., 120.)
    noise: float = .05
    shape: tuple[int, int] = (1024, 1280)
    seed: int = 1

    @property
    def unit(self) -> float:
        '''The wavelength in vacuum [pixels]'''
        return (self.instrument['wavelength']
                / self.instrument['magnification'])

    def truth(self) -> pd.DataFrame:
        '''Where every particle is in every frame

        Returns
        -------
        truth : pandas.DataFrame
            ``framenum``, ``particle``, ``x_p``, ``y_p`` and ``z_p``
            [pixels], ``a_p`` [um], ``n_p``, and ``inside``: the center is in
            the image.  The others are near enough to be seen in it.
        '''
        g = np.random.default_rng(self.seed)
        rows, columns = self.shape
        reach = REACH * self.unit
        way = self.speed * (self.frames - 1)
        length = rows + 2. * reach + way
        count = round(self.density * length / rows)
        depth = g.uniform(.05, .95, count)
        low, high = np.asarray(self.heights) / self.instrument['magnification']
        p = pd.DataFrame(dict(
            particle=range(count),
            x_p=g.uniform(0., columns - 1., count),
            start=g.uniform(-reach - way, rows + reach, count),
            speed=4. * self.speed * depth * (1. - depth),
            z_p=low + depth * (high - low),
            a_p=np.exp(g.uniform(np.log(self.radii[0]),
                                 np.log(self.radii[1]), count)),
            n_p=g.uniform(self.indexes[0], self.indexes[1], count)))
        q = pd.concat([p.assign(framenum=f, y_p=p.start + f * p.speed)
                       for f in range(self.frames)], ignore_index=True)
        q = q.loc[(q.y_p > -reach) & (q.y_p < rows - 1 + reach)].copy()
        q['inside'] = (q.y_p >= 0) & (q.y_p <= rows - 1)
        return q.drop(columns=['start', 'speed']).reset_index(drop=True)

    def record(self, truth: pd.DataFrame, workers: int = 8) -> np.ndarray:
        '''The video

        Parameters
        ----------
        truth : pandas.DataFrame
            The particles (:meth:`truth`).
        workers : int
            Processes.  Default: 8

        Returns
        -------
        levels : numpy.ndarray of uint8, shape (frames, rows, columns)
        '''
        tasks = [(self, f, truth.loc[truth.framenum == f])
                 for f in range(self.frames)]
        if workers <= 1:
            return np.array([_frame(t) for t in tasks])
        with ProcessPoolExecutor(
                workers, multiprocessing.get_context('spawn')) as pool:
            return np.array(list(pool.map(_frame, tasks)))


def _frame(task: tuple[Flow, int, pd.DataFrame]) -> np.ndarray:
    '''A frame of a video'''
    flow, number, particles = task
    g = np.random.default_rng((flow.seed, number))
    rows, columns = flow.shape
    y, x = np.mgrid[:1.:rows * 1j, :1.:columns * 1j]
    light = LIGHT * (1. + .1 * x - .1 * y * y + .03 * np.sin(40. * (x + y)))
    image = (render(particles, flow.shape, flow.noise, g, flow.instrument)
             if len(particles)
             else 1. + flow.noise * g.normal(size=flow.shape))
    return np.clip(np.round(light * image + DARK), 0, 255).astype(np.uint8)


#: the flows of the benchmark: one that is usual, and what is different
FLOWS: dict[str, Flow] = dict(
    usual=Flow(),
    fine=Flow(FINE, heights=(20., 80.)),
    red=Flow(RED),
    crowded=Flow(density=25., frames=60),
    fast=Flow(speed=200., density=8., frames=60),
    slow=Flow(speed=5., density=20., frames=150),
    small=Flow(radii=(.2, .6), indexes=(1.38, 1.5)),
    aberrated=Flow(dict(BLUE, spherical=2.)))


def identify(detections: pd.DataFrame, truth: pd.DataFrame,
             gate: float) -> np.ndarray:
    '''The particle that each detection is of

    Parameters
    ----------
    detections : pandas.DataFrame
        ``framenum``, ``x_p`` and ``y_p``.
    truth : pandas.DataFrame
        As from ``Flow.truth``.
    gate : float
        Largest distance [pixels].

    Returns
    -------
    particle : numpy.ndarray of int
        -1 for a detection that is of none.
    '''
    result = np.full(len(detections), -1)
    frames = dict(tuple(truth.groupby('framenum')))
    when = detections.framenum.to_numpy()
    x = detections[['x_p', 'y_p']].to_numpy(float)
    for f in np.unique(when):
        here, rows = frames.get(f), np.flatnonzero(when == f)
        if here is None:
            continue
        pairs = match(here[['x_p', 'y_p']], x[rows], gate)
        result[rows[pairs.detection]] = here.particle.to_numpy()[pairs.truth]
    return result


def score(results: Any, truth: pd.DataFrame,
          gate: float) -> tuple[dict[str, Any], pd.DataFrame]:
    '''How well a video was analyzed

    Parameters
    ----------
    results : CATCH.video.FlowAnalyzer.Results
        Of the analyzer.
    truth : pandas.DataFrame
        As from ``Flow.truth``.
    gate : float
        Largest distance of a detection from its particle [pixels].

    Returns
    -------
    score : dict
        ``recall`` of the particles inside the images and ``precision`` of
        the detections; ``pieces``, the tracks of a particle, and ``mixed``,
        the share of the tracks that have several particles; ``trusted``, the
        share of the particles of the fits that are ``ok`` or ``single``;
        ``right``, the share of those whose radius and index are right
        (``RIGHT``), and ``close``, near enough to be polished
        (``CLOSE``); ``wrong``, the share of those that are not right, by
        more than three of the stated errors; ``characterized``, the share of
        all the particles in the images that are trusted and right; the
        median errors ``a_p`` (relative) and ``n_p`` of the trusted, and
        ``pull``, the typical error in units of the stated one.
    particles : pandas.DataFrame
        The table of the results, with ``true``, the number of the particle,
        ``true_a_p``, ``true_n_p`` and ``right``.
    '''
    p = results.detections
    own = identify(p, truth, gate)
    inside = truth[truth.inside]
    seen = set(zip(p.framenum, own, strict=True))
    found = np.array([key in seen for key in
                      zip(inside.framenum, inside.particle, strict=True)])
    q = p.assign(true=own)[own >= 0]
    pieces = q.groupby('true').track.nunique()
    mixed = q.groupby('track').true.nunique() > 1
    table = results.particles.copy()
    fits = results.fits.assign(
        true=own[p.index.get_indexer(results.fits.detection)])
    table['true'] = table.particle.map(
        fits.groupby('particle').true.agg(lambda v: v.mode().iloc[0])
        ).fillna(-1).astype(int)
    sphere = truth.groupby('particle')[['a_p', 'n_p']].first()
    for name in ('a_p', 'n_p'):
        table['true_' + name] = table.true.map(sphere[name])
    a = table.a_p / table.true_a_p - 1.
    n = table.n_p - table.true_n_p
    table['right'] = (abs(a) < RIGHT[0]) & (abs(n) < RIGHT[1])
    close = (abs(a) < CLOSE[0]) & (abs(n) < CLOSE[1])
    trusted = table.status.isin(['ok', 'single'])
    good = trusted & table.right
    covered = (abs(a * table.true_a_p) < 3. * table.da_p) & (
        abs(n) < 3. * table.dn_p)
    wrong = trusted & ~table.right & ~covered
    pull = abs(a * table.true_a_p / table.da_p)[good].median() / .6745
    return dict(
        particles=int(inside.particle.nunique()),
        detections=len(p),
        recall=float(found.mean()), precision=float((own >= 0).mean()),
        pieces=float(pieces.mean()), mixed=float(mixed.mean()),
        trusted=float(trusted.mean()), right=float(good.sum()
                                                   / max(trusted.sum(), 1)),
        close=float((trusted & close).sum() / max(trusted.sum(), 1)),
        wrong=float(wrong.sum() / max(trusted.sum(), 1)),
        characterized=(table.true[good].nunique()
                       / inside.particle.nunique()),
        a_p=float(abs(a[trusted]).median()),
        n_p=float(abs(n[trusted]).median()), pull=float(pull),
        status=table.status.value_counts().to_dict()), table


def main(argv: list[str] | None = None) -> None:
    '''Analyze some of the flows, and write their scores

    Parameters
    ----------
    argv : list[str] | None
        Command line.  Default: None, ``sys.argv``
    '''
    from CATCH.video.__main__ import kind_of
    parser = argparse.ArgumentParser(
        description=(__doc__ or '').split('\n')[0])
    parser.add_argument('out', type=Path, help='directory for the results')
    parser.add_argument('--flows', nargs='+', choices=FLOWS,
                        default=list(FLOWS))
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--two-pass', action='store_true',
                        help='with the TwoPassFlowAnalyzer')
    parser.add_argument('--videos', type=Path, default=None,
                        help='directory that keeps the simulated videos')
    a = parser.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name in a.flows:
        flow = FLOWS[name]
        truth = flow.truth()
        file = a.videos / f'{name}.npy' if a.videos else None
        if file is not None and file.exists():
            levels = np.load(file)
        else:
            levels = flow.record(truth, a.workers)
            if file is not None:
                file.parent.mkdir(parents=True, exist_ok=True)
                np.save(file, levels)
        # the analyzer is not told the aberration
        optics = {k: v for k, v in flow.instrument.items()
                  if k != 'spherical'}
        kind = kind_of('spherical' in flow.instrument, a.two_pass)
        analyzer = kind(optics, DARK, workers=a.workers)
        start = time.perf_counter()
        results = analyzer.analyze(levels)
        seconds = time.perf_counter() - start
        rows[name], table = score(results, truth, GATE * flow.unit)
        rows[name].update(seconds=round(seconds, 1), frames=flow.frames)
        table.drop(columns='alternatives', errors='ignore').to_csv(
            a.out / f'{name}.csv', index=False)
        (a.out / 'scores.json').write_text(json.dumps(rows, indent=1) + '\n')
        print(name, json.dumps(rows[name]), flush=True)


if __name__ == '__main__':  # pragma: no cover
    main()
