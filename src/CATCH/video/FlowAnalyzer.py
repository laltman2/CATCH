'''From a video of particles in a flow to their sizes and refractive indexes

The steps:

1. **Background.**  Each frame is divided by the median of the frames around
   it.
2. **Detection.**  The network of :class:`CATCH.Localizer.Localizer` finds the
   particles.
3. **Estimates.**  The radial profile of each hologram is measured with all
   the pixels that are nearest to it, and
   :class:`CATCH.Estimator.Estimator` proposes starts for a fit.
4. **Tracks.**  The detections of the same particle are linked.
5. **Fits.**  Each particle is fitted in some of its views, with all the
   pixels, by pylorenzmie's ``RadialOptimizer``, and the views have to agree
   on the kind of solution.  A particle that was seen once is fitted too.
6. **Checks.**  The views of a particle test the errors, and the contrast of
   the rings tests the microscope.

:class:`FlowAnalyzer` assumes an ideal microscope.  It reports what it finds
wrong and corrects nothing.  What a real one needs goes in a subclass that
overrides a *hook* and says so in :attr:`FlowAnalyzer.corrections`.
'''
from __future__ import annotations

import logging
import multiprocessing
import os
import shutil
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import (
    Future, ProcessPoolExecutor, ThreadPoolExecutor)
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pylorenzmie.analysis import RadialOptimizer
from pylorenzmie.theory import LorenzMie

from CATCH.CATCHapp import CATCHapp
from CATCH.lib.profiles import isolate
from CATCH.Localizer import polish
from CATCH.video import profiles
from CATCH.video.background import MovingMedian, median
from CATCH.video.fitting import (
    Fits, View, combine, fit_views, ring_contrast)
from CATCH.video.linking import link, stationary
from CATCH.video.reading import SATURATED, read_video

logger = logging.getLogger(__name__)

#: frames that are prepared together, that share a background, and that one
#: process looks at
BLOCK, STEP, GROUP = 50, 5, 8
#: frames whose median is the background of the whole video
WHOLE = 61
#: a particle has to move this far while the background is taken [wavelengths
#: in vacuum]
CLEAR = 80.
#: fewest views that test the errors, and particles that have as many
VIEWS, TESTED = 3, 10

#: a fit of a kind that is not to be trusted
DOUBTFUL = 'ambiguous', 'limit', 'misfit'

#: the thread libraries, of which each process needs one thread
_THREADS = ('OMP_NUM_THREADS', 'NUMBA_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
            'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')


@dataclass
class Results:
    '''What a analyzer finds in a video

    Attributes
    ----------
    particles : pandas.DataFrame
        One row for each particle (see :doc:`/video`).
    fits : pandas.DataFrame
        One row for each fit of a particle in a frame.
    detections : pandas.DataFrame
        One row for each detection in each frame.
    summary : dict
        How the video was analyzed, the results of the checks and the
        warnings.
    crops : dict
        Holograms of some of the particles, for a figure.
    '''
    particles: pd.DataFrame
    fits: pd.DataFrame
    detections: pd.DataFrame
    summary: dict[str, Any]
    crops: dict[int, np.ndarray] = field(default_factory=dict)


@dataclass
class Movie:
    '''A video that is being analyzed

    Attributes
    ----------
    levels : numpy.ndarray
        Gray levels, of the shape (frames, rows, columns).
    images : numpy.memmap
        The normalized images, a file that the processes share.
    saturation : int
        The level at which a pixel counts as saturated.
    pool : concurrent.futures.ProcessPoolExecutor
        The processes.
    '''
    levels: np.ndarray
    images: np.memmap
    saturation: int
    pool: ProcessPoolExecutor


class FlowAnalyzer:
    '''Characterizes the particles in a video

    Parameters
    ----------
    instrument : mapping
        ``wavelength`` [um], ``magnification`` [um/pixel] and ``n_m``.
    dark : float | None
        What the camera records without light [gray levels].  Default: None,
        which is 0 with a warning.
    polarization : float
        Direction of the polarization of the light, from the x axis of the
        camera [rad].  Default: 0
    workers : int
        Processes for the fits.  Default: 8, or the number of processors if
        that is less.
    app : CATCH.CATCHapp.CATCHapp | None
        The networks.  Default: None, the default ones.

    Attributes
    ----------
    corrections : tuple of str
        For a subclass: what it corrects, for the report.
    aberrated : bool
        For a subclass: it uses the ``spherical`` of the instrument.
    radius : float
        Of the holograms that are analyzed [wavelengths in vacuum].
    reach : float
        A neighbor takes the pixels nearest to it up to this distance
        [wavelengths in vacuum].
    margin : float
        A particle nearer to an edge of the image is marked [wavelengths in
        vacuum].
    views : int
        Largest number of frames in which a particle is fitted.
    faint : float
        Signal-to-noise ratio below which a particle is not characterized.
    misfit : float
        Share of the power of the center of a hologram that a good fit may
        leave, beyond two standard errors.
    window : int
        Frames before and after each one for its background.
    '''

    corrections: tuple[str, ...] = ()
    aberrated = False
    radius = 112.8
    reach = 35.
    margin = 16.
    views = 5
    faint = 80.
    misfit = .1
    window = 48

    def __init__(self,
                 instrument: Mapping[str, float],
                 dark: float | None = None,
                 polarization: float = 0.,
                 workers: int = 8,
                 app: CATCHapp | None = None) -> None:
        if instrument.get('spherical') and not self.aberrated:
            raise ValueError('FlowAnalyzer is for an ideal microscope: use '
                             'AberratedFlowAnalyzer for one with a spherical '
                             'aberration')
        self.instrument = {k: float(v) for k, v in instrument.items()}
        self.dark = dark
        self.polarization = polarization
        self.workers = max(min(workers, os.cpu_count() or 1), 1)
        self.app = app or CATCHapp(instrument=self.instrument)

    @property
    def unit(self) -> float:
        '''The wavelength in vacuum [pixels]'''
        return (self.instrument['wavelength']
                / self.instrument['magnification'])

    # Hooks: what a subclass overrides for a microscope that is not ideal

    def optimizer(self) -> RadialOptimizer:
        '''How the microscope records the hologram of a sphere

        Returns
        -------
        optimizer : pylorenzmie.analysis.RadialOptimizer
            For another microscope, one whose model has a spherical
            aberration, or a subclass that overrides ``record``.
        '''
        model = LorenzMie()
        for name in ('wavelength', 'magnification', 'n_m'):
            setattr(model.instrument, name, self.instrument[name])
        model.instrument.polarization = self.polarization
        return RadialOptimizer(model, radius=self.radius)

    def normalize(self, levels: np.ndarray,
                  background: np.ndarray) -> np.ndarray:
        '''Images with a background of 1

        Parameters
        ----------
        levels : numpy.ndarray, shape (frames, rows, columns)
            Gray levels of the camera.
        background : numpy.ndarray, shape (rows, columns)
            Their background, without the dark level.

        Returns
        -------
        images : numpy.ndarray of float32
        '''
        dark = self.dark or 0.
        return ((levels - dark) / np.maximum(background, 1.)
                ).astype(np.float32)

    def background(self, levels: np.ndarray) -> np.ndarray:
        '''The background of a whole video, without the dark level

        Parameters
        ----------
        levels : numpy.ndarray, shape (frames, rows, columns)
            Gray levels of the camera.

        Returns
        -------
        background : numpy.ndarray, shape (rows, columns)
            The median of some of the frames.
        '''
        return median(levels[_spread(len(levels), WHOLE)]) - (self.dark or 0.)

    def estimate(self, measured: Sequence[profiles.Profile | None]
                 ) -> list[list[tuple[float, float, float]]]:
        '''Starts of fits for some particles

        Parameters
        ----------
        measured : sequence of CATCH.video.profiles.Profile | None
            The radial profile of each hologram.

        Returns
        -------
        starts : list of list of tuple
            For each profile, ``z_p`` [pixels], ``a_p`` [um] and ``n_p`` of
            its starts, best first.
        '''
        starts: list[list[tuple[float, float, float]]] = [[] for _ in measured]
        good = [i for i, p in enumerate(measured) if p is not None]

        def measure(radii: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            kept = [p for p in measured if p is not None]
            parts = [p.on(r) for p, r in zip(kept, radii, strict=True)]
            value, seen, count = zip(*parts, strict=True)
            return np.array(value), np.array(seen), np.array(count)

        found = self.app.estimator.estimate_profiles(
            measure, len(good), self.app.instrument)
        for i, s in zip(good, found.starts, strict=True):
            starts[i] = s
        return starts

    def fit(self, movie: Movie, detections: pd.DataFrame,
            plan: Mapping[int, Sequence[int]]) -> dict[int, Fits | str]:
        '''Fits of all the particles

        Parameters
        ----------
        movie : Movie
            The images, and the processes for the work.
        detections : pandas.DataFrame
            Of all the frames, with ``framenum``, ``x_p``, ``y_p``, ``track``,
            ``starts`` and ``snr``.
        plan : mapping
            For each particle, the rows of the detections to be fitted.

        Returns
        -------
        fits : dict
            For each particle, a :class:`~CATCH.video.fitting.Fits` with a
            view for each of those rows, or why there is none.
        '''
        p = detections
        margin, near = self.margin * self.unit, 1.08 * self.reach * self.unit
        rank = (p.snr * np.minimum(p.edge / (2.5 * margin), 1.)
                * np.minimum(p.neighbor / (1.5 * near), 1.))
        centers = _centers(p)
        tasks = [[(*centers[i], p.starts[i], float(rank[i])) for i in rows]
                 for rows in plan.values()]
        return dict(zip(plan, movie.pool.map(_fit, tasks), strict=True))

    def characterize(self, levels: np.ndarray, saturation: int) -> None:
        '''Learn about the microscope from the video, before the analysis

        An ideal microscope has nothing to be learned.

        Parameters
        ----------
        levels : numpy.ndarray, shape (frames, rows, columns)
            Gray levels of the camera.
        saturation : int
            The level at which a pixel counts as saturated.
        '''

    # The analysis

    def __call__(self, video: str | Path | np.ndarray,
                 frames: int = 0) -> Results:
        '''Characterizes the particles in a video

        Equivalent to :meth:`analyze`.
        '''
        return self.analyze(video, frames)

    def analyze(self, video: str | Path | np.ndarray,
                frames: int = 0) -> Results:
        '''Characterizes the particles in a video

        Parameters
        ----------
        video : str | pathlib.Path | numpy.ndarray
            A file that FFmpeg can read, or gray levels of ``uint8`` with
            the shape (frames, rows, columns).
        frames : int
            Analyze the first frames only.  Default: 0, all of them

        Returns
        -------
        results : Results
            Its files are written by :func:`CATCH.video.report.write`.

        Raises
        ------
        ValueError
            If the video cannot be read, or has no particles.
        '''
        clock = _Clock()
        with self._opened(video, frames) as movie:
            clock.lap('read')
            p, about = self._find(movie)
            clock.lap('detect')
            plan = self._plan(p)
            logger.info('%d detections, %d particles', len(p), len(plan))
            fits = self.fit(movie, p, plan)
            clock.lap('fit')
            contrast = self._contrast(movie, p, plan, fits, about['axis'])
            clock.lap('check')
            name = 'array' if isinstance(video, np.ndarray) else str(video)
            results = self._results(p, plan, fits, contrast,
                                    dict(video=name, **about))
            results.crops = _crops(results, movie.images, self.unit)
        results.summary['seconds'] = clock.laps
        return results

    @contextmanager
    def _opened(self, video: str | Path | np.ndarray,
                frames: int) -> Iterator[Movie]:
        '''The video, a file for its normalized images and the processes'''
        directory = Path(tempfile.mkdtemp(prefix='catch_'))
        pool = None
        try:
            if isinstance(video, np.ndarray):
                if (video.ndim != 3 or video.dtype != np.uint8
                        or not video.size):
                    raise ValueError('a video is an array of uint8 of the '
                                     'shape (frames, rows, columns)')
                levels = video[:frames or None]
                saturation = SATURATED
            else:
                levels, saturation = read_video(video, directory / 'levels',
                                                frames)
            self.characterize(levels, saturation)
            path = directory / 'images'
            images = np.memmap(path, np.float16, 'w+', shape=levels.shape)
            pool = self._pool(path, levels.shape)
            yield Movie(levels, images, saturation, pool)
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)
            shutil.rmtree(directory, ignore_errors=True)

    def _pool(self, path: Path, shape: tuple[int, ...]
              ) -> ProcessPoolExecutor:
        '''Processes that share the images, with one thread for each'''
        before = {name: os.environ.get(name) for name in _THREADS}
        os.environ.update(dict.fromkeys(_THREADS, '1'))
        try:
            pool = ProcessPoolExecutor(
                self.workers, multiprocessing.get_context('spawn'), _setup,
                (path, shape, self.optimizer(), self.radius * self.unit,
                 self.reach * self.unit))
            pool.submit(_ready)         # they start with the first task
            return pool
        finally:
            for name, value in before.items():
                if value is None:
                    del os.environ[name]
                else:
                    os.environ[name] = value

    # Detection

    def _find(self, movie: Movie) -> tuple[pd.DataFrame, dict[str, Any]]:
        '''The detections in all the frames, linked, and how it was done'''
        count = len(movie.levels)
        # a particle has to leave its place while the background is taken
        slow = CLEAR * self.unit / self.window
        whole = count <= 2.5 * self.window
        found = self._linked(movie, whole, slow)
        if not whole and (found is None or abs(found[2]) <= slow):
            logger.info('slow flow: again, with the background of the whole '
                        'video')
            whole = True
            found = self._linked(movie, whole, slow)
        assert found is not None
        p, axis, speed, saturated = found
        height, width = movie.levels.shape[1:]
        p['stationary'] = stationary(p, speed)
        p['edge'] = np.minimum.reduce([p.x_p, p.y_p, width - 1 - p.x_p,
                                       height - 1 - p.y_p])
        p['neighbor'] = np.inf
        for _, group in p.groupby('framenum'):
            if len(group) > 1:
                x = group[['x_p', 'y_p']].to_numpy(float)
                d = np.hypot(*(x[:, None] - x[None]).transpose(2, 0, 1))
                np.fill_diagonal(d, np.inf)
                p.loc[group.index, 'neighbor'] = d.min(axis=1)
        return p, dict(frames=count, axis=axis, speed=speed,
                       background='whole video' if whole else 'moving median',
                       saturated=saturated)

    def _linked(self, movie: Movie, whole: bool, slow: float
                ) -> tuple[pd.DataFrame, str, float, float] | None:
        '''The detections with their tracks, the axis and the speed of the
        flow and the share of saturated pixels; None as from _detect'''
        found = self._detect(movie, whole, slow)
        if found is None:
            return None
        p, saturated = found
        if not len(p):
            raise ValueError('no particles were found in the video')
        return *link(p), saturated

    def _detect(self, movie: Movie, whole: bool, slow: float
                ) -> tuple[pd.DataFrame, float] | None:
        '''Normalizes the images and finds the particles in them

        The next images are prepared, and the profiles of the last ones are
        measured, while the network looks at these.  Returns the detections
        and the share of saturated pixels, or None if the flow is too slow for
        a background that moves with the frames.
        '''
        localizer = self.app.localizer
        count, saturated = len(movie.levels), 0
        prepare = self._preparer(movie, whole)
        looks: list[_Look] = []
        first = range(0, count, BLOCK)
        with ThreadPoolExecutor(1) as ahead:
            job: Future = ahead.submit(prepare, 0)
            for start in first:
                images, hits = job.result()
                saturated += hits
                if start + BLOCK < count:
                    job = ahead.submit(prepare, start + BLOCK)
                found = [q.assign(framenum=start + i) for i, q in enumerate(
                    localizer.detect(list(images), self.app.scale)) if len(q)]
                self._propose(looks)            # for the frames before these
                for i in range(0, len(found), GROUP):
                    part = found[i:i + GROUP]
                    looks.append(_Look(part, movie.pool.submit(
                        _look, [(int(q.framenum.iloc[0]),
                                 q[['x_p', 'y_p']].to_numpy())
                                for q in part], localizer.guard)))
                if start == BLOCK and not whole and count > 5 * BLOCK:
                    self._propose(looks)
                    p = _detections(looks)
                    if len(p) and 0 < abs(link(p)[2]) <= slow:
                        return None
        self._propose(looks)
        return _detections(looks), saturated / movie.levels.size

    def _preparer(self, movie: Movie, whole: bool) -> Any:
        '''A function that normalizes the images of a block'''
        levels, count = movie.levels, len(movie.levels)
        dark = self.dark or 0.
        moving = MovingMedian(levels)
        fixed = self.background(levels) if whole else None

        def prepare(start: int) -> tuple[np.ndarray, int]:
            stop, parts, hits = min(start + BLOCK, count), [], 0
            for f in range(start, stop, STEP):
                if fixed is None:
                    k = np.arange(f - self.window, f + self.window + STEP,
                                  STEP)
                    background = moving(k[(k >= 0) & (k < count)]) - dark
                else:
                    background = fixed
                part = levels[f:min(f + STEP, stop)]
                images = self.normalize(part, background)
                bad = part >= movie.saturation
                images[bad] = np.nan
                hits += int(bad.sum())
                movie.images[f:f + len(part)] = images
                parts.append(images)
            return np.concatenate(parts), hits

        return prepare

    def _propose(self, looks: list[_Look]) -> None:
        '''Starts for the particles whose profiles have been measured'''
        for look in looks:
            if look.starts is None:
                look.seen = look.job.result()
                look.starts = self.estimate([s[1] for s in look.seen])

    # The fits

    def _plan(self, p: pd.DataFrame) -> dict[int, list[int]]:
        '''The detections of each particle that are fitted: spread over its
        track, and away from edges and neighbors if possible'''
        margin, near = self.margin * self.unit, 1.08 * self.reach * self.unit
        plan = {}
        when, track = p.framenum.to_numpy(), p.track.to_numpy()
        clear = ((p.edge > margin) & (p.neighbor > near)).to_numpy()
        moving = ~p.stationary.to_numpy()
        for number in np.unique(track[moving]):
            rows = np.flatnonzero(moving & (track == number))
            rows = rows[np.argsort(when[rows], kind='stable')]
            if clear[rows].sum() >= min(VIEWS, len(rows)):
                rows = rows[clear[rows]]
            k = np.linspace(0, len(rows) - 1, self.views).astype(int)
            plan[int(number)] = rows[np.unique(k)].tolist()
        return plan

    def _contrast(self, movie: Movie, p: pd.DataFrame,
                  plan: dict[int, list[int]], fits: dict[int, Fits | str],
                  axis: str) -> dict[str, float]:
        '''Contrast of the rings and fitted radius along the flow

        Of the particles that cross a good part of the image.  In an ideal
        microscope neither changes.
        '''
        along = 'xy'.index(axis)
        size = movie.levels.shape[2 - along]
        chosen = {}
        for k, fit in fits.items():
            if isinstance(fit, str) or fit.ambiguous or len(fit.views) < VIEWS:
                continue
            where = np.array([v.values[along] for v in fit.views])
            if (np.ptp(where) > size / 4.
                    and np.median([v.signal for v in fit.views]) > 200.):
                chosen[k] = fit, where / 1000.
        result: dict[str, float] = dict(particles=len(chosen))
        if len(chosen) < 6:
            return result
        centers = _centers(p)
        tasks = []
        for k, (fit, _) in chosen.items():
            sphere = np.median([v.values[3:] for v in fit.views], axis=0)
            tasks.extend((*centers[i], [*v.values[:3], *sphere])
                         for i, v in zip(plan[k], fit.views, strict=True))
        measured = np.array(list(
            movie.pool.map(_ring, tasks, chunksize=2)))
        rows, outer, first = [], [], 0
        for fit, y in chosen.values():
            part = measured[first:first + len(y)]
            first += len(y)
            along_flow = y - y.mean()
            radius = np.log([v.values[3] for v in fit.views])
            rows.append((along_flow @ part[:, 0], along_flow @ radius,
                         along_flow @ along_flow))
            if np.isfinite(part[:, 1]).any():
                outer.append(np.nanmedian(part[:, 1]))
        s = np.array(rows)
        sample = np.random.default_rng(0).integers(0, len(s), (300, len(s)))
        for i, name in enumerate(('contrast', 'radius')):
            result[name] = s[:, i].sum() / s[:, 2].sum()
            result[name + '_error'] = float(np.std(
                s[sample, i].sum(axis=1) / s[sample, 2].sum(axis=1)))
        if len(outer) > 5:
            result['outer'] = np.median(outer)
            result['outer_error'] = 1.25 * np.std(outer) / len(outer) ** .5
        return {k: float(v) for k, v in result.items()}

    # The results

    def _results(self, p: pd.DataFrame, plan: dict[int, list[int]],
                 fits: dict[int, Fits | str], contrast: dict[str, float],
                 about: dict[str, Any]) -> Results:
        '''The tables, with errors that the views of the particles support'''
        disagreement = [combine(f.views).disagreement for f in fits.values()
                        if not isinstance(f, str) and len(f.views) >= VIEWS
                        and not f.ambiguous]
        tested = len(disagreement) >= TESTED
        # the median of chi-squared is below its mean
        scale = (float(max(np.sqrt(np.median(disagreement) / .9), 1.))
                 if tested else 1.)
        detections = p.track.value_counts()
        rows, single = [], []
        for k, fit in fits.items():
            seen = p.loc[plan[k]]
            row = dict(particle=k, detections=int(detections[k]),
                       frames=len(seen), first=int(seen.framenum.min()))
            if isinstance(fit, str):
                rows.append(dict(row, status='no fit', flags=fit))
                continue
            rows.append(dict(row, **self._particle(fit, seen, scale)))
            for i, v in zip(plan[k], fit.views, strict=True):
                errors = scale * np.sqrt(np.diag(v.covariance))
                single.append(dict(
                    particle=k, detection=i, framenum=int(p.framenum[i]),
                    x_p=v.values[0], y_p=v.values[1], z_p=v.values[2],
                    a_p=v.values[3], n_p=v.values[4],
                    da_p=errors[3], dn_p=errors[4],
                    noise=v.noise, signal=v.signal))
        particles = pd.DataFrame(rows)
        summary = dict(
            about, analyzer=type(self).__name__,
            corrections=list(self.corrections), instrument=self.instrument,
            polarization=self.polarization, dark=self.dark,
            detections=len(p), stationary=int(p.stationary.sum()),
            particles=len(particles),
            status=particles.status.value_counts().to_dict(),
            contrast=contrast, error_scale=scale, error_tested=tested)
        summary['checks'], summary['warnings'] = self._findings(
            p, particles, summary)
        return Results(particles, pd.DataFrame(single),
                       p.drop(columns=['starts', 'label']), summary)

    def _particle(self, fit: Fits, seen: pd.DataFrame,
                  scale: float) -> dict[str, Any]:
        '''A row of the table of the particles'''
        mean = combine(fit.views, scale)
        a_p, n_p = mean.values
        errors = mean.errors
        for other in fit.alternatives:      # as good, and not a wavelength off
            if abs(other.waves) <= .5:
                away = np.abs([other.a_p - a_p, other.n_p - n_p])
                errors = np.maximum(errors, away / max(other.sigmas, 1.))

        def typical(name: str) -> float:
            return float(np.median([getattr(v, name) for v in fit.views]))

        excess = np.median([v.unexplained - 2. * v.error for v in fit.views])
        near = 1.08 * self.reach * self.unit
        marks = dict(
            ambiguous=fit.ambiguous,
            faint=typical('signal') < self.faint,
            single=len(fit.views) == 1,
            edge=bool((seen.edge < self.margin * self.unit).all()),
            neighbor=bool((seen.neighbor < near).all()),
            limit=not (.12 <= a_p <= .97 * self.optimizer_limit
                       and self.instrument['n_m'] + .005 <= n_p <= 2.75),
            misfit=bool(excess > self.misfit),
            varies=len(fit.views) >= VIEWS and mean.disagreement > 4.)
        flags = [name for name, marked in marks.items() if marked]
        if marks['faint']:
            status = 'faint'
        elif any(marks[name] for name in DOUBTFUL):
            status = 'doubtful'
        else:
            status = 'single' if marks['single'] else 'ok'
        return dict(
            status=status, a_p=a_p, n_p=n_p, da_p=errors[0], dn_p=errors[1],
            sd_a=mean.scatter[0], sd_n=mean.scatter[1],
            disagreement=mean.disagreement,
            z_p=float(np.median([v.values[2] for v in fit.views])),
            signal=typical('signal'), noise=typical('noise'),
            unexplained=typical('unexplained'), flags=' '.join(flags),
            alternatives=[vars(a) for a in fit.alternatives])

    @property
    def optimizer_limit(self) -> float:
        '''Largest radius of a fit [um]'''
        return self.optimizer().largest

    def _findings(self, p: pd.DataFrame, particles: pd.DataFrame,
                  summary: dict[str, Any]) -> tuple[list[str], list[str]]:
        '''What the checks found, and warnings'''
        checks, warnings = [], []
        c, scale = summary['contrast'], summary['error_scale']
        if self.dark is None:
            warnings.append(
                'No dark level was given: 0 assumed.  A wrong level changes '
                'the contrast and with it every size.')
        if 'contrast' in c:
            checks.append(
                f'Contrast of the rings along the flow: '
                f'{c["contrast"]:+.1%} ± {c["contrast_error"]:.1%} per 1000 '
                f'pixels ({c["particles"]:.0f} particles).')
            checks.append(
                f'Fitted radius of the same particles: {c["radius"]:+.1%} ± '
                f'{c["radius_error"]:.1%} per 1000 pixels.')
            if abs(c['radius']) > max(3. * c['radius_error'], .01):
                warnings.append(
                    f'The fitted radius of a particle changes by '
                    f'{c["radius"]:+.1%} per 1000 pixels as it crosses the '
                    'image: an error of that size that is not corrected and '
                    'not in the stated errors.')
        else:
            checks.append(f'Contrast along the flow: not checked '
                          f'({c["particles"]:.0f} particles cross enough of '
                          'the image).')
        if 'outer' in c:
            checks.append(f'Contrast of the outer rings less that of the '
                          f'inner ones: {c["outer"]:+.1%} ± '
                          f'{c["outer_error"]:.1%} of the theory.')
            if abs(c['outer']) > max(3. * c['outer_error'], .05):
                warnings.append(
                    'The outer rings do not have the contrast of the theory: '
                    'the microscope is not ideal, and sizes may be shifted.')
        if summary['error_tested']:
            checks.append(f'The frames of a particle disagree {scale:.1f} '
                          'times more than their errors; the errors are '
                          'multiplied by this.')
            if scale > 3.:
                warnings.append(
                    'The frames of a particle disagree much more than '
                    'expected: the microscope is not ideal, or the particles '
                    'change.')
        else:
            warnings.append(
                f'Too few particles were seen in {VIEWS} frames or more to '
                'test the errors: they are those of single holograms, and '
                'probably too small.')
        if p.stationary.mean() > .02:
            warnings.append(
                f'{p.stationary.sum()} detections ({p.stationary.mean():.0%})'
                ' stay in place and were not fitted.')
        if summary['saturated'] > 1e-4:
            warnings.append(f'{summary["saturated"]:.2%} of the pixels are '
                            'saturated and were left out.')
        crowded = (p.neighbor < 1.08 * self.reach * self.unit).mean()
        if crowded > .3:
            warnings.append(f'Crowded: {crowded:.0%} of the detections have '
                            'a close neighbor.')
        faint = (particles.status == 'faint').mean()
        if faint > .2:
            warnings.append(f'{faint:.0%} of the particles are too faint to '
                            'be characterized; some may not be particles.')
        flags = [str(f).split() for f, status in
                 zip(particles['flags'], particles.status, strict=True)
                 if status != 'faint']
        for name, most in dict(ambiguous=.2, misfit=.1, limit=.05,
                               varies=.2).items():
            share = np.mean([name in f for f in flags]) if len(flags) else 0.
            if share > most:
                warnings.append(f'{share:.0%} of the particles that are not '
                                f'faint are marked "{name}".')
        return checks, warnings


def _spread(count: int, most: int) -> np.ndarray:
    '''Indexes of up to ``most`` of ``count`` frames, evenly spaced'''
    return np.linspace(0, count - 1, min(count, most)).astype(int)


class _Clock:
    '''Seconds that the steps take'''

    def __init__(self) -> None:
        self.laps: dict[str, float] = {}
        self._last = time.perf_counter()

    def lap(self, name: str) -> None:
        now = time.perf_counter()
        self.laps[name] = round(now - self._last, 1)
        self._last = now
        logger.info('%s: %.1f s', name, self.laps[name])


@dataclass
class _Look:
    '''Some frames whose profiles a process measures'''
    found: list[pd.DataFrame]
    job: Future
    seen: list[tuple] = field(default_factory=list)
    starts: list[list[tuple[float, float, float]]] | None = None


def _detections(looks: list[_Look]) -> pd.DataFrame:
    '''The detections that have a start, with polished centers, the height of
    the best start and the signal'''
    tables = []
    for look in looks:
        q = pd.concat(look.found, ignore_index=True)
        q[['x_p', 'y_p']] = [center for center, _ in look.seen]
        q['snr'] = [0. if s is None else s.signal for _, s in look.seen]
        q['starts'] = look.starts
        tables.append(q[q.starts.map(bool)])
    if not tables:
        return pd.DataFrame()
    p = pd.concat(tables, ignore_index=True)
    return p.assign(z_p=[s[0][0] for s in p.starts])


def _centers(p: pd.DataFrame) -> dict[int, tuple[int, int, np.ndarray]]:
    '''For each detection, its frame, its place among the detections there and
    the centers of all of those'''
    result = {}
    when, x = p.framenum.to_numpy(int), p[['x_p', 'y_p']].to_numpy(float)
    for frame in np.unique(when):
        rows = np.flatnonzero(when == frame)
        for k, i in enumerate(rows):
            result[int(i)] = int(frame), k, x[rows]
    return result


def _crops(results: Results, images: np.ndarray,
           unit: float) -> dict[int, np.ndarray]:
    '''Holograms of four good particles of different sizes and of the four
    doubtful ones whose fits are the worst'''
    q = results.particles
    if 'a_p' not in q:
        return {}
    number, status = q.particle.to_numpy(int), q.status.to_numpy()
    good = np.flatnonzero((status == 'ok') & (q.signal > 150))
    good = good[np.argsort(q.a_p.to_numpy()[good])]
    if len(good):
        k = np.linspace(0, len(good) - 1, 4).astype(int)
        good = good[np.unique(k)]
    bad = np.flatnonzero(status == 'doubtful')
    bad = bad[np.argsort(-q.noise.to_numpy()[bad])][:4]
    half, crops = int(45 * unit), {}
    fits = results.fits.groupby('particle').first()
    for k in number[np.r_[good, bad].astype(int)]:
        fit = fits.loc[k]
        image = np.pad(np.asarray(images[int(fit.framenum)], np.float32),
                       half, constant_values=1.)
        x, y = int(fit.x_p), int(fit.y_p)
        crops[int(k)] = image[y:y + 2 * half + 1, x:x + 2 * half + 1]
    return crops


# In the processes: the images and the microscope, which do not change

_shared: dict[str, Any] = {}


def _setup(path: Path, shape: tuple[int, ...], optimizer: RadialOptimizer,
           radius: float, reach: float) -> None:
    _shared.update(images=np.memmap(path, np.float16, 'r', shape=shape),
                   optimizer=optimizer, radius=radius, reach=reach)


def _ready() -> None:
    '''Nothing, for a process that starts'''


def _isolated(frame: int, k: int, centers: np.ndarray) -> np.ndarray:
    return isolate(_shared['images'][frame], k, centers,
                   _shared['radius'], _shared['reach'])


def _look(frames: list[tuple[int, np.ndarray]], guard: float
          ) -> list[tuple[np.ndarray, profiles.Profile | None]]:
    '''The polished center and the profile of each particle of some frames'''
    result = []
    for frame, found in frames:
        image = np.array(_shared['images'][frame], np.float32)
        filled = np.where(np.isfinite(image), image, np.float32(1.))
        centers = np.array([polish(filled, x, y, guard) for x, y in found])
        result.extend((centers[k], profiles.measure(
            image, k, centers, _shared['radius'], _shared['reach']))
            for k in range(len(centers)))
    return result


def _fit(rows: list[tuple]) -> Fits | str:
    '''The fits of a particle, or why there are none'''
    try:
        views = [View(_isolated(frame, k, centers), centers[k, 0],
                      centers[k, 1], starts, rank)
                 for frame, k, centers, starts, rank in rows]
        return fit_views(_shared['optimizer'], views) or 'no solution'
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
        return f'{type(error).__name__}: {error}'


def _ring(task: tuple) -> tuple[float, float]:
    frame, k, centers, values = task
    return ring_contrast(_shared['optimizer'], _isolated(frame, k, centers),
                         values)
