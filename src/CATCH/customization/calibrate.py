'''Measure the spherical aberration of a microscope with CATCH

All the particles that a microscope records share its spherical aberration.
The :class:`Calibrator` fits it to each particle together with the properties
of the particle, and the value that the particles agree on is that of the
microscope.  It is a step to take once for a microscope, a lens and a setting
of its correction collar: the result is the ``spherical`` of the instrument
of :class:`~CATCH.CATCHapp.CATCHapp`.

.. code-block:: sh

   python -m CATCH.customization.calibrate frames/*.png \\
       --instrument 0.640 0.173 1.34

Needs pylorenzmie 4.2 (the ``fit`` extra), and OpenCV to read a video.
'''
from __future__ import annotations

import argparse
import importlib
import logging
import multiprocessing
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageSequence

from CATCH.CATCHapp import (
    LOW_SNR, NOISE_FLOOR, CATCHapp, Images, is_one_image, noise_of,
    saturation_of, with_invalid)
from CATCH.customization.options import (
    add_instrument_option, instrument_from_option)
from CATCH.lib.aberration import LIMIT, reference_spherical
from CATCH.lib.profiles import isolate
from CATCH.Localizer import normalize

logger = logging.getLogger(__name__)

#: aberrations from which the fits start, as fractions of the range
STARTS = -.75, -.375, 0., .375, .75
#: a fit may go this far beyond the range
BEYOND = 1.25
#: first and last step of the aberration in a fit [wavelengths]
STEP, LEAST = .3, .02
#: largest change of ``z_p`` [pixels], ``a_p`` [um] and ``n_p`` that is
#: extrapolated from one step to the next
LEAP = 60., .3, .1
#: radius of the holograms, and reach of a neighbor [wavelengths in vacuum]
RADIUS, REACH = 112.8, 35.
#: most particles that are fitted, evenly spaced over the images
MOST = 200
#: with fewer particles than this the result is doubtful
FEWEST = 10
#: particles of an ideal microscope scatter less than this [wavelengths]
SCATTER = .5
#: no particle counts as if it determined the aberration better than this
#: [wavelengths]
BEST = .1
#: frames whose median is the background of a video
BACKGROUND = 50
#: file name extensions of the videos
VIDEOS = ('.avi', '.mp4', '.mov', '.mkv', '.m4v')

#: ``z_p`` [pixels], ``a_p`` [um] and ``n_p``
Start = tuple[float, float, float]


@dataclass(frozen=True)
class Calibration:
    '''The result of a :class:`Calibrator`

    Attributes
    ----------
    spherical : float
        Spherical aberration [wavelengths in vacuum], as in the ``spherical``
        of an instrument: the median of the particles, weighted by how well
        each determines it.  ``nan`` if no particle can be used.
    uncertainty : float
        Its standard error [wavelengths], from the scatter of the particles.
        It does not count what all of them share, such as an error of the
        size of a pixel.
    problem : str
        Why not to trust the result; ``''`` if there is no reason for doubt.
    particles : pandas.DataFrame
        One row for each particle that was used: ``framenum``, ``x_p``,
        ``y_p``, and the best fit: ``spherical``, the aberration that this
        particle alone prefers, ``error``, how well it determines it,
        ``z_p``, ``a_p`` and ``n_p``.
    '''

    spherical: float
    uncertainty: float
    problem: str
    particles: pd.DataFrame

    def __str__(self) -> str:
        text = (f'spherical = {self.spherical:.2f} +/- '
                f'{self.uncertainty:.2f} wavelengths, from '
                f'{len(self.particles)} particles')
        return f'{text}\nDoubtful: {self.problem}' if self.problem else text


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    '''The value with half of the weight on each side

    Parameters
    ----------
    values, weights : numpy.ndarray
        One or more, with a weight that is not zero.

    Returns
    -------
    median : float
        One of the values, or the middle of two of them.
    '''
    order = np.argsort(values)
    total = np.cumsum(weights[order])
    # rounding must not decide between two values
    half = total[-1] / 2. * np.array([1. - 1e-9, 1. + 1e-9])
    return float(values[order][np.searchsorted(total, half)].mean())


def descend(optimizer: Any, spherical: float, starts: Sequence[Start],
            limit: float) -> tuple[float, float, np.ndarray]:
    '''Fit the aberration together with the properties of a particle

    A change of the aberration is nearly made up for by changes of the
    height, the radius and the index, so the best fit is at the bottom of a
    narrow curved valley.  This goes along the valley: it steps the
    aberration, and fits the others at each step.

    Parameters
    ----------
    optimizer : pylorenzmie.analysis.RadialOptimizer
        With the hologram of the particle.
    spherical : float
        Where to start [wavelengths].
    starts : sequence of tuple
        ``z_p``, ``a_p`` and ``n_p`` at that aberration, one or more.
    limit : float
        Largest aberration, of either sign [wavelengths].

    Returns
    -------
    cost : float
        Of the best fit.
    spherical : float
        Its aberration.
    values : numpy.ndarray
        Its ``z_p``, ``a_p`` and ``n_p``.
    '''
    optimizer.spherical = spherical
    best = min((optimizer.fit_profile(start, 8, coarse=True, wide=True)
                for start in starts), key=lambda fit: fit.cost)
    best = optimizer.fit_profile(best.values, 8)
    cost, values = best.cost, best.values
    slope, step = np.zeros(3), STEP
    while step > LEAST:
        for change in (step, -step):
            if abs(spherical + change) > limit:
                continue
            start = values + slope * change
            if (abs(start - values) > LEAP).any() or start[1] <= 0.:
                start = values
            optimizer.spherical = spherical + change
            fit = optimizer.fit_profile(start, 8)
            if fit.cost < cost:
                slope = (fit.values - values) / change
                cost, values = fit.cost, fit.values
                spherical += change
                step = min(1.5 * step, .8)
                break
        else:
            step /= 3.
    return cost, spherical, values


#: the hologram of a particle for the process that fits it: the optimizer,
#: the image, the center, the largest aberration, and starts for several
Task = tuple[Any, np.ndarray, float, float, float,
             list[tuple[float, list[Start]]]]
#: the aberration and its error, ``z_p``, ``a_p`` and ``n_p``
Own = tuple[float, float, float, float, float]


def _own(task: Task) -> Own:
    '''The best fit of a particle, from several aberrations'''
    optimizer, image, x, y, limit, starts = task
    optimizer.load(image, x, y)
    cost, spherical, values = min((descend(optimizer, s, own, limit)
                                   for s, own in starts), key=lambda r: r[0])
    # the cost is one more a standard error away
    rise = 0.
    for change in (-STEP, STEP):
        optimizer.spherical = spherical + change
        rise += (optimizer.fit_profile(values, 8).cost - cost) / 2.
    z_p, a_p, n_p = (float(v) for v in values)
    error = STEP / rise ** .5 if rise > 0. else np.inf
    return spherical, error, z_p, a_p, n_p


class Calibrator:
    '''Measures the spherical aberration of a microscope

    For each of several values of the aberration, the Estimator proposes
    starts for every particle.  From each of them a fit of the radial profile
    (pylorenzmie's ``RadialOptimizer``) finds the aberration that suits the
    particle best, together with its height, radius and index.  The result
    is the median of the particles, each weighted by the inverse of its
    error.  They do not have to be alike, and nothing has to be known about
    them.  Of more than 200 particles, 200 are fitted.

    Parameters
    ----------
    app : CATCHapp
        Has the models and the instrument (whose own ``spherical``, if any,
        is not used).
    workers : int
        Processes for the fits.  With more than one, a program needs an
        ``if __name__ == '__main__'`` guard.  Default: 1, no other process
    '''

    def __init__(self, app: CATCHapp, workers: int = 1) -> None:
        self.app = app
        self.workers = workers

    @property
    def limit(self) -> float:
        '''Largest aberration that CATCH corrects [wavelengths in vacuum]'''
        # inside the limit, whatever the rounding
        return (min(LIMIT, self.app.estimator.max_spherical) * (1. - 1e-9)
                / reference_spherical(dict(self.app.instrument, spherical=1.),
                                      self.app.estimator.reference))

    def __call__(self, images: Images, saturation: Any = None,
                 noise: float | None = None) -> Calibration:
        '''Measure the aberration

        Parameters
        ----------
        images : numpy.ndarray | list[numpy.ndarray]
            Holograms, as for :meth:`CATCH.CATCHapp.CATCHapp.analyze`.
            Particles at many heights, and some near the focal plane,
            determine the aberration best.
        saturation : float | numpy.ndarray | sequence | None
            As for :meth:`CATCH.CATCHapp.CATCHapp.analyze`.  Default: None
        noise : float | None
            Standard deviation of the noise, in units of the background.
            Default: None, estimated from each image.

        Returns
        -------
        calibration : Calibration
            The aberration, its uncertainty, and any reason to doubt it.
        '''
        if isinstance(images, np.ndarray) and is_one_image(images):
            images = [images]
        images = list(images)
        optimizer = self._optimizer()
        found, tasks, rows = 0, [], []
        for k, raw in enumerate(images):
            image = normalize(raw)
            level = with_invalid(
                saturation_of(raw, saturation, k, len(images)), raw, image)
            count, own = self._tasks(image, level, noise, optimizer)
            found += count
            for x, y, task in own:
                rows.append((k, x, y))
                tasks.append(task)
        logger.info('%d images: %d particles, %d can be used', len(images),
                    found, len(tasks))
        kept = np.linspace(0, len(tasks) - 1, min(len(tasks), MOST)
                           ).astype(int)
        return self._result([rows[i] for i in kept],
                            self._fits([tasks[i] for i in kept]), found)

    def _optimizer(self) -> Any:
        try:
            from pylorenzmie.analysis import RadialOptimizer
        except ImportError as error:
            raise ImportError('measuring the aberration needs pylorenzmie '
                              '4.2 or later', name='pylorenzmie') from error
        from pylorenzmie.theory import DistortedLorenzMie
        model = DistortedLorenzMie()
        for name in ('wavelength', 'magnification', 'n_m'):
            setattr(model.instrument, name, self.app.instrument[name])
        return RadialOptimizer(model, radius=RADIUS)

    def _tasks(self, image: np.ndarray, saturation: float | np.ndarray | None,
               noise: float | None, optimizer: Any
               ) -> tuple[int, list[tuple[float, float, Task]]]:
        '''The number of particles in an image; and the center of each that
        stands out of the noise and has a start, with the task of its fit'''
        app = self.app
        features = app.localizer(image, app.scale)
        centers = features[['x_p', 'y_p']].to_numpy(float)
        if len(centers) == 0:
            return 0, []
        sigma = (noise if noise is not None
                 else max(noise_of(image[::8]), NOISE_FLOOR))
        frame = app.estimator._prepare(image, saturation)
        values = [f * self.limit for f in STARTS]
        tables = [app.estimator(frame, centers[:, 0], centers[:, 1],
                                dict(app.instrument, spherical=v),
                                noise=sigma, rings=app.rings) for v in values]
        snr = np.max([np.nan_to_num(t.snr) for t in tables], axis=0)
        valid = frame.cpu().numpy()
        unit = app.instrument['wavelength'] / app.instrument['magnification']
        tasks = []
        for i in np.flatnonzero(snr >= LOW_SNR):
            starts = [(v, own) for v, t in zip(values, tables, strict=True)
                      if (own := t.starts.iloc[i])]
            if not starts:
                continue
            x, y = centers[i].tolist()
            alone = isolate(valid, int(i), centers, RADIUS * unit,
                            REACH * unit)
            half = int(RADIUS * unit) + 3
            top, left = max(int(y) - half, 0), max(int(x) - half, 0)
            crop = alone[top:int(y) + half + 1, left:int(x) + half + 1].copy()
            tasks.append((x, y, (optimizer, crop, x - left, y - top,
                                 BEYOND * self.limit, starts)))
        return len(centers), tasks

    def _fits(self, tasks: list[Task]) -> list[Own]:
        if min(self.workers, len(tasks)) <= 1:
            return [_own(task) for task in tasks]
        with ProcessPoolExecutor(
                min(self.workers, len(tasks)),
                multiprocessing.get_context('spawn')) as pool:
            return list(pool.map(_own, tasks))

    def _result(self, rows: list[tuple[int, float, float]],
                fits: list[Own], found: int) -> Calibration:
        '''The aberration that the particles agree on'''
        particles = pd.DataFrame(
            [(*row, *fit) for row, fit in zip(rows, fits, strict=True)],
            columns=['framenum', 'x_p', 'y_p', 'spherical', 'error', 'z_p',
                     'a_p', 'n_p'])
        count = len(particles)
        if count == 0:
            return Calibration(
                np.nan, np.nan,
                f'none of the {found} particles that were found can be used: '
                'their signal-to-noise ratio is low, or they have no estimate'
                if found else 'no particle was found', particles)
        own = particles.spherical.to_numpy(float)
        weights = 1. / np.maximum(particles.error.to_numpy(float), BEST)
        if not weights.any():
            return Calibration(np.nan, np.nan, 'the holograms do not depend '
                               'on the aberration', particles)
        spherical = weighted_median(own, weights)
        # 1.48 and 1.25: for a normal distribution
        scatter = 1.48 * weighted_median(abs(own - spherical), weights)
        effective = weights.sum() ** 2 / (weights ** 2).sum()
        problems = []
        if effective < FEWEST:
            problems.append(
                f'only {count} particle{"s"[:count > 1]}' if count < FEWEST
                else f'only about {effective:.0f} of the particles determine '
                'it')
        if abs(spherical) > self.limit:
            problems.append(f'CATCH corrects no more than {self.limit:.2f} '
                            'wavelengths')
        if scatter > SCATTER:
            problems.append(f'the particles scatter by {scatter:.1f} '
                            'wavelengths, so the microscope or the particles '
                            'differ from the theory in another way')
        return Calibration(spherical, 1.25 * scatter / effective ** .5,
                           '; '.join(problems), particles)


def flatten(frame: np.ndarray, dark: float = 0.,
            background: np.ndarray | None = None) -> np.ndarray:
    '''A recorded frame divided by its background

    Parameters
    ----------
    frame : numpy.ndarray
        As the camera recorded it.
    dark : float
        What the camera records without light.  Default: 0
    background : numpy.ndarray | None
        Image of the background, recorded likewise.  Default: None, the
        median of the frame.

    Returns
    -------
    image : numpy.ndarray
        ``(frame - dark) / (background - dark)``, with ``nan`` where the
        background is dark (below 5% of its median) or the frame is
        saturated (255, in a frame of ``uint8``).

    Raises
    ------
    ValueError
        If the background does not have the shape of the frame.
    '''
    if background is not None and background.shape != frame.shape:
        raise ValueError(f'the background has the shape {background.shape}, '
                         f'the frame {frame.shape}')
    light = (np.median(frame) if background is None
             else np.asarray(background, float)) - dark
    light = np.broadcast_to(light, frame.shape)
    lit = light > max(.05 * float(np.median(light)), 0.)
    if frame.dtype == np.uint8:
        lit = lit & (frame < 255)
    image = np.full(frame.shape, np.nan)
    np.divide(frame - dark, light, out=image, where=lit)
    return image


def grayscale(image: Image.Image) -> np.ndarray:
    '''The pixels of an image, with those of a color image converted

    Parameters
    ----------
    image : PIL.Image.Image

    Returns
    -------
    pixels : numpy.ndarray, shape (rows, columns)
        With the depth of the image, of up to 32 bits.
    '''
    if image.mode in ('L', 'F') or image.mode.startswith('I'):
        return np.asarray(image)
    return np.asarray(image.convert('L'))


def _video(path: str | Path, count: int, dark: float,
           background: np.ndarray | None) -> list[np.ndarray]:
    '''``count`` frames, evenly spaced over a video, normalized'''
    try:
        cv2 = importlib.import_module('cv2')
    except ImportError as error:
        raise ImportError('reading a video needs OpenCV (the package '
                          'opencv-python-headless)') from error
    video = cv2.VideoCapture(str(path))
    last = int(video.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
    chosen = set(np.linspace(0, last, count).astype(int).tolist())
    spread = (set() if background is not None else
              set(np.linspace(0, last, BACKGROUND).astype(int).tolist()))
    frames = {}
    for k in range(last + 1):
        if not video.grab():
            break
        if k in chosen | spread:
            frame = np.asarray(video.retrieve()[1])
            frames[k] = frame[..., 0] if frame.ndim == 3 else frame
    video.release()
    if not frames:
        raise ValueError(f'{path}: no frame can be read')
    if background is None:
        background = np.asarray(np.median(
            [frame for k, frame in frames.items() if k in spread], axis=0))
    return [flatten(frame, dark, background)
            for k, frame in frames.items() if k in chosen]


def read(paths: Sequence[str | Path], count: int = 10, dark: float = 0.,
         background: np.ndarray | None = None) -> list[np.ndarray]:
    '''Normalized holograms from image files and videos

    Parameters
    ----------
    paths : sequence of str | pathlib.Path
        Images (every page of a file that has several) and videos.
    count : int
        Frames to take from each video.  Default: 10
    dark : float
        What the camera records without light.  Default: 0
    background : numpy.ndarray | None
        Image of the background.  Default: None, which is the median of each
        image, and for a video, the median of frames spread over it.

    Returns
    -------
    images : list[numpy.ndarray]
        See :func:`flatten`.
    '''
    images = []
    for path in paths:
        if Path(path).suffix.lower() in VIDEOS:
            images.extend(_video(path, count, dark, background))
            continue
        with Image.open(path) as pages:
            images.extend(flatten(grayscale(page), dark, background)
                          for page in ImageSequence.Iterator(pages))
    return images


def main(argv: list[str] | None = None) -> None:
    '''Print the spherical aberration of a microscope

    Parameters
    ----------
    argv : list[str] | None
        Command line.  Default: None, ``sys.argv``
    '''
    parser = argparse.ArgumentParser(
        description=(__doc__ or '').split('\n')[0])
    parser.add_argument('files', nargs='+', help='images and videos')
    add_instrument_option(parser, '[um], [um per pixel] and the index of the '
                          'medium', required=True)
    parser.add_argument('--dark', type=float, default=0.,
                        help='what the camera records without light')
    parser.add_argument('--background', default=None,
                        help='image of the background')
    parser.add_argument('--frames', type=int, default=10,
                        help='frames to take from each video')
    parser.add_argument('--workers', type=int, default=8,
                        help='processes for the fits')
    a = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    background = None
    if a.background is not None:
        with Image.open(a.background) as image:
            background = grayscale(image)
    app = CATCHapp(instrument=instrument_from_option(a.instrument))
    images = read(a.files, a.frames, a.dark, background)
    result = Calibrator(app, a.workers)(images)
    print(result)


if __name__ == '__main__':  # pragma: no cover
    main()
