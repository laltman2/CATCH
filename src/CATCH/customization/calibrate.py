'''Measure the spherical aberration of a microscope with CATCH

All the particles that a microscope records share its spherical aberration.
The :class:`Calibrator` analyzes holograms with several values of it, and
finds the one with which the Lorenz-Mie theory describes the holograms best.
It is a step to take once for a microscope, a lens and a setting of its
correction collar: the result is the ``spherical`` of the instrument of
:class:`~CATCH.CATCHapp.CATCHapp`.

.. code-block:: sh

   python -m CATCH.customization.calibrate frames/*.png \\
       --instrument 0.640 0.173 1.34

Needs pylorenzmie (the ``fit`` extra), and OpenCV to read a video.
'''
from __future__ import annotations

import argparse
import importlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageSequence

from CATCH.CATCHapp import (
    LOW_SNR, NOISE_FLOOR, CATCHapp, Images, is_one_image, noise_of,
    saturation_of, with_invalid)
from CATCH.Estimator import ring_radius
from CATCH.lib.aberration import aberrated_radii, reference_spherical
from CATCH.lib.instruments import to_reference
from CATCH.lib.lorenzmie import RadialModel
from CATCH.lib.networks import RADII
from CATCH.Localizer import normalize

logger = logging.getLogger(__name__)

#: the largest aberration that is tried, in wavelengths, in the medium of the
#: reference instrument, if the network of the heights was trained for it
LIMIT = 4.
#: values of the aberration that are tried
COUNT = 17
#: radii of the model [reference pixels]: an aberration of ``LIMIT`` moves a
#: ring by as much as 360 pixels
MODEL_RADII = np.arange(0., 1680.)
#: spheres in a pass of the model: a few hundred starts a frame
CHUNK = 256
#: samples of the particles that give the uncertainty
SAMPLES = 400
#: with fewer particles than this the result is doubtful
FEWEST = 10
#: the misfit rises by at least this fraction one wavelength from a clear
#: minimum (13 to 47% on simulated holograms)
RISE = .05
#: frames whose median is the background of a video
BACKGROUND = 50
#: file name extensions of the videos
VIDEOS = ('.avi', '.mp4', '.mov', '.mkv', '.m4v')


@dataclass(frozen=True)
class Calibration:
    '''The result of a :class:`Calibrator`

    Attributes
    ----------
    spherical : float
        Spherical aberration [wavelengths in vacuum], as in the ``spherical``
        of an instrument; ``nan`` if no particle can be used.  At the end of
        the range of the values that were tried, it is only a bound.
    uncertainty : float
        Its standard error [wavelengths], from the scatter of the particles.
        It does not count what all of them share, such as an error of the
        size of a pixel.  ``nan`` at the end of the range.
    problem : str
        Why not to trust the result; ``''`` if there is no reason for doubt.
    curve : pandas.DataFrame
        ``spherical``, the values that were tried, and ``misfit``, the
        geometric mean over the particles of their misfits.
    particles : pandas.DataFrame
        One row for each particle that was used: ``framenum``, ``x_p``,
        ``y_p``, its estimates ``z_p``, ``a_p`` and ``n_p`` with the value
        that was tried nearest to the result, and ``spherical``, the value
        that this particle alone prefers.
    '''

    spherical: float
    uncertainty: float
    problem: str
    curve: pd.DataFrame
    particles: pd.DataFrame

    def __str__(self) -> str:
        text = (f'spherical = {self.spherical:.2f} +/- '
                f'{self.uncertainty:.2f} wavelengths, from '
                f'{len(self.particles)} particles')
        return f'{text}\nDoubtful: {self.problem}' if self.problem else text


def minimum(values: np.ndarray, curve: np.ndarray) -> float:
    '''Position of the minimum of a sampled curve

    Parameters
    ----------
    values : numpy.ndarray
        Where the curve is sampled, evenly.
    curve : numpy.ndarray
        The samples.

    Returns
    -------
    position : float
        The vertex of the parabola through the lowest sample and its two
        neighbors; the end of ``values`` if the lowest sample is there.
    '''
    i = int(np.argmin(curve))
    if i in (0, len(curve) - 1):
        return float(values[i])
    before, lowest, after = curve[i - 1:i + 2]
    bend = before - 2 * lowest + after
    if bend <= 0:                                       # a flat curve
        return float(values[i])
    return float(values[i] + (before - after) / (2 * bend)
                 * (values[1] - values[0]))


def interpolate(samples: np.ndarray, at: np.ndarray) -> np.ndarray:
    '''Cubic interpolation of rows that are sampled at 0, 1, 2...

    Parameters
    ----------
    samples : numpy.ndarray, shape (K, M)
        One curve in each row.
    at : numpy.ndarray, shape (K, N)
        Where to interpolate each row; clipped to the samples.

    Returns
    -------
    values : numpy.ndarray, shape (K, N)
        By the cubic polynomial through the four nearest samples.
    '''
    at = np.clip(at, 0, samples.shape[1] - 1)
    first = np.clip(np.floor(at).astype(int) - 1, 0, samples.shape[1] - 4)
    t = at - first
    weights = (-(t - 1) * (t - 2) * (t - 3) / 6, t * (t - 2) * (t - 3) / 2,
               -t * (t - 1) * (t - 3) / 2, t * (t - 1) * (t - 2) / 6)
    return np.sum([w * np.take_along_axis(samples, first + k, axis=1)
                   for k, w in enumerate(weights)], axis=0)


class Calibrator:
    '''Measures the spherical aberration of a microscope

    For each of several values of the aberration, the Estimator proposes the
    starts of every particle.  The Lorenz-Mie theory gives the profile of
    each start, the aberration moves its rings, and the misfit to the profile
    that was recorded is that of :meth:`CATCH.Estimator.Estimator.misfits`.
    The profile is measured once, on the same rings for every value.  The
    result is the minimum of the geometric mean of the misfits of the
    particles, each with its best start.

    Parameters
    ----------
    app : CATCHapp
        Has the models and the instrument (whose own ``spherical``, if any,
        is not used).
    compile : bool
        Compile the inner loop of the model with ``torch.compile``, which
        pays off over several images.  Default: True

    Attributes
    ----------
    count : int
        Number of values that are tried, evenly spaced over the range of the
        network of the heights.  Default: 17
    '''

    def __init__(self, app: CATCHapp,
                 compile: bool = True) -> None:  # noqa: A002 (as in torch)
        self.app = app
        self.count = COUNT
        reference = app.estimator.reference
        self.model = RadialModel(MODEL_RADII, reference['wavelength'],
                                 reference['magnification'],
                                 reference['n_m'], app.estimator.device,
                                 chunk=CHUNK, compile=compile)

    @property
    def values(self) -> np.ndarray:
        '''The values of the aberration that are tried [wavelengths]'''
        limit = min(LIMIT, self.app.estimator.max_spherical)
        # inside the limit, whatever the rounding
        return (np.linspace(-limit, limit, self.count) * self._wavelength
                * (1 - 1e-9))

    @property
    def _wavelength(self) -> float:
        '''The aberration of the instrument that is one wavelength in the
        medium of the reference'''
        return 1. / reference_spherical(
            dict(self.app.instrument, spherical=1.),
            self.app.estimator.reference)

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
        found, curves = [], []
        for k, raw in enumerate(images):
            image = normalize(raw)
            level = with_invalid(
                saturation_of(raw, saturation, k, len(images)), raw, image)
            particles, misfits, estimates = self.scan(image, level, noise)
            found.append((particles.assign(framenum=k), estimates))
            curves.append(misfits)
            logger.info('frame %d of %d: %d particles', k + 1, len(images),
                        len(particles))
        return self._result(
            pd.concat([p for p, _ in found], ignore_index=True)
            if found else pd.DataFrame(),
            np.concatenate(curves) if curves else np.zeros((0, self.count)),
            np.concatenate([e for _, e in found])
            if found else np.zeros((0, self.count, 3)),
            sum(p.attrs['found'] for p, _ in found))

    def scan(self, image: np.ndarray,
             saturation: float | np.ndarray | None = None,
             noise: float | None = None
             ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        '''How well each value describes each particle of an image

        Parameters
        ----------
        image : numpy.ndarray
            Normalized hologram.
        saturation : float | numpy.ndarray | None
            See :meth:`CATCH.Estimator.Estimator.estimate`.  Default: None
        noise : float | None
            Standard deviation of the noise, in units of the background.
            Default: None, estimated from the image.

        Returns
        -------
        particles : pandas.DataFrame
            ``x_p`` and ``y_p`` of the particles whose holograms stand out
            of the noise (:data:`CATCH.CATCHapp.LOW_SNR`), and that have an
            estimate for every value.  ``attrs['found']`` is the number of
            particles in the image, with the others.
        misfits : numpy.ndarray, shape (P, count)
            Misfit of each for each of :attr:`values`.
        estimates : numpy.ndarray, shape (P, count, 3)
            ``z_p`` [pixels], ``a_p`` [um] and ``n_p``.
        '''
        app, estimator, values = self.app, self.app.estimator, self.values
        features = app.localizer(image, app.scale)
        x, y = features.x_p.to_numpy(float), features.y_p.to_numpy(float)
        shape = len(x), len(values)
        misfits: np.ndarray = np.full(shape, np.inf)
        estimates: np.ndarray = np.full((*shape, 3), np.nan)
        if len(x) == 0:
            particles = pd.DataFrame(dict(x_p=x, y_p=y))
            particles.attrs['found'] = 0
            return particles, misfits, estimates
        sigma = (noise if noise is not None
                 else max(noise_of(image[::8]), NOISE_FLOOR))
        frame = estimator._prepare(image, saturation)
        tables = [estimator(frame, x, y, dict(app.instrument, spherical=v),
                            noise=sigma, rings=app.rings) for v in values]
        snr = np.max([np.nan_to_num(t.snr) for t in tables], axis=0)
        starts = np.array([(i, j, *start) for j, table in enumerate(tables)
                           for i, own in enumerate(table.starts)
                           for start in own]).reshape(-1, 5)
        if len(starts):
            scores = self._misfits(frame, x, y, starts)
            cell = np.ravel_multi_index(starts[:, :2].astype(int).T, shape)
            order = np.argsort(scores)
            first, place = np.unique(cell[order], return_index=True)
            best = order[place]
            misfits.reshape(-1)[first] = scores[best]
            estimates.reshape(-1, 3)[first] = starts[best, 2:]
        good = (snr >= LOW_SNR) & np.isfinite(misfits).all(axis=1)
        particles = pd.DataFrame(dict(x_p=x[good], y_p=y[good]))
        particles.attrs['found'] = len(x)
        return particles, misfits[good], estimates[good]

    def _misfits(self, frame: torch.Tensor, x: np.ndarray, y: np.ndarray,
                 starts: np.ndarray) -> np.ndarray:
        '''Misfits of the starts to the profiles of an image

        ``starts`` has the columns: number of the particle, number of the
        value of the aberration, ``z_p``, ``a_p`` and ``n_p``.
        '''
        app, estimator = self.app, self.app.estimator
        owner, which = starts[:, :2].astype(int).T
        z, a, n = to_reference(starts[:, 2], starts[:, 3], starts[:, 4],
                               app.instrument, estimator.reference)
        # the same rings for all the values: those of the usual box
        reach = [ring_radius(float(np.median(z[owner == i])), 1., app.rings,
                             estimator.reference) if i in owner else 0.
                 for i in range(len(x))]
        inside = torch.as_tensor(np.array(reach)[:, None] >= RADII,
                                 device=frame.device)
        # where the recorded rings are in the ideal holograms: the opposite
        # coefficient of the one that moves the ideal rings
        radii = np.empty((len(starts), len(RADII)))
        for j, value in enumerate(self.values):
            own = which == j
            radii[own] = aberrated_radii(
                RADII / app.scale, starts[own, 2],
                dict(app.instrument, spherical=-value)) * app.scale
        with torch.no_grad():
            b, m, c = estimator.profiler(frame, x, y, app.scale)
            ideal = self.model(z, a, n).cpu().numpy().astype(float)
            h = torch.as_tensor(interpolate(ideal, radii),
                                dtype=torch.float32, device=b.device)
            return estimator.compare(h, owner, b, m * inside, c)

    def _rise(self, curve: np.ndarray, spherical: float) -> float:
        '''How much the logarithm of the misfit rises one wavelength (in the
        medium of the reference) from its minimum, on the lower side'''
        values = self.values
        step = self._wavelength
        sides = [s for s in (spherical - step, spherical + step)
                 if values[0] <= s <= values[-1]]
        return float(np.interp(sides, values, curve).min() - curve.min())

    def _result(self, particles: pd.DataFrame, misfits: np.ndarray,
                estimates: np.ndarray, found: int = 0) -> Calibration:
        '''The aberration that suits all the particles'''
        values, count = self.values, len(particles)
        if count == 0:
            return Calibration(
                np.nan, np.nan,
                f'none of the {found} particles that were found can be used: '
                'their signal-to-noise ratio is low, or they have no estimate'
                if found else 'no particle was found',
                pd.DataFrame(dict(spherical=values, misfit=np.nan)),
                pd.DataFrame(columns=['framenum', 'x_p', 'y_p', 'z_p', 'a_p',
                                      'n_p', 'spherical']))
        logs = np.log(misfits)
        spherical = minimum(values, logs.mean(axis=0))
        rng = np.random.default_rng(0)
        samples = [minimum(values, logs[rng.integers(count, size=count)]
                           .mean(axis=0)) for _ in range(SAMPLES)]
        uncertainty = float(np.std(samples))
        problems = []
        if count < FEWEST:
            problems.append(f'only {count} particle{"s"[:count > 1]}')
        if spherical in (values[0], values[-1]):
            problems.append('the aberration may be beyond the range of '
                            f'{values[0]:.2f} to {values[-1]:.2f}')
            uncertainty = np.nan
        elif self._rise(logs.mean(axis=0), spherical) < RISE:
            problems.append('the misfit hardly depends on the aberration, so '
                            'the error may be much larger')
        nearest = int(np.argmin(np.abs(values - spherical)))
        z, a, n = estimates[:, nearest].T
        return Calibration(
            spherical, uncertainty, '; '.join(problems),
            pd.DataFrame(dict(spherical=values,
                              misfit=np.exp(logs.mean(axis=0)))),
            pd.DataFrame(dict(
                framenum=particles.framenum, x_p=particles.x_p,
                y_p=particles.y_p, z_p=z, a_p=a, n_p=n,
                spherical=[minimum(values, one) for one in logs])))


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
    parser.add_argument('--instrument', type=float, nargs=3, required=True,
                        metavar=('WAVELENGTH', 'MAGNIFICATION', 'N_M'),
                        help='[um], [um per pixel] and the index of the '
                        'medium')
    parser.add_argument('--dark', type=float, default=0.,
                        help='what the camera records without light')
    parser.add_argument('--background', default=None,
                        help='image of the background')
    parser.add_argument('--frames', type=int, default=10,
                        help='frames to take from each video')
    a = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    background = None
    if a.background is not None:
        with Image.open(a.background) as image:
            background = grayscale(image)
    wavelength, magnification, n_m = a.instrument
    app = CATCHapp(instrument=dict(wavelength=wavelength,
                                   magnification=magnification, n_m=n_m))
    result = Calibrator(app)(read(a.files, a.frames, a.dark, background))
    print(result.curve.to_string(index=False, float_format='%.3f'))
    print(result)


if __name__ == '__main__':  # pragma: no cover
    main()
