'''Finds the holograms of particles in a frame and their centers

The detector (:class:`CATCH.lib.networks.DetectorNet`) marks the cell of
4 x 4 pixels that holds each center and the position of the center inside
it.  The center is then polished with the inversion symmetry of the
hologram (the peak of its masked autocorrelation in a window of 256
pixels), which is precise for most particles but strays for the large
holograms of particles far above the focal plane; the polished center is
kept only within :attr:`Localizer.guard` of the detector's.

Images of the same shape go through the detector together, and on a GPU it
runs in half precision, which is about twice as fast.  A program that reads a
video can take the two steps apart: :meth:`Localizer.detect` keeps the GPU
busy while other processes polish the centers (:func:`polish`).
'''
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import overload

import numpy as np
import pandas as pd
import torch

from CATCH.lib.networks import DetectorNet, peaks
from CATCH.lib.resample import resize

#: columns of the output
COLUMNS = ('label', 'confidence', 'x_p', 'y_p')
#: a frame whose median is within this of 1 is taken to be normalized already
NORMALIZED = 0.5
#: pixels that the median of a frame is taken over (a few thousand give it to
#: a part in a thousand, for the noise of a camera, and cost almost nothing)
MEDIAN_SAMPLES = 4096
#: side of the window of the symmetry [pixels], and the largest shift
WINDOW, LIMIT = 256, 12
#: images that go through the detector together
BATCH = 8


def default_device() -> torch.device:
    '''The fastest device: CUDA, Apple's GPU, or the CPU

    Returns
    -------
    device : torch.device
    '''
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def normalize(image: np.ndarray) -> np.ndarray:
    '''A hologram normalized to a background of 1, without bad pixels

    The median of a hologram is its background, because the fringes cover
    few of the pixels, so a frame whose median is not near 1 (a recorded
    image with a background of 100, say) is divided by its median.  The
    pixels that are not finite, such as the ones where a division by a
    background of zero was made, are set to 1.

    Parameters
    ----------
    image : numpy.ndarray
        Hologram, gray or with a color axis (the first channel is used).

    Returns
    -------
    image : numpy.ndarray
        Two-dimensional ``float32`` array with a background of 1, whose
        pixels are all finite.
    '''
    image = np.asarray(image, dtype=np.float32)
    if image.ndim == 3:
        image = image[..., 0]
    step = max(int(np.sqrt(image.size / MEDIAN_SAMPLES)), 1)
    sample = image[::step, ::step]        # about MEDIAN_SAMPLES pixels
    sample = sample[np.isfinite(sample)]
    background = float(np.median(sample)) if sample.size else 1.
    if background > 0 and abs(background - 1.) > NORMALIZED:
        image = image / np.float32(background)
    finite = np.isfinite(image)
    if not finite.all():
        image = np.where(finite, image, np.float32(1.))
    return image


def weights_digest(path: str | Path) -> str:
    '''SHA-256 of a file of weights, as a hexadecimal string

    The shipped models record it as ``weights_sha256`` in their
    ``configuration.json``, and a training run records the one of the weights
    that it made, so that a result can be traced to the exact model.

    Parameters
    ----------
    path : str | pathlib.Path
        The file, such as ``weights.pt``.

    Returns
    -------
    digest : str
        64 hexadecimal digits.
    '''
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_weights(path: str | Path, config: dict) -> None:
    '''Check the weights of a model against the hash that it records

    Parameters
    ----------
    path : str | pathlib.Path
        The model directory, with ``weights.pt``.
    config : dict
        Its configuration.  A model whose configuration has no
        ``weights_sha256`` (one that is still training, or a test model) is
        not checked.

    Raises
    ------
    ValueError
        If the hash of ``weights.pt`` is not the recorded one: the weights
        were changed, damaged or only partly downloaded, or the directory
        holds the weights of one model and the configuration of another.
    '''
    recorded = config.get('weights_sha256')
    if recorded is None:
        return
    found = weights_digest(Path(path) / 'weights.pt')
    if found != recorded:
        raise ValueError(
            f'{Path(path) / "weights.pt"}: SHA-256 {found} is not the '
            f'{recorded} that configuration.json records; the weights were '
            'changed or damaged, or belong to another model')


def model_directory(kind: str, model: str | Path | None) -> Path:
    '''Directory of a trained model

    A name is a directory ``models/<kind>/<name>`` of the package; a path to
    a directory (such as the output of ``CATCH.customization.training``) is
    used as it is.  Either holds ``weights.pt`` and ``configuration.json``.

    Parameters
    ----------
    kind : str
        ``'localizer'``, ``'estimator'`` or ``'height'``.
    model : str | pathlib.Path | None
        Name of a model of the package, or the path of a directory.
        Default: None, which is ``'default'``.

    Returns
    -------
    directory : pathlib.Path

    Raises
    ------
    FileNotFoundError
        If the package has no model of that name.
    '''
    if model is not None and Path(model).is_dir():
        return Path(model)
    path = Path(__file__).parent / 'models' / kind / (model or 'default')
    if not path.is_dir():
        raise FileNotFoundError(f'no {kind} model {model!r} ({path})')
    return path


def _subpixel(a: float, b: float, c: float) -> float:
    d = a - 2 * b + c
    return 0. if d == 0 else float(np.clip(.5 * (a - c) / d, -.5, .5))


def symmetry_center(image: np.ndarray, x: float, y: float,
                    n: int = WINDOW, limit: int = LIMIT
                    ) -> tuple[float, float]:
    '''Center of inversion symmetry of the hologram near (x, y)

    The autocorrelation of the hologram with itself, inverted, peaks at
    twice the displacement of the center; it is normalized by the overlap
    of the pixels inside the frame, so that a hologram cut by an edge is
    not pulled inward.

    Parameters
    ----------
    image : numpy.ndarray
        Normalized hologram.
    x, y : float
        Starting center [pixels].
    n : int
        Side of the window [pixels].  Default: 256
    limit : int
        Largest shift of the center [pixels].  Default: 12

    Returns
    -------
    x, y : float
        The center of symmetry [pixels].
    '''
    rows, columns = image.shape
    x0, y0 = int(round(x)), int(round(y))
    top, left = y0 - n // 2, x0 - n // 2
    window = np.hanning(n)
    window = window[None] * window[:, None]
    yy = np.arange(top, top + n)[:, None]
    xx = np.arange(left, left + n)[None, :]
    visible = (xx >= 0) & (xx < columns) & (yy >= 0) & (yy < rows)
    crop = np.ones((n, n))
    r0, r1 = max(top, 0), min(top + n, rows)
    c0, c1 = max(left, 0), min(left + n, columns)
    if r1 > r0 and c1 > c0:
        crop[r0 - top:r1 - top, c0 - left:c1 - left] = image[r0:r1, c0:c1]
    c = (crop - 1.) * window * visible
    m = window * visible
    A = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(c) ** 2, s=(n, n)))
    B = np.fft.fftshift(np.fft.irfft2(np.fft.rfft2(m) ** 2, s=(n, n)))
    C = A / (B + .02 * B.max())
    h, L = n // 2, 2 * limit
    part = C[h - L:h + L + 1, h - L:h + L + 1]
    i, j = np.unravel_index(np.argmax(part), part.shape)
    row, col = i + h - L, j + h - L
    return (x0 + (col - h + _subpixel(C[row, col - 1], C[row, col],
                                      C[row, col + 1])) / 2,
            y0 + (row - h + _subpixel(C[row - 1, col], C[row, col],
                                      C[row + 1, col])) / 2)


def polish(image: np.ndarray, x: float, y: float,
           guard: float) -> tuple[float, float]:
    '''Center of symmetry of a hologram, if it is near the detector's center

    Parameters
    ----------
    image : numpy.ndarray
        Normalized hologram, whose pixels are all finite.
    x, y : float
        Center from the detector [pixels].
    guard : float
        Largest distance between the two centers [pixels]
        (:attr:`Localizer.guard`).

    Returns
    -------
    x, y : float
        The center of symmetry (:func:`symmetry_center`), or the detector's
        center if they are farther apart than ``guard`` [pixels].
    '''
    fx, fy = symmetry_center(image, float(x), float(y))
    if np.hypot(fx - x, fy - y) > guard:
        return float(x), float(y)
    return fx, fy


class Localizer:
    '''Finds the holograms of particles and their centers

    Parameters
    ----------
    model : str | pathlib.Path | None
        Name of a trained model of the package (``models/localizer/<model>``)
        or the path of a directory with ``weights.pt`` and
        ``configuration.json``.  Default: None, which is ``'default'``.
    device : torch.device | str | None
        Where the network runs.  Default: None, the fastest available.

    Attributes
    ----------
    threshold : float
        Smallest score of a detection.
    guard : float
        Largest distance [pixels] between the polished center and the
        detector's center for the polished center to be used.
    scales : tuple of float
        Range of the scale (pixel of the camera in pixels of the reference
        instrument) that the detector was trained on; a frame outside it
        is resized into it.
    '''

    def __init__(self, model: str | Path | None = None,
                 device: torch.device | str | None = None) -> None:
        self.model = model or 'default'
        self.device = torch.device(device) if device else default_device()
        path = model_directory('localizer', self.model)
        config = json.loads((path / 'configuration.json').read_text())
        self.threshold = float(config['threshold'])
        self.guard = float(config['guard'])
        self.scales = tuple(config['scales'])
        self.count = int(config.get('count', 40))
        self.net = DetectorNet().to(self.device).eval()
        verify_weights(path, config)
        state = torch.load(path / 'weights.pt', map_location=self.device,
                           weights_only=True)
        self.net.load_state_dict(state)
        if self.device.type != 'cpu':
            self.net.half()

    @overload
    def __call__(self, images: np.ndarray,
                 scale: float = ...) -> pd.DataFrame: ...

    @overload
    def __call__(self, images: Sequence[np.ndarray],
                 scale: float = ...) -> list[pd.DataFrame]: ...

    def __call__(self, images: np.ndarray | Sequence[np.ndarray],
                 scale: float = 1.) -> pd.DataFrame | list[pd.DataFrame]:
        '''Finds the particles in one image or a list of images

        Equivalent to :meth:`localize`.
        '''
        return self.localize(images, scale)

    def localize(self, images: np.ndarray | Sequence[np.ndarray],
                 scale: float = 1.) -> pd.DataFrame | list[pd.DataFrame]:
        '''Finds the particles in one image or a list of images

        Parameters
        ----------
        images : numpy.ndarray | list[numpy.ndarray]
            Hologram(s), normalized to a background of 1 or not (see
            :func:`normalize`).
        scale : float
            Size of a pixel of the camera in pixels of the reference
            instrument (:func:`CATCH.lib.instruments.pixel_ratio`).
            Default: 1

        Returns
        -------
        features : pandas.DataFrame | list[pandas.DataFrame]
            For each image, one row per particle: ``label``
            (``'hologram'``), ``confidence`` (the score of the detector),
            and the center ``x_p``, ``y_p`` [pixels].
        '''
        if isinstance(images, np.ndarray) and images.ndim == 2:
            return self._localize([images], scale)[0]
        return self._localize(list(images), scale)

    def detect(self, images: Sequence[np.ndarray], scale: float = 1.,
               batch: int = BATCH) -> list[pd.DataFrame]:
        '''Where the detector sees particles, before the centers are polished

        Parameters
        ----------
        images : sequence of numpy.ndarray
            Holograms, normalized to a background of 1 or not.
        scale : float
            As for :meth:`localize`.  Default: 1
        batch : int
            Largest number of images that go through the detector together,
            if they have the same shape.  Default: 8

        Returns
        -------
        features : list[pandas.DataFrame]
            As :meth:`localize`.  The centers are within a pixel or so;
            :func:`polish` refines them.
        '''
        return self._detect([normalize(image) for image in images],
                            scale, batch)

    def _localize(self, images: list[np.ndarray],
                  scale: float) -> list[pd.DataFrame]:
        '''The particles in each image, with polished centers'''
        images = [normalize(image) for image in images]
        found = self._detect(images, scale, BATCH)
        for image, features in zip(images, found, strict=True):
            centers = [polish(image, x, y, self.guard)
                       for x, y in zip(features.x_p, features.y_p,
                                       strict=True)]
            if centers:
                features[['x_p', 'y_p']] = centers
        return found

    def _detect(self, images: list[np.ndarray], scale: float,
                batch: int) -> list[pd.DataFrame]:
        '''As detect, for normalized images'''
        found: list[pd.DataFrame] = []
        while len(found) < len(images):
            first = len(found)
            shape = images[first].shape
            last = first + 1
            while (last < min(first + batch, len(images))
                   and images[last].shape == shape):
                last += 1
            found.extend(self._batch(images[first:last], scale))
        return found

    def _batch(self, images: list[np.ndarray],
               scale: float) -> list[pd.DataFrame]:
        '''The detections in images of the same shape'''
        low, high = self.scales
        # resize into the trained range: a new pixel is ``factor`` pixels
        # of the camera (a scale in reference pixels within the range)
        factor = float(np.clip(scale, low, high)) / scale
        if factor != 1.:
            h, w = images[0].shape
            size = (max(int(round(w / factor)), 32),
                    max(int(round(h / factor)), 32))
            images = [resize(image, size, shrink=factor > 1)
                      for image in images]
        stack = torch.from_numpy(np.stack(images)).to(self.device)
        with torch.no_grad():
            x, y, s = peaks(self.net, stack, self.count)
        if factor != 1.:
            x, y = (x + .5) * factor - .5, (y + .5) * factor - .5
        found = []
        for xi, yi, si in zip(x, y, s, strict=True):
            keep = si >= self.threshold
            features = pd.DataFrame(dict(confidence=si[keep], x_p=xi[keep],
                                         y_p=yi[keep]), dtype=float)
            features.insert(0, 'label', 'hologram')
            found.append(features[list(COLUMNS)])
        return found
