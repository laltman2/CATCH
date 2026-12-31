'''Radial profiles of the holograms of all the particles of a frame

The profile of a particle is the median of the hologram on rings around
its center, at the radii :data:`CATCH.lib.networks.RADII` of the reference
instrument.  Each ring is sampled at :data:`ANGLES` directions, taking the
nearest pixel of the camera (no interpolation, so the noise of the camera
is not smoothed); the median ignores the samples outside the frame and is
robust against the fringes of neighbors.  Pixels that are NaN (those that a
camera saturated, say) are left out like the pixels outside the frame, and a
ring with too few samples is not measured.  All the particles of a frame are
done at once, on a GPU if there is one.
'''
from __future__ import annotations

import warnings

import numpy as np
import torch
from numpy.typing import ArrayLike

from CATCH.lib.networks import RADII

#: the brightest pixel that an 8-bit camera records, in units of the
#: background (255 of an image with a background of 100)
CAMERA_LEVEL = 2.55
#: directions sampled on each ring
ANGLES = 2048
#: fewest samples inside the frame for a ring to count
MINCOUNT = 8
#: scales whose offsets a Profiler keeps (about 10 MB for each)
KEPT = 4


def _sample(flat: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
            dx: torch.Tensor, dy: torch.Tensor, height: int,
            width: int) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.round(x[:, None, None] + dx)
    iy = torch.round(y[:, None, None] + dy)
    ok = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    lin = (iy.clamp(0, height - 1) * width
           + ix.clamp(0, width - 1)).to(torch.int64)
    pixel = flat[lin]
    ok = ok & torch.isfinite(pixel)      # a pixel that is NaN is not a sample
    v = torch.where(ok, pixel, torch.full_like(dx, float('nan')))
    return v, ok.to(dx.dtype).mean(2)


def _sample_moved(flat: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
                  r: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                  height: int, width: int
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    '''As _sample, on rings of the radii r, shape (P, NRADII)'''
    return _sample(flat, x, y, r[:, :, None] * cos, r[:, :, None] * sin,
                   height, width)


class Profiler:
    '''Measures the radial profiles of particles in a frame

    Parameters
    ----------
    device : torch.device or str
        Where to compute.  Default: ``'cpu'``
    chunk : int
        Particles per pass (one shape for the compiled sampler).
        Default: 16
    compile : bool
        Fuse the sampling into one kernel with ``torch.compile`` (three
        times faster on a GPU); if compiling fails, the sampling runs
        uncompiled, with a warning.  Default: True
    '''

    def __init__(self, device: torch.device | str = 'cpu', chunk: int = 16,
                 compile: bool = True) -> None:  # noqa: A002 (as in torch)
        self.device = torch.device(device)
        self.chunk = int(chunk)
        self.sample = _sample
        self.sample_moved = _sample_moved
        if compile:
            try:
                self.sample = torch.compile(_sample, dynamic=False)
                self.sample_moved = torch.compile(_sample_moved,
                                                  dynamic=False)
            except Exception as error:  # pragma: no cover
                warnings.warn(f'torch.compile failed ({error}); the '
                              'profiles are measured uncompiled',
                              stacklevel=2)
        self._offsets: dict[float, tuple[torch.Tensor, ...]] = {}

    def offsets(self, scale: float) -> tuple[torch.Tensor, ...]:
        '''Polar offsets [camera pixels] of the rings, and circumferences

        Parameters
        ----------
        scale : float
            Size of a camera pixel in reference pixels.

        Returns
        -------
        dx, dy, circumference : torch.Tensor
            Offsets of the samples of each ring, shape (NRADII, ANGLES),
            and the circumference of each ring [camera pixels], capped at
            the number of angles.
        '''
        if scale not in self._offsets:
            if len(self._offsets) >= KEPT:      # drop the oldest
                del self._offsets[next(iter(self._offsets))]
            r = torch.as_tensor(RADII / scale, device=self.device,
                                dtype=torch.float32)
            theta = ((torch.arange(ANGLES, device=self.device,
                                   dtype=torch.float32) + .5)
                     * (2 * np.pi / ANGLES))
            circumference = (2 * np.pi * r).clamp(max=ANGLES)
            self._offsets[scale] = (r[:, None] * torch.cos(theta),
                                    r[:, None] * torch.sin(theta),
                                    circumference)
        return self._offsets[scale]

    def __call__(self, image: torch.Tensor, x: ArrayLike,
                 y: ArrayLike, scale: float,
                 radii: np.ndarray | None = None
                 ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        '''Profiles of the particles centered at (x, y)

        Parameters
        ----------
        image : torch.Tensor, shape (H, W)
            Normalized hologram, on the device.
        x, y : sequence of float
            Centers [camera pixels].
        scale : float
            Size of a pixel of the camera in pixels of the reference
            (:func:`CATCH.lib.instruments.pixel_ratio`).
        radii : numpy.ndarray | None, shape (P, NRADII)
            Radii of the rings of each particle [camera pixels], for an
            instrument that moves them
            (:func:`CATCH.lib.aberration.aberrated_radii`).  Default: None,
            ``RADII / scale`` for all.

        Returns
        -------
        b, m, c : torch.Tensor, shape (P, NRADII)
            The profile (1 where it is not measured), the mask of the
            measured radii and the number of pixels on each ring.
        '''
        height, width = image.shape
        flat = image.reshape(-1).to(torch.float32)
        dx, dy, circumference = self.offsets(float(scale))
        ra = None if radii is None else np.asarray(radii, np.float32)
        theta = ((torch.arange(ANGLES, device=self.device,
                               dtype=torch.float32) + .5)
                 * (2 * np.pi / ANGLES))
        cos, sin = torch.cos(theta), torch.sin(theta)
        compiled = (self.sample is not _sample if ra is None
                    else self.sample_moved is not _sample_moved)
        xa = np.asarray(x, np.float32)
        ya = np.asarray(y, np.float32)
        B, M, C = [], [], []
        for s in range(0, len(xa), self.chunk):
            xs, ys = xa[s:s + self.chunk], ya[s:s + self.chunk]
            n = len(xs)
            row = np.arange(n)
            if compiled and n < self.chunk:         # pad to the one shape
                row = np.r_[row, np.zeros(self.chunk - n, int)]
            xs, ys = xs[row], ys[row]
            tx = torch.as_tensor(xs, device=self.device)
            ty = torch.as_tensor(ys, device=self.device)
            if ra is None:
                v, inside = self.sample(flat, tx, ty, dx, dy, height, width)
            else:
                r = torch.as_tensor(ra[s:s + self.chunk][row],
                                    device=self.device)
                circumference = (2 * np.pi * r).clamp(max=ANGLES)
                v, inside = self.sample_moved(flat, tx, ty, r, cos, sin,
                                              height, width)
            b = torch.nanmedian(v, dim=2).values[:n]
            c = (inside * circumference)[:n]
            good = c >= MINCOUNT
            B.append(torch.where(good, b, torch.ones_like(b)))
            M.append(good.to(torch.float32))
            C.append(c * good)
        if not B:
            empty = torch.zeros((0, len(RADII)), device=self.device)
            return empty, empty, empty
        return torch.cat(B), torch.cat(M), torch.cat(C)


def isolate(image: np.ndarray, k: int, centers: np.ndarray, radius: float,
            reach: float) -> np.ndarray:
    '''The image without the pixels that belong to the other particles

    Parameters
    ----------
    image : numpy.ndarray
        Normalized hologram.
    k : int
        Index of the particle.
    centers : numpy.ndarray, shape (particles, 2)
        ``x_p`` and ``y_p`` of all the particles of the image [pixels].
    radius : float
        Of the hologram [pixels].
    reach : float
        A neighbor takes the pixels that are nearer to it than to the
        particle, up to this distance from it [pixels].

    Returns
    -------
    image : numpy.ndarray
        A copy that is ``nan`` outside the hologram of the particle.
    '''
    x, y = centers[k]
    result = np.full(image.shape, np.nan, np.float32)

    def around(u: float, v: float, r: float) -> tuple[slice, slice]:
        return (slice(max(int(v - r), 0), max(int(v + r) + 2, 0)),
                slice(max(int(u - r), 0), max(int(u + r) + 2, 0)))

    window = around(x, y, radius + 2.)
    result[window] = image[window]
    for j, (u, v) in enumerate(centers):
        if j == k or np.hypot(u - x, v - y) > radius + 2. + reach:
            continue
        window = around(u, v, reach)
        part = result[window]
        yy, xx = np.ogrid[window[0].start:window[0].start + part.shape[0],
                          window[1].start:window[1].start + part.shape[1]]
        away = (xx - u) ** 2 + (yy - v) ** 2
        part[(away < (xx - x) ** 2 + (yy - y) ** 2)
             & (away < reach ** 2)] = np.nan
    return result
