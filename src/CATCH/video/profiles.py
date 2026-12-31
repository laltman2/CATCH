'''Radial profiles of the holograms in an image, from all their pixels

A hologram that overlaps its neighbors shares the pixels with them: each pixel
belongs to the nearest particle.  A profile is the average of the pixels that
belong to its particle, over rings.  The pixels are summed once, in rings a
quarter of a pixel wide, and those rings are combined into the ones that are
needed (:meth:`Profile.on`), so that no value is interpolated.
'''
from __future__ import annotations

from dataclasses import dataclass

import numba
import numpy as np

#: rings for each pixel of the radius
FINE = 4
#: fewest pixels of a hologram that is analyzed
FEWEST = 2000


@dataclass
class Profile:
    '''The pixels of a hologram, summed over narrow rings

    Attributes
    ----------
    count, radius, value : numpy.ndarray
        Number of the pixels in each ring, and the sums of their distances
        from the center [pixels] and of their values.
    signal : float
        Signal-to-noise ratio of the rings, whatever makes them.
    '''
    count: np.ndarray
    radius: np.ndarray
    value: np.ndarray
    signal: float

    def on(self, radii: np.ndarray
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        '''The profile on other rings

        Parameters
        ----------
        radii : numpy.ndarray
            Increasing [pixels].  Each ring has the pixels that are nearer
            to its radius than to the others.

        Returns
        -------
        value : numpy.ndarray
            Average of the pixels of each ring, 1 if there are fewer than 3.
        measured : numpy.ndarray of bool
            The rings that have more.
        count : numpy.ndarray
            Number of pixels for each pixel of the radius.
        '''
        k = self.count > 0
        n, b = self.count[k], self.value[k]
        edges = np.r_[1.5 * radii[0] - .5 * radii[1],
                      (radii[1:] + radii[:-1]) / 2.,
                      1.5 * radii[-1] - .5 * radii[-2]]
        ring = np.searchsorted(edges, self.radius[k] / n) - 1
        inside = (ring >= 0) & (ring < len(radii))
        n, b = (np.bincount(ring[inside], v[inside], len(radii))
                for v in (n, b))
        return (np.where(n > 2, b / np.maximum(n, 1.), 1.), n > 2,
                n / np.diff(edges))


@numba.njit(cache=True)
def _sums(image, x0, y0, radius, others, reach):  # pragma: no cover
    rings = FINE * int(radius)
    count, total, value = np.zeros(rings), np.zeros(rings), np.zeros(rings)
    power = 0.
    height, width = image.shape
    for i in range(max(int(y0 - radius), 0),
                   min(int(y0 + radius) + 2, height)):
        y = i - y0
        for j in range(max(int(x0 - radius), 0),
                       min(int(x0 + radius) + 2, width)):
            x = j - x0
            r2 = x * x + y * y
            b = image[i, j]
            if FINE * FINE * r2 >= rings * rings or not np.isfinite(b):
                continue
            for k in range(len(others)):
                d2 = (j - others[k, 0]) ** 2 + (i - others[k, 1]) ** 2
                if d2 < r2 and d2 < reach * reach:
                    break
            else:
                r = np.sqrt(r2)
                ring = int(FINE * r)
                count[ring] += 1
                total[ring] += r
                value[ring] += b
                power += (b - 1.) ** 2
    return count, total, value, power


def measure(image: np.ndarray, k: int, centers: np.ndarray, radius: float,
            reach: float) -> Profile | None:
    '''The radial profile of one of the particles of an image

    Parameters
    ----------
    image : numpy.ndarray
        Normalized hologram.  Pixels that are not finite are left out.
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
    profile : Profile | None
        None if the hologram has too few pixels.
    '''
    distance = np.hypot(*(centers - centers[k]).T)
    others = centers[(distance < radius + reach)
                     & (np.arange(len(centers)) != k)]
    count, total, value, power = _sums(image, centers[k, 0], centers[k, 1],
                                       radius, others, reach)
    pixels = count.sum()
    if pixels <= FEWEST:
        return None
    n, b = (v.reshape(-1, FINE).sum(axis=1) for v in (count, value))
    n, b = n[n > 3], b[n > 3]
    rings = np.sum(n * (b / n - 1.) ** 2)
    noise = max((power - rings) / pixels, 1e-12)
    signal = float(np.sqrt(max(rings / noise - len(n), 0.)))
    return Profile(count, total, value, signal)


def isolate(image: np.ndarray, k: int, centers: np.ndarray, radius: float,
            reach: float) -> np.ndarray:
    '''The image without the pixels that belong to the other particles

    Parameters
    ----------
    image, k, centers, radius, reach
        As for :func:`measure`.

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
