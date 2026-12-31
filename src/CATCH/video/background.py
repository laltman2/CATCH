'''The background of a video: the median of its frames

What moves is in no pixel for long, so the median over time of each pixel is
the image without the particles.  The illumination of most microscopes drifts,
so the median of the frames around each moment, a :class:`MovingMedian`, is
better than that of the whole video, if the particles move out of the way
within those frames.
'''
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numba
import numpy as np

#: threads for a median, and strips of the image for each of them
THREADS, STRIPS = 6, 3
#: a set of frames that differs by more frames is sorted again
FEW = 4


def median(frames: np.ndarray) -> np.ndarray:
    '''The median over time of each pixel

    Parameters
    ----------
    frames : numpy.ndarray, shape (frames, rows, columns)
        Images.

    Returns
    -------
    background : numpy.ndarray, shape (rows, columns)
    '''
    strips = np.array_split(np.arange(frames.shape[1]), STRIPS * THREADS)
    with ThreadPoolExecutor(THREADS) as pool:
        parts = pool.map(lambda k: np.median(frames[:, k], axis=0),
                         [k for k in strips if len(k)])
        return np.concatenate(list(parts))


@numba.njit(cache=True, nogil=True)
def _exchange(ordered, old, new):  # pragma: no cover (compiled)
    '''Replace one value of each row, whose values stay in order'''
    count = ordered.shape[1]
    for i in range(len(ordered)):
        a, b = old[i], new[i]
        if a == b:
            continue
        row = ordered[i]
        j = 0
        while row[j] != a:
            j += 1
        if b > a:
            while j + 1 < count and row[j + 1] < b:
                row[j] = row[j + 1]
                j += 1
        else:
            while j > 0 and row[j - 1] > b:
                row[j] = row[j - 1]
                j -= 1
        row[j] = b


class MovingMedian:
    '''Median of a set of frames that changes little from call to call

    The values of each pixel are kept in order, and only the frames that
    leave and enter the set are exchanged, which takes a small part of the
    time that a new median would.

    Parameters
    ----------
    frames : numpy.ndarray, shape (frames, rows, columns)
        The video.
    '''

    def __init__(self, frames: np.ndarray) -> None:
        self.frames = frames
        self._chosen: list[int] = []
        self._ordered = np.empty((0, 0))

    def __call__(self, chosen: Sequence[int] | np.ndarray) -> np.ndarray:
        '''The median of some of the frames

        Parameters
        ----------
        chosen : sequence of int
            Indexes of different frames.

        Returns
        -------
        background : numpy.ndarray, shape (rows, columns)
        '''
        now = [int(k) for k in chosen]
        leave = sorted(set(self._chosen) - set(now))
        enter = sorted(set(now) - set(self._chosen))
        if len(now) == len(self._chosen) and len(enter) < FEW:
            for i, j in zip(leave, enter, strict=True):
                _exchange(self._ordered, self.frames[i].ravel(),
                          self.frames[j].ravel())
        else:
            stack = np.sort(self.frames[now], axis=0)
            self._ordered = np.ascontiguousarray(
                stack.reshape(len(now), -1).T)
        self._chosen = now
        middle = len(now) // 2
        result = self._ordered[:, middle].astype(float)
        if len(now) % 2 == 0:
            result = (result + self._ordered[:, middle - 1]) / 2.
        return result.reshape(self.frames.shape[1:])
