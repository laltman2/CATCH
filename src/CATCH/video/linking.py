'''Links the detections of particles that a flow carries along

The particles move along one of the axes of the camera, in the same direction,
at speeds that depend on where they are in the channel.  A detection is linked
to the one in the next frames that is where the flow takes it and has the same
height.  The height is from an estimate, which is sometimes quite wrong, so it
is compared with the usual one of the track, and a detection in the right
place is linked whatever its height.
'''
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment

Tracks = list[list[int]]

#: most that a detection may differ from what is expected of a track, and
#: how much of that a wrong height counts
MOST, HEIGHT = 6., 4.
#: detections of a track that give its height
RECENT = 7


def _pairs(x: np.ndarray, frames: list[np.ndarray], sign: int) -> np.ndarray:
    '''Displacements between detections in successive frames that may be of
    the same particle: frame, along the flow'''
    rows = []
    for f in range(len(frames) - 1):
        i, j = frames[f], frames[f + 1]
        if not len(i) or not len(j):
            continue
        across = np.abs(x[j, 0][None] - x[i, 0][:, None])
        along = x[j, 1][None] - x[i, 1][:, None]
        height = np.abs(x[j, 2][None] / x[i, 2][:, None] - 1.)
        good = ((height < .03) & (across < 20) & (sign * along > 0)
                & (sign * along < 300))
        rows.append(np.column_stack([np.full(good.sum(), f), along[good]]))
    return np.concatenate(rows) if rows else np.empty((0, 2))


def _speed(pairs: np.ndarray, count: int) -> np.ndarray | None:
    '''Speed of the flow between successive frames, the most frequent of the
    displacements at about that time'''
    speed = np.full(count - 1, np.nan)
    for f in range(count - 1):
        d = pairs[np.abs(pairs[:, 0] - f) <= 3, 1]
        if len(d) > 2:
            number, edges = np.histogram(d, np.arange(-300, 301, 12))
            m = number.argmax()
            d = d[(d > edges[m] - 12) & (d < edges[m + 1] + 12)]
            speed[f] = np.median(d)
    k = np.isfinite(speed)
    if not k.any():
        return None
    filled = np.interp(np.arange(count - 1), np.flatnonzero(k), speed[k])
    return median_filter(filled, 9)


def _link(p: pd.DataFrame, sign: int) -> tuple[Tracks, np.ndarray | None]:
    '''Tracks of particles that move along y in the direction of the sign,
    and the speed of the flow'''
    x = p[['x_p', 'y_p', 'z_p']].to_numpy(float)
    when = p.framenum.to_numpy(int)
    count = int(when.max()) + 1
    frames = [np.flatnonzero(when == f) for f in range(count)]
    pairs = _pairs(x, frames, sign)
    if len(pairs) < 20:
        return [], None
    speed = _speed(pairs, count)
    if speed is None:
        return [], None
    tracks: Tracks = []
    live: Tracks = []
    for f, here in enumerate(frames):
        used = set()
        if live and len(here):
            cost = np.full((len(live), len(here)), 1e3)
            for a, track in enumerate(live):
                i = track[-1]
                height = np.median(x[track[-RECENT:], 2])
                move, tolerance = speed[when[i]:f].sum(), .25
                if len(track) > 1:
                    h = track[-2]
                    before = speed[when[h]:when[i]].sum() + 1e-9
                    move *= np.clip((x[i, 1] - x[h, 1]) / before, .5, 1.6)
                    tolerance = .08
                cost[a] = (np.hypot((x[here, 0] - x[i, 0]) / 10,
                                    (x[here, 1] - x[i, 1] - move)
                                    / (tolerance * abs(move) + 4))
                           + np.minimum(np.abs(x[here, 2] / height - 1.)
                                        / .03, HEIGHT))
            for i, j in zip(*linear_sum_assignment(np.minimum(cost, MOST)),
                            strict=True):
                if cost[i, j] < MOST:
                    live[i].append(int(here[j]))
                    used.add(j)
        for j, k in enumerate(here):
            if j not in used:
                track = [int(k)]
                tracks.append(track)
                live.append(track)
        live = [t for t in live if f - when[t[-1]] < 3]
    return tracks, speed


def link(detections: pd.DataFrame) -> tuple[pd.DataFrame, str, float]:
    '''Find which detections are of the same particle

    Parameters
    ----------
    detections : pandas.DataFrame
        ``x_p``, ``y_p`` and ``z_p`` [pixels] and ``framenum``.

    Returns
    -------
    detections : pandas.DataFrame
        With the number of the ``track``.  A detection that was not linked
        has a track of its own.
    axis : str
        ``'x'`` or ``'y'``, along which the particles move.
    speed : float
        Median of the speed of the flow [pixels per frame], 0 if there is
        none.
    '''
    p = detections.reset_index(drop=True)
    found = []
    for axis in 'yx':
        q = p if axis == 'y' else p.rename(columns=dict(x_p='y_p', y_p='x_p'))
        for sign in (-1, 1):
            tracks, speed = _link(q, sign)
            if speed is not None:
                links = sum(len(t) for t in tracks if len(t) > 3)
                found.append((links, float(np.median(speed)), axis, tracks))
    number = np.full(len(p), -1)
    axis, speed = 'y', 0.
    if found:
        # of those with about as many links, the faster
        most = max(f[0] for f in found)
        _, speed, axis, tracks = max((f for f in found if f[0] > .8 * most),
                                     key=lambda f: abs(f[1]),
                                     default=(0, 0., 'y', []))
        for k, track in enumerate(tracks):
            number[track] = k
    alone = number < 0
    number[alone] = number.max() + 1 + np.arange(alone.sum())
    return p.assign(track=number), axis, speed


def stationary(p: pd.DataFrame, speed: float, radius: float = 25.,
               share: float = .02) -> np.ndarray:
    '''Detections that stay in place, such as dirt on a window

    Parameters
    ----------
    p : pandas.DataFrame
        From :func:`link`.
    speed : float
        Of the flow [pixels per frame].
    radius : float
        Size of a place [pixels].  Default: 25
    share : float
        Of the frames in which something has to be in a place.
        Default: 0.02

    Returns
    -------
    stationary : numpy.ndarray of bool
        For each detection, whether its place is occupied at other times too
        and its track does not leave it.
    '''
    x = p[['x_p', 'y_p']].to_numpy(float)
    when = p.framenum.to_numpy(int)
    least = max(share * (when.max() - when.min() + 1), 3)
    gap = max(3., 2. * radius / max(abs(speed), .5))
    recurs = np.array([
        len(np.unique(when[(np.hypot(*(x - here).T) < radius)
                           & (np.abs(when - now) > gap)])) > least
        for here, now in zip(x, when, strict=True)])
    tracks = p.groupby('track')
    moved = np.hypot(tracks.x_p.transform(np.ptp),
                     tracks.y_p.transform(np.ptp)).to_numpy()
    return recurs & (moved <= 2. * radius)
