'''Estimates the properties of particles from the radial profiles of their
holograms

For every particle of a frame, the Estimator measures the radial profile
of the hologram (:class:`CATCH.lib.profiles.Profiler`), and the
:class:`CATCH.lib.networks.ProfileNet` proposes 64 candidates for ``z_p``,
``a_p`` and ``n_p``.  Each candidate is checked against the profile with
the Lorenz-Mie theory (:class:`CATCH.lib.lorenzmie.RadialModel`), by a robust
misfit, and the best ones become the starts of a fit:

* the best :attr:`Estimator.top` candidates, and
* the best :attr:`Estimator.preferred` candidates with ``n_p`` in a
  preferred range: the standard range (``n_p`` up to 1.8) or a prior that
  the user gives for the sample.  If no candidate falls in it, a scan of
  ``a_p`` and ``n_p`` at the ``z_p`` of the best candidate provides them.

Large spheres far from the focal plane have holograms that are nearly the
same for different sizes and indexes (the size-index degeneracy), so the
best candidate is often not the right one, and the reported start is the
best by the misfit of the profile: a fit (``CATCHapp.analyze(fit=True)``)
decides among the starts.

The networks work in pixels of a reference instrument; the results are
converted to the instrument of the camera (:mod:`CATCH.lib.instruments`).
If the instrument has a spherical aberration, the
:class:`CATCH.lib.networks.HeightNet` finds the height of each particle from
its profile, and the profile is measured again on rings that undo the
aberration at that height (:mod:`CATCH.lib.aberration`).
'''
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.typing import ArrayLike

from CATCH.lib.aberration import (
    aberrated_radii, reference_spherical, spherical_of)
from CATCH.lib.instruments import REFERENCE, from_reference, pixel_ratio
from CATCH.Localizer import (
    default_device, model_directory, normalize, verify_weights)
from CATCH.lib.lorenzmie import RadialModel
from CATCH.lib.networks import (
    RADII, HeightNet, ProfileNet, profile_features)
from CATCH.lib.profiles import Profiler

#: columns of the output
COLUMNS = ('z_p', 'a_p', 'n_p', 'misfit', 'snr', 'starts')

#: the largest candidates that are checked against the profile: the height
#: [reference pixels], the radius [um] and the index.  They are the bounds
#: of the fits (``CATCH.lib.fitter``), far beyond what the networks are
#: trained for.  A network that sees an input unlike its training, such as a
#: focal spot much brighter than a camera records, can propose absurd values,
#: and the Lorenz-Mie model of a sphere of millions of wavelengths never
#: finishes.
MAXIMUM = dict(z=20000., a=10., n=3.)

Instrument = Mapping[str, float]
#: from the radii of the rings of each particle [camera pixels], shape
#: (P, NRADII), to its profile, mask and count of pixels, of that shape
Measure = Callable[[np.ndarray], tuple[ArrayLike, ArrayLike, ArrayLike]]


def ring_radius(z_p: float, scale: float, rings: int = 10,
                reference: Instrument = REFERENCE) -> float:
    '''Radius [camera pixels] of the ``rings``-th bright ring of a hologram

    ``z_p`` in pixels of the reference instrument: the fringe of order
    ``m`` is where the path from the particle is ``m`` wavelengths longer
    than ``z_p``.

    Parameters
    ----------
    z_p : float
        Height of the particle [pixels of the reference instrument].
    scale : float
        Size of a camera pixel in reference pixels
        (:func:`CATCH.lib.instruments.pixel_ratio`).
    rings : int
        Order of the bright ring.  Default: 10
    reference : mapping
        The instrument of the networks.  Default: ``REFERENCE``

    Returns
    -------
    radius : float
        Radius of the ring [pixels of the camera].
    '''
    wavelength = (reference['wavelength'] / reference['n_m']
                  / reference['magnification'])        # reference pixels
    return float(np.sqrt((z_p + rings * wavelength) ** 2 - z_p ** 2)) / scale


class Estimator:
    '''Proposes the starts of fits for the particles of a frame

    Parameters
    ----------
    model : str | pathlib.Path | None
        Name of a trained model of the package (``models/estimator/<model>``)
        or the path of a directory with ``weights.pt`` and
        ``configuration.json``.  Default: None, which is ``'default'``.
    device : torch.device | str | None
        Where to compute.  Default: None, the fastest available.
    compile : bool
        Compile the inner loops with ``torch.compile``.  Default: True

    Attributes
    ----------
    top : int
        Best candidates kept as starts.
    preferred : int
        Best candidates in the preferred range of ``n_p`` added to them.
    standard : tuple of float
        The preferred range of ``n_p`` when no prior is given.
    scales : tuple of float
        Range of the scale (pixel of the camera in reference pixels) that
        the network was trained on.
    height_model : str | pathlib.Path
        Name of a model of the package (``models/height/<name>``) or path
        of a directory: the network that is used for an instrument with
        spherical aberration, and loaded only then.  Default: ``'default'``
    '''

    def __init__(self, model: str | Path | None = None,
                 device: torch.device | str | None = None,
                 compile: bool = True) -> None:  # noqa: A002 (as in torch)
        self.model = model or 'default'
        self.device = torch.device(device) if device else default_device()
        path = model_directory('estimator', self.model)
        config = json.loads((path / 'configuration.json').read_text())
        self.reference: dict[str, float] = dict(config['reference'])
        self.top = int(config['top'])
        self.preferred = int(config['preferred'])
        self.standard = tuple(config['standard'])
        self.scales = tuple(config['scales'])
        self.stride = int(config['stride'])
        self.noise = float(config['noise'])
        self.floor = float(config['floor'])
        self.clearance = float(config['clearance'])
        self.height_model: str | Path = 'default'
        self._heights: tuple[HeightNet, float] | None = None
        self.net = ProfileNet().to(self.device).eval()
        verify_weights(path, config)
        state = torch.load(path / 'weights.pt', map_location=self.device,
                           weights_only=True)
        self.net.load_state_dict(state)
        self.profiler = Profiler(self.device, compile=compile)
        self.radial = RadialModel(RADII[::self.stride],
                                  self.reference['wavelength'],
                                  self.reference['magnification'],
                                  self.reference['n_m'], self.device,
                                  compile=compile)

    def __call__(self, image: np.ndarray | torch.Tensor,
                 x: ArrayLike, y: ArrayLike,
                 instrument: Instrument | None = None,
                 nrange: tuple[float, float] | None = None,
                 explore: int = 0,
                 saturation: float | np.ndarray | None = None,
                 noise: float | None = None,
                 rings: int = 10) -> pd.DataFrame:
        '''Starts of fits for the particles centered at (x, y)

        Equivalent to :meth:`estimate`, to which the arguments go.
        '''
        return self.estimate(image, x, y, instrument, nrange, explore,
                             saturation, noise, rings)

    def misfits(self, owner: np.ndarray, z: np.ndarray, a: np.ndarray,
                n: np.ndarray, b: torch.Tensor, m: torch.Tensor,
                c: torch.Tensor) -> np.ndarray:
        '''Robust misfit of candidates of the particles ``owner``

        The mean over the measured radii of ``log(1 + (residual /
        scale)**2)``, with the scale set by the noise of the median of the
        pixels on each ring.

        Parameters
        ----------
        owner : numpy.ndarray
            For each candidate, the index of its particle.
        z, a, n : numpy.ndarray
            Candidates: ``z_p`` [reference pixels], ``a_p`` [um], ``n_p``.
        b, m, c : torch.Tensor
            Profiles, masks and counts of the particles, as measured by
            :class:`CATCH.lib.profiles.Profiler`.

        Returns
        -------
        misfits : numpy.ndarray
            One value for each candidate; lower is better.
        '''
        if len(z) == 0:
            return np.zeros(0)
        s = self.stride
        return self.compare(self.radial(z, a, n).to(torch.float32), owner,
                            b[:, ::s], m[:, ::s], c[:, ::s])

    def compare(self, h: torch.Tensor, owner: np.ndarray, b: torch.Tensor,
                m: torch.Tensor, c: torch.Tensor) -> np.ndarray:
        '''Robust misfit of model profiles to measured ones

        Parameters
        ----------
        h : torch.Tensor, shape (K, N)
            Model profiles, one for each candidate.
        owner : numpy.ndarray
            For each candidate, the index of its particle.
        b, m, c : torch.Tensor, shape (P, N)
            Profiles, masks and counts of the particles, on the rings of
            ``h``.

        Returns
        -------
        misfits : numpy.ndarray
            As :meth:`misfits`.
        '''
        scale = torch.clamp(np.sqrt(np.pi / 2) * self.noise
                            / torch.sqrt(c.clamp(min=1)), min=self.floor)
        o = torch.as_tensor(owner, device=self.device)
        e = torch.log1p(((b[o] - h) / scale[o]) ** 2) * m[o]
        return (e.sum(1) / m[o].sum(1).clamp(min=1)).cpu().numpy()

    def estimate(self, image: np.ndarray | torch.Tensor,
                 x: ArrayLike, y: ArrayLike,
                 instrument: Instrument | None = None,
                 nrange: tuple[float, float] | None = None,
                 explore: int = 0,
                 saturation: float | np.ndarray | None = None,
                 noise: float | None = None,
                 rings: int = 10) -> pd.DataFrame:
        '''Starts of fits for the particles centered at (x, y)

        Parameters
        ----------
        image : numpy.ndarray | torch.Tensor
            Hologram, normalized to a background of 1 or not (see
            :func:`CATCH.Localizer.normalize`).
        x, y : sequence of float
            Centers of the particles [pixels].
        instrument : mapping | None
            ``wavelength`` and ``magnification`` [um] and ``n_m``, and
            optionally ``spherical``, the spherical aberration [wavelengths
            in vacuum], which needs pylorenzmie.  Default: None, the
            reference instrument.
        nrange : tuple of float | None
            Preferred range of ``n_p`` (a prior for the sample).
            Default: None, the standard range.
        explore : int
            With a prior: starts of distinct ``a_p`` (3% apart) added
            from a scan inside the range, to sample a valley of
            near-degenerate solutions.  Default: 0
        saturation : float | numpy.ndarray | None
            Pixels at or above this value (in units of the background), or
            the ``True`` pixels of this boolean mask of the shape of the
            image, are not used to measure the profiles: a camera that
            saturates records the limit of its range, not the hologram.
            Default: None, every pixel counts.
        noise : float | None
            Standard deviation of the noise of the image, in units of the
            background, for ``snr``.  Default: None, the noise of the
            configuration of the model (0.05).
        rings : int
            Order of the outermost bright ring that ``snr`` counts: the
            box that is analyzed.  Default: 10

        Returns
        -------
        estimates : pandas.DataFrame
            One row per particle: the best start ``z_p`` [pixels of the
            camera], ``a_p`` [um] and ``n_p``; its ``misfit``; ``snr``, the
            signal-to-noise ratio of the hologram (see
            :meth:`signal_to_noise`); and ``starts``, the list of all the
            starts as ``(z_p, a_p, n_p)``, best first.

        Raises
        ------
        ValueError
            If a mask does not have the shape of the image, or the
            spherical aberration is outside the range of the model.
        '''
        instrument = dict(instrument or self.reference)
        scale = pixel_ratio(instrument, self.reference)
        xs = np.asarray(x, float)
        ys = np.asarray(y, float)
        if len(xs) == 0:
            return pd.DataFrame(columns=list(COLUMNS))
        image = self._prepare(image, saturation)
        with torch.no_grad():
            b, m, c = self.profiler(image, xs, ys, scale)
            if spherical_of(instrument):
                b, m, c = self.profiler(image, xs, ys, scale,
                                        self._ideal_radii(b, m, instrument))
        return self._estimate(b, m, c, instrument, nrange, explore, noise,
                              rings)

    def estimate_profiles(self, measure: Measure, count: int,
                          instrument: Instrument | None = None,
                          nrange: tuple[float, float] | None = None,
                          explore: int = 0,
                          noise: float | None = None,
                          rings: int = 10) -> pd.DataFrame:
        '''Starts of fits from profiles that the caller measures

        For a program that has the radial profiles already, or measures them
        in its own way, such as one that averages all the pixels of each ring
        and leaves out those of the neighbors.  The particles may come from
        any number of images.

        Parameters
        ----------
        measure : callable
            ``measure(radii)`` returns the profile, the mask and the number
            of pixels of each ring, for the radii [pixels of the camera] of
            the rings of each particle.  All of them have the shape
            ``(count, NRADII)``.  The profile is 1 and the mask 0 where a
            ring is not measured.  It is called once, and again with the
            rings of an ideal instrument if the instrument has a spherical
            aberration.
        count : int
            Number of particles.
        instrument, nrange, explore, noise, rings
            As for :meth:`estimate`.

        Returns
        -------
        estimates : pandas.DataFrame
            As :meth:`estimate`.

        Raises
        ------
        ValueError
            If the spherical aberration is outside the range of the model.
        '''
        if count == 0:
            return pd.DataFrame(columns=list(COLUMNS))
        instrument = dict(instrument or self.reference)

        def measured(radii: np.ndarray) -> list[torch.Tensor]:
            return [torch.as_tensor(np.asarray(v, np.float32),
                                    device=self.device)
                    for v in measure(radii)]

        scale = pixel_ratio(instrument, self.reference)
        with torch.no_grad():
            b, m, c = measured(np.tile(RADII / scale, (count, 1)))
            if spherical_of(instrument):
                b, m, c = measured(self._ideal_radii(b, m, instrument))
        return self._estimate(b, m, c, instrument, nrange, explore, noise,
                              rings)

    def _estimate(self, b: torch.Tensor, m: torch.Tensor, c: torch.Tensor,
                  instrument: Instrument,
                  nrange: tuple[float, float] | None, explore: int,
                  noise: float | None, rings: int) -> pd.DataFrame:
        '''The estimates from the profiles on the rings of an ideal
        instrument'''
        scale = pixel_ratio(instrument, self.reference)
        low, high = self.standard if nrange is None else (
            # from the medium of the sample to that of the reference
            nrange[0] / instrument['n_m'] * self.reference['n_m'],
            nrange[1] / instrument['n_m'] * self.reference['n_m'])
        with torch.no_grad():
            z, a, nn, mis = self._candidates(b, m, c)
            starts, need = self._rank(mis, z, a, nn, (low, high), explore)
            if need:
                self._scan(need, starts, (low, high), explore, b, m, c)
        sigma = self.noise if noise is None else float(noise)
        snr = self.signal_to_noise(
            b, m, c, [s[0][0] if s else np.nan for s in starts], scale,
            sigma, rings)
        return self._rows(starts, snr, instrument)

    @property
    def max_spherical(self) -> float:
        '''The largest spherical aberration, of either sign, that the
        network of the heights was trained for [wavelengths, in the medium of
        the reference]'''
        return self._height_net()[1]

    def _height_net(self) -> tuple[HeightNet, float]:
        '''The network of the heights, loaded when it is first needed, and
        the largest aberration that it was trained for'''
        if self._heights is None:
            path = model_directory('height', self.height_model)
            config = json.loads((path / 'configuration.json').read_text())
            verify_weights(path, config)
            net = HeightNet().to(self.device).eval()
            net.load_state_dict(torch.load(path / 'weights.pt',
                                           map_location=self.device,
                                           weights_only=True))
            self._heights = net, float(config['spherical'])
        return self._heights

    def _ideal_radii(self, b: torch.Tensor, m: torch.Tensor,
                     instrument: Instrument) -> np.ndarray:
        '''Where the rings of the ideal holograms are in the image

        How far the aberration moves a ring depends on the height of the
        particle, which a network reads from the profile with the
        aberration.

        Parameters
        ----------
        b, m : torch.Tensor
            Profiles and masks on the usual rings.
        instrument : mapping
            With ``spherical``.

        Returns
        -------
        radii : numpy.ndarray, shape (P, NRADII)
            In pixels of the camera.
        '''
        net, limit = self._height_net()
        spherical = reference_spherical(instrument, self.reference)
        if abs(spherical) > limit:
            raise ValueError(
                f'a spherical aberration of {spherical_of(instrument):g} '
                f'wavelengths is outside the range of the model ({limit:g} '
                f'in a medium of index {self.reference["n_m"]:g})')
        height = torch.exp(net(
            profile_features(b, m, self.reference['magnification']),
            torch.full((len(b),), spherical, device=b.device)))
        scale = pixel_ratio(instrument, self.reference)
        return aberrated_radii(RADII / scale, height.cpu().numpy() / scale,
                               instrument)

    def _prepare(self, image: np.ndarray | torch.Tensor,
                 saturation: float | np.ndarray | None) -> torch.Tensor:
        '''The image as a tensor on the device, with NaN where it is not
        to be used (saturated)'''
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(np.ascontiguousarray(normalize(image)))
        image = image.to(self.device, torch.float32)
        if isinstance(saturation, np.ndarray):
            if saturation.shape != tuple(image.shape):
                raise ValueError(
                    f'the mask of the saturated pixels has the shape '
                    f'{saturation.shape}, the image {tuple(image.shape)}')
            image = torch.where(
                torch.as_tensor(saturation, dtype=torch.bool,
                                device=image.device),
                torch.full_like(image, float('nan')), image)
        elif saturation is not None:
            image = torch.where(image >= saturation - 1e-6,
                                torch.full_like(image, float('nan')), image)
        return image

    def _candidates(self, b: torch.Tensor, m: torch.Tensor, c: torch.Tensor
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                               np.ndarray]:
        '''The candidates of the network and how well each fits the profile

        Returns
        -------
        z, a, n, misfit : numpy.ndarray, shape (P, K)
            ``z_p`` [reference pixels], ``a_p`` [um] and ``n_p`` of the ``K``
            candidates of each of the ``P`` particles, and their misfits
            (infinite for a candidate that is not checked: inside the
            sphere, or beyond :data:`MAXIMUM`).
        '''
        cand = self.net.candidates(profile_features(
            b, m, self.reference['magnification'])).cpu().numpy()
        P, K = cand.shape[:2]
        z, a, q = cand.reshape(-1, 3).T
        nn = self.reference['n_m'] + q
        ok = (z * self.reference['magnification'] >= self.clearance * a)
        ok &= ((z <= MAXIMUM['z']) & (a <= MAXIMUM['a'])
               & (nn <= MAXIMUM['n']))
        owner = np.repeat(np.arange(P), K)
        mis = np.full(P * K, np.inf)
        mis[ok] = self.misfits(owner[ok], z[ok], a[ok], nn[ok], b, m, c)
        return (z.reshape(P, K), a.reshape(P, K), nn.reshape(P, K),
                mis.reshape(P, K))

    def _rank(self, mis: np.ndarray, z: np.ndarray, a: np.ndarray,
              nn: np.ndarray, nrange: tuple[float, float], explore: int
              ) -> tuple[list[list[tuple]], list[int]]:
        '''The starts of each particle: the best, and the best in the range

        Returns
        -------
        starts : list of list of tuple
            For each particle, ``(z, a, n, misfit)`` of the ``top`` best
            candidates and the ``preferred`` best of the rest whose index is
            in ``nrange``.
        need : list of int
            The particles that need a scan for more starts: those with
            none in the range, and all of them if ``explore``.
        '''
        low, high = nrange
        starts: list[list[tuple]] = []
        need: list[int] = []
        for i in range(len(mis)):
            order = [j for j in np.argsort(mis[i]) if np.isfinite(mis[i, j])]
            ranked = [(float(z[i, j]), float(a[i, j]), float(nn[i, j]),
                       float(mis[i, j])) for j in order]
            best = ranked[:self.top]
            inside = [r for r in ranked[self.top:]
                      if low <= r[2] <= high][:self.preferred]
            starts.append(best + inside)
            if best and (explore or (not inside and not any(
                    low <= r[2] <= high for r in best))):
                need.append(i)
        return starts, need

    def _rows(self, starts: list[list[tuple]], snr: np.ndarray,
              instrument: Instrument) -> pd.DataFrame:
        '''The table of the estimates, in the units of the instrument'''
        rows = []
        for s, ratio in zip(starts, snr, strict=True):
            if not s:
                rows.append(dict(z_p=np.nan, a_p=np.nan, n_p=np.nan,
                                 misfit=np.nan, snr=np.nan, starts=[]))
                continue
            conv = [from_reference(zz, aa, nn_, instrument, self.reference)
                    for zz, aa, nn_, _ in s]
            conv = [tuple(float(v) for v in q) for q in conv]
            rows.append(dict(z_p=conv[0][0], a_p=conv[0][1],
                             n_p=conv[0][2], misfit=s[0][3],
                             snr=float(ratio), starts=conv))
        return pd.DataFrame(rows, columns=list(COLUMNS))

    def signal_to_noise(self, b: torch.Tensor, m: torch.Tensor,
                        c: torch.Tensor, z: ArrayLike, scale: float,
                        noise: float, rings: int = 10) -> np.ndarray:
        '''Signal-to-noise ratio of the holograms, from their profiles

        The energy of the hologram, the sum over the pixels of its
        deviation from the background squared, in units of the variance of
        the noise, is measured on the rings of the profile that lie within
        the ``rings``-th bright ring and were measured (not outside the
        frame, not saturated).  The median of a ring of ``c`` pixels has the
        noise of variance ``pi / 2 * noise**2 / c``, which is subtracted.  A
        hologram that is lost in the noise has a ratio near 1 or less.

        Parameters
        ----------
        b, m, c : torch.Tensor, shape (P, NRADII)
            Profiles, masks and counts of the particles, as measured by
            :class:`CATCH.lib.profiles.Profiler`.
        z : array_like
            Axial position of each particle [reference pixels]; the box is
            as large as its ``rings``-th bright ring.  ``nan`` for a
            particle without an estimate.
        scale : float
            Size of a pixel of the camera in reference pixels.
        noise : float
            Standard deviation of the noise, in units of the background.
        rings : int
            Order of the outermost bright ring.  Default: 10

        Returns
        -------
        snr : numpy.ndarray
            The square root of the energy, for each particle; ``nan`` where
            ``z`` is.
        '''
        z = np.asarray(z, float)
        wavelength = (self.reference['wavelength'] / self.reference['n_m']
                      / self.reference['magnification'])    # pixels
        with np.errstate(invalid='ignore'):
            radius = np.sqrt((z + rings * wavelength) ** 2 - z ** 2)
        radii = np.asarray(RADII, float)
        step = float(radii[1] - radii[0]) / scale   # camera pixels per ring
        inside = torch.as_tensor(radii[None, :] <= radius[:, None],
                                 device=b.device) & (m > 0)
        pixels = c * step                           # in the annulus
        energy = pixels * (b - 1.) ** 2 / noise ** 2 - np.pi / 2 * step
        total = (energy * inside).sum(1).clamp(min=0).cpu().numpy()
        return np.where(np.isnan(z), np.nan, np.sqrt(total))

    def _scan(self, need: list[int], starts: list[list[tuple]],
              nrange: tuple[float, float], explore: int,
              b: torch.Tensor, m: torch.Tensor, c: torch.Tensor) -> None:
        '''Starts in the preferred range from a scan of a_p and n_p'''
        low, high = nrange
        first = max(low, self.reference['n_m'] + .04)
        if high <= first:
            return
        ns = np.linspace(first, high,
                         max(int(round((high - first) / .05)) + 1, 3))
        separation = min(.1, (high - first) / 3)
        rows = []
        for i in need:
            z0, a0 = starts[i][0][:2]
            top = z0 * self.reference['magnification'] / self.clearance
            rows.extend((i, z0, aa, nn) for nn in ns
                        for aa in np.geomspace(.5 * a0, 1.3 * a0, 25)
                        if aa <= top)
        if not rows:
            return
        grid = np.array(rows)
        v = self.misfits(grid[:, 0].astype(int), grid[:, 1], grid[:, 2],
                         grid[:, 3], b, m, c)
        for i in need:
            sel = grid[:, 0] == i
            points = [(float(zz), float(aa), float(nn), float(vv))
                      for (_, zz, aa, nn), vv in
                      zip(grid[sel], v[sel], strict=True)]
            if explore:
                picked = self._distinct(points, starts[i], explore)
            else:
                picked = self._spread(points, separation)
            starts[i].extend(picked)

    @staticmethod
    def _distinct(points: list[tuple[float, float, float, float]],
                  have: list[tuple], count: int
                  ) -> list[tuple[float, float, float, float]]:
        '''The best points of the scan, ``count`` of them, whose radii
        differ by more than 3% from each other and from the starts'''
        radii = [r[1] for r in have]
        picked: list[tuple[float, float, float, float]] = []
        for r in sorted(points, key=lambda p: p[3]):
            if all(abs(r[1] / h - 1) > .03
                   for h in radii + [p[1] for p in picked]):
                picked.append(r)
            if len(picked) == count:
                break
        return picked

    def _spread(self, points: list[tuple[float, float, float, float]],
                separation: float) -> list[tuple[float, float, float, float]]:
        '''The best point of the scan at each index, then the best of those
        whose indexes are more than ``separation`` apart (``preferred``
        of them)'''
        best: dict[float, tuple[float, float, float, float]] = {}
        for p in points:
            if p[2] not in best or p[3] < best[p[2]][3]:
                best[p[2]] = p
        picked: list[tuple[float, float, float, float]] = []
        for r in sorted(best.values(), key=lambda p: p[3]):
            if all(abs(r[2] - p[2]) > separation for p in picked):
                picked.append(r)
            if len(picked) == self.preferred:
                break
        return picked
