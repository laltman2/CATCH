'''Rings of the holograms that a microscope with spherical aberration makes

Spherical aberration moves the points of a hologram toward its center or
away from it, by a distance that depends on the height of the particle, and
changes nothing else (the operator formalism of pylorenzmie's
:func:`~pylorenzmie.theory.Distorted.Distorted`).  A profile that is measured
on the moved rings is therefore that of the ideal microscope, for which the
networks were trained.  :class:`AberratedModel` goes the other way: it computes
the profiles that such a microscope records.

Needs pylorenzmie (the ``fit`` extra), which is imported only for an
instrument whose ``spherical`` is not zero.
'''
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch
from numpy.typing import ArrayLike

from CATCH.lib.instruments import REFERENCE
from CATCH.lib.lorenzmie import RadialModel
from CATCH.lib.networks import RADII

#: largest aberration, of either sign, of an :class:`AberratedModel`
#: [wavelengths, in the medium of the reference]
LIMIT = 4.
#: radii of the ideal profiles that are interpolated [reference pixels]: an
#: aberration of ``LIMIT`` brings a ring in from as far as 1,640
IDEAL_RADII = np.arange(0., 1680.)


def spherical_of(instrument: Mapping[str, float]) -> float:
    '''Spherical aberration of an instrument

    Parameters
    ----------
    instrument : mapping
        May have ``spherical`` [wavelengths in vacuum].

    Returns
    -------
    spherical : float
        The coefficient; 0 if the instrument does not have one.

    Raises
    ------
    ValueError
        If the coefficient is not finite.
    '''
    spherical = float(instrument.get('spherical') or 0.)
    if not np.isfinite(spherical):
        raise ValueError(f'spherical must be finite, not {spherical}')
    return spherical


def reference_spherical(instrument: Mapping[str, float],
                        reference: Mapping[str, float] = REFERENCE) -> float:
    '''Spherical aberration of an instrument as in the reference's medium

    Two instruments for which ``spherical * n_m**4`` is the same move the
    rings of the same particle by the same distances, all of them in
    wavelengths of the medium, so that one network serves both.

    Parameters
    ----------
    instrument, reference : mapping
        ``n_m`` of both, and ``spherical`` of the instrument.  Default of
        ``reference``: ``REFERENCE``

    Returns
    -------
    spherical : float
        The coefficient in the medium of the reference.
    '''
    return (spherical_of(instrument)
            * (instrument['n_m'] / reference['n_m']) ** 4)


def aberrated_radii(radii: ArrayLike, z_p: ArrayLike,
                    instrument: Mapping[str, float]) -> np.ndarray:
    '''Where the rings of ideal holograms are in the recorded ones

    Parameters
    ----------
    radii : array_like, shape (N,)
        Radii in the ideal hologram [pixels of the camera].
    z_p : array_like, shape (P,)
        Axial position of each particle [pixels of the camera].  The rings
        of a particle whose ``z_p`` is not finite are not moved.
    instrument : mapping
        ``wavelength`` and ``magnification`` [um], ``n_m`` and ``spherical``
        [wavelengths in vacuum].

    Returns
    -------
    moved : numpy.ndarray, shape (P, N)
        Radii in the recorded hologram [pixels of the camera].

    Raises
    ------
    ImportError
        Without pylorenzmie.
    '''
    try:
        from pylorenzmie.theory import DistortedLorenzMie, Sphere
    except ImportError as error:
        raise ImportError('an instrument with spherical aberration needs '
                          'pylorenzmie: install the fit extra') from error
    r = np.asarray(radii, float)
    heights = np.atleast_1d(np.asarray(z_p, float))
    model = DistortedLorenzMie()
    model.instrument.properties = {
        key: instrument[key] for key in ('wavelength', 'magnification', 'n_m')}
    # the model maps the recorded points to the ideal ones; the opposite
    # coefficient maps them back
    model.spherical = -spherical_of(instrument)
    model.coordinates = np.stack([r, np.zeros_like(r)])
    moved = np.tile(r, (len(heights), 1))
    for i in np.flatnonzero(np.isfinite(heights)):
        moved[i] = model.warp(Sphere(x_p=0., y_p=0.,
                                     z_p=float(heights[i])))[0]
    return moved


def interpolate(samples: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    '''Cubic interpolation of rows that are sampled at 0, 1, 2...

    Parameters
    ----------
    samples : torch.Tensor, shape (K, M)
        One curve in each row.
    at : torch.Tensor, shape (K, N)
        Where to interpolate each row; clipped to the samples.

    Returns
    -------
    values : torch.Tensor, shape (K, N)
        By the cubic polynomial through the four nearest samples.
    '''
    last = samples.shape[1] - 1
    at = at.clamp(0, last)
    first = (at.long() - 1).clamp(0, last - 3)
    t = at - first
    return (-samples.gather(1, first) * (t - 1) * (t - 2) * (t - 3) / 6
            + samples.gather(1, first + 1) * t * (t - 2) * (t - 3) / 2
            - samples.gather(1, first + 2) * t * (t - 1) * (t - 3) / 2
            + samples.gather(1, first + 3) * t * (t - 1) * (t - 2) / 6)


class AberratedModel:
    '''Profiles of spheres as a microscope with spherical aberration has them

    The profile of the ideal microscope, read where the aberration takes each
    ring from.  Everything is in the units of the reference instrument.

    Parameters
    ----------
    device : torch.device | str
        Where the profiles are computed.
    chunk : int
        Spheres computed at once.
    compile : bool
        See :class:`CATCH.lib.lorenzmie.RadialModel`.  Default: True
    reference : mapping
        The reference instrument.  Default: ``REFERENCE``
    '''

    def __init__(self, device: torch.device | str, chunk: int,
                 compile: bool = True,  # noqa: A002 (as in torch)
                 reference: Mapping[str, float] = REFERENCE) -> None:
        self.device = torch.device(device)
        self.reference = dict(reference)
        self.ideal = RadialModel(IDEAL_RADII, reference['wavelength'],
                                 reference['magnification'],
                                 reference['n_m'], self.device, chunk=chunk,
                                 compile=compile)

    def __call__(self, z: np.ndarray, a: np.ndarray, n: np.ndarray,
                 spherical: np.ndarray) -> torch.Tensor:
        '''Profiles of the spheres, for each of their aberrations

        Parameters
        ----------
        z, a, n : numpy.ndarray, shape (P,)
            ``z_p`` [reference pixels], ``a_p`` [um] and ``n_p``.
        spherical : numpy.ndarray, shape (P, S)
            Aberrations of each sphere [wavelengths], within ``LIMIT`` of
            zero.

        Returns
        -------
        profiles : torch.Tensor, shape (P * S, NRADII)
            The profiles on ``RADII``, those of the first sphere first.
        '''
        z, spherical = np.asarray(z, float), np.asarray(spherical, float)
        radii = np.empty((*spherical.shape, len(RADII)))
        for value in np.unique(spherical):
            sphere, column = np.nonzero(spherical == value)
            # the opposite aberration maps the recorded rings to the ideal
            # ones
            radii[sphere, column] = aberrated_radii(
                RADII, z[sphere], dict(self.reference, spherical=-value))
        ideal = self.ideal(z, a, n).to(torch.float32)
        return interpolate(
            ideal.repeat_interleave(spherical.shape[1], 0),
            torch.as_tensor(radii.reshape(-1, len(RADII)),
                            dtype=torch.float32, device=self.device))
