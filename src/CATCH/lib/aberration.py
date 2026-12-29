'''Rings of the holograms that a microscope with spherical aberration makes

Spherical aberration moves the points of a hologram toward its center or
away from it, by a distance that depends on the height of the particle, and
changes nothing else (the operator formalism of pylorenzmie's
:func:`~pylorenzmie.theory.Distorted.Distorted`).  A profile that is measured
on the moved rings is therefore that of the ideal microscope, for which the
networks were trained.

Needs pylorenzmie (the ``fit`` extra), which is imported only for an
instrument whose ``spherical`` is not zero.
'''
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike

from CATCH.lib.instruments import REFERENCE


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
