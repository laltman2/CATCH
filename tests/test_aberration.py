'''Spherical aberration as a property of the instrument'''
import importlib
import sys
import tempfile
import unittest
from importlib.util import find_spec
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import random_models
from CATCH.lib import aberration, fitter, profiles
from CATCH.lib.instruments import REFERENCE
from CATCH.lib.networks import RADII

E = importlib.import_module('CATCH.Estimator')
HAVE_PYLORENZMIE = find_spec('pylorenzmie') is not None
CAMERA: dict[str, Any] = dict(wavelength=0.640, magnification=0.1732, n_m=1.34)
ABERRATED: dict[str, Any] = dict(CAMERA, spherical=2.)
SHAPE = (601, 601)
TRUTH = dict(z_p=180., a_p=1., n_p=1.45)


def render(instrument, shape=SHAPE, noise=0.):
    '''A frame with one particle at its center'''
    from pylorenzmie.theory import DistortedLorenzMie, Sphere
    model = DistortedLorenzMie(spherical=instrument.get('spherical', 0.))
    model.instrument.properties = {k: instrument[k] for k in CAMERA}
    model.coordinates = model.meshgrid(shape)
    model.particle = Sphere(x_p=shape[1] // 2, y_p=shape[0] // 2, **TRUTH)
    image = np.asarray(model.hologram()).reshape(shape)
    image = image + noise * np.random.default_rng(0).normal(size=shape)
    return image.astype(np.float32)


class TestSphericalOf(unittest.TestCase):

    def test_the_default_is_none(self) -> None:
        self.assertEqual(aberration.spherical_of(REFERENCE), 0.)
        self.assertEqual(aberration.spherical_of(ABERRATED), 2.)

    def test_it_must_be_finite(self) -> None:
        with self.assertRaisesRegex(ValueError, 'finite'):
            aberration.spherical_of(dict(CAMERA, spherical=np.nan))

    def test_pylorenzmie_is_needed(self) -> None:
        with patch.dict(sys.modules, {'pylorenzmie.theory': None}), \
                self.assertRaisesRegex(ImportError, 'fit extra'):
            aberration.aberrated_radii([1.], [100.], ABERRATED)


@unittest.skipUnless(HAVE_PYLORENZMIE, 'pylorenzmie is not installed')
class TestAberratedRadii(unittest.TestCase):

    def test_no_aberration_moves_nothing(self) -> None:
        r = np.linspace(1., 300., 50)
        moved = aberration.aberrated_radii(r, [100., 200.], CAMERA)
        np.testing.assert_allclose(moved, np.tile(r, (2, 1)))

    def test_an_unknown_height_moves_nothing(self) -> None:
        r = np.linspace(1., 300., 50)
        moved = aberration.aberrated_radii(r, [np.nan, 200.], ABERRATED)
        np.testing.assert_allclose(moved[0], r)
        self.assertGreater(np.abs(moved[1] - r).max(), 0.1)

    def test_the_moved_rings_carry_the_ideal_hologram(self) -> None:
        from pylorenzmie.theory import (
            DistortedLorenzMie, LorenzMie, Sphere)
        r = np.linspace(1., 300., 200)
        for s in (-2., 2.):
            instrument = dict(CAMERA, spherical=s)
            moved = aberration.aberrated_radii(r, [TRUTH['z_p']],
                                               instrument)[0]
            found = []
            for model, radii in ((LorenzMie(), r),
                                 (DistortedLorenzMie(spherical=s), moved)):
                model.instrument.properties = CAMERA
                model.coordinates = np.stack([radii, 0. * radii])
                model.particle = Sphere(x_p=0., y_p=0., **TRUTH)
                found.append(np.asarray(model.hologram()).ravel())
            np.testing.assert_allclose(found[1], found[0], atol=1e-5)


class TestMovedRings(unittest.TestCase):

    def test_the_usual_radii_give_the_usual_profiles(self) -> None:
        image = torch.from_numpy(np.random.default_rng(1).normal(
            1., .1, (200, 240)).astype(np.float32))
        x, y = [100., 60., 130.], [90., 40., 100.]
        plain = profiles.Profiler('cpu', chunk=2, compile=False)
        padded = profiles.Profiler('cpu', chunk=2, compile=False)

        def wrapped(flat, x, y, r, cos, sin, height, width):
            return profiles._sample_moved(      # as if compiled, so it pads
                flat, x, y, r, cos, sin, height, width)

        padded.sample_moved = wrapped
        usual = plain(image, x, y, 2.)
        radii = np.tile(RADII / 2., (3, 1))
        for profiler in (plain, padded):
            moved = profiler(image, x, y, 2., radii)
            for a, b in zip(usual, moved, strict=True):
                self.assertTrue(torch.allclose(a, b))


@unittest.skipUnless(HAVE_PYLORENZMIE, 'pylorenzmie is not installed')
class TestEstimates(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = tempfile.mkdtemp()
        _, epath = random_models.write_models(cls.directory)
        cls.estimator = E.Estimator(epath, device='cpu', compile=False)
        cls.image = render(ABERRATED)

    @classmethod
    def tearDownClass(cls) -> None:
        random_models.remove(cls.directory)

    def test_zero_is_the_same_as_none(self) -> None:
        none, zero = (self.estimator(self.image, [300.], [300.], instrument)
                      for instrument in (CAMERA, dict(CAMERA, spherical=0.)))
        pd.testing.assert_frame_equal(none, zero)

    def test_no_candidate_is_left_as_it_is(self) -> None:
        def nothing(b, m, c):
            shape = (len(b), 4)
            return (*(np.ones(shape) for _ in range(3)),
                    np.full(shape, np.inf))

        with patch.object(self.estimator, '_candidates',
                          side_effect=nothing) as candidates:
            out = self.estimator(self.image, [300.], [300.], ABERRATED)
        self.assertTrue(np.isnan(out.z_p[0]))
        self.assertEqual(candidates.call_count, 1)

    def test_the_passes_are_limited(self) -> None:
        heights = iter(range(1000, 2000, 100))

        def restless(b, m, c):
            z = np.full((len(b), 1), float(next(heights)))
            return z, np.ones_like(z), 1.5 * np.ones_like(z), np.ones_like(z)

        with patch.object(self.estimator, '_candidates',
                          side_effect=restless) as candidates:
            self.estimator(self.image, [300.], [300.], ABERRATED,
                           nrange=(1.4, 1.6))
        self.assertEqual(candidates.call_count, 1 + E.PASSES)


@unittest.skipUnless(HAVE_PYLORENZMIE, 'pylorenzmie is not installed')
class TestFits(unittest.TestCase):

    def test_a_fit_keeps_the_aberration(self) -> None:
        image = render(ABERRATED, (201, 201), .01)
        start = dict(x_p=100.2, y_p=99.8, z_p=183., a_p=1.02, n_p=1.45)
        right = fitter.fit_particle(image, .01, start, instrument=ABERRATED)
        self.assertAlmostEqual(right['a_p'], TRUTH['a_p'], delta=.005)
        self.assertAlmostEqual(right['z_p'], TRUTH['z_p'], delta=.5)
        self.assertLess(right['redchi'], 1.2)
        wrong = fitter.fit_particle(image, .01, start, instrument=CAMERA)
        self.assertGreater(wrong['redchi'], 2 * right['redchi'])


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
