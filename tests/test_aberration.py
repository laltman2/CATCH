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
from CATCH.lib.instruments import REFERENCE, pixel_ratio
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

    def test_the_coefficient_of_the_reference(self) -> None:
        '''Two instruments move the rings alike, in wavelengths'''
        other = dict(wavelength=.7, magnification=.2, n_m=1.5, spherical=1.3)
        same = dict(REFERENCE,
                    spherical=aberration.reference_spherical(other))
        moved = []
        for instrument in (other, same):
            pixels = (instrument['wavelength'] / instrument['n_m']
                      / instrument['magnification'])      # per wavelength
            moved.append(aberration.aberrated_radii(
                np.linspace(1., 150., 40) * pixels, [200. * pixels],
                instrument)[0] / pixels)
        np.testing.assert_allclose(moved[0], moved[1], rtol=1e-9)
        self.assertNotAlmostEqual(same['spherical'], 1.3)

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
        _, cls.epath = random_models.write_models(cls.directory)
        cls.estimator = E.Estimator(cls.epath, device='cpu', compile=False)
        cls.estimator.height_model = f'{cls.directory}/height'
        cls.image = render(ABERRATED)

    @classmethod
    def tearDownClass(cls) -> None:
        random_models.remove(cls.directory)

    def test_zero_is_the_same_as_none(self) -> None:
        none, zero = (self.estimator(self.image, [300.], [300.], instrument)
                      for instrument in (CAMERA, dict(CAMERA, spherical=0.)))
        pd.testing.assert_frame_equal(none, zero)

    def test_the_network_is_loaded_only_for_an_aberration(self) -> None:
        estimator = E.Estimator(self.epath, device='cpu', compile=False)
        estimator.height_model = 'missing'
        estimator(self.image, [300.], [300.], CAMERA)
        with self.assertRaises(FileNotFoundError):
            estimator(self.image, [300.], [300.], ABERRATED)

    def test_the_height_places_the_rings(self) -> None:
        '''With the right height, the profile is that of the ideal hologram'''
        scale = pixel_ratio(CAMERA)
        height = torch.log(torch.tensor([TRUTH['z_p'] * scale]))
        seen = []

        def candidates(b, m, c):
            seen.append((b, m))
            shape = (len(b), 1)
            return tuple(np.ones(shape) for _ in range(4))

        def found(x, spherical):
            self.assertAlmostEqual(float(spherical[0]), 2., places=5)
            return height

        with patch.object(self.estimator, '_candidates', candidates), \
                patch.object(self.estimator, '_height_net',
                             return_value=(found, 4.)):
            for image, instrument in ((self.image, ABERRATED),
                                      (self.image, CAMERA),
                                      (render(CAMERA), CAMERA)):
                self.estimator(image, [300.], [300.], instrument,
                               nrange=(.5, 1.5))
        self.assertEqual(len(seen), 3)
        # rings of several pixels, inside the frame
        g = ((RADII > 20) & (RADII / scale < 280)
             & (seen[0][1][0].numpy() > 0))
        right, wrong, ideal = (b[0].numpy()[g] for b, _ in seen)
        self.assertLess(np.std(right - ideal), .2 * np.std(wrong - ideal))

    def test_measured_profiles_are_measured_again(self) -> None:
        seen = []

        def measure(radii):
            seen.append(radii)
            return np.ones(radii.shape), np.ones(radii.shape), 50. * radii

        self.estimator.estimate_profiles(measure, 2, ABERRATED)
        usual, moved = seen
        self.assertEqual(moved.shape, usual.shape)
        self.assertGreater(np.abs(moved - usual).max(), .1)

    def test_a_large_aberration_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, 'outside the range'):
            self.estimator(self.image, [300.], [300.],
                           dict(CAMERA, spherical=-5.))


class TestInterpolate(unittest.TestCase):

    def test_it_is_exact_for_cubics(self) -> None:
        def cubic(x: torch.Tensor) -> torch.Tensor:
            return 1. + x - .3 * x ** 2 + .02 * x ** 3
        at = torch.tensor([[0., .4, 5.5, 18.7, 19.]], dtype=torch.float64)
        found = aberration.interpolate(
            cubic(torch.arange(20., dtype=torch.float64))[None], at)
        np.testing.assert_allclose(found, cubic(at))

    def test_it_stays_inside_the_samples(self) -> None:
        found = aberration.interpolate(torch.arange(10.)[None],
                                       torch.tensor([[-3., 40.]]))
        np.testing.assert_allclose(found, [[0., 9.]])


@unittest.skipUnless(HAVE_PYLORENZMIE, 'pylorenzmie is not installed')
class TestAberratedModel(unittest.TestCase):

    def test_the_profiles_are_those_of_the_distorted_hologram(self) -> None:
        from pylorenzmie.theory import DistortedLorenzMie, Sphere
        z, a, n = (np.array(v) for v in ([800., 2000.], [1., .5],
                                         [1.5, 1.45]))
        # a value that two spheres share, and values of one sphere only
        spherical = np.array([[2., -4.], [4., 2.]])
        found = aberration.AberratedModel('cpu', 2, compile=False)(
            z, a, n, spherical)
        self.assertEqual(tuple(found.shape), (4, len(RADII)))
        for i, row in enumerate(spherical):
            for j, value in enumerate(row):
                model = DistortedLorenzMie(spherical=value)
                model.instrument.properties = dict(REFERENCE)
                # the mean over the polarization is at 45 degrees
                model.coordinates = np.stack([RADII, RADII]) / np.sqrt(2)
                model.particle = Sphere(x_p=0., y_p=0., z_p=z[i], a_p=a[i],
                                        n_p=n[i])
                np.testing.assert_allclose(
                    found[2 * i + j], np.asarray(model.hologram()).ravel(),
                    atol=2e-3)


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
