'''The shipped weights, loaded and run on the example hologram

Most other tests use random weights (``random_models``).  This one loads
the models that CATCH ships, whose hashes ``Localizer`` and ``Estimator``
verify, and checks that they find and size the particle of the example
hologram, which a bad or swapped weights file would not.  The numbers are
those of the shipped models, with tolerances for the platform.  A simulated
hologram checks that a spherical aberration of the instrument is corrected,
and measured.
'''
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from CATCH.CATCHapp import CATCHapp
from CATCH.Estimator import Estimator
from CATCH.Localizer import Localizer

IMAGE = (Path(__file__).resolve().parent.parent / 'docs' / 'images' /
         'test_image_large.png')


@unittest.skipUnless(IMAGE.is_file(), 'the example image is not installed')
class TestShippedModels(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        image = np.asarray(Image.open(IMAGE).convert('L'))
        app = CATCHapp(device='cpu', compile=False)
        cls.found = app(image)

    def test_the_brightest_particle_is_found_and_sized(self) -> None:
        found = self.found
        self.assertGreaterEqual(len(found), 1)
        best = found.loc[found['confidence'].idxmax()]
        self.assertGreater(best['confidence'], 0.8)
        self.assertAlmostEqual(best['x_p'], 941.1, delta=3.)
        self.assertAlmostEqual(best['y_p'], 705.4, delta=3.)
        # about 1 um (a colloidal sphere of index near 1.5), well above the
        # focal plane of this instrument
        self.assertAlmostEqual(best['a_p'], 1.02, delta=0.15)
        self.assertAlmostEqual(best['n_p'], 1.53, delta=0.1)
        self.assertTrue(100. < best['z_p'] < 250.)
        self.assertGreater(best['snr'], 100.)
        self.assertTrue(np.isfinite(best['misfit']))
        self.assertFalse(best['edge'])

    def test_every_estimate_is_finite_and_in_range(self) -> None:
        for column in ('x_p', 'y_p', 'z_p', 'a_p', 'n_p', 'snr'):
            values = self.found[column].to_numpy(dtype=float)
            self.assertTrue(np.isfinite(values).all(), column)
        self.assertTrue((self.found['a_p'] > 0.).all())
        self.assertTrue(self.found['n_p'].between(1.3, 2.6).all())

    def test_the_center_does_not_depend_on_the_size_of_the_frame(
            self) -> None:
        image = np.asarray(Image.open(IMAGE).convert('L'))
        best = self.found.loc[self.found['confidence'].idxmax()]
        localizer = Localizer(device='cpu')
        x, y = best['x_p'], best['y_p']
        # a width of 1250 is not a multiple of 32, which shifted this
        # particle by 4 pixels; the transposed frame checks the other axis
        for name, frame, where in (
                ('columns', image[:1000, :1250], (x, y)),
                ('rows', image.T[:1250, :1000], (y, x))):
            with self.subTest(name):
                found = localizer(frame)
                assert isinstance(found, pd.DataFrame)
                d = np.hypot(found['x_p'] - where[0],
                             found['y_p'] - where[1])
                self.assertLess(d.min(), 1.)


@unittest.skipUnless(find_spec('pylorenzmie'), 'pylorenzmie is not installed')
class TestSphericalAberration(unittest.TestCase):

    def test_the_setting_removes_the_aberration(self) -> None:
        from pylorenzmie.theory import DistortedLorenzMie, Sphere
        camera = dict(wavelength=0.640, magnification=0.1732, n_m=1.34)
        model = DistortedLorenzMie(spherical=2.)
        model.instrument.properties = camera
        model.coordinates = model.meshgrid((601, 601))
        model.particle = Sphere(x_p=300., y_p=300., z_p=180., a_p=1.,
                                n_p=1.45)
        image = np.asarray(model.hologram()).reshape(601, 601)
        estimator = Estimator(device='cpu', compile=False)
        ideal, aberrated = (
            estimator(image, [300.], [300.], instrument).iloc[0]
            for instrument in (camera, dict(camera, spherical=2.)))
        self.assertAlmostEqual(aberrated.z_p, 180., delta=2.)
        self.assertAlmostEqual(aberrated.a_p, 1., delta=.02)
        self.assertGreater(abs(ideal.z_p - 180.), 9.)
        self.assertLess(aberrated.misfit, ideal.misfit / 2)

    def test_the_calibrator_measures_the_aberration(self) -> None:
        from pylorenzmie.theory import DistortedLorenzMie, Sphere

        from CATCH.customization.calibrate import Calibrator
        try:
            from pylorenzmie.analysis import RadialOptimizer
            self.assertTrue(RadialOptimizer)
        except ImportError:
            self.skipTest('pylorenzmie 4.2 is not installed')
        camera = dict(wavelength=0.640, magnification=0.1732, n_m=1.34)
        model = DistortedLorenzMie(spherical=1.8)
        model.instrument.properties = camera
        model.coordinates = model.meshgrid((601, 601))
        model.particle = [
            Sphere(x_p=150., y_p=300., z_p=180., a_p=1., n_p=1.45),
            Sphere(x_p=450., y_p=300., z_p=250., a_p=.7, n_p=1.5)]
        image = np.asarray(model.hologram()).reshape(601, 601)
        app = CATCHapp(instrument=camera, device='cpu', compile=False)
        result = Calibrator(app)(image)
        self.assertEqual(len(result.particles), 2)
        self.assertAlmostEqual(result.spherical, 1.8, delta=.02)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
