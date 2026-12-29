'''Measuring the spherical aberration of a microscope'''
import contextlib
import importlib
import io
import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
from random_models import write_models

from CATCH import CATCHapp
from CATCH.customization import calibrate as module
from CATCH.customization.calibrate import (
    Calibrator, flatten, interpolate, minimum, read)

HAVE_PYLORENZMIE = find_spec('pylorenzmie') is not None
CAMERA: dict[str, Any] = dict(wavelength=0.640, magnification=0.1732, n_m=1.34)
SHAPE = (301, 301)
TRUTH = (180., 1., 1.45)


def render(spherical: float) -> np.ndarray:
    '''A frame with one particle at its center'''
    from pylorenzmie.theory import DistortedLorenzMie, Sphere
    model = DistortedLorenzMie(spherical=spherical)
    model.instrument.properties = CAMERA
    model.coordinates = model.meshgrid(SHAPE)
    model.particle = Sphere(x_p=150., y_p=150., z_p=TRUTH[0], a_p=TRUTH[1],
                            n_p=TRUTH[2])
    return np.asarray(model.hologram()).reshape(SHAPE).astype(np.float32)


class TestCurves(unittest.TestCase):

    def test_the_minimum_is_the_vertex_of_a_parabola(self) -> None:
        values = np.linspace(-4, 4, 17)
        self.assertAlmostEqual(minimum(values, (values - 1.2) ** 2), 1.2)

    def test_a_minimum_at_the_end_is_the_end(self) -> None:
        values = np.linspace(-4, 4, 17)
        self.assertEqual(minimum(values, values), -4.)
        self.assertEqual(minimum(values, -values), 4.)

    def test_a_flat_curve_has_a_minimum(self) -> None:
        curve = np.array([2., 1., 1., 1., 2.])
        self.assertTrue(np.isfinite(minimum(np.arange(5.), curve)))
        self.assertEqual(minimum(np.arange(5.), np.zeros(5)), 0.)

    def test_interpolation_is_exact_for_cubics(self) -> None:
        def cubic(x):
            return 1. + x - .3 * x ** 2 + .02 * x ** 3
        at = np.array([[0., .4, 5.5, 18.7, 19.]])
        found = interpolate(cubic(np.arange(20.))[None], at)
        np.testing.assert_allclose(found, cubic(at))

    def test_interpolation_stays_inside_the_samples(self) -> None:
        found = interpolate(np.arange(10.)[None], np.array([[-3., 40.]]))
        np.testing.assert_allclose(found, [[0., 9.]])


class CalibratorCase(unittest.TestCase):

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        lmodel, emodel = write_models(directory.name)
        self.app = CATCHapp(lmodel, emodel, instrument=CAMERA, device='cpu',
                            compile=False)
        self.app.estimator.height_model = Path(directory.name) / 'height'
        self.calibrator = Calibrator(self.app)


class TestResult(CalibratorCase):

    def result(self, logs: np.ndarray) -> module.Calibration:
        count = len(logs)
        return self.calibrator._result(
            pd.DataFrame(dict(framenum=0, x_p=np.zeros(count),
                              y_p=np.zeros(count))),
            np.exp(logs), np.zeros((count, len(self.calibrator.values), 3)))

    def test_the_values_span_the_range_of_the_network(self) -> None:
        self.app.instrument['n_m'] = 1.40
        values = self.calibrator.values
        self.assertEqual(len(values), 17)
        self.assertAlmostEqual(values[-1], 4. * (1.34 / 1.40) ** 4, places=6)
        self.assertAlmostEqual(values[8], 0.)

    def test_a_network_of_a_smaller_range_limits_the_values(self) -> None:
        path = Path(self.app.estimator.height_model) / 'configuration.json'
        config = json.loads(path.read_text())
        path.write_text(json.dumps(dict(config, spherical=2.)))
        values = self.calibrator.values
        self.assertAlmostEqual(values[-1], 2., places=6)
        # a wavelength is not a fraction of the range
        self.assertAlmostEqual(
            self.calibrator._rise(.1 * values ** 2, 0.), .1, places=6)

    def test_a_clear_minimum(self) -> None:
        own = 1.2 + np.random.default_rng(1).normal(scale=.2, size=(30, 1))
        result = self.result(.1 * (self.calibrator.values - own) ** 2)
        self.assertAlmostEqual(result.spherical, own.mean(), places=6)
        self.assertAlmostEqual(result.uncertainty, .2 / np.sqrt(30),
                               delta=.015)
        self.assertEqual(result.problem, '')
        np.testing.assert_allclose(result.particles.spherical, own[:, 0])
        self.assertNotIn('Doubtful', str(result))

    def test_a_shallow_minimum_is_doubtful(self) -> None:
        curve = .001 * (self.calibrator.values - 1.) ** 2
        result = self.result(np.tile(curve, (30, 1)))
        self.assertIn('hardly depends', result.problem)
        self.assertIn('Doubtful', str(result))

    def test_the_end_of_the_range_is_doubtful(self) -> None:
        result = self.result(np.tile(-self.calibrator.values, (30, 1)))
        self.assertIn('beyond', result.problem)
        self.assertTrue(np.isnan(result.uncertainty))

    def test_few_particles_are_doubtful(self) -> None:
        curve = .1 * (self.calibrator.values - 1.) ** 2
        self.assertEqual(self.result(curve[None]).problem,
                         'only 1 particle')


class TestCalibrator(CalibratorCase):

    def calibrate(self, images: Any, found: int = 1, **kwargs: Any
                  ) -> module.Calibration:
        '''With the center and the properties of the particle given, so that
        only the aberration is to be found'''
        def features(*_: Any) -> pd.DataFrame:
            return pd.DataFrame(dict(x_p=[150.] * found, y_p=[150.] * found))

        def estimate(image: Any, x: Any, *_: Any, **__: Any) -> pd.DataFrame:
            wrong = (300., 2., 1.6)
            return pd.DataFrame(dict(snr=[500.] * len(x),
                                     starts=[[wrong, TRUTH]] * len(x)))
        with patch.object(self.app, 'localizer', features), \
                patch.object(self.app.estimator, 'estimate', estimate):
            return self.calibrator(images, **kwargs)

    @unittest.skipUnless(HAVE_PYLORENZMIE, 'pylorenzmie is not installed')
    def test_finds_the_aberration(self) -> None:
        for spherical in (-2.2, 0., 1.3):
            with self.subTest(spherical=spherical):
                result = self.calibrate(render(spherical))
                self.assertAlmostEqual(result.spherical, spherical, delta=.15)
                row = result.particles.iloc[0]
                self.assertEqual((row.z_p, row.a_p, row.n_p), TRUTH)

    @unittest.skipUnless(HAVE_PYLORENZMIE, 'pylorenzmie is not installed')
    def test_several_images(self) -> None:
        result = self.calibrate([render(1.)] * 2)
        self.assertEqual(result.particles.framenum.tolist(), [0, 1])

    def test_no_particle(self) -> None:
        for images in ([], np.ones(SHAPE, np.float32)):
            result = self.calibrate(images, found=0)
            self.assertTrue(np.isnan(result.spherical))
            self.assertIn('no particle', result.problem)

    def test_a_particle_without_a_start_is_left_out(self) -> None:
        def nothing(image: Any, x: Any, *_: Any, **__: Any) -> pd.DataFrame:
            return pd.DataFrame(dict(snr=[np.nan], starts=[[]]))
        with patch.object(self.app, 'localizer', lambda *_: pd.DataFrame(
                dict(x_p=[150.], y_p=[150.]))), \
                patch.object(self.app.estimator, 'estimate', nothing):
            result = self.calibrator(np.ones(SHAPE, np.float32))
        self.assertIn('none of the 1 particles', result.problem)

    def test_the_noise_is_that_of_the_image(self) -> None:
        image = 1. + .01 * np.random.default_rng(0).normal(size=SHAPE)
        for noise, expected in ((None, .01), (.2, .2)):
            with patch.object(
                    self.app, 'localizer', lambda *_: pd.DataFrame(
                        dict(x_p=[150.], y_p=[150.]))), \
                    patch.object(self.app.estimator, 'estimate',
                                 return_value=pd.DataFrame(dict(
                                     snr=[np.nan], starts=[[]]))) as estimate:
                self.calibrator(image, noise=noise)
            self.assertAlmostEqual(estimate.call_args.args[7], expected,
                                   delta=.001)


class TestRead(unittest.TestCase):

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)

    def test_flatten(self) -> None:
        frame = np.array([[60, 110, 255, 60]], np.uint8)
        background = np.array([[110, 110, 110, 11]], np.uint8)
        np.testing.assert_allclose(flatten(frame, 10., background),
                                   [[.5, 1., np.nan, np.nan]])
        np.testing.assert_allclose(flatten(np.full((2, 2), 50.)), 1.)
        with self.assertRaisesRegex(ValueError, 'the background has the sha'):
            flatten(frame, 10., background[:, :2])

    def test_images(self) -> None:
        gray = np.full((4, 5), 100, np.uint8)
        Image.fromarray(gray).save(self.path / 'gray.png')
        Image.fromarray(np.stack([gray] * 3, axis=-1)).save(
            self.path / 'color.png')
        deep = Image.fromarray(np.full((4, 5), 3000, np.uint16))
        deep.save(self.path / 'pages.tif', save_all=True,
                  append_images=[deep])
        images = read(sorted(self.path.iterdir()))
        self.assertEqual(len(images), 4)
        for image in images:
            np.testing.assert_allclose(image, np.ones((4, 5)))

    @unittest.skipUnless(find_spec('cv2'), 'OpenCV is not installed')
    def test_a_video(self) -> None:
        cv2 = importlib.import_module('cv2')
        path = self.path / 'video.avi'
        video = cv2.VideoWriter(
            str(path), cv2.VideoWriter.fourcc(*'MJPG'), 10., (64, 48))
        for k in range(30):
            frame = np.full((48, 64, 3), 100, np.uint8)
            frame[:, 2 * k:2 * k + 4] = 200     # moves, so not background
            video.write(frame)
        video.release()
        images = read([path], count=3)
        self.assertEqual(len(images), 3)
        self.assertAlmostEqual(float(np.median(images[1])), 1., delta=.02)
        self.assertGreater(images[1].max(), 1.8)
        given = np.full((48, 64), 50.)
        self.assertAlmostEqual(
            float(np.median(read([path], 1, background=given)[0])), 2.,
            delta=.05)
        (self.path / 'empty.avi').write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'no frame'):
            read([self.path / 'empty.avi'])

    def test_a_video_needs_opencv(self) -> None:
        with patch.dict(sys.modules, {'cv2': None}), \
                self.assertRaisesRegex(ImportError, 'OpenCV'):
            read(['some.avi'])

    def test_the_command(self) -> None:
        path = str(self.path / 'image.png')
        Image.fromarray(np.full((4, 5), 100, np.uint8)).save(path)
        result = module.Calibration(
            1.5, .1, '', pd.DataFrame(dict(spherical=[1.], misfit=[2.])),
            pd.DataFrame(index=range(12)))
        with patch.object(module, 'CATCHapp') as app, \
                patch.object(module, 'Calibrator') as calibrator, \
                contextlib.redirect_stdout(io.StringIO()) as out:
            calibrator.return_value.return_value = result
            module.main([path, '--instrument', '.64', '.17', '1.34',
                         '--dark', '20', '--background', path])
        self.assertEqual(app.call_args.kwargs['instrument'],
                         dict(wavelength=.64, magnification=.17, n_m=1.34))
        images, = calibrator.return_value.call_args.args
        np.testing.assert_allclose(images[0], np.ones((4, 5)))
        self.assertIn('spherical = 1.50 +/- 0.10 wavelengths, from 12 '
                      'particles', out.getvalue())


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
