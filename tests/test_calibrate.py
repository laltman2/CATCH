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
    Calibrator, flatten, read, weighted_median)

try:
    from pylorenzmie.analysis import RadialOptimizer
    HAVE_OPTIMIZER = RadialOptimizer is not None
except ImportError:
    HAVE_OPTIMIZER = False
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


class TestWeightedMedian(unittest.TestCase):

    def test_equal_weights(self) -> None:
        for values in ([3., 1., 2.], [4., 1., 3., 2.]):
            self.assertEqual(
                weighted_median(np.array(values), np.full(len(values), .1)),
                np.median(values))

    def test_what_has_no_weight_does_not_count(self) -> None:
        self.assertEqual(weighted_median(np.array([1., 5., 6., 7.]),
                                         np.array([3., 1., 0., 1.])), 1.)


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

    def result(self, own: Any, error: Any = .1) -> module.Calibration:
        '''Of particles that prefer some aberrations'''
        own, error = np.broadcast_arrays(np.asarray(own, float), error)
        return self.calibrator._result(
            [(0, 0., 0.)] * len(own),
            [(s, e, *TRUTH) for s, e in zip(own, error, strict=True)],
            len(own))

    def test_the_limit(self) -> None:
        self.app.instrument['n_m'] = 1.40
        self.assertAlmostEqual(self.calibrator.limit,
                               4. * (1.34 / 1.40) ** 4, places=6)

    def test_a_network_of_a_smaller_range(self) -> None:
        path = Path(self.app.estimator.height_model) / 'configuration.json'
        config = json.loads(path.read_text())
        path.write_text(json.dumps(dict(config, spherical=2.)))
        self.assertAlmostEqual(self.calibrator.limit, 2., places=6)

    def test_the_particles_agree(self) -> None:
        own = 1.2 + np.random.default_rng(1).normal(scale=.2, size=400)
        result = self.result(own)
        self.assertAlmostEqual(result.spherical, float(np.median(own)))
        self.assertAlmostEqual(result.uncertainty, 1.25 * .2 / 20.,
                               delta=.002)
        self.assertEqual(result.problem, '')
        self.assertNotIn('Doubtful', str(result))

    def test_particles_that_do_not_determine_it_do_not_count(self) -> None:
        result = self.result([1.] * 12 + [4.] * 30, [.1] * 12 + [20.] * 30)
        self.assertAlmostEqual(result.spherical, 1.)
        self.assertEqual(result.problem, '')
        few = self.result([1.] * 3 + [1.1] * 30, [.1] * 3 + [20.] * 30)
        self.assertIn('only about 3 of the particles', few.problem)

    def test_no_particle_determines_it(self) -> None:
        result = self.result([1., 2.], np.inf)
        self.assertTrue(np.isnan(result.spherical))
        self.assertIn('do not depend', result.problem)

    def test_particles_that_disagree_are_doubtful(self) -> None:
        result = self.result(np.linspace(-1., 3., 20))
        self.assertIn('scatter by', result.problem)
        self.assertIn('Doubtful', str(result))

    def test_beyond_the_range_is_doubtful(self) -> None:
        self.assertIn('no more than 4.00', self.result([4.5] * 20).problem)

    def test_few_particles_are_doubtful(self) -> None:
        self.assertEqual(self.result([1.]).problem, 'only 1 particle')


@unittest.skipUnless(HAVE_OPTIMIZER, 'pylorenzmie 4.2 is not installed')
class TestCalibrator(CalibratorCase):

    def calibrate(self, images: Any, found: int = 1, **kwargs: Any
                  ) -> module.Calibration:
        '''With the center and the properties of the particle given, so that
        only the aberration is to be found'''
        def features(*_: Any) -> pd.DataFrame:
            return pd.DataFrame(dict(x_p=[150.] * found, y_p=[150.] * found))

        def estimate(image: Any, x: Any, *_: Any, **__: Any) -> pd.DataFrame:
            wrong, near = (300., 2., 1.6), (184., 1.03, 1.44)
            return pd.DataFrame(dict(snr=[500.] * len(x),
                                     starts=[[wrong, near]] * len(x)))
        with patch.object(self.app, 'localizer', features), \
                patch.object(self.app.estimator, 'estimate', estimate):
            return self.calibrator(images, **kwargs)

    def test_finds_the_aberration(self) -> None:
        for spherical in (-2.2, 0., 1.3):
            with self.subTest(spherical=spherical):
                result = self.calibrate(render(spherical))
                self.assertAlmostEqual(result.spherical, spherical, delta=.03)
                row = result.particles.iloc[0]
                self.assertAlmostEqual(row.z_p, TRUTH[0], delta=.5)
                self.assertAlmostEqual(row.a_p, TRUTH[1], delta=.005)
                self.assertAlmostEqual(row.n_p, TRUTH[2], delta=.002)
                self.assertLess(row.error, .1)

    def test_several_images(self) -> None:
        self.calibrator.workers = 2
        result = self.calibrate([render(1.)] * 2)
        self.assertEqual(result.particles.framenum.tolist(), [0, 1])
        self.assertAlmostEqual(result.spherical, 1., delta=.03)

    def test_an_older_pylorenzmie(self) -> None:
        with patch.dict(sys.modules, {'pylorenzmie.analysis': None}), \
                self.assertRaisesRegex(ImportError, '4.2'):
            self.calibrator(np.ones(SHAPE, np.float32))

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
            1.5, .1, '', pd.DataFrame(index=range(12)))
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
