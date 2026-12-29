'''The ONNX file computes what CATCH does, but for the Lorenz-Mie check

The tests of the file need the ``onnx`` extra, and those that run it need
OpenCV or ONNX Runtime; each is skipped without its library.
'''
import importlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import torch
from PIL import Image
from random_models import write_models

from CATCH.customization import export as module
from CATCH.customization.export import COLUMNS, Pipeline, as_2d, export
from CATCH.lib.instruments import REFERENCE, from_reference
from CATCH.lib.networks import NRADII, DetectorNet, ProfileNet
from CATCH.lib.profiles import ANGLES, Profiler

ROOT = Path(__file__).resolve().parent.parent
SHAPE = (250, 320)      # the rows are not a multiple of 32
COARSE = dict(wavelength=.640, magnification=.1732, n_m=1.332)


def needs(name: str) -> Any:
    '''Skip a test without an optional library'''
    return unittest.skipUnless(importlib.util.find_spec(name),
                               f'{name} is not installed')


def rings(x: float, y: float, shape: tuple[int, int] = (400, 500)
          ) -> np.ndarray:
    '''A pattern of rings about a center'''
    rows, columns = np.indices(shape)
    r = np.hypot(columns - x, rows - y)
    return (1 + .3 * np.cos(r / 5) * np.exp(-r / 100)).astype(np.float32)


class TestPipeline(unittest.TestCase):

    def setUp(self) -> None:
        torch.manual_seed(1)
        self.nets = DetectorNet().eval(), ProfileNet().eval()

    def pipeline(self, instrument: Any = REFERENCE, **kwargs) -> Pipeline:
        return Pipeline(*self.nets, instrument, REFERENCE, **kwargs).eval()

    def test_two_dimensional_convolutions_change_nothing(self) -> None:
        net = self.nets[1]
        x = torch.randn(3, 4, NRADII)
        with torch.no_grad():
            for one, two in zip(net(x), as_2d(net)(x), strict=True):
                torch.testing.assert_close(one, two)
        self.assertIsInstance(net.body[0], torch.nn.Conv1d)     # a copy

    def test_centers_are_refined(self) -> None:
        for x, y in ((250.3, 199.6), (20.4, 300.2)):    # the second is cut
            for instrument in (REFERENCE, COARSE):
                with self.subTest(x=x, instrument=instrument):
                    net = self.pipeline(instrument)
                    at = torch.tensor([x + .6]), torch.tensor([y - .7])
                    for _ in range(module.STEPS):
                        at = net.refine(torch.from_numpy(rings(x, y)), *at)
                    self.assertAlmostEqual(float(at[0]), x, delta=.1)
                    self.assertAlmostEqual(float(at[1]), y, delta=.1)

    def test_a_blank_frame_moves_no_center(self) -> None:
        at = torch.tensor([50.]), torch.tensor([60.])
        x, y = self.pipeline().refine(torch.ones(200, 200), *at)
        self.assertEqual((float(x), float(y)), (50., 60.))

    def test_profiles_are_those_of_the_profiler(self) -> None:
        image = torch.from_numpy(rings(250.3, 199.6))
        x, y = np.array([250.3, 15.]), np.array([199.6, 390.])
        for instrument in (REFERENCE, COARSE):
            with self.subTest(instrument=instrument):
                net = self.pipeline(instrument, angles=ANGLES)
                scale = module.pixel_ratio(instrument, REFERENCE)
                b, m, _ = Profiler(compile=False)(image, x, y, scale)
                got, mask = net.profile(
                    image, torch.tensor(x, dtype=torch.float32),
                    torch.tensor(y, dtype=torch.float32))
                self.assertLess(float((m - mask).abs().mean()), .01)
                both = (m * mask) > 0
                self.assertLess(
                    float((b - got)[both].abs().quantile(.99)), 1e-3)

    def test_results_are_in_the_units_of_the_instrument(self) -> None:
        image = torch.from_numpy(rings(150., 100., SHAPE))[None, None]
        same_pixel = dict(wavelength=.894, magnification=.096, n_m=1.34)
        with torch.no_grad():
            one = self.pipeline()(image).numpy()
            two = self.pipeline(same_pixel)(image).numpy()
        self.assertEqual(one.shape, (module.COUNT, len(COLUMNS)))
        self.assertTrue((np.diff(one[:, 2]) <= 0).all())
        np.testing.assert_allclose(one[:, :3], two[:, :3], atol=1e-3)
        z, a, n = from_reference(one[:, 3], one[:, 4], one[:, 5],
                                 same_pixel)
        np.testing.assert_allclose(two[:, 3:], np.stack([z, a, n], 1),
                                   rtol=1e-3)


class TestShipped(unittest.TestCase):

    def test_the_example_hologram(self) -> None:
        '''The particle that CATCH finds, at the same place and size.'''
        image = np.asarray(Image.open(
            ROOT / 'docs' / 'images' / 'test_image_large.png').convert('L'))
        image = (image / np.median(image)).astype(np.float32)
        estimator = module.Estimator(None, 'cpu', compile=False)
        net = Pipeline(module.Localizer(None, 'cpu').net, estimator.net,
                       REFERENCE, estimator.reference, 2).eval()
        with torch.no_grad():
            best = net(torch.from_numpy(image)[None, None]).numpy()[0]
        x, y, confidence, z, a, n = best
        self.assertGreater(confidence, .9)
        self.assertLess(np.hypot(x - 941.1, y - 705.4), .5)
        self.assertAlmostEqual(z, 152.7, delta=3.)
        self.assertAlmostEqual(a, 1.02, delta=.03)
        self.assertAlmostEqual(n, 1.527, delta=.015)


class TestExport(unittest.TestCase):

    folder: tempfile.TemporaryDirectory
    models: dict[str, Any]
    path: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        lmodel, emodel = write_models(cls.folder.name)
        cls.models = dict(lmodel=lmodel, emodel=emodel)
        cls.path = Path(cls.folder.name) / 'catch.onnx'
        if importlib.util.find_spec('onnx'):
            export(cls.path, SHAPE, count=3, **cls.models)

    def setUp(self) -> None:
        self.image = rings(150., 100., SHAPE)[None, None]

    def expected(self) -> np.ndarray:
        estimator = module.Estimator(self.models['emodel'], 'cpu',
                                     compile=False)
        net = Pipeline(module.Localizer(self.models['lmodel'], 'cpu').net,
                       estimator.net, REFERENCE, estimator.reference, 3)
        with torch.no_grad():
            return net.eval()(torch.from_numpy(self.image)).numpy()

    @needs('onnx')
    def test_the_file_describes_itself(self) -> None:
        onnx = importlib.import_module('onnx')
        model = onnx.load(str(self.path))
        found = {p.key: p.value for p in model.metadata_props}
        self.assertEqual(json.loads(found['columns']), list(COLUMNS))
        self.assertEqual(json.loads(found['shape']), list(SHAPE))
        self.assertEqual(json.loads(found['instrument']), dict(REFERENCE))
        self.assertEqual(float(found['threshold']), .35)
        self.assertEqual([i.name for i in model.graph.input], ['image'])
        self.assertEqual([o.name for o in model.graph.output], ['particles'])

    @needs('onnx')
    @needs('cv2')
    def test_opencv_agrees_with_torch(self) -> None:
        cv2 = importlib.import_module('cv2')
        if int(cv2.__version__.split('.')[0]) < 5:
            self.skipTest('OpenCV 4 cannot read the file')
        net = cv2.dnn.readNetFromONNX(str(self.path))
        net.setInput(self.image)
        np.testing.assert_allclose(net.forward(), self.expected(),
                                   rtol=1e-2, atol=1e-2)

    @needs('onnx')
    @needs('onnxruntime')
    def test_onnx_runtime_agrees_with_torch(self) -> None:
        ort = importlib.import_module('onnxruntime')
        session = ort.InferenceSession(str(self.path),
                                       providers=['CPUExecutionProvider'])
        found = session.run(None, {'image': self.image})[0]
        np.testing.assert_allclose(found, self.expected(),
                                   rtol=1e-2, atol=1e-2)

    def test_a_pixel_out_of_range_is_refused(self) -> None:
        for magnification in (.02, .3):
            with self.assertRaisesRegex(ValueError, 'reference pixels'):
                export(self.path, SHAPE,
                       dict(REFERENCE, magnification=magnification),
                       **self.models)

    def test_a_spherical_aberration_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, 'spherical'):
            export(self.path, SHAPE, dict(REFERENCE, spherical=1.),
                   **self.models)

    def test_a_count_that_is_impossible_is_refused(self) -> None:
        for count in (0, 10**6):
            with self.assertRaisesRegex(ValueError, 'cannot return'):
                export(self.path, SHAPE, count=count, **self.models)

    def test_the_command_line(self) -> None:
        with mock.patch.object(module, 'export') as run:
            module.main(['a.onnx', '--shape', '480', '640', '--count', '5',
                         '--instrument', '.64', '.1732', '1.332'])
            module.main(['b.onnx'])
        self.assertEqual(run.call_args_list[0].args,
                         ('a.onnx', (480, 640), COARSE, 5, None, None))
        self.assertEqual(run.call_args_list[1].args,
                         ('b.onnx', (1024, 1280), None, 40, None, None))


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
