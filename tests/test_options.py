'''The options that the commands of CATCH have in common'''
import argparse
import contextlib
import importlib
import io
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd

from CATCH.customization.options import (
    add_instrument_option, instrument_from_option)

MICROSCOPE = ['--instrument', '0.532', '0.1', '1.33']
OTHER = dict(wavelength=0.532, magnification=0.1, n_m=1.33)


class TestInstrument(unittest.TestCase):

    def parse(self, *argv: str, **kwargs: Any) -> dict[str, float] | None:
        parser = argparse.ArgumentParser()
        add_instrument_option(parser, 'the microscope', **kwargs)
        return instrument_from_option(parser.parse_args(argv).instrument)

    def test_no_option_is_the_reference_instrument(self) -> None:
        self.assertIsNone(self.parse())

    def test_the_option_names_the_properties(self) -> None:
        self.assertEqual(self.parse(*MICROSCOPE), OTHER)

    def test_a_command_can_require_it(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            self.parse(required=True)


@unittest.skipIf(find_spec('pylorenzmie') is None,
                 'pylorenzmie is not installed')
class TestTraining(unittest.TestCase):
    '''What each command passes to its ``train``'''

    def call(self, name: str, *argv: str) -> Any:
        module = importlib.import_module(
            f'CATCH.customization.training.{name}')
        with patch.object(module, 'train') as train, \
                patch.object(module, 'show_progress'):
            module.main(['OUT', *argv])
        return train.call_args

    def test_the_defaults_of_the_localizer(self) -> None:
        args, kwargs = self.call('localizer')
        self.assertEqual(args[:6], ('OUT', 20000, None, None, 4, 1000))
        self.assertEqual((args[6].shape, args[6].scales),
                         ((1024, 1280), (1., 2.5)))
        self.assertEqual(args[7:], (7900, 40))
        self.assertEqual(kwargs, dict(device=None))

    def test_the_defaults_of_the_estimator(self) -> None:
        args, kwargs = self.call('estimator')
        self.assertEqual(args, ('OUT', 40000, None, 1e-3, 512, 3000,
                                (1., 2.5), 1500, 120, 21))
        self.assertEqual(kwargs, dict(device=None, saturated=.5, levels=None))

    def test_the_defaults_of_the_height(self) -> None:
        args, kwargs = self.call('height')
        self.assertEqual(args, ('OUT', 20000, None, 2e-3, 512, 2000,
                                (1., 2.5), 1500, 120, 21))
        self.assertEqual(kwargs, dict(device=None, saturated=.5))

    def test_the_options_are_passed(self) -> None:
        args, kwargs = self.call(
            'height', '--steps', '5', '--init', 'default', '--lr', '0.1',
            '--batch', '8', '--every', '2', '--scales', '2', '3', '--seed',
            '4', '--device', 'cpu', '--library-frames', '6',
            '--validation-frames', '7', '--saturated', '0')
        self.assertEqual(args, ('OUT', 5, 'default', .1, 8, 2, (2., 3.), 6, 7,
                                4))
        self.assertEqual(kwargs, dict(device='cpu', saturated=0.))


@unittest.skipIf(find_spec('pylorenzmie') is None,
                 'pylorenzmie is not installed')
class TestDetectImages(unittest.TestCase):
    '''The instrument that ``detect_images`` gives to CATCHapp'''

    def instrument(self, *argv: str) -> dict[str, float] | None:
        module = importlib.import_module(
            'CATCH.customization.evaluation.detect_images')
        found = pd.DataFrame(dict(scene=[0]))
        times = pd.DataFrame(dict(scene=[0], seconds=[1.]))
        with tempfile.TemporaryDirectory() as tmp, \
                contextlib.redirect_stdout(io.StringIO()), \
                patch.object(importlib.import_module('CATCH.CATCHapp'),
                             'CATCHapp') as app, \
                patch.object(module, 'detect', return_value=(found, times)):
            module.main([tmp, str(Path(tmp) / 'found.csv'), *argv])
        return app.call_args.kwargs['instrument']

    def test_the_instrument(self) -> None:
        self.assertIsNone(self.instrument())
        self.assertEqual(self.instrument(*MICROSCOPE), OTHER)

    def test_the_aberration(self) -> None:
        self.assertEqual(self.instrument(*MICROSCOPE, '--spherical', '-1.3'),
                         dict(OTHER, spherical=-1.3))

    def test_the_aberration_needs_the_instrument(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()) as text, \
                self.assertRaises(SystemExit):
            self.instrument('--spherical', '1')
        self.assertIn('--spherical needs --instrument', text.getvalue())


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
