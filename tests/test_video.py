'''The video analyzer: its parts, and all of it on a small simulated video'''
import contextlib
import importlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from pylorenzmie.analysis import RadialOptimizer
    from pylorenzmie.theory import DistortedLorenzMie, LorenzMie

    from CATCH.customization.calibrate import Calibration
    from CATCH.lib.profiles import isolate
    from CATCH.video import (
        AberratedFlowAnalyzer, FlowAnalyzer, TwoPassFlowAnalyzer, background,
        fitting, linking)
    from CATCH.video import __main__ as command
    from CATCH.video import profiles, reading, report
    # the module, which the class of the same name hides
    FP = importlib.import_module('CATCH.video.FlowAnalyzer')
    TP = importlib.import_module('CATCH.video.TwoPassFlowAnalyzer')
except ImportError as error:
    raise unittest.SkipTest(f'needs the video extra: {error}') from error

INSTRUMENT = dict(wavelength=.447, magnification=.12, n_m=1.34)
UNIT = .447 / .12
SPHERE = 150., .75, 1.45
RADIUS = 60.                    # wavelengths: small holograms, quick tests


def optimizer(spherical=0.):
    model = (DistortedLorenzMie(spherical=spherical) if spherical
             else LorenzMie())
    for name, value in INSTRUMENT.items():
        setattr(model.instrument, name, value)
    return RadialOptimizer(model, radius=RADIUS)


def hologram(shape, x, y, sphere=SPHERE, spherical=0.):
    '''The normalized image of a sphere'''
    model = optimizer(spherical).model
    for name, value in zip(('x_p', 'y_p', 'z_p', 'a_p', 'n_p'),
                           (x, y, *sphere), strict=True):
        setattr(model.particle, name, value)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    model.coordinates = np.vstack([xx.ravel(), yy.ravel()]).astype(float)
    return model.hologram().reshape(shape)


def simulated_flow(speed, frames=60, particles=12, seed=0, wrong=0.):
    '''Detections of particles that move along y, with their true tracks'''
    g = np.random.default_rng(seed)
    x, y = g.uniform(0, 1200, particles), g.uniform(-200, 800, particles)
    z = g.uniform(500, 2000, particles)
    rows = []
    for f in range(frames):
        height = z * g.normal(1., .005, particles)
        bad = g.random(particles) < wrong
        height[bad] *= 1.4
        rows.extend((f, x[i], y[i] + speed * f, height[i], i)
                    for i in range(particles)
                    if 0 < y[i] + speed * f < 1000)
    return pd.DataFrame(rows, columns=['framenum', 'x_p', 'y_p', 'z_p',
                                       'true'])


class TestBackground(unittest.TestCase):

    def setUp(self) -> None:
        self.frames = np.random.default_rng(0).integers(
            0, 60, (40, 23, 17), dtype=np.uint8)

    def test_median(self) -> None:
        np.testing.assert_array_equal(background.median(self.frames),
                                      np.median(self.frames, axis=0))

    def test_moving_median(self) -> None:
        moving = background.MovingMedian(self.frames)
        for k in (range(0, 9), range(1, 10), range(2, 11), range(2, 11),
                  range(20, 29), range(20, 30), range(21, 31), range(5)):
            with self.subTest(frames=k):
                np.testing.assert_array_equal(
                    moving(list(k)), np.median(self.frames[list(k)], axis=0))


class TestProfiles(unittest.TestCase):

    def setUp(self) -> None:
        g = np.random.default_rng(0)
        self.image = g.normal(1., .1, (150, 180)).astype(np.float32)
        self.image[60:63, 60:63] = np.nan
        self.centers = np.array([[70.3, 71.8], [120.6, 80.1]])

    def test_each_pixel_belongs_to_the_nearest(self) -> None:
        alone = isolate(self.image, 0, self.centers, 50., 40.)
        y, x = np.mgrid[:150, :180]
        mine, other = (np.hypot(x - u, y - v) for u, v in self.centers)
        kept = np.isfinite(self.image) & (mine < 49.) & ~(
            (other < mine) & (other < 40.))
        np.testing.assert_array_equal(np.isfinite(alone)[mine < 49.],
                                      kept[mine < 49.])
        found = profiles.measure(self.image, 0, self.centers, 50., 40.)
        assert found is not None
        # the sums have the same pixels
        inside = np.isfinite(alone) & (mine < 50.)
        self.assertEqual(found.count.sum(), inside.sum())
        self.assertAlmostEqual(found.value.sum(), alone[inside].sum(),
                               places=2)
        self.assertLess(found.signal, 5.)           # only noise

    def test_other_rings(self) -> None:
        found = profiles.measure(self.image, 0, self.centers, 50., 40.)
        assert found is not None
        radii = np.arange(1., 60., 2.)
        value, measured, count = found.on(radii)
        self.assertTrue(measured[3:23].all())
        self.assertFalse(measured[-3:].any())
        np.testing.assert_array_equal(value[~measured], 1.)
        np.testing.assert_allclose(value[measured][3:], 1., atol=.06)
        self.assertAlmostEqual(count[5], 2 * np.pi * 11., delta=8)

    def test_too_few_pixels(self) -> None:
        self.assertIsNone(
            profiles.measure(self.image, 0, self.centers, 20., 10.))


class TestLinking(unittest.TestCase):

    def assert_tracks(self, p) -> None:
        self.assertEqual(p.groupby('true').track.nunique().max(), 1)
        self.assertEqual(p.groupby('track').true.nunique().max(), 1)

    def test_tracks(self) -> None:
        for speed in (4., 25., -25.):
            with self.subTest(speed=speed):
                p, axis, found = linking.link(simulated_flow(speed))
                self.assertEqual(axis, 'y')
                self.assertAlmostEqual(found, speed, delta=.1)
                self.assert_tracks(p)

    def test_along_x(self) -> None:
        flow = simulated_flow(25.).rename(columns=dict(x_p='y_p', y_p='x_p'))
        p, axis, _ = linking.link(flow)
        self.assertEqual(axis, 'x')
        self.assert_tracks(p)

    def test_a_wrong_height_does_not_cut_a_track(self) -> None:
        self.assert_tracks(linking.link(simulated_flow(8., wrong=.05))[0])

    def test_no_flow(self) -> None:
        few = simulated_flow(25.).iloc[::40]
        p, _, speed = linking.link(few)
        self.assertEqual(speed, 0.)
        self.assertEqual(p.track.nunique(), len(p))

    def test_what_stays_in_place(self) -> None:
        flow = simulated_flow(25.)
        dirt = pd.DataFrame(dict(framenum=np.arange(60), x_p=600., y_p=500.,
                                 z_p=900., true=99))
        p, _, speed = linking.link(pd.concat([flow, dirt]))
        stays = linking.stationary(p, speed)
        self.assertGreater(stays[p.true == 99].mean(), .9)
        self.assertEqual(stays[p.true != 99].sum(), 0)


class TestFitting(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        g = np.random.default_rng(0)
        cls.shape = 301, 301
        cls.clean = hologram(cls.shape, 150.2, 149.7)
        cls.images = [cls.clean + g.normal(0, .03, cls.shape)
                      for _ in range(3)]
        cls.views = [fitting.View(im, 150., 150., [(152., .74, 1.45)], 1.)
                     for im in cls.images]
        fits = fitting.fit_views(optimizer(), cls.views)
        assert fits is not None
        cls.fits = fits

    def test_the_views_agree(self) -> None:
        self.assertEqual(len(self.fits.views), 3)
        self.assertFalse(self.fits.ambiguous)
        for v in self.fits.views:
            errors = np.sqrt(np.diag(v.covariance))
            np.testing.assert_array_less(
                np.abs(v.values - [150.2, 149.7, *SPHERE]), 6. * errors)
            self.assertAlmostEqual(v.noise, .03, delta=.002)
            self.assertLess(abs(v.unexplained), .05)
        mean = fitting.combine(self.fits.views)
        np.testing.assert_allclose(mean.values, SPHERE[1:], rtol=.01)
        self.assertLess(mean.disagreement, 6.)
        double = fitting.combine(self.fits.views, 2.)
        self.assertGreater(double.errors[0], 1.5 * mean.errors[0])
        alone = fitting.combine(self.fits.views[:1])
        self.assertTrue(np.isnan(alone.disagreement))

    def test_another_solution_is_compared(self) -> None:
        wrong = 150., .75, 1.60
        views = [v._replace(starts=[*v.starts, wrong]) for v in self.views]
        fits = fitting.fit_views(optimizer(), views)
        assert fits is not None
        np.testing.assert_allclose(fits.views[0].values[3:], SPHERE[1:],
                                   rtol=.02)
        for other in fits.alternatives:
            self.assertGreater(other.sigmas, 3.)

    def test_ambiguous(self) -> None:
        other = fitting.Alternative(150., .8, 1.5, sigmas=1., waves=1.)
        self.assertTrue(fitting.Fits([], [other]).ambiguous)
        other.waves = .1
        self.assertFalse(fitting.Fits([], [other]).ambiguous)

    def test_no_starts(self) -> None:
        self.assertIsNone(fitting.fit_views(
            optimizer(), [self.views[0]._replace(starts=[])]))

    def test_contrast_of_the_rings(self) -> None:
        values = [150.2, 149.7, *SPHERE]
        for contrast in (1., .8):
            with self.subTest(contrast=contrast):
                found, _ = fitting.ring_contrast(
                    optimizer(), 1. + contrast * (self.images[0] - 1.),
                    values)
                self.assertAlmostEqual(found, contrast - 1., delta=.03)


class TestReading(unittest.TestCase):

    def test_ffmpeg_is_needed(self) -> None:
        with (patch.object(reading.shutil, 'which', return_value=None),
              self.assertRaises(ImportError)):
            reading.read_video('video.avi', 'levels')

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),
                         'FFmpeg is not installed')
    def test_levels(self) -> None:
        levels = np.random.default_rng(0).integers(0, 255, (5, 48, 64),
                                                   dtype=np.uint8)
        with tempfile.TemporaryDirectory() as d:
            video = Path(d) / 'video.avi'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo',
                            '-pix_fmt', 'gray', '-s', '64x48', '-i', '-',
                            '-c:v', 'ffv1', str(video)],
                           input=levels.tobytes(), check=True)
            for frames, count in ((0, 5), (2, 2)):
                found, saturation = reading.read_video(
                    video, Path(d) / 'levels', frames)
                np.testing.assert_array_equal(found, levels[:count])
                self.assertEqual(saturation, reading.SATURATED)
                del found
            text = Path(d) / 'text.avi'
            text.write_text('not a video')
            with self.assertRaises(ValueError):
                reading.read_video(text, Path(d) / 'levels')


SHAPE = 260, 280
FRAMES, SPEED = 150, 13
CONTRAST = .7                   # of the rings of a microscope


class Networks:
    '''In place of CATCHapp: finds the particles where they are, and
    proposes a start that is a little wrong'''

    scale = 2.5

    def __init__(self, truth):
        self.instrument = dict(INSTRUMENT)
        self.truth, self.next = truth, 0
        self.localizer = self.estimator = self
        self.guard = 1.

    def detect(self, images, scale):
        found = []
        for _ in images:
            here = self.truth.get(self.next % FRAMES, [])
            found.append(pd.DataFrame(
                [('hologram', .9, x + .3, y - .2) for x, y in here],
                columns=['label', 'confidence', 'x_p', 'y_p']))
            self.next += 1
        return found

    def estimate_profiles(self, measure, count, instrument):
        z, a, n = SPHERE
        if count:
            value, *_ = measure(np.tile(np.arange(2., 100.), (count, 1)))
            assert value.shape == (count, 98)
        return pd.DataFrame(dict(starts=[[(1.01 * z, .99 * a, n)]] * count))


class WeakRings(RadialOptimizer):
    '''A microscope that records the rings with less contrast'''

    def record(self, field, dx, dy, z_p):
        return 1. + CONTRAST * (super().record(field, dx, dy, z_p) - 1.)


class Weak(FlowAnalyzer):
    corrections = ('weak rings',)

    def optimizer(self):
        return WeakRings(super().optimizer().model, radius=self.radius)


def make_video(speed=SPEED, every=16, contrast=1., spherical=0.):
    '''One particle after another crosses the image; its gray levels, and
    the centers of the particles in each frame'''
    g = np.random.default_rng(1)
    big = contrast * (
        hologram((1041, 601), 300., 520., spherical=spherical) - 1.)
    levels = np.empty((FRAMES, *SHAPE), np.uint8)
    truth = {}
    light = 100. + 10. * np.linspace(-1, 1, SHAPE[1])
    columns = g.integers(90, 190, 100)
    for f in range(FRAMES):
        image, truth[f] = np.ones(SHAPE), []
        for i in range(-20, FRAMES // every + 1):
            y, x = speed * (f - every * i) - 20, columns[i]
            if -100 < y < SHAPE[0] + 100:
                image += big[520 - y:520 - y + SHAPE[0],
                             300 - x:300 - x + SHAPE[1]]
            if 5 < y < SHAPE[0] - 5:
                truth[f].append((float(x), float(y)))
        levels[f] = np.round(light * image + 10.
                             + g.normal(0, 1.5, SHAPE)).clip(0, 255)
    return levels, truth


class TestAnalyzer(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.levels, cls.truth = make_video()
        cls.analyzer = cls.make()
        cls.results = cls.analyzer(cls.levels)

    @classmethod
    def make(cls, dark: float | None = 10., kind: Any = None) -> Any:
        analyzer = (kind or FlowAnalyzer)(
            INSTRUMENT, dark, workers=2, app=cast(Any, Networks(cls.truth)))
        analyzer.radius, analyzer.margin, analyzer.reach = RADIUS, 6., 15.
        return analyzer

    def test_the_particles_are_characterized(self) -> None:
        p = self.results.particles
        good = p[p.status == 'ok']
        self.assertGreaterEqual(len(good), 8)
        np.testing.assert_allclose(good.a_p, SPHERE[1], atol=.05)
        np.testing.assert_allclose(good.n_p, SPHERE[2], atol=.02)
        self.assertEqual(self.results.fits.particle.nunique(), len(p))

    def test_how_it_was_done(self) -> None:
        s = self.results.summary
        self.assertEqual((s['analyzer'], s['corrections'], s['axis']),
                         ('FlowAnalyzer', [], 'y'))
        self.assertAlmostEqual(s['speed'], SPEED, delta=.2)
        self.assertEqual(s['background'], 'moving median')
        self.assertEqual(sum(s['status'].values()), s['particles'])
        # an ideal microscope has rings with the contrast of the theory
        self.assertGreaterEqual(s['contrast']['particles'], 6)
        self.assertLess(abs(s['contrast']['contrast']), .5)
        self.assertEqual(set(s['seconds']), {'read', 'detect', 'fit',
                                             'check'})

    def test_the_files(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            text = report.write(self.results, Path(d) / 'out').read_text(
                encoding='utf-8')
            out = Path(d) / 'out'
            self.assertIn('## Particles marked ok', text)
            table = pd.read_csv(out / 'particles.csv')
            self.assertEqual(len(table), len(self.results.particles))
            json.loads(table.alternatives.dropna().iloc[0])
            self.assertEqual(len(pd.read_csv(out / 'fits.csv')),
                             len(self.results.fits))
            self.assertEqual(json.loads((out / 'summary.json').read_text()
                                        )['frames'], FRAMES)
            self.assertGreater((out / 'summary.png').stat().st_size, 10000)

    def test_a_subclass_describes_another_microscope(self) -> None:
        weak, _ = make_video(contrast=CONTRAST)
        errors = []
        for kind in (Weak, FlowAnalyzer):
            results = self.make(kind=kind).analyze(weak[:60])
            p = results.particles
            good = p[p.status != 'no fit']
            self.assertGreater(len(good), 0)
            errors.append(abs(good.n_p.median() - SPHERE[2])
                          + abs(good.a_p.median() - SPHERE[1]))
            self.assertEqual(results.summary['corrections'],
                             list(kind.corrections))
            self.assertEqual(results.summary['background'], 'whole video')
        self.assertLess(errors[0], .02)
        self.assertGreater(errors[1], 2. * errors[0])

    def test_an_aberrated_microscope(self) -> None:
        moved, _ = make_video(spherical=2.)
        analyzer = self.make(kind=AberratedFlowAnalyzer)
        measured = Calibration(2., .1, 'a reason', pd.DataFrame(
            index=range(12)))
        with patch('CATCH.video.AberratedFlowAnalyzer.Calibrator') as calibrator:
            calibrator.return_value.limit = 4.
            calibrator.return_value.return_value = measured
            results = analyzer.analyze(moved[:60])
        images, = calibrator.return_value.call_args.args
        self.assertEqual(len(images), 25)
        self.assertAlmostEqual(float(np.median(images[0])), 1., delta=.02)
        self.assertEqual(analyzer.app.instrument['spherical'], 2.)
        good = results.particles[results.particles.status != 'no fit']
        self.assertAlmostEqual(good.a_p.median(), SPHERE[1], delta=.01)
        self.assertAlmostEqual(good.n_p.median(), SPHERE[2], delta=.005)
        self.assertIn('+2.00 wavelengths ± 0.10, measured from 12',
                      results.summary['corrections'][0])
        self.assertIn('a reason', results.summary['warnings'][0])
        with patch('CATCH.video.AberratedFlowAnalyzer.Calibrator') as calibrator:
            calibrator.return_value.return_value = Calibration(
                np.nan, np.nan, 'no particle was found', pd.DataFrame())
            with self.assertRaisesRegex(ValueError, 'no particle'):
                analyzer.characterize(moved[:3], 255)

    def test_an_aberration_that_is_given(self) -> None:
        instrument = dict(INSTRUMENT, spherical=1.5)
        with self.assertRaisesRegex(ValueError, 'AberratedFlowAnalyzer'):
            FlowAnalyzer(instrument)
        analyzer = AberratedFlowAnalyzer(
            instrument, 10., app=cast(Any, Networks(self.truth)))
        analyzer.characterize(self.levels, 255)     # nothing to measure
        self.assertIsNone(analyzer.calibration)
        self.assertEqual(analyzer.optimizer().spherical, 1.5)
        self.assertEqual(analyzer.corrections,
                         ('spherical aberration of +1.50 wavelengths',))

    def test_the_neighbors_are_subtracted(self) -> None:
        levels, truth = make_video(every=5)         # 65 pixels apart
        analyzer = self.make(kind=TwoPassFlowAnalyzer)
        errors, left = [], []
        for passes in (1, 2):
            analyzer.passes, analyzer.app.next = passes, 0
            analyzer.app.truth = truth
            fits = analyzer.analyze(levels[:60]).fits
            errors.append(np.median(abs(fits.a_p - SPHERE[1])))
            left.append(fits.noise.median())
        self.assertLess(errors[1], 1.05 * errors[0])
        self.assertLess(left[1], .9 * left[0])

    def test_a_particle_without_neighbors_is_fitted_once(self) -> None:
        analyzer = self.make(kind=TwoPassFlowAnalyzer)
        p = pd.DataFrame(dict(neighbor=[np.inf]))
        fits: Any = {0: SimpleNamespace(), 1: 'no solution'}
        self.assertIs(analyzer._again(None, p, {0: [0], 1: [0]}, fits), fits)

    def test_the_kinds_of_analyzer(self) -> None:
        self.assertIs(command.kind_of(False, False), FlowAnalyzer)
        self.assertIs(command.kind_of(True, False), AberratedFlowAnalyzer)
        self.assertIs(command.kind_of(False, True), TwoPassFlowAnalyzer)
        both = command.kind_of(True, True)(
            dict(INSTRUMENT, spherical=1.5), 10.,
            app=cast(Any, Networks(self.truth)))
        self.assertIsInstance(both, TwoPassFlowAnalyzer)
        self.assertEqual(both.optimizer().spherical, 1.5)

    def test_nothing_is_found(self) -> None:
        analyzer = self.make()
        analyzer.app.truth = {}
        with self.assertRaises(ValueError):
            analyzer.analyze(self.levels[:20])

    def test_not_a_video(self) -> None:
        for wrong in (np.ones((3, 4), np.uint8), np.ones((3, 4, 5)),
                      np.ones((0, 4, 5), np.uint8)):
            with self.subTest(shape=wrong.shape), self.assertRaises(
                    ValueError):
                self.analyzer.analyze(wrong)

    def test_a_slow_flow_is_analyzed_again(self) -> None:
        # by the background of the whole video, where a particle stays
        # longer than the moving one can bear
        analyzer = self.make()
        calls = []

        def detect(movie, whole, slow):
            calls.append(whole)
            return (None if not whole else
                    (simulated_flow(4.).assign(snr=100., starts=None), 0.))

        movie: Any = SimpleNamespace(levels=self.levels)
        with patch.object(analyzer, '_detect', side_effect=detect):
            _, about = analyzer._find(movie)
        self.assertEqual(calls, [False, True])
        self.assertEqual(about['background'], 'whole video')

    def test_warnings(self) -> None:
        p = pd.DataFrame(dict(stationary=[True] * 10, neighbor=1.))
        q = pd.DataFrame(dict(status=['faint'] * 5 + ['doubtful'] * 5,
                              flags=['faint'] * 5 + ['ambiguous misfit'] * 5))
        contrast = dict(particles=9, contrast=-.2, contrast_error=.01,
                        radius=-.05, radius_error=.001, outer=-.2,
                        outer_error=.01)
        analyzer = self.make(dark=None)
        summary = dict(contrast=contrast, error_scale=4., error_tested=True,
                       saturated=.01)
        checks, warnings = analyzer._findings(p, q, summary)
        text = ' '.join(warnings)
        for word in ('dark', 'radius', 'outer', 'disagree', 'place',
                     'saturated', 'Crowded', 'faint', 'ambiguous', 'misfit'):
            self.assertIn(word, text)
        self.assertEqual(len(checks), 4)
        summary.update(contrast=dict(particles=0), error_tested=False)
        self.assertIn('Too few', ' '.join(analyzer._findings(p, q,
                                                             summary)[1]))

    def test_a_process_that_cannot_start_is_an_error(self) -> None:
        from concurrent.futures.process import BrokenProcessPool
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'small'
            path.write_bytes(b'12')
            with contextlib.redirect_stderr(io.StringIO()):
                pool = self.analyzer._pool(path, (3, 4, 5))
                with self.assertRaises(BrokenProcessPool):
                    pool.submit(abs, 1).result(60)


class TestInProcess(unittest.TestCase):
    '''What the other processes do, done here'''

    def setUp(self) -> None:
        self.centers = np.array([[140., 130.]])
        image = hologram(SHAPE, 140., 130.)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / 'images'
        np.memmap(path, np.float16, 'w+', shape=(1, *SHAPE))[:] = image
        self.addCleanup(FP._shared.clear)
        FP._setup(path, (1, *SHAPE), optimizer(), RADIUS * UNIT, 15. * UNIT)

    def test_look(self) -> None:
        [(center, profile)] = FP._look([(0, self.centers + .3)], 1.)
        np.testing.assert_allclose(center, [140., 130.], atol=.1)
        self.assertGreater(profile.signal, 100.)

    def test_fit(self) -> None:
        fits = FP._fit([(0, 0, self.centers, [SPHERE], 1.)])
        np.testing.assert_allclose(fits.views[0].values[3:], SPHERE[1:],
                                   rtol=.01)
        self.assertEqual(
            FP._fit([(0, 0, self.centers, [], 1.)]), 'no solution')
        self.assertIn('ValueError', FP._fit(
            [(0, 0, self.centers - 900., [SPHERE], 1.)]))
        FP._ready()

    def test_the_second_pass(self) -> None:
        # two spheres, whose fields add before the camera records them
        spheres = [np.array([110., 120., *SPHERE]),
                   np.array([190., 150., 210., 1.1, 1.42])]
        y, x = np.mgrid[:SHAPE[0], :SHAPE[1]].astype(float)
        fields = [optimizer().field(v[2:], 400.)(
            x.ravel() - v[0], y.ravel() - v[1]) for v in spheres]
        both = optimizer().record(fields[0] + fields[1], x, y, 0.).reshape(SHAPE)
        images = FP._shared['images']
        path = Path(images.filename)
        for name in (path, path.with_name('left')):
            np.memmap(name, np.float16, 'w+', shape=(1, *SHAPE))[:] = both
        left = np.memmap(path.with_name('left'), np.float16, 'r',
                         shape=(1, *SHAPE))
        TP._subtract((path.with_name('left'), 0, spheres))
        near = np.hypot(x - 150., y - 135.) < 100.
        self.assertGreater(both[near].std(), .1)
        self.assertLess(left[0][near].std(), .005)
        # the second sphere is not quite right when it is subtracted
        TP._subtract((path.with_name('left'), 0,
                      [spheres[0], spheres[1] * [1., 1., 1., 1.002, 1.]]))
        fits = TP._fit_alone((path.with_name('left'), [(0, spheres[0], 1.)]))
        np.testing.assert_allclose(fits.views[0].values[3:], SPHERE[1:],
                                   rtol=.003)
        self.assertIsNone(TP._fit_alone(
            (path.with_name('left'), [(0, spheres[0] - [900., 0, 0, 0, 0],
                                       1.)])))

    def test_a_particle_is_placed(self) -> None:
        near = 1.002 * np.array(SPHERE)
        values = TP._locate((0, 0, self.centers + .2, near))
        np.testing.assert_allclose(values[:2], [140., 130.], atol=.05)
        self.assertIsNone(TP._locate((0, 0, self.centers - 900., near)))

    def test_ring(self) -> None:
        contrast, _ = FP._ring(
            (0, 0, self.centers, [140., 130., *SPHERE]))
        self.assertAlmostEqual(contrast, 0., delta=.02)


class TestReport(unittest.TestCase):

    def test_nothing_is_good(self) -> None:
        particles = pd.DataFrame(dict(particle=[0], status=['no fit'],
                                      flags=['no solution']))
        summary = dict(video='a.avi', frames=1, detections=1, particles=1,
                       status={'no fit': 1}, speed=0., axis='y',
                       analyzer='FlowAnalyzer', corrections=[], checks=[],
                       warnings=[], instrument=INSTRUMENT)
        results = FP.Results(particles, pd.DataFrame(), pd.DataFrame(
            dict(x_p=[1.])), summary)
        with tempfile.TemporaryDirectory() as d:
            text = report.write(results, d).read_text(encoding='utf-8')
        self.assertIn('1 no fit', text)
        self.assertIn('None.', text)
        self.assertNotIn('marked ok', text)


class TestCommand(unittest.TestCase):

    def test_arguments(self) -> None:
        with (patch.object(command, 'FlowAnalyzer') as analyzer,
              patch.object(command, 'write', return_value='report.md'),
              contextlib.redirect_stdout(io.StringIO()) as out):
            command.main(['a.avi', 'out', '--instrument', '.447', '.12',
                          '1.34', '--dark', '30', '--frames', '9'])
        analyzer.assert_called_once_with(INSTRUMENT, 30., 0., 8)
        analyzer.return_value.analyze.assert_called_once_with('a.avi', 9)
        self.assertIn('report.md', out.getvalue())

    def test_the_aberration(self) -> None:
        for option, own in (([], {}), (['1.5'], dict(spherical=1.5))):
            with (patch.object(command, 'AberratedFlowAnalyzer') as analyzer,
                  patch.object(command, 'write', return_value='report.md'),
                  contextlib.redirect_stdout(io.StringIO())):
                command.main(['a.avi', 'out', '--instrument', '.447', '.12',
                              '1.34', '--dark', '30', '--spherical', *option])
            analyzer.assert_called_once_with(dict(INSTRUMENT, **own), 30.,
                                             0., 8)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
