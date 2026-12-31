'''The benchmark of the video analyzer: its simulated flows and its scores'''
import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd

try:
    from CATCH.customization.evaluation import flows
    from CATCH.customization.evaluation.flows import Flow, identify, score
    from CATCH.video import __main__ as command
except ImportError as error:
    raise unittest.SkipTest(f'needs the video extra: {error}') from error

SMALL = Flow(shape=(48, 64), frames=6, speed=20., density=3.)


def found(truth: pd.DataFrame, **changes: Any) -> SimpleNamespace:
    '''Results that agree with the truth, except for some changes'''
    p = truth[truth.inside].reset_index(drop=True)
    detections = p.filter(['framenum', 'x_p', 'y_p']).assign(
        track=p.particle)
    first = p.groupby('particle').first().reset_index()
    fits = pd.DataFrame(dict(
        particle=p.particle, detection=p.index, framenum=p.framenum))
    particles = pd.DataFrame(dict(
        particle=first.particle, status='ok', a_p=1.001 * first.a_p,
        n_p=first.n_p, da_p=.001 * first.a_p, dn_p=.001))
    return SimpleNamespace(**{**dict(detections=detections, fits=fits,
                                     particles=particles), **changes})


class TestFlow(unittest.TestCase):

    def test_the_truth(self) -> None:
        flow = Flow(frames=40)
        p = flow.truth()
        pd.testing.assert_frame_equal(p, flow.truth())
        self.assertAlmostEqual(p.inside.sum() / 40, flow.density, delta=3.)
        one = p.groupby('particle')
        self.assertTrue((one.a_p.nunique() == 1).all())
        self.assertTrue((one.y_p.diff().dropna() > 0.).all())
        self.assertLess(one.y_p.diff().max(), flow.speed + 1e-6)
        self.assertTrue(p.a_p.between(*flow.radii).all())
        self.assertTrue(p[p.inside].y_p.between(0, 1023).all())

    def test_the_video(self) -> None:
        truth = SMALL.truth()
        levels = SMALL.record(truth, workers=1)
        self.assertEqual((levels.shape, levels.dtype), ((6, 48, 64), np.uint8))
        self.assertAlmostEqual(float(np.median(levels)), 110., delta=20.)
        np.testing.assert_array_equal(levels, SMALL.record(truth, workers=2))
        moved = replace(SMALL, instrument=dict(SMALL.instrument,
                                               spherical=3.))
        self.assertGreater(np.std(moved.record(truth, 1) - 1. * levels), 1.)

    def test_a_frame_without_particles(self) -> None:
        truth = SMALL.truth()
        levels = SMALL.record(truth.loc[truth.framenum > 0], workers=1)
        self.assertLess(levels[0].std(), 20.)


class TestScore(unittest.TestCase):

    def setUp(self) -> None:
        self.truth = Flow(frames=30, density=5.).truth()

    def test_identify(self) -> None:
        p = self.truth[self.truth.inside]
        q = p.filter(['framenum', 'x_p', 'y_p']).assign(x_p=p.x_p + 1.)
        np.testing.assert_array_equal(identify(q, self.truth, 5.), p.particle)
        self.assertTrue((identify(q.assign(x_p=-90.), self.truth, 5.)
                         == -1).all())
        self.assertTrue((identify(q.assign(framenum=99), self.truth, 5.)
                         == -1).all())

    def test_all_is_right(self) -> None:
        s, table = score(found(self.truth), self.truth, 5.)
        for name in ('recall', 'precision', 'pieces', 'trusted', 'right',
                     'close', 'characterized'):
            self.assertEqual(s[name], 1., name)
        self.assertEqual((s['mixed'], s['wrong']), (0., 0.))
        self.assertAlmostEqual(s['a_p'], .001)
        self.assertAlmostEqual(s['pull'], 1. / .6745)
        self.assertTrue(table.right.all())

    def test_what_is_wrong(self) -> None:
        good = found(self.truth)
        particles = good.particles.copy()
        particles.loc[0, 'a_p'] *= 1.1              # and is trusted
        particles.loc[1, 'a_p'] *= 1.1
        particles.loc[1, 'status'] = 'doubtful'
        particles.loc[2, 'a_p'] *= 1.1
        particles.loc[2, 'da_p'] *= 500.
        detections = pd.concat([good.detections, pd.DataFrame(dict(
            framenum=[0], x_p=[-99.], y_p=[0.], track=[999]))],
            ignore_index=True)
        s, _ = score(found(self.truth, particles=particles,
                           detections=detections), self.truth, 5.)
        n = len(particles)
        self.assertAlmostEqual(s['trusted'], (n - 1) / n)
        self.assertAlmostEqual(s['right'], (n - 3) / (n - 1))
        self.assertAlmostEqual(s['close'], (n - 3) / (n - 1))
        self.assertAlmostEqual(s['wrong'], 1 / (n - 1))
        self.assertAlmostEqual(s['characterized'], (n - 3) / n)
        self.assertLess(s['precision'], 1.)

    def test_the_tracks(self) -> None:
        good = found(self.truth)
        p = good.detections
        cut = p.assign(track=2 * p.track + p.groupby('track').cumcount() % 2)
        s, _ = score(found(self.truth, detections=cut), self.truth, 5.)
        self.assertGreater(s['pieces'], 1.5)
        s, _ = score(found(self.truth, detections=p.assign(track=0)),
                     self.truth, 5.)
        self.assertEqual((s['pieces'], s['mixed']), (1., 1.))


class TestCommand(unittest.TestCase):

    def test_the_files(self) -> None:
        kinds = dict(ideal=SMALL, moved=replace(SMALL, instrument=dict(
            SMALL.instrument, spherical=1.)))
        with (tempfile.TemporaryDirectory() as d,
              patch.dict(flows.FLOWS, kinds, clear=True),
              patch.object(command, 'FlowAnalyzer') as ideal,
              patch.object(command, 'AberratedFlowAnalyzer') as moved,
              contextlib.redirect_stdout(io.StringIO())):
            for kind in (ideal, moved):
                kind.return_value.analyze.return_value = found(SMALL.truth())
            for _ in range(2):              # the second time, from the files
                flows.main([f'{d}/out', '--workers', '1', '--videos',
                            f'{d}/videos'])
            self.assertEqual(len(list(Path(d, 'videos').iterdir())), 2)
            scores = json.loads(Path(d, 'out/scores.json').read_text())
            self.assertEqual(set(scores), set(kinds))
            self.assertEqual(len(pd.read_csv(f'{d}/out/ideal.csv')),
                             scores['ideal']['particles'])
        # the analyzer is not told the aberration
        self.assertNotIn('spherical', moved.call_args.args[0])
        self.assertEqual((ideal.call_count, moved.call_count), (2, 2))


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
