import unittest

import numpy as np

from starfield.fit import MU, dynamics, propagate, refine
from starfield.orbit import unit
from scripts.eval_fit import N, evaluate, setup


class FitTests(unittest.TestCase):
    def test_circular_orbit(self):
        r = 7000.
        v = np.sqrt(MU/r)
        xyz = propagate([r, 0, 0, 0, v, 0], np.array([0, np.pi*r/(2*v)]))
        np.testing.assert_allclose(xyz, [[r, 0, 0], [0, r, 0]], atol=1e-5)

    def test_invalid_time(self):
        with self.assertRaises(ValueError):
            propagate(np.zeros(6), [2, 1])

    def test_refinement(self):
        t, _, state, site, _ = setup()
        times = t[:2*N]
        rays = unit(propagate(state, times)-site[:2*N])
        result = refine(state + [1., -1., 0., .001, 0., 0.], times, site[:2*N], rays)
        self.assertTrue(result.success)
        np.testing.assert_allclose(result.x, state, atol=1e-5, rtol=0)

    def test_holdout_guard(self):
        t, _, state, site, truth = setup()
        with self.assertRaises(ValueError):
            evaluate(t, state, site, truth, count=2*N+1)

    def test_j2_pole_and_equator(self):
        # J2 increases equatorial attraction and decreases polar attraction.
        r = 7000.
        correction = 1.5*0.00108262998905*MU*6378.137**2/r**4
        for axis, factor in [(0, -1), (2, 2)]:
            state = np.zeros(6)
            state[axis] = r
            difference = dynamics(0, state, True) - dynamics(0, state)
            expected = np.zeros(6)
            expected[axis+3] = factor*correction
            np.testing.assert_allclose(difference, expected, atol=1e-14)

    def test_j2_recovery(self):
        t, _, state, site, _ = setup()
        times = t[:2*N]
        rays = unit(propagate(state, times, j2=True)-site[:2*N])
        result = refine(state + [1., -1., 0., .001, 0., 0.], times, site[:2*N],
                        rays, j2=True)
        np.testing.assert_allclose(result.x, state, atol=1e-5, rtol=0)

    def test_image_pipeline(self):
        from scripts.build_demo import build
        report, frames = build()
        self.assertEqual(len(frames), 61)
        self.assertGreaterEqual(len(report["used_indices"]), 8)
        self.assertLess(max(report["used_indices"]), 2*N)
        self.assertTrue(all("prediction" in row and "track" not in row for row in frames[40:]))
        self.assertTrue(all("detections" in row and "prediction" not in row for row in frames[:40]))
