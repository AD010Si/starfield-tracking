import unittest

import numpy as np
from skyfield.api import load

from starfield.orbit import Camera, catalogue, identify, reference_error, separation
from scripts.eval_orbit import experiment


class OrbitTests(unittest.TestCase):
    def test_camera(self):
        camera = Camera([1, 0, 0])
        xy = np.array([[0, 0], [127.5, 127.5], [255, 255]])
        np.testing.assert_allclose(camera.project(camera.unproject(xy)), xy, atol=1e-10)
        np.testing.assert_allclose(camera.project(np.array([1, .01, .01])), [139.5, 115.5])
        with self.assertRaises(ValueError):
            camera.project(np.array([-1, 0, 0]))

    def test_arcseconds(self):
        angle = np.radians(1/3600)
        self.assertAlmostEqual(separation(np.array([1, 0, 0]),
                                         np.array([np.cos(angle), np.sin(angle), 0])), 1)

    def test_horizons(self):
        ts = load.timescale(builtin=True)
        self.assertLess(reference_error(ts, catalogue(ts)["ISS July"]), 2)

    def test_reject(self):
        self.assertIsNone(identify({}))
        self.assertIsNone(identify({"candidate": [301, 302, 1]}))

    def test_pass(self):
        report, _, _, _ = experiment()
        self.assertEqual(report["match"], "ISS July")
        self.assertIsNone(report["without_correct"])
        self.assertEqual(report["tracked_frames"], list(range(2, 40)))
        self.assertGreater(report["altitude_deg"][0], 0)
