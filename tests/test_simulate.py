import unittest

import numpy as np

from starfield.simulate import add_spot, simulate


class SimulatorTests(unittest.TestCase):
    def test_repeatable(self):
        a, rows = simulate(42, "faint")
        b, other = simulate(42, "faint")
        np.testing.assert_array_equal(a, b)
        self.assertEqual(rows, other)

    def test_clean_motion(self):
        frames, rows = simulate(700, "clean")
        xy = np.array(rows)[:, 3:5]
        np.testing.assert_allclose(np.diff(xy, n=2, axis=0), 0, atol=1e-10)
        self.assertTrue(((xy >= 0) & (xy < 256)).all())
        # Static stars cancel. The largest positive change is at the new target.
        delta = frames[-1].astype(float) - frames[0]
        y, x = np.unravel_index(delta.argmax(), delta.shape)
        np.testing.assert_allclose([x, y], xy[-1], atol=0.51)

    def test_edges(self):
        image = np.zeros((8, 13))
        add_spot(image, 12, 0, 100)
        self.assertEqual(image[0, 12], 100)
        self.assertEqual(image[-1, 0], 0)
        add_spot(image, -30, 0, 200)
        self.assertEqual(image.max(), 100)

    def test_negative(self):
        frames, rows = simulate(701, "empty")
        self.assertEqual(rows, [])
        self.assertEqual(frames.shape, (5, 256, 256))
        self.assertGreater(frames.std(), 0)

    def test_fixed_camera(self):
        _, rows = simulate(700, "fixed")
        xy = np.array(rows)[:, 3:5]
        np.testing.assert_allclose(np.linalg.norm(np.diff(xy, axis=0), axis=1), 0.15)
