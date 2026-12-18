import unittest
import numpy as np

from starfield.detect import match, offsets, peaks, score_maps, stack_track


class DetectionTests(unittest.TestCase):
    def test_alignment_sign_and_order(self):
        image = np.random.default_rng(9).normal(size=(63, 75))
        shifted = np.roll(image, (-4, 6), axis=(0, 1))
        np.testing.assert_allclose(offsets(np.stack([image, shifted]))[1], [-4, 6], atol=.1)

    def test_duplicate_and_radius(self):
        pred = np.array([[4, 7, 10], [4, 8, 8], [11, 7, 6], [20, 7, 5]])
        np.testing.assert_equal(match(pred, [[4, 7], [14, 7], [24, 7]]),
                                [0, np.inf, 3, np.inf])

    def test_negative(self):
        for _, maps in score_maps(np.ones((5, 32, 32))):
            self.assertEqual(peaks(maps[0]).shape, (0, 3))
        self.assertTrue(np.isinf(match(np.array([[1, 2, 3]]), []))[0])

    def test_sensor_coordinates(self):
        rng = np.random.default_rng(42)
        sky = rng.normal(80, 8, (80, 96))
        frames = np.stack([np.roll(sky, (t, -t), axis=(0, 1)) for t in range(5)])
        frames[3, 33:36, 60:63] += 60
        image = dict(score_maps(frames))["matched"][3]
        np.testing.assert_allclose(peaks(image)[0, :2], [61, 34], atol=1)

    def test_stack(self):
        images = np.zeros((5, 40, 40))
        self.assertEqual(stack_track(images).shape, (5, 0, 3))
        for t in range(5):
            images[t, 20-t, 8+3*t] = 8
        track = stack_track(images)
        np.testing.assert_equal(track[:, 0, 0], [8, 11, 14, 17, 20])
        np.testing.assert_equal(track[:, 0, 1], [20, 19, 18, 17, 16])
