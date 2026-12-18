import unittest
import numpy as np

from starfield.tracking import Tracker, associate
from starfield.simulate import crossing


class TrackingTests(unittest.TestCase):
    def test_global_assignment(self):
        a, b = [[0, 0], [3, 0]], [[1, 0], [-2, 0]]
        self.assertEqual(len(associate(a, b, 2, greedy=True)), 1)
        self.assertEqual(set(associate(a, b, 2)), {(0, 1), (1, 0)})

    def test_gap_and_expiry(self):
        tracker = Tracker()
        self.assertFalse(tracker.step([[0, 0]]))
        self.assertFalse(tracker.step([[3, 1]]))
        self.assertEqual(tracker.step([[6, 2]])[0].id, 1)
        tracker.step([])
        np.testing.assert_allclose(tracker.step([])[0].state[:2], [12, 4], atol=.1)
        self.assertEqual(tracker.step([[15, 5]])[0].id, 1)
        for _ in range(3):
            tracker.step([])
        self.assertFalse(tracker.tracks)

    def test_crossing_and_forecast(self):
        tracker = Tracker()
        for t in range(10):
            tracks = tracker.step(sorted([[2*t, 0], [19-2*t, 0]]))
        np.testing.assert_allclose(tracks[0].forecast(5), [28, 0], atol=.1)
        np.testing.assert_allclose(tracks[1].forecast(5), [-9, 0], atol=.1)

    def test_persistence(self):
        tracker = Tracker(kalman=False)
        for i in range(4):
            tracks = tracker.step([[i, 0]])
        np.testing.assert_equal(tracks[0].forecast(5), [3, 0])

    def test_hidden_tail(self):
        frames, truth = crossing(3000)
        self.assertEqual(frames.shape, (20, 256, 256))
        self.assertEqual(truth.shape, (25, 3, 2))
        self.assertTrue(((truth >= 0) & (truth < 256)).all())
