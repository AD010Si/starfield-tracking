"""One tracking step per frame. All distances are in sensor pixels."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

F = np.eye(4)
F[:2, 2:] = np.eye(2)
H = np.eye(4)[:2]
G = np.vstack([0.5*np.eye(2), np.eye(2)])
Q = 0.12**2 * G @ G.T
R = 0.6**2 * np.eye(2)


def associate(a, b, gate, greedy=False):
    """One-to-one pairs. Penalize invalid edges before solving assignment."""
    if not len(a) or not len(b):
        return []
    distance = cdist(a, b)
    if greedy:
        pairs, used_a, used_b = [], set(), set()
        for k in np.argsort(distance, axis=None):
            i, j = np.unravel_index(k, distance.shape)
            if distance[i, j] > gate:
                break
            if i not in used_a and j not in used_b:
                pairs.append((i, j))
                used_a.add(i)
                used_b.add(j)
        return pairs
    penalty = (min(distance.shape)+1)*(gate+1)
    i, j = linear_sum_assignment(np.where(distance <= gate, distance, penalty))
    return [(x, y) for x, y in zip(i, j) if distance[x, y] <= gate]


class Track:
    def __init__(self, identity, xy):
        self.id = identity
        self.state = np.r_[xy, 0., 0.]
        self.cov = np.diag([.36, .36, 36., 36.])
        self.hits = 1
        self.misses = 0

    def predict(self):
        self.state = F @ self.state
        self.cov = F @ self.cov @ F.T + Q

    def update(self, xy, kalman):
        if kalman:
            innovation = H @ self.cov @ H.T + R
            gain = np.linalg.solve(innovation, H @ self.cov).T
            self.state += gain @ (xy - H @ self.state)
            residual = np.eye(4) - gain @ H
            self.cov = residual @ self.cov @ residual.T + gain @ R @ gain.T
        else:
            self.state[:2] = xy
        self.misses = 0
        self.hits += 1

    def forecast(self, horizon):
        return self.state[:2] + horizon*self.state[2:]


class Tracker:
    def __init__(self, kalman=True, gate=9, max_gap=2):
        self.kalman = kalman
        self.gate = gate
        self.max_gap = max_gap
        self.tracks = []
        self.next_id = 1

    def step(self, detections):
        points = np.asarray(detections, dtype=float).reshape(-1, 2)
        for track in self.tracks:
            track.predict()
            track.misses += 1
        pairs = associate([t.state[:2] for t in self.tracks], points,
                          self.gate, greedy=not self.kalman)
        for i, j in pairs:
            self.tracks[i].update(points[j], self.kalman)
        self.tracks = [t for t in self.tracks if t.misses <= self.max_gap]
        used = {j for _, j in pairs}
        for j, point in enumerate(points):
            if j not in used:
                self.tracks.append(Track(self.next_id, point))
                self.next_id += 1
        return [t for t in self.tracks if t.hits >= 3]
