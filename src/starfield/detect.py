"""Batch detectors. All peaks are returned in the original sensor coordinates."""
import numpy as np
from scipy import fft, ndimage as ndi


def offsets(frames):
    """Estimate star displacement (dy, dx) from frame zero by cross-correlation."""
    high = frames - ndi.gaussian_filter(frames, (0, 5, 5))
    spectra = fft.rfft2(high)
    shifts = []
    for spectrum in spectra:
        corr = fft.irfft2(spectrum * spectra[0].conj(), s=frames.shape[1:])
        peak = np.unravel_index(corr.argmax(), corr.shape)
        # Fit a parabola through three neighbouring correlation samples per axis.
        position = []
        for axis, (p, n) in enumerate(zip(peak, corr.shape)):
            line = corr[:, peak[1]] if axis == 0 else corr[peak[0]]
            left, mid, right = line[p-1], line[p], line[(p+1) % n]
            curvature = 2*mid - left - right
            delta = (right-left)/(2*curvature) if curvature > 0 else 0
            position.append((p if p <= n//2 else p-n) + delta)
        shifts.append(position)
    return np.array(shifts)


def score_maps(frames):
    frames = np.asarray(frames, dtype=np.float32)
    yield "brightness", frames - ndi.gaussian_filter(frames, (0, 6, 6))
    yield "median", frames - np.median(frames, axis=0)
    # Clip isolated hot pixels before they move across the registered sky.
    neighbours = ndi.median_filter(frames, size=(1, 3, 3))
    clean = np.minimum(frames, 2*neighbours + 10)
    shifts = offsets(clean)
    aligned = np.stack([ndi.shift(f, -s, order=1, mode="nearest")
                        for f, s in zip(clean, shifts)])
    residual = aligned - np.median(aligned, axis=0)
    for name, maps in [("aligned", residual),
                       ("matched", ndi.gaussian_filter(residual, (0, 1.15, 1.15)))]:
        restored = np.stack([ndi.shift(f, s, order=1, mode="nearest")
                             for f, s in zip(maps, shifts)])
        # Mask unreliable edges where the registered fields do not overlap.
        for f, s in zip(restored, shifts):
            margins = np.ceil(np.abs(shifts-s).max(axis=0)).astype(int) + 3
            y, x = margins
            f[:y] = f[-y:] = 0
            f[:, :x] = f[:, -x:] = 0
        yield name, restored


def peaks(image):
    """Local maxima scored in robust background units, strongest first."""
    centre = np.median(image)
    noise = max(1., 1.4826 * np.median(np.abs(image-centre)))
    score = (image-centre)/noise
    y, x = np.where((image == ndi.maximum_filter(image, 5)) & (score >= 2))
    order = np.argsort(-score[y, x])
    return np.column_stack((x, y, score[y, x]))[order]


def match(predictions, truth, radius=3.):
    """Greedy confidence-order matching. Infinity denotes an unmatched peak."""
    errors = np.full(len(predictions), np.inf)
    if len(truth) and len(predictions):
        distances = np.linalg.norm(predictions[:, None, :2] - np.asarray(truth), axis=2)
        for i in np.where(distances.min(axis=1) <= radius)[0]:
            j = distances[i].argmin()
            if distances[i, j] <= radius:
                errors[i] = distances[i, j]
                distances[:, j] = np.inf
    return errors


def stack_track(maps, vmax=7):
    """Single-target experiment. Search integer velocities around middle-frame peaks."""
    if len(maps) != 5:
        raise ValueError("Expected five frames")
    seeds = peaks(maps[2])[:, :2].astype(int)
    if not len(seeds):
        return np.empty((5, 0, 3))
    dy, dx = np.mgrid[-vmax:vmax+1, -vmax:vmax+1]
    velocities = np.column_stack((dx.ravel(), dy.ravel()))
    height, width = maps.shape[1:]
    scores = np.zeros((len(seeds), len(velocities)))
    for t, image in enumerate(maps):
        pos = seeds[:, None, :] + (t-2)*velocities
        x, y = pos[..., 0], pos[..., 1]
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        scores[~valid] = -np.inf
        # Cap bright outliers so one frame cannot dominate a trajectory.
        scores[valid] += np.minimum(image[y[valid], x[valid]], 25)
    if not np.isfinite(scores).any():
        return np.empty((5, 0, 3))
    i, j = np.unravel_index(scores.argmax(), scores.shape)
    track = seeds[i] + np.arange(-2, 3)[:, None]*velocities[j]
    return np.column_stack((track, np.full(5, scores[i, j]/5)))[:, None, :]
