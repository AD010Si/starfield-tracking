"""Toy sensor in electrons. Positions are (x, y), arrays are indexed [y, x]."""
import numpy as np

SIZE = 256
FRAMES = 5
CASES = ("clean", "photon", "read", "hot", "drift", "faint", "fixed", "empty")
FIELDS = ("frame", "time_s", "object_id", "x", "y", "peak_e")


def add_spot(image, x, y, peak, sigma=1.15):
    """Sample a Gaussian on a local grid, clipping its wings at the sensor edge."""
    radius = int(np.ceil(4 * sigma))
    ix, iy = int(np.floor(x)), int(np.floor(y))
    x0, x1 = max(0, ix-radius), min(image.shape[1], ix+radius+1)
    y0, y1 = max(0, iy-radius), min(image.shape[0], iy+radius+1)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    image[y0:y1, x0:x1] += peak * np.exp(-((xx-x)**2 + (yy-y)**2) / (2*sigma**2))


def simulate(seed, case):
    """Return a uint16 sequence and one ground-truth row per visible target."""
    level = CASES.index(case)
    sky, path, defects, shot, read = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(5)
    ]
    stars = sky.uniform(-10, SIZE+10, (1100, 2))
    peaks = np.exp(sky.uniform(np.log(5), np.log(350), len(stars)))
    hot = defects.choice(SIZE**2, 12, replace=False)
    start = path.uniform(40, SIZE-40, 2)
    angle = path.uniform(0, 2*np.pi)
    speed = 0.15 if case == "fixed" else path.uniform(2, 7)
    velocity = speed * np.array([np.cos(angle), np.sin(angle)])
    drift = np.array([1.5, -0.5]) if level >= 4 else np.zeros(2)
    frames, labels = [], []
    for t in range(FRAMES):
        image = np.full((SIZE, SIZE), 40.0)
        for (x, y), peak in zip(stars + t*drift, peaks):
            add_spot(image, x, y, peak)
        if case != "empty":
            x, y = start + t*velocity
            peak = path.uniform(10, 32) if case == "faint" else 110
            add_spot(image, x, y, peak)
            labels.append((t, float(t), 1, x, y, peak))
        if level >= 1:
            image = shot.poisson(image).astype(float)
        if level >= 2:
            image += read.normal(0, 3, image.shape)
        if level >= 3:
            image.flat[hot] += 500
        frames.append(np.clip(np.rint(image), 0, 65535).astype(np.uint16))
    return np.stack(frames), labels


def crossing(seed):
    """20 observed exposures and 5 hidden positions. Object order is stable."""
    from scipy.ndimage import shift

    rng = np.random.default_rng(seed)
    sky = np.full((SIZE, SIZE), 40.)
    for x, y in rng.uniform(0, SIZE, (1100, 2)):
        add_spot(sky, x, y, np.exp(rng.uniform(np.log(5), np.log(350))))
    centre = rng.uniform(110, 145, 2)
    phase = rng.uniform(-.45, .45)
    velocity = rng.uniform(3, 5)
    t = np.arange(25) - 10 - phase
    truth = centre + np.stack([
        np.column_stack((velocity*t, 1.2*t)),
        np.column_stack((-velocity*t, .8*t)),
        np.column_stack((2*t, 54-1.5*t)),
    ], axis=1)
    frames = []
    for k, positions in enumerate(truth[:20]):
        image = shift(sky, (-.5*k, 1.5*k), order=1, mode="wrap")
        for j, (x, y) in enumerate(positions):
            if j == 0 and k in (6, 7):
                continue  # target still exists, but is invisible for two exposures
            add_spot(image, x, y, (110, 110, 32)[j])
        frames.append(rng.poisson(image) + rng.normal(0, 3, image.shape))
    return np.clip(np.rint(frames), 0, 65535).astype(np.uint16), truth
