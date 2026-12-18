"""Historical fixtures from Skyfield 1.55 tests, with geometric ICRS-aligned rays."""
import numpy as np
from skyfield.api import EarthSatellite, wgs84
from skyfield.constants import AU_M

# test_earth_satellites.py and test_io_parsing.py
ELEMENTS = {
    "ISS July": (
        "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
        "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106"),
    "ISS May": (
        "1 25544U 98067A   18135.61844383  .00002728  00000-0  48567-4 0  9998",
        "2 25544  51.6402 181.0633 0004018  88.8954  22.2246 15.54059185113452"),
    "FLOCK 2E-1": (
        "1 41483U 98067JD  18135.38689952  .00096183  14684-4  28212-3 0  9990",
        "2 41483  51.6270 103.3896 0004826  61.7810 298.3684 15.92672255114129"),
}
SITE = (28.6139, 77.209, 216)


def catalogue(ts):
    return {name: EarthSatellite(*lines, name, ts) for name, lines in ELEMENTS.items()}


def reference_error(ts, satellite):
    """Distance in metres to the JPL Horizons vector at midnight TDB, not UTC."""
    expected = np.array([2.633404251158200e-5, 1.015087620439817e-5, 3.544778677556393e-5])
    return np.linalg.norm(satellite.at(ts.tdb(2018, 7, 4)).xyz.au - expected)*AU_M


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def directions(satellite, times):
    relative = (satellite - wgs84.latlon(*SITE)).at(times)
    return unit(relative.xyz.km.T), relative.altaz()[0].degrees


class Camera:
    """Fixed inertial pinhole camera, x east and y south at the optical axis."""
    def __init__(self, axis, focal=1200., centre=(127.5, 127.5)):
        z = unit(np.asarray(axis))
        east = np.cross([0, 0, 1], z)
        if np.linalg.norm(east) < 1e-10:
            raise ValueError("East is undefined at the pole")
        x = unit(east)
        self.basis = np.stack([x, np.cross(x, z), z])
        self.centre = np.asarray(centre)
        self.focal = focal

    def project(self, rays):
        local = rays @ self.basis.T
        if np.any(local[..., 2] <= 0):
            raise ValueError("Ray behind camera")
        return self.centre + self.focal * local[..., :2] / local[..., 2:]

    def unproject(self, pixels):
        xy = (pixels-self.centre)/self.focal
        return unit(xy @ self.basis[:2] + self.basis[2])


def separation(a, b):
    return 3600*np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1),
                                      np.sum(a*b, axis=-1)))


def identify(residuals, gate=300):
    """Select lowest median angular error if it passes the arcsecond gate."""
    scores = {name: np.median(values) for name, values in residuals.items()}
    if not scores:
        return None
    best = min(scores, key=scores.get)
    return best if scores[best] <= gate else None
