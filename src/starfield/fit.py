"""Local angles-only orbit refinement in geocentric inertial km and seconds."""
import numpy as np
from sgp4.earth_gravity import wgs84
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from .orbit import unit

MU = 398600.4418


def dynamics(t, state, j2=False):
    r = state[:3]
    radius = np.linalg.norm(r)
    acceleration = -MU*r/radius**3
    if j2:
        # Approximate the Earth's spin axis by inertial +Z over this short arc.
        factor = 1.5*wgs84.j2*MU*wgs84.radiusearthkm**2/radius**5
        latitude_term = 5*(r[2]/radius)**2
        acceleration += factor*r*(latitude_term - np.array([1., 1., 3.]))
    return np.concatenate((state[3:], acceleration))


def propagate(state, seconds, j2=False):
    """Integrate from the state epoch to strictly increasing observation times."""
    t = np.asarray(seconds, dtype=float)
    if t.ndim != 1 or not t.size or t[0] < 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Expected increasing, nonnegative times")
    if t[-1] == 0:
        return np.asarray(state)[None, :3]
    solution = solve_ivp(dynamics, (0, t[-1]), state, args=(j2,), t_eval=t, method="DOP853",
                         rtol=1e-10, atol=1e-12)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y[:3].T


def refine(guess, seconds, observers, rays, j2=False):
    """Fit six components using unit-vector differences, without range labels."""
    if len(seconds) < 4 or observers.shape != rays.shape or rays.shape != (len(seconds), 3):
        raise ValueError("Supply at least four paired observer positions and rays")

    def residual(state):
        predicted = unit(propagate(state, seconds, j2)-observers)
        return (predicted-rays).ravel()*206264.806

    scale = np.array([1., 1., 1., .001, .001, .001])
    # Keep the solution local to the supplied prior, especially on short arcs.
    result = least_squares(residual, guess, x_scale=scale, max_nfev=40,
                           bounds=(guess-50*scale, guess+50*scale))
    return result
