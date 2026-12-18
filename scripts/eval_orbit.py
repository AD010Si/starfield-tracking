"""Offline pass simulation. Only the simulated centroids enter the tracker."""
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skyfield.api import load

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from starfield.orbit import Camera, SITE, catalogue, directions, identify, reference_error, separation
from starfield.tracking import Tracker


def experiment():
    ts = load.timescale(builtin=True)
    sats = catalogue(ts)
    times = ts.utc(2018, 7, 3, 22, 15, np.arange(8, 28, .5))
    paths = {k: directions(v, times) for k, v in sats.items()}
    rays, elevation = paths["ISS July"]
    camera = Camera(rays[20])
    pixels = camera.project(rays)
    measurements = pixels + np.random.default_rng(4000).normal(0, .35, pixels.shape)
    if not ((measurements >= 0) & (measurements < 256)).all():
        raise ValueError("Pass outside sensor")
    tracker = Tracker()
    positions, indices = [], []
    for i, xy in enumerate(measurements):
        tracks = tracker.step([xy])
        if tracks:
            positions.append(tracks[0].forecast(0))
            indices.append(i)
    recovered = camera.unproject(np.array(positions))
    errors = {k: separation(recovered, path[indices]) for k, (path, _) in paths.items()}
    report = dict(site_lat_lon_m=SITE, utc=list(times.utc_iso(places=1)), seed=4000,
                  focal_px=camera.focal, centre_px=camera.centre.tolist(),
                  basis=camera.basis.tolist(), tracked_frames=indices,
                  altitude_deg=[float(elevation.min()), float(elevation.max())],
                  epochs={k: s.epoch.utc_iso(places=6) for k, s in sats.items()},
                  horizons_error_m=reference_error(ts, sats["ISS July"]),
                  median_arcsec={k: float(np.median(e)) for k, e in errors.items()},
                  gate_arcsec=300, match=identify(errors),
                  without_correct=identify({k: e for k, e in errors.items() if k != "ISS July"}))
    return report, pixels, np.array(positions), errors


def main():
    start = time.perf_counter()
    report, pixels, tracked, errors = experiment()
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    left.plot(*pixels.T, label="Projected ISS", color="0.5", lw=3)
    left.scatter(*tracked.T, s=9, label="M3 track")
    left.set(xlabel="Sensor x (px)", ylabel="Sensor y (px)", title="Simulated pass over New Delhi")
    left.invert_yaxis()
    left.set(xlim=(0, 255), ylim=(255, 0), aspect="equal")
    left.legend()
    for name, values in errors.items():
        right.semilogy(np.array(report["tracked_frames"])*.5, values, label=name)
    right.axhline(report["gate_arcsec"], ls="--", color="0.4", label="Median gate")
    right.set(xlabel="Elapsed seconds", ylabel="Angular error (arcsec)", title="Catalogue residuals")
    right.legend(ncol=2, fontsize=8)
    fig.savefig("docs/figures/m4_pass.png", dpi=150)
    report["seconds"] = time.perf_counter()-start
    Path("docs/results/m4.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report["median_arcsec"], report["match"], report["without_correct"])


if __name__ == "__main__":
    main()
