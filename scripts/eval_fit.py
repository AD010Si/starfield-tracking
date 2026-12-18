"""Local orbit refinement from two simulated passes with a third held out."""
from pathlib import Path
import json
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skyfield.api import load, wgs84

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from starfield.fit import propagate, refine
from starfield.orbit import Camera, SITE, catalogue, separation, unit

N = 21
SEED = 5000
OFFSET = np.array([2., -3., 1., .002, -.001, .001])


def setup():
    ts = load.timescale(builtin=True)
    sat = catalogue(ts)["ISS July"]
    seconds = (np.array([0, 5782, 29335])[:, None] + np.arange(N)).ravel()
    times = ts.utc(2018, 7, 3, 20, 38, 46 + seconds)
    orbit = sat.at(times)
    state = np.r_[orbit.xyz.km[:, 0], orbit.velocity.km_per_s[:, 0]]
    site = wgs84.latlon(*SITE).at(times)
    return seconds, list(times.utc_iso()), state, site.xyz.km.T, orbit.xyz.km.T


def observe(truth, observers, noise, seed=SEED):
    rng = np.random.default_rng(seed)
    measured = []
    for rays in np.split(unit(truth-observers), 2):
        camera = Camera(rays[N//2])
        pixels = camera.project(rays)
        pixels += rng.normal(0, noise, pixels.shape)
        if not ((pixels >= 0) & (pixels < 256)).all():
            raise ValueError("Observation outside sensor")
        measured.extend(camera.unproject(pixels))
    return np.array(measured)


def evaluate(seconds, state, observers, truth, noise=.35, multiplier=1., count=2*N,
             seed=SEED, j2=False):
    if count > 2*N:
        raise ValueError("Third pass is reserved for evaluation")
    measured = observe(truth[:2*N], observers[:2*N], noise, seed)
    guess = state + multiplier*OFFSET
    fit = refine(guess, seconds[:count], observers[:count], measured[:count], j2)
    train = propagate(fit.x, seconds[:count], j2)
    target = truth[-N:]
    site = observers[-N:]
    report = dict(samples=count, noise_px=noise, offset_multiplier=multiplier,
                  range_km=float(np.linalg.norm(fit.x[:3]-observers[0])),
                  state=fit.x.tolist(), converged=bool(fit.success),
                  at_bound=bool(fit.active_mask.any()), evaluations=fit.nfev,
                  train_median_arcsec=float(np.median(separation(unit(train-observers[:count]),
                                                                 measured[:count]))))
    for name, initial in [("initial", guess), ("fit", fit.x)]:
        prediction = propagate(initial, seconds[-N:], j2)
        arc = separation(unit(prediction-site), unit(target-site))
        km = np.linalg.norm(prediction-target, axis=1)
        report[name] = dict(median_arcsec=float(np.median(arc)), median_km=float(np.median(km)),
                            arcsec=arc.tolist(), km=km.tolist())
    report["ambiguous"] = count <= N or not fit.success or report["at_bound"]
    return report


def main():
    start = time.perf_counter()
    cpu = time.process_time()
    seconds, utc, state, observers, sgp4 = setup()
    ideal = propagate(state, seconds)
    cases = {}
    for label, options in [("Two-body", {}), ("Short arc", dict(count=5)),
                           ("Short alternate", dict(count=5, multiplier=-2.)),
                           ("One pass", dict(count=N)), ("Higher noise", dict(noise=1.)),
                           ("Other prior", dict(multiplier=-2.)), ("SGP4", {})]:
        truth = sgp4 if label == "SGP4" else ideal
        row = evaluate(seconds, state, observers, truth, **options)
        cases[label] = row
        print(label, *(round(row[k]["median_km"], 4) for k in ("initial", "fit")),
              round(row["fit"]["median_arcsec"], 2), row["ambiguous"], flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, name in zip(axes, ["Two-body", "SGP4"]):
        for key in ["initial", "fit"]:
            ax.semilogy(range(N), cases[name][key]["arcsec"], label=key)
        ax.set(title=f"{name} truth", xlabel="Seconds into held-out pass",
               ylabel="Angular error (arcsec)")
        ax.legend()
    fig.savefig("docs/figures/m5_forecast.png", dpi=140)
    report = dict(seed=SEED, utc=utc, reference_state=state.tolist(), cases=cases,
                  cpu_s=time.process_time()-cpu, runtime_s=time.perf_counter()-start)
    Path("docs/results/m5.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
