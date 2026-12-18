"""Generate an offline replay using measured centroids from synthetic images."""
import base64
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_fit import N, OFFSET, setup
from starfield.orbit import Camera, unit, separation
from starfield.fit import propagate, refine
from starfield.detect import peaks, score_maps
from starfield.simulate import add_spot
from starfield.tracking import Tracker


def render(xy, rng):
    sky = np.full((256, 256), 40.)
    for x, y in rng.uniform(0, 256, (1100, 2)):
        add_spot(sky, x, y, np.exp(rng.uniform(np.log(5), np.log(350))))
    frames = []
    for x, y in xy:
        image = sky.copy()
        add_spot(image, x, y, 110)
        frames.append(rng.poisson(image) + rng.normal(0, 3, image.shape))
    return np.clip(np.rint(frames), 0, 65535).astype(np.uint16)


def measure(frames, threshold):
    tracker = Tracker(gate=12)
    rows = []
    for batch in np.split(frames, 4):
        for image in dict(score_maps(batch))["matched"]:
            p = peaks(image)
            points = p[p[:, 2] >= threshold, :2]
            active = [tr for tr in tracker.step(points) if not tr.misses]
            best = max(active, key=lambda tr: tr.hits, default=None)
            rows.append(dict(detections=points.tolist(),
                             track=best.forecast(0).tolist() if best else None))
    return rows


def encode(frame):
    stream = BytesIO()
    Image.fromarray(np.clip((frame.astype(float)-25)*1.8, 0, 255).astype("uint8")).save(
        stream, format="JPEG", quality=88)
    return base64.b64encode(stream.getvalue()).decode()


def build():
    start = perf_counter()
    seconds, utc, state, sites, truth = setup()
    rng = np.random.default_rng(5000)
    threshold = json.loads(Path("docs/results/m2.json").read_text())["synthetic"]["matched"]["threshold"]
    rows, indices, rays = [], [], []
    for start_idx in (0, N):
        section = slice(start_idx, start_idx+20)
        directions = unit(truth[section]-sites[section])
        camera = Camera(directions[10])
        xy = camera.project(directions)
        images = render(xy, rng)
        observations = measure(images, threshold)
        if sum(r["track"] is not None for r in observations) < 4:
            raise ValueError("Insufficient confirmed measurements in pass")
        for j, row in enumerate(observations):
            i = start_idx+j
            if row["track"] is not None:
                indices.append(i)
                rays.append(camera.unproject(np.array(row["track"])))
            rows.append(dict(**row, utc=utc[i], image=encode(images[j]), truth=xy[j].tolist()))

    # Forecast before consulting any third-pass directions or images.
    fit = refine(state+OFFSET, seconds[indices], sites[indices], np.array(rays), j2=True)
    predicted = propagate(fit.x, seconds[-N:], j2=True)
    predicted_rays = unit(predicted-sites[-N:])
    actual = unit(truth[-N:]-sites[-N:])
    camera = Camera(actual[10])
    xy = camera.project(actual)
    forecasts = camera.project(predicted_rays)
    km = np.linalg.norm(predicted-truth[-N:], axis=1)
    arc = separation(predicted_rays, actual)
    for j, frame in enumerate(render(xy, rng)):
        rows.append(dict(utc=utc[2*N+j], image=encode(frame), truth=xy[j].tolist(),
                         prediction=forecasts[j].tolist(), km=float(km[j]), arc=float(arc[j])))
    report = dict(seed=5000, threshold=threshold, used_indices=indices,
                  median_km=float(np.median(km)), median_arcsec=float(np.median(arc)),
                  ambiguous=not fit.success or bool(fit.active_mask.any()),
                  runtime_s=perf_counter()-start)
    return report, rows


if __name__ == "__main__":
    report, rows = build()
    print(report, flush=True)
    Path("outputs").mkdir(exist_ok=True)
    Path("docs/results/m5_demo.json").write_text(json.dumps(report, indent=2)+"\n")
    template = Path(__file__).with_name("demo.html").read_text()
    Path("outputs/replay.html").write_text(template.replace("/*DATA*/", json.dumps([report, rows])))
