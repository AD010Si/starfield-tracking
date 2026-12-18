"""Evaluate identical detection streams and score forecasts without future images."""
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from starfield.detect import peaks, score_maps
from starfield.simulate import crossing
from starfield.tracking import Tracker, associate


def detect(frames, threshold):
    for block in np.split(frames, 4):
        for image in dict(score_maps(block))["matched"]:
            p = peaks(image)
            yield p[p[:, 2] >= threshold, :2]


def evaluate(stream, truth, kalman):
    tracker = Tracker(kalman)
    previous, history = {}, {}
    switches = hits = extras = 0
    for t, points in enumerate(stream):
        tracks = tracker.step(points)
        positions = [tr.forecast(0) for tr in tracks]
        pairs = associate(positions, truth[t], 3)
        hits += len(pairs)
        extras += len(tracks)-len(pairs)
        for tr, xy in zip(tracks, positions):
            history.setdefault(tr.id, []).append((t, *xy))
        for i, j in pairs:
            if j in previous and previous[j] != tracks[i].id:
                switches += 1
            previous[j] = tracks[i].id
    errors, persistence = [], []
    for i, j in pairs:
        future = truth[t+1:, j]
        pred = np.array([tracks[i].forecast(h) for h in range(1, len(future)+1)])
        errors.append(np.linalg.norm(pred-future, axis=1))
        persistence.append(np.linalg.norm(tracks[i].forecast(0)-future, axis=1))
    return (hits, extras, switches, errors, persistence), history


def summary(rows, total, objects):
    hits, extras, switches, errors, persistence = zip(*rows)
    def mean(groups):
        values = [v for group in groups for v in group]
        return np.mean(values, axis=0).round(3).tolist() if values else None
    return dict(coverage=round(sum(hits)/total, 4), id_switches=int(sum(switches)),
                unmatched_outputs=sum(extras), forecast_count=sum(map(len, errors)),
                possible_forecasts=objects, mean_error_px=mean(errors),
                persistence_px=mean(persistence))


def overlay(ax, truth, history, title):
    for path in truth[:20].transpose(1, 0, 2):
        ax.plot(*path.T, "--", color="0.55", lw=3)
    for identity, points in history.items():
        t, x, y = np.array(points).T
        ax.plot(x, y, ".-", label=f"ID {identity}")
    ax.set(title=title, xlabel="x (px)", ylabel="y (px)", aspect="equal")
    ax.invert_yaxis()
    ax.legend(fontsize=7, ncol=2)


def main():
    start = time.perf_counter()
    threshold = json.loads(Path("docs/results/m2.json").read_text())["synthetic"]["matched"]["threshold"]
    seeds = list(range(3000, 3012))
    rows = {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for seed in seeds:
        frames, truth = crossing(seed)
        detections = list(detect(frames, threshold))
        for r, (source, stream) in enumerate([("Perfect", truth[:20]), ("M2", detections)]):
            for c, method in enumerate(["Nearest", "Kalman"]):
                stats, history = evaluate(stream, truth, method == "Kalman")
                rows.setdefault(f"{source} {method}", []).append(stats)
                if seed == seeds[0]:
                    overlay(axes[r, c], truth, history,
                            f"{source} / {method} · {stats[2]} ID changes")
    fig.suptitle("Crossing paths · dashed lines show truth · seed 3000")
    fig.savefig("docs/figures/m3_tracks.png", dpi=150)
    objects = len(seeds)*3
    metrics = {k: summary(v, objects*20, objects) for k, v in rows.items()}
    report = dict(seeds=seeds, threshold=threshold, metrics=metrics,
                  seconds=round(time.perf_counter()-start, 2))
    Path("docs/results/m3.json").write_text(json.dumps(report, indent=2)+"\n")
    print(metrics)


if __name__ == "__main__":
    main()
