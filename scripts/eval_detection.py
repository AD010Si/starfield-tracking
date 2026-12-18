"""Tune on validation sequences, then evaluate frozen thresholds on held-out skies."""
import csv
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from starfield.detect import match, peaks, score_maps, stack_track

GRID = np.arange(2, 40.25, .25)


def scenes(domain, split):
    if domain == "synthetic":
        root = Path("data/m1")
        for row in csv.DictReader((root/"manifest.csv").read_text().splitlines()):
            if row["split"] != split:
                continue
            name = row["scene"]
            targets = [[] for _ in range(5)]
            for r in csv.DictReader((root/f"{name}.csv").read_text().splitlines()):
                targets[int(r["frame"])].append([float(r["x"]), float(r["y"])])
            yield name, row["case"], np.load(root/f"{name}.npy"), targets
    else:
        root = Path("data/geo")
        ids = (root/"ids.txt").read_text().split()
        assert len(set(ids)) == len(ids) == 20
        labels = {(str(r["sequence_id"]), r["frame"]): r["object_coords"]
                  for r in json.loads((root/"train_anno.json").read_text())}
        for name in (ids[:10] if split == "val" else ids[10:]):
            frames = np.stack([np.asarray(Image.open(root/"train"/name/f"{t}.png"))
                               for t in range(1, 6)])
            yield name, "geo", frames, [labels[name, t] for t in range(1, 6)]


def measure(rows, thresholds):
    total = sum(r[1] for r in rows)
    values = np.concatenate([r[2] for r in rows])
    values = values[np.argsort(-values[:, 0])]
    hit = np.isfinite(values[:, 1])
    counts = np.searchsorted(-values[:, 0], -thresholds, side="right")
    tp = np.r_[0, hit.cumsum()][counts]
    return dict(precision=tp/np.maximum(counts, 1), recall=tp/max(total, 1),
                f1=2*tp/np.maximum(total+counts, 1), fp_per_frame=(counts-tp)/len(rows),
                tp=tp, fp=counts-tp, fn=total-tp,
                error_px=np.r_[0, np.where(hit, values[:, 1], 0).cumsum()][counts]/np.maximum(tp, 1))


def summarize(rows, threshold):
    stats = measure(rows, np.array([threshold]))
    out = {key: round(value[0].item(), 4) for key, value in stats.items()}
    if not out["tp"]:
        out["error_px"] = None
    if not out["tp"] + out["fn"]:
        out["recall"] = None
    return out


def evaluate(domain, ax):
    results, thresholds = {}, {}
    for split in ["val", "test"]:
        records = {}
        for name, case, frames, labels in scenes(domain, split):
            for method, maps in score_maps(frames):
                for t, (image, truth) in enumerate(zip(maps, labels)):
                    pred = peaks(image)
                    values = np.column_stack((pred[:, 2], match(pred, truth)))
                    records.setdefault(method, []).append((case, len(truth), values))
                if method == "matched" and domain == "synthetic":
                    for pred, truth in zip(stack_track(maps), labels):
                        values = np.column_stack((pred[:, 2], match(pred, truth)))
                        records.setdefault("stack", []).append((case, len(truth), values))
        for method, rows in records.items():
            if split == "val":
                curve = measure(rows, GRID)
                threshold = GRID[curve["f1"].argmax()]
                thresholds[method] = threshold
                results[method] = dict(threshold=threshold, val=summarize(rows, threshold))
                ax.plot(curve["recall"], curve["precision"], ".-", ms=3, label=method)
            else:
                threshold = thresholds[method]
                results[method]["test"] = summarize(rows, threshold)
                results[method]["cases"] = {
                    c: summarize([r for r in rows if r[0] == c], threshold)
                    for c in sorted({r[0] for r in rows})}
                print(domain, method, threshold, results[method]["test"], flush=True)
    ax.set(title=domain, xlabel="Recall", ylabel="Precision", xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    ax.legend()
    return results


if __name__ == "__main__":
    start = time.perf_counter()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    report = {d: evaluate(d, ax) for d, ax in zip(["synthetic", "spotGEO"], axes)}
    report["runtime_s"] = round(time.perf_counter()-start, 2)
    Path("docs/results/m2.json").write_text(json.dumps(report, indent=2)+"\n")
    fig.suptitle("M2 · Validation threshold sweep")
    fig.savefig("docs/figures/m2_pr.png", dpi=140)
