"""Audit generated files and visualize training examples only."""
import argparse
import csv
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def audit(root, docs):
    start = time.perf_counter()
    manifest = rows(root / "manifest.csv")
    if len(manifest) != 128 or len({r["scene"] for r in manifest}) != 128:
        raise ValueError("Expected 128 distinct sequences. Finish generate_data.py before auditing.")
    splits, counts, samples = {}, {}, {}
    peaks, speeds = [], []
    negatives = 0
    for row in manifest:
        split, seed, name = row["split"], row["seed"], row["scene"]
        assert splits.setdefault(seed, split) == split, "sky leaked across splits"
        counts[split] = counts.get(split, 0) + 1
        frames = np.load(root / f"{name}.npy")
        assert frames.shape == (5, 256, 256) and frames.dtype == np.uint16
        labels = rows(root / f"{name}.csv")
        assert len(labels) == 5 * int(row["targets"])
        negatives += int(not labels)
        xy = np.array([[float(r["x"]), float(r["y"])] for r in labels])
        assert ((xy >= 0) & (xy < 256)).all()
        if labels:
            assert [int(r["frame"]) for r in labels] == list(range(5))
        if split == "train":
            samples.setdefault(row["case"], (frames, xy))
            if labels:
                peaks.extend(float(r["peak_e"]) for r in labels)
                speeds.extend(np.linalg.norm(np.diff(xy, axis=0), axis=1))
    figures = docs / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    (docs / "results").mkdir(exist_ok=True)
    fig, axes = plt.subplots(4, 6, figsize=(12, 8), layout="constrained")
    for i, case in enumerate(["clean", "faint", "fixed", "empty"]):
        frames, xy = samples[case]
        for j, ax in enumerate(axes[i]):
            t = (0, 2, 4)[j//2]
            ax.imshow(frames[t], cmap="gray", vmin=25, vmax=175)
            if j % 2 and len(xy):
                ax.add_patch(plt.Circle(xy[t], 9, fill=False, color="#40ffbc", lw=1.3))
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(case.capitalize(), fontsize=12)
            if i == 0:
                ax.set_title(f"{t} s · " + ("truth" if j % 2 else "raw"))
    fig.savefig(figures / "m1_sky.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
    for ax, values, unit, count in zip(axes, (peaks, speeds),
            ("Target peak (electrons)", "Displacement (pixels/frame)"), ("Frames", "Steps")):
        ax.hist(values, bins=20, color="#176780")
        ax.set(xlabel=unit, ylabel=count)
    fig.savefig(figures / "m1_stats.png", dpi=120)
    report = dict(sequences=counts, skies=len(splits), frames=len(manifest)*5,
                  empty_sequences=negatives, train_peak_range=[min(peaks), max(peaks)],
                  train_speed_range=[min(speeds), max(speeds)],
                  audit_seconds=round(time.perf_counter()-start, 3))
    output = json.dumps(report, indent=2)
    (docs / "results/m1.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/m1"))
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    args = parser.parse_args()
    audit(args.root, args.docs)
