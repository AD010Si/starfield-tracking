"""Paired trials with identical noisy centroids for both models."""
import json
from pathlib import Path
import time

from eval_fit import evaluate, setup, plt, np


def main():
    start = time.perf_counter()
    cpu = time.process_time()
    seconds, _, state, sites, truth = setup()
    rows = []
    for seed in range(5000, 5010):
        for model in ("two-body", "J2"):
            result = evaluate(seconds, state, sites, truth, seed=seed, j2=model == "J2")
            rows.append(dict(seed=seed, model=model, ambiguous=result["ambiguous"],
                             initial_km=result["initial"]["median_km"],
                             km=result["fit"]["median_km"],
                             arcsec=result["fit"]["median_arcsec"]))
            print(rows[-1], flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, key, label in zip(axes, ["km", "arcsec"], ["Position (km)", "Angle (arcsec)"]):
        values = np.array([r[key] for r in rows]).reshape(-1, 2)
        ax.plot([0, 1], values.T, "o-", color="#6293ae", alpha=.55)
        ax.plot([0, 1], np.median(values, axis=0), "o-", color="#a74c14", label="Median")
        ax.set(xticks=[0, 1], xticklabels=["Two-body", "J2"], ylabel=label, xlim=(-.2, 1.2))
        ax.legend()
    fig.suptitle("Held-out pass · each line pairs the same noise seed")
    fig.savefig("docs/figures/m5_gravity.png", dpi=140)
    Path("docs/results/m5_gravity.json").write_text(json.dumps(dict(
        rows=rows, cpu_s=time.process_time()-cpu, runtime_s=time.perf_counter()-start), indent=2)+"\n")


if __name__ == "__main__":
    main()
