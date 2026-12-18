"""Create paired scenes and a manifest that includes negative examples."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from starfield.simulate import CASES, FIELDS, simulate


def generate(root, seed):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "manifest.csv").open("w", newline="") as f:
        manifest = csv.writer(f)
        manifest.writerow(("scene", "split", "seed", "case", "targets"))
        for i, split in enumerate(["train"]*10 + ["val"]*3 + ["test"]*3):
            for case in CASES:
                name = f"sky{i:02d}_{case}"
                frames, labels = simulate(seed+i, case)
                np.save(root / name, frames)
                with (root / f"{name}.csv").open("w", newline="") as out:
                    writer = csv.writer(out)
                    writer.writerow(FIELDS)
                    writer.writerows(labels)
                manifest.writerow((name, split, seed+i, case, int(bool(labels))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/m1"))
    parser.add_argument("--seed", type=int, default=700)
    args = parser.parse_args()
    generate(args.root, args.seed)
