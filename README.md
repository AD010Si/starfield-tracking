# P7 · Star-field tracking

Can we spot a faint satellite among thousands of stars, follow it across frames and predict where it will appear next?

**M1 complete** · 640 synthetic frames generated and audited. Next up is [M2 detection](ROADMAP.md#m2--detect-faint-objects).

The planned demo will replay a calibrated simulated observation. It will overlay detections, linked tracks and a forecast made before revealing the last frames. A separate gallery will show how the detector performs on real telescope images.

## Layout

- `src/starfield/` holds reusable Python modules. Small command-line scripts in `scripts/` run experiments from the repository root.
- `tests/` checks each stage on tiny fixtures. `pytest.ini` adds the source directory to the import path.
- `notebooks/` holds Kaggle runs that use the same modules.
- `data/`, `models/`, `runs/` and `outputs/` stay local. Keep selected plots in `docs/figures/` and small metrics files in `docs/results/`.

See the [roadmap](ROADMAP.md) for experiments, data sources and completion checks.

## M1 · A controlled night sky

![Raw frames beside ground truth for four cases](docs/figures/m1_sky.png)

Read each pair left to right. The green circle marks the satellite in the second copy. Compare the clean and fixed rows over four seconds. In the fixed row the satellite moves just 0.6 pixels while the stars shift about 6.3 pixels. A detector that simply looks for changes will pick up many stars. The empty row lets us measure how often that happens without a satellite present.

### How the simulator works

1. Draw 1,100 stars in a padded sky around a 256 × 256 sensor. Each light source adds a Gaussian spot. At distance r pixels from its centre the signal is `peak × exp(−r² / (2σ²))`, with σ = 1.15 pixels. The target uses the same shape as a star.
2. Move the target by a constant velocity each second. A shared seed keeps the background and initial target position identical across variants.
3. Starting with **clean**, add **photon** noise (Poisson sampling), **read** noise (Gaussian with standard deviation 3 electrons), **hot** pixels (12 persistent defects) and **drift** of the star field (+1.5, −0.5 pixels per frame). Three branches from drift vary the target alone. **Faint** changes its brightness, **fixed** slows it to 0.15 pixels per frame and **empty** removes it.

### Reproduce locally

Run from the repository root with NumPy and Matplotlib installed from requirements.txt.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/generate_data.py --seed 700
python scripts/eda.py
```

Generation took 45 seconds locally and used 82 MiB. The 16 independent skies yield 80 training, 24 validation and 24 test sequences. Each split has eight variants per sky. Test seeds 713–715 are reserved for final scoring. Only training scenes appear in the plots.

In `data/m1/`, each manifest entry identifies a uint16 NumPy array indexed by [frame, y, x] and a matching CSV with zero-based frame, seconds, object ID, x, y and expected peak above background in electrons. The top-left pixel centre is (0, 0). The 16 negative sequences have header-only CSVs.

![Training brightness and displacement](docs/figures/m1_stats.png)

[Audit results](docs/results/m1.json) · The distributions reflect repeated variants of ten training skies. This small dataset tests software and controlled changes. It cannot establish real telescope performance. Motion is in pixels and has no orbital calibration yet.
