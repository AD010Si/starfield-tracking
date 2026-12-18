# P7 · Star-field tracking

Can we spot a faint satellite among thousands of stars, follow it across frames and predict where it will appear next?

**M3 complete** · Tracking and forecasts evaluated on synthetic crossings.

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

## M2 · Finding moving points

What changes when we remove the stars before searching for satellites?

![Validation examples showing a clean detection and two misses](docs/figures/m2_examples.png)

Each row zooms in on a labelled target in frame three. The cyan circle marks ground truth. The orange cross marks a detection. The faint synthetic target and the real target leave visible responses below the selected threshold.

### Experiments

1. **Brightness** subtracts a blurred local background and finds peaks in a 5 × 5 neighbourhood. Bright stars generate many false alarms.
2. **Median** subtracts the five-frame temporal median at each pixel. A drifting star no longer occupies the same pixels across exposures.
3. **Aligned** clips isolated hot pixels, estimates star translations with FFT cross-correlation and subtracts the median in registered coordinates. It maps the residuals back to the sensor and masks uncertain borders.
4. **Matched** smooths those residuals with the simulator's Gaussian profile before mapping back. This combines evidence across neighbouring pixels.
5. **Stack** tests 225 integer velocities around each middle-frame peak and keeps the strongest five-frame path by mean clipped response. This exploratory follow-up assumes at most one target and motion within ±7 pixels per axis per frame. It is specific to M1.

### Held-out results

| Domain | Method | Precision | Recall | F1 | False alarms/frame | Mean error (px) |
|---|---|---:|---:|---:|---:|---:|
| Synthetic | Brightness | 0.0022 | 0.7524 | 0.0043 | 302.66 | 0.77 |
| Synthetic | Median | 0.0213 | 0.1429 | 0.0371 | 5.73 | 0.39 |
| Synthetic | Aligned | 0.7822 | 0.7524 | 0.7670 | 0.18 | 0.51 |
| Synthetic | Matched | 0.9278 | 0.8571 | 0.8911 | 0.058 | 0.41 |
| Synthetic | Stack | 0.7917 | 0.9048 | 0.8444 | 0.21 | 0.67 |
| spotGEO | Brightness | 0.0063 | 0.1143 | 0.0120 | 37.66 | 0.57 |
| spotGEO | Median | 0.0038 | 0.1048 | 0.0074 | 57.22 | 0.49 |
| spotGEO | Aligned | 0.0272 | 0.1048 | 0.0432 | 7.86 | 0.65 |
| spotGEO | Matched | 0.0307 | 0.0952 | 0.0464 | 6.32 | 0.64 |

Matched filtering missed all 15 faint synthetic targets. We tried stacking after seeing that result, so its comparison reuses the test scenes. It raised total hits from 90 to 95 and false positives from 7 to 25.

On real images the matched filter found only 10 of 105 labels. The sample is small and the synthetic Gaussian shape and translation model are assumptions. In validation sequence 1069 the estimated star shift reaches 156 vertical pixels, so border masking alone removes a substantial search area. A useful next experiment is to count excluded labels and compare partial-overlap registration on fresh sequences.

### Evaluation protocol

The synthetic test has 120 frames from three independent skies. For real data we take the first 20 complete training sequences in ZIP order, using the first ten for validation and the next ten for a local test (50 frames each). This is a convenience sample. No official challenge score is claimed.

Select a threshold per method and domain by maximum pooled validation F1 over 2 to 40 in increments of 0.25. Peak scores use median absolute deviation scaled by 1.4826 with a floor of one. Stack uses mean clipped intensity. Greedily assign peaks in descending score order to the nearest unused label within three pixels. Include empty frames in false alarm rates and only matches in mean centre error. All temporal methods use the entire five-frame batch.

![Validation precision and recall](docs/figures/m2_pr.png)

### Reproduce M2

With M1 generated, install the updated requirements and run from the repository root. The fetcher uses curl byte ranges and a sparse temporary file on Linux. The cache occupies about 30 MiB.

```bash
python scripts/fetch_spotgeo.py
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/eval_detection.py
python scripts/m2_examples.py
```

[Full metrics by case](docs/results/m2.json) · [Detection code](src/starfield/detect.py)

Real data and cropped, contrast-scaled example from [spotGEO dataset](https://doi.org/10.5281/zenodo.4432143) by Bo Chen, Daqi Liu, Tat-Jun Chin, Mark Rutten, Dawa Derksen, Marcus Märtens, Moritz von Looz, Gurvan Lecuyer and Dario Izzo, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The right panel adds filtering and annotations.

## M3 · Tracking through crossings

![Nearest neighbour swaps identities at crossings while Kalman keeps them. Neither recovers the faint third path with M2.](docs/figures/m3_tracks.png)

Follow a colour through the crossing. On the left it doubles back because the nearest detection belongs to the other target. On the right the predicted velocity carries the track through the crossing. The dashed path at the bottom shows a shared failure on M2 detections. The faint target never becomes a confirmed track in this example.

### How the comparison works

Each of 12 new skies (seeds 3000–3011) contains two bright objects crossing near frame 10 and a faint third object. One bright object disappears in frames 6 and 7, counting from zero. The simulator renders only the first 20 exposures and retains five future positions for scoring. The frozen M2 matched filter runs in four disjoint five-frame batches at threshold 13.75. Results within a batch use later exposures, so this is an offline experiment.

- **Nearest** greedily assigns the closest pair first and holds the last measured position during gaps.
- **Kalman** predicts x, y and both velocity components, assigns detections jointly with the Hungarian algorithm and updates the state from each measurement. The model assumes one time unit per frame, acceleration noise of 0.12 pixels/frame² and measurement noise of 0.6 pixels (standard deviations).
- Both use a nine-pixel gate, require three hits and retain tracks for two missed frames. Each receives the same detections. The perfect-input control supplies all true positions, including during the gap.

| Input | Tracker | Coverage | ID switches | Unmatched outputs | Forecasts |
|---|---|---:|---:|---:|---:|
| Perfect | Nearest | 90% | 24 | 0 | 36/36 |
| Perfect | Kalman | 90% | 0 | 0 | 36/36 |
| M2 | Nearest | 52.08% | 24 | 24 | 24/36 |
| M2 | Kalman | 60% | 0 | 0 | 24/36 |

Coverage counts confirmed outputs matched one-to-one within three pixels across all 720 visible or hidden target positions in the observed interval. The two confirmation frames cap coverage at 90%. An ID switch counts any change from the last matched ID for a target, including after a gap.

### Five hidden frames

Mean Euclidean error in pixels for the **same 24 targets** matched to M2 Kalman tracks in frame 19. Persistence freezes each filtered position at that frame.

| Forecast | +1 | +2 | +3 | +4 | +5 |
|---|---:|---:|---:|---:|---:|
| Persistence | 4.031 | 8.093 | 12.156 | 16.219 | 20.282 |
| Kalman | 0.245 | 0.298 | 0.354 | 0.411 | 0.470 |

The simulator uses constant velocity, which favours this filter. The error excludes 12 untracked targets. Real spotGEO identity tracking and physical orbit estimation remain untested.

### Reproduce M3

Run from the repository root using the M2 requirements and checked-in threshold file. Scenes are generated in memory.

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
python scripts/eval_tracking.py
```

[Tracker](src/starfield/tracking.py) · [Experiment](scripts/eval_tracking.py) · [Full results](docs/results/m3.json)
