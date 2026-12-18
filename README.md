# P7 · Star-field tracking

Can we spot a faint satellite among thousands of stars, follow it across frames and predict where it will appear next?

**M5 complete** · [Image-to-orbit replay and J2 benchmark](#m5--image-to-orbit-replay) · [Two-body baseline](#m5--multi-pass-orbit-refinement)

Run `.venv/bin/python scripts/build_demo.py` and open `outputs/replay.html` locally. See M2 for real telescope crops and M3 for tracking overlays.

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

## M4 · Matching a track to a known orbit

![Projected and tracked ISS path on the sensor and angular errors by catalogue entry](docs/figures/m4_pass.png)

Can a measured pixel track be explained by a known orbit? This experiment uses a historical ISS pass over New Delhi on 3 July 2018, from 22:15:08.0 to 22:15:27.5 UTC. The observer is at 28.6139° N, 77.209° E and 216 m elevation. The simulated pass reaches 22.72° above the horizon.

1. Propagate the July ISS two-line element set (TLE) with [Skyfield and SGP4](https://rhodesmill.org/skyfield/earth-satellites.html). Subtract the observer position to obtain geometric sky directions.
2. Project onto a 256 × 256 inertially fixed pinhole camera aimed at the predicted direction at 22:15:18 UTC. Focal length is 1,200 pixels and the optical centre is (127.5, 127.5). Add independent Gaussian centroid errors with 0.35 pixel standard deviation per axis using seed 4000.
3. Feed these positions to the M3 Kalman tracker at 2 Hz. Convert the 38 confirmed positions back to unit directions. For each candidate, measure angular separation at the same timestamps.
4. Accept the candidate with the smallest median separation if it is within 300 arcseconds, about 1.75 pixels near the optical centre. This gate is illustrative.

| Candidate | TLE epoch (UTC) | Median separation |
|---|---|---:|
| ISS | 2018-07-03 19:25:57 | 52.02 arcsec |
| ISS, stale elements | 2018-05-15 14:50:34 | 75.36° |
| FLOCK 2E-1 | 2018-05-15 09:17:09 | 155.57° |

Removing the July entry returned **no match**. The May elements are about 49 days old, an extreme stress test. The wrong satellite also uses stale elements. These are easy negatives. The same July elements generate and score the simulated pass, so the residual tests camera geometry and tracking. It does not establish real satellite identification accuracy. This stage bypasses M2 and assumes calibrated centroids.

As a separate propagation check, the geocentric ISS position at 2018-07-04 00:00:00 TDB differed by **1.51 m** from the JPL Horizons vector archived in [Skyfield's satellite tests](https://github.com/skyfielders/python-skyfield/blob/1.55/skyfield/tests/test_earth_satellites.py). The older TLEs come from [Skyfield's parser fixtures](https://github.com/skyfielders/python-skyfield/blob/1.55/skyfield/tests/test_io_parsing.py).

### Reproduce M4

From the project root, install requirements in a virtual environment. The experiment runs offline after installation.

```bash
uv venv .venv
uv pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/eval_orbit.py
```

[Projection and orbit code](src/starfield/orbit.py) · [Experiment](scripts/eval_orbit.py) · [Calibration, timestamps and results](docs/results/m4.json)

## M5 · Multi-pass orbit refinement

Can two short sky tracks improve a forecast six hours later? The baseline fits a nearby orbital state to simulated directions from New Delhi. It assumes the object is already identified. M2 detections and M3 tracks are evaluated separately.

![Angular errors on the third pass for matched and mismatched dynamics](docs/figures/m5_forecast.png)

### Protocol

Start with the July ISS state from M4 on 2018-07-03 at 20:38:46 UTC. Use 21 samples at one-second intervals per pass. The second begins at 22:15:08 UTC. Hold out the entire third window starting at 04:47:41 UTC on July 4. Observation times follow the SGP4 passes and stay fixed in the two-body control.

Each simulated camera uses the M4 calibration, centred on the middle ray of its window. Seed 5000 adds independent centroid noise of 0.35 pixels per axis. The fitter receives unit directions and observer positions. Range and final-pass labels stay outside the optimizer.

Perturb the initial position by (2, −3, 1) km and velocity by (2, −1, 1) m/s. Integrate Newtonian central gravity with DOP853 and fit all six components by nonlinear least squares on unit-vector differences. Allow ±50 km and ±50 m/s per component around the initial guess. Flag single-pass fits, failed convergence and boundary solutions as ambiguous. This flag is a diagnostic heuristic.

### Held-out median errors

| Scenario | Initial km | Fitted km | Fitted arcsec | Ambiguous |
|---|---:|---:|---:|---|
| Two-body, two passes | 405.42 | 11.65 | 1,239 | No |
| First five samples | 405.42 | 315.44 | 50,520 | Yes |
| One full pass | 405.42 | 3,138.90 | 240,055 | Yes |
| Two passes, 1 px noise | 405.42 | 33.34 | 3,513 | No |
| Two passes, offset multiplied by −2 | 811.76 | 11.65 | 1,239 | No |
| SGP4 truth, two-body fit | 602.89 | 169.60 | 10,792 | Yes |

The first five samples admit similar angular fits from different starting guesses. Changing the offset multiplier from 1 to −2 moved the estimated initial range from 1,024.84 to 1,024.61 km. Training residuals were 53.5 and 53.7 arcseconds, yet held-out errors were 315 and 472 km. Both solutions hit bounds. Even the full single pass made the forecast worse. The two-pass SGP4 case also hit a bound, so model mismatch deserves further testing. These are single-seed simulations.

### Run and replay

From the repository root with the project virtual environment installed, run the following commands. The saved results can be replayed without refitting.

```bash
uv pip install -r requirements.txt
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/eval_fit.py
.venv/bin/python scripts/replay_fit.py
```

Open the localhost URL printed by the replay, select a scenario and press Play or drag the time slider. Stop the server with Ctrl+C. All seven experiments used about 6.6 CPU seconds locally.

[Solver](src/starfield/fit.py) · [Benchmark](scripts/eval_fit.py) · [Per-second errors and fitted states](docs/results/m5.json)

## M5 · Image-to-orbit replay

![Replay showing the forecast and reference on the last simulated frame](docs/figures/m5_replay.png)

The [demo builder](scripts/build_demo.py) renders two 20-frame passes against synthetic star fields. M2 filters groups of five exposures using the frozen threshold of 13.75. M3 links detections with a 12-pixel gate because inter-frame motion reaches 9.6 pixels. Only confirmed, measurement-updated positions from the most established active track enter the fit. The first two frames of each pass establish the track.

M4 converts 36 filtered positions to directions. M5 fits a J2 trajectory and predicts the third pass before generating its images. The 21 withheld frames give a median position error of **11.57 km** and an angular error of **1,234 arcseconds**. The orbit and camera pointing used to render the reference are known in simulation. The white reference circle is for scoring and display only. The initial guess is a perturbation of the true state. These are controlled tests of refinement with known calibration and a bright target.

### Does J2 improve the forecast?

J2 accounts for Earth's equatorial bulge. We use the [standard acceleration formula](https://github.com/poliastro/poliastro/blob/main/src/poliastro/core/perturbations.py) with the WGS84 radius and J2 from sgp4, retaining the baseline gravitational parameter. We approximate Earth's rotation axis by inertial +Z. Drag and higher harmonics remain unmodelled.

![Paired model comparisons](docs/figures/m5_gravity.png)

This separate experiment uses synthetic centroids with 0.35 pixel noise, matching the original M5 protocol. Each pair uses identical observations, timestamps, SGP4 truth and initial state. For each seed we take the median over the third pass, then summarize the ten seeds (5000–5009).

| Fit model | Median position error | Range across seeds | Median angular error | Flagged fits |
|---|---:|---:|---:|---:|
| Two-body | 168.19 km | 165.24–171.84 km | 10,863 arcsec | 10/10 |
| J2 | 4.68 km | 0.97–18.56 km | 665 arcsec | 0/10 |

J2 reduced position error for every pair. The spread reflects measurement noise for a single satellite and geometry. Different orbits, observing sites and real observations remain untested. The comparison took 37.3 CPU seconds locally.

### Reproduce the final experiments

From the project root with the M5 environment installed, run the following commands.

```bash
.venv/bin/python scripts/compare_gravity.py
.venv/bin/python scripts/build_demo.py
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

Open `outputs/replay.html` in a browser. The file includes the images and runs offline. Use the pass buttons, Play, the frame slider and the reference checkbox. The earlier WebAgg replay remains available for the seven baseline scenarios.

[Paired trials](docs/results/m5_gravity.json) · [Image-based fit](docs/results/m5_demo.json) · [Replay interface](scripts/demo.html)
