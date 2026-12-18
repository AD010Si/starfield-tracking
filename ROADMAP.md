# P7 roadmap · From pixels to orbit forecasts

The first experiment asks whether five frames reveal a satellite that looks like a star in one frame. Each milestone keeps the previous baseline available for comparison.

| Stage | Main question | Evidence | Compute |
|---|---|---|---|
| M1 ✓ | Can we trust our inputs? | Labelled contact sheet and data audit | CPU |
| M2 | Does motion improve detection? | Precision–recall curves on synthetic and real data | CPU and Kaggle |
| M3 | Which sightings belong together? | Track overlays and held-out forecasts | CPU |
| M4 | Can a known orbit explain a track? | Predicted sky path and angular errors | CPU |
| M5 | Can observations improve a forecast? | Multi-pass orbit fit and replay | CPU |

## M1 · Make a small sky we can check

1. Write `src/starfield/simulate.py` with NumPy. Start with five 256 × 256 frames, stationary stars, one moving Gaussian spot and a fixed seed. Save frame index, time in seconds, object ID and true pixel centre in CSV. Define (0, 0) at the top-left pixel centre.
2. Add photon and read noise, hot pixels, star drift, variable brightness and empty scenes one at a time. Include a fixed camera case where stars drift and the satellite barely moves.
3. Build `scripts/generate_data.py` and `scripts/eda.py`. Plot raw frames beside labelled copies, then chart brightness and displacement. Generate on demand and keep local samples below 100 MB.
4. Test repeatability, coordinate order, boundaries and empty labels. Split by sky scene before generating variations. Reserve unseen seeds for final evaluation.

Finish when a clean fixture follows its expected path, the tests pass and the contact sheet makes the hard cases visible. Pixel velocities here are illustrative. Physical motion enters in M4.

## M2 · Detect faint objects

Compare a single-frame local background threshold against star alignment, temporal median subtraction and matched filtering. Map peaks back to original pixels. Check where subtraction erases slow objects. If faint targets dominate the misses, try summing frames along candidate velocities before trying a small CNN.

Use [ESA spotGEO](https://zenodo.org/records/4432143) for real imagery. Its 6,400 five-frame sequences motivate M1's length. Inspect [the dataset description](https://kelvins.esa.int/spot-the-geo-satellites/dataset/) and label conventions on Kaggle first. Split labelled sequences as units. Export small results and permitted examples only.

Match predictions one-to-one within a predeclared pixel radius. Tune on validation data. Report precision, recall, false alarms per frame and centre error separately for each domain. Include empty scenes and missed examples.

## M3 · Link detections and predict the next frame

Start with nearest neighbours, then compare a constant-velocity Kalman filter with Hungarian assignment. Simulate longer sequences with crossings and missed frames. Compare both trackers on identical detections and on perfect labels to isolate detector errors.

Hide the last frames. Compare against persistence using pixel error by forecast horizon, reporting track coverage and ID switches alongside it. Save an overlay showing a failure and a success. Score identities only where labels support it.

## M4 · Connect pixels to a known orbit

Use a dated public two-line element set (TLE) with [Skyfield and SGP4](https://rhodesmill.org/skyfield/earth-satellites.html). Record the source, epoch, observer location, UTC timestamps and camera calibration. Generate a simulated pass, project it into pixels and recover sky directions from M3 tracks. Test pixel-to-sky round trips and check a reference position independently.

Compare a candidate catalogue path with measured directions. Include a wrong candidate and a no-match case. Plot angular residuals in arcseconds. Using identical elements for simulation and prediction checks geometry only. Repeat with older elements to study sensitivity. Keep uncalibrated real images in the detection benchmark.

## M5 · Fit and validate an orbit forecast

Generate multiple calibrated passes with known truth. Start with a perturbed state and fit a six-component orbital state to measured directions using numerical two-body propagation and least squares. Begin with matched synthetic dynamics. Then test against SGP4-generated observations to expose model mismatch. Keep the final pass hidden from fitting.

Compare the initial and fitted forecasts on that pass. Report angular error over time, simulated position error in kilometres and sensitivity to noise, starting guesses and number of passes. Show when different ranges explain a short track equally well. Mark ambiguous solutions explicitly.

Finish with a local replay, CPU timing, reproducible commands and a README results table. Keep real detection results separate from simulated orbit recovery.

## Working agreement

For each milestone, save the command, seed, data split, runtime and metrics with one figure and a short explanation of what failed. Update the README and tests before moving on. Defer GPU training until a measured failure justifies it.
