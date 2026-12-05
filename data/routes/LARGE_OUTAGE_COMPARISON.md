# Large overlapping communication/GNSS outages

## Test design

This is an extension of the baseline paired flight test, not a new flight model. It uses the same two 9 km routes, two wind phases (0/120 s), archived ERA5 scenario, truth-only smooth wind-speed profile, sensor noise, seed, controller settings, and four control modes (`autopilot`, `persistence`, `ema`, `kalman`). It adds 32 flights: two larger cellular no-link widths (5,000 and 6,500 m) × two routes × two wind phases × four modes. The original 1,500/3,500 m data remains unchanged in `forecast_comparison.csv`.

The cellular no-link interval is defined along the simulator's eastward X coordinate. The GNSS callback uses the same baseline limits and is 200 m shorter. At 6,500 m, both outages extend beyond the end of the planned route, so the signals do not recover during the simulated flight. These are overlapping cellular/GNSS gaps, not a cellular-only test or a two-dimensional radio-propagation model.

The new 1 Hz Ridge model is deliberately not included. It predicts wind in one anemometer's sensor frame, while this simulator requires a route-local ENU wind vector. Sensor location and orientation needed for a valid transformation are not available. Its maximum trained horizon is also 30 seconds, while these large outages last several minutes.

## Results by outage width

`MAE`/`RMSE` are based on second-by-second absolute cross-track error. `Mean max` averages the per-flight maximum absolute cross-track error. `Nav MAE` and `Nav max` use only GNSS-outage samples and compare estimated to simulated true horizontal position.

| Cellular no-link width | Method | Cross-track MAE (m) | RMSE (m) | Mean max (m) | Endpoint error (m) | Nav MAE (m) | Nav max (m) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5,000 m | autopilot | 92.22 | 137.93 | 299.02 | 199.97 | 226.58 | 687.46 |
| 5,000 m | persistence | **91.92** | **136.48** | **289.07** | **197.81** | **226.39** | **676.86** |
| 5,000 m | EMA | 94.06 | 139.65 | 295.08 | 204.04 | 227.87 | 679.30 |
| 5,000 m | Kalman | 94.13 | 139.75 | 295.31 | 204.20 | 227.92 | 679.22 |
| 6,500 m | autopilot | 108.34 | 170.74 | 439.72 | 440.53 | 357.59 | 1,003.53 |
| 6,500 m | persistence | **107.59** | **167.39** | **427.87** | **428.61** | **354.45** | **986.94** |
| 6,500 m | EMA | 109.75 | 170.58 | 434.55 | 435.30 | 356.15 | 989.90 |
| 6,500 m | Kalman | 109.81 | 170.65 | 434.63 | 435.38 | 356.16 | 989.74 |

Across all eight large-gap route/phase scenarios:

| Method | Cross-track MAE (m) | RMSE (m) | Mean max (m) | Endpoint error (m) | Nav MAE (m) | Nav max (m) |
|---|---:|---:|---:|---:|---:|---:|
| autopilot | 100.28 | 154.34 | 369.37 | 320.25 | 292.09 | 845.49 |
| persistence | **99.75** | **151.94** | **358.47** | **313.21** | **290.42** | **831.90** |
| EMA | 101.91 | 155.11 | 364.81 | 319.67 | 292.01 | 834.60 |
| Kalman | 101.97 | 155.20 | 364.97 | 319.79 | 292.04 | 834.48 |

Relative to the 3,500 m baseline, paired mean cross-track MAE rises by 29–33 m at 5,000 m and 45–49 m at 6,500 m, depending on method. The average selected mode is `persistence`, but its MAE advantage over autopilot is only 0.53 m (about 0.5%). Autopilot has lower route MAE in five of the eight individual large-gap route/phase cases; Kalman wins two, both straight-route zero-phase cases, and persistence wins one. In those two straight-route zero-phase cases persistence also beats autopilot by about 11–12 m, though Kalman is slightly better still. No method is consistently best across route and wind phase.

At 6,500 m, mean endpoint errors are 429–441 m and mean GNSS-outage navigation maxima are 987–1,004 m. GNSS does not return before the planned route ends in this setup. The simulator stops at the planned along-track length and this experiment does not require the aircraft to reach the endpoint tolerance; therefore endpoint error is a failure indicator, not a verified arrival.

## Provisional strategy

If selecting strictly by average cross-track MAE in these 32 added flights, `persistence` is the most promising existing forecast mode. The margin over `autopilot` is small, however, and the per-scenario winners vary. For a robustness-first baseline, retain autopilot as a challenger rather than replacing it based on the small average gain. EMA and Kalman are not attractive in this test: neither improves the aggregate route or navigation errors over persistence.

This does not validate the proposed math-plus-ML hybrid. A candidate hybrid would need a defensible sensor-frame-to-ENU mapping, a forecast valid for the outage duration, and a predeclared switching/combination rule. The current 1 Hz model cannot be used to claim a benefit in this flight simulation.

## Resources and reproduction

Mean per-flight wall-clock compute time under `tracemalloc` was 17.85 s (autopilot), 15.65 s (persistence), 17.40 s (EMA), and 18.63 s (Kalman). Mean `tracemalloc` peaks were 56.8, 77.2, 74.2, and 74.0 KiB respectively. These include Python allocation tracing and are neither real-time guarantees nor total-process RSS.

Run from the repository root with the simulation dependencies installed:

```powershell
python -B -m scripts.compare_large_outages
```

The script saves resumable progress to `.large_outage_comparison_progress.json` and writes `large_outage_comparison.csv` and `large_outage_comparison.json`; it does not overwrite the baseline results.
