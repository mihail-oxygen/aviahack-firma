# 1 Hz wind forecast: training and held-out results

Follow-up study: the same large 1 Hz source was later compared across 1/5/10/30/60/120/240/400-second horizons using Persistence, EMA, Kalman, matched-sample Ridge, and CatBoost. See [EXPANDED_HORIZON_RESULTS.md](EXPANDED_HORIZON_RESULTS.md); the original results below remain specific to the earlier 1/5/10/30-second Ridge experiment.

## Task and protocol

This is a causal forecast of the measured wind-flow vector in the anemometer's sensor frame, not a classifier, geographical U/V forecast, or aircraft-position estimate. It predicts 1, 5, 10, and 30 seconds ahead from 60 consecutive 1 Hz observations. No anomaly labels were supplied, so no anomaly classifier was trained.

The source is Koji Ito's *Turbulence Dataset* ([Zenodo DOI 10.5281/zenodo.17988010](https://doi.org/10.5281/zenodo.17988010), CC BY 4.0), as imported by dataset commit `061c08786e950d2dbafaba9276f670399ed208a1`. The experiment verifies the published SHA-256 and size for every downloaded shard, and checks timestamp continuity against segment IDs. It does not interpolate across gaps or create windows that cross segment boundaries.

| Chronological split | Rows | Eligible 60 s history / 30 s target windows |
|---|---:|---:|
| Train | 11,799,980 | 10,437,664 |
| Embargo | 1,600 | — |
| Validation | 2,527,853 | 2,240,208 |
| Test | 2,528,254 | 2,127,640 |

Train-only feature normalization was used. A Ridge model predicts four vector deltas from 36 causal features; alpha was selected on validation from `0.01, 0.1, 1, 10, 100` (`100` selected). Persistence, EMA, and Kalman parameters were separately selected using validation. The zero-vector "no forecast" baseline was also scored. The final test partition was evaluated once after selection. The result is not a random split: test is later in time than train and validation. Previous ML models are excluded from this comparison because they were trained on different data and targets.

Vector convention: `(-speed*cos(direction), -speed*sin(direction))`, matching the dataset's reported sensor-frame direction convention. These are not geographic wind components. Direction error is calculated only where the measured speed exceeds 0.1 m/s.

## Untouched test metrics

MAE/RMSE are in m/s. Component MAE/RMSE average the absolute/squared errors across both vector components. Speed MAE is the absolute error in vector magnitude; direction MAE is circular degrees, computed only when both measured and predicted speeds exceed 0.1 m/s. Each horizon has 2,127,640 forecast examples. A direction error is undefined for the zero-vector baseline.

| Horizon | Method | Component MAE | Component RMSE | Speed MAE | Direction MAE (deg) |
|---:|---|---:|---:|---:|---:|
| 1 s | Ridge (new) | **0.1401** | **0.2913** | 0.1223 | **10.887** |
| 1 s | No forecast (zero vector) | 0.5234 | 0.8094 | 0.8287 | — |
| 1 s | Persistence | 0.1412 | 0.3046 | **0.1138** | 11.029 |
| 1 s | EMA (`alpha=0.5`) | 0.1469 | 0.3070 | 0.1273 | 11.326 |
| 1 s | Kalman (`q=0.1`) | 0.1490 | 0.3101 | 0.1298 | 11.483 |
| 5 s | Ridge (new) | **0.2451** | **0.4634** | 0.2442 | 19.433 |
| 5 s | No forecast (zero vector) | 0.5234 | 0.8093 | 0.8287 | — |
| 5 s | Persistence | 0.2554 | 0.5140 | 0.2254 | 19.678 |
| 5 s | EMA (`alpha=0.5`) | 0.2477 | 0.4925 | **0.2240** | **19.180** |
| 5 s | Kalman (`q=0.1`) | 0.2476 | 0.4916 | 0.2244 | 19.204 |
| 10 s | Ridge (new) | **0.2971** | **0.5343** | 0.3081 | 24.870 |
| 10 s | No forecast (zero vector) | 0.5234 | 0.8094 | 0.8287 | — |
| 10 s | Persistence | 0.3171 | 0.6147 | 0.2830 | 25.048 |
| 10 s | EMA (`alpha=0.5`) | 0.3068 | 0.5886 | 0.2789 | 24.469 |
| 10 s | Kalman (`q=0.1`) | 0.3063 | 0.5867 | **0.2787** | **24.463** |
| 30 s | Ridge (new) | **0.3706** | **0.6174** | 0.4004 | 35.958 |
| 30 s | No forecast (zero vector) | 0.5232 | 0.8090 | 0.8284 | — |
| 30 s | Persistence | 0.4220 | 0.7523 | 0.3760 | 36.579 |
| 30 s | EMA (`alpha=0.5`) | 0.4097 | 0.7236 | 0.3693 | 35.992 |
| 30 s | Kalman (`q=0.1`) | 0.4086 | 0.7210 | **0.3686** | **35.957** |

| Method | Mean component MAE | Mean component RMSE | Mean speed MAE |
|---|---:|---:|---:|
| Ridge (new) | **0.2632** | **0.4766** | 0.2687 |
| No forecast (zero vector) | 0.5233 | 0.8093 | 0.8286 |
| Persistence | 0.2839 | 0.5464 | **0.2495** |
| EMA (`alpha=0.5`) | 0.2778 | 0.5279 | 0.2499 |
| Kalman (`q=0.1`) | 0.2779 | 0.5273 | 0.2504 |

Ridge is best on component MAE and RMSE at every horizon. Its mean component MAE is 5.25% below the best single mathematical baseline (EMA) and 7.3% below persistence; against the zero-vector baseline it is 49.7% lower. However, Ridge does not win speed MAE at any horizon: persistence is best at 1 s, EMA at 5 s, and Kalman at 10 and 30 s. Direction error is best for Ridge at 1 s, best for EMA at 5 s, and best for Kalman at 10 and 30 s (the 30 s difference is negligible). Thus the new model improves vector-component forecasts, but is not a universal winner.

This is a same-target comparison of wind-vector forecasters. The simulator's `autopilot` is a flight-control policy, measured by route/navigation error rather than wind-vector forecast error, so it cannot be ranked fairly in this table without integrating the new model and running the flight experiment. Likewise, previous ML models are excluded as requested and are not directly comparable because they use different datasets and targets.

## Runtime and memory

On the local Windows/Python environment, the complete train, validation-selection, and test-evaluation run took 90.1 seconds. Peak training RSS was not captured. A separate warm inference microbenchmark ran 5,000 calls per method on a preloaded 60-vector history:

| Method | Median per call | p95 per call |
|---|---:|---:|
| Ridge, including feature construction | 102.6 µs | 118.6 µs |
| No forecast | 0.4 µs | 0.4 µs |
| Persistence | 2.8 µs | 3.0 µs |
| EMA (`alpha=0.5`) | 107.7 µs | 130.2 µs |
| Kalman (`q=0.1`) | 297.0 µs | 354.6 µs |

The inference process used 31.3 MiB RSS after loading NumPy and the model artifact (13.7 MiB above the process reading `psutil` before those imports). This is a desktop process measurement, not an embedded target or aircraft memory specification. Timing includes Python-call overhead and is environment-specific.

## Scope and limitations

- The dataset describes one sonic anemometer in its sensor coordinate frame. Geographic location, installation orientation, and correspondence to a particular aircraft or route are not established.
- Audits of the source reported long gaps, conflicting duplicate timestamps, and 16 values at or above 30 m/s whose validity could not be determined. This model consumes the published processed split; it does not prove those measurements are physically valid.
- The chronologically later test reduces direct time leakage, but it is still from the same source series and does not establish transfer to another location, sensor, season, or aircraft.
- A forecast horizon of 30 seconds does not provide trustworthy estimates beyond 30 seconds. Direction is ill-defined at very low speed, hence its explicit speed threshold.
- No anomaly labels, aircraft telemetry, navigation-loss trials, or real flight validation were available. The model was not integrated into a flight controller and must remain a software research result.

## Reproduction and artifacts

The large processed split is external to this ML branch and is deliberately not committed. Place the published, hash-verified `high_frequency_wind_1hz` split at `data/external/high_frequency_wind_1hz`. From the repository root, with the ML dependencies installed:

```powershell
python -B -m ml_wind.long_train
python -B -m unittest -q test_long_wind.py test_second_wind.py
```

The run writes `ml_wind/long_artifacts/ridge.npz`, `results.json`, and `test_metrics.csv`. JSON contains the full validation candidate metrics and held-out test metrics, plus source commit, split manifest hash, split bounds, selected parameters, and elapsed time. CSV is the flat held-out comparison table. The trained model is loaded with `LongSeriesWindForecast` from `ml_wind.long_model`; inference requires exactly 60 consecutive sensor-frame vector observations.
