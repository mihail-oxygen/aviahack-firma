# 1 Hz wind forecast: training and held-out results

## Task and protocol

This is a causal forecast of the measured wind-flow vector in the anemometer's sensor frame, not a classifier, geographical U/V forecast, or aircraft-position estimate. It predicts 1, 5, 10, and 30 seconds ahead from 60 consecutive 1 Hz observations. No anomaly labels were supplied, so no anomaly classifier was trained.

The source is Koji Ito's *Turbulence Dataset* ([Zenodo DOI 10.5281/zenodo.17988010](https://doi.org/10.5281/zenodo.17988010), CC BY 4.0), as imported by dataset commit `061c08786e950d2dbafaba9276f670399ed208a1`. The experiment verifies the published SHA-256 and size for every downloaded shard, and checks timestamp continuity against segment IDs. It does not interpolate across gaps or create windows that cross segment boundaries.

| Chronological split | Rows | Eligible 60 s history / 30 s target windows |
|---|---:|---:|
| Train | 11,799,980 | 10,437,664 |
| Embargo | 1,600 | — |
| Validation | 2,527,853 | 2,240,208 |
| Test | 2,528,254 | 2,127,640 |

Train-only feature normalization was used. A Ridge model predicts four vector deltas from 36 causal features; alpha was selected on validation from `0.01, 0.1, 1, 10, 100` (`100` selected). Persistence, EMA, and Kalman parameters were separately selected using validation. The final test partition was evaluated once after selection. The result is not a random split: test is later in time than train and validation.

Vector convention: `(-speed*cos(direction), -speed*sin(direction))`, matching the dataset's reported sensor-frame direction convention. These are not geographic wind components. Direction error is calculated only where the measured speed exceeds 0.1 m/s.

## Untouched test metrics

MAE/RMSE are in m/s. Component MAE/RMSE average the absolute/squared errors across both vector components. Speed MAE is the absolute error in vector magnitude; direction MAE is circular degrees. Each horizon has 2,127,640 examples.

| Horizon | Method | Vector-component MAE | Vector-component RMSE | Speed MAE | Direction MAE |
|---:|---|---:|---:|---:|---:|
| 1 s | Ridge | 0.1401 | 0.2913 | 0.1223 | **11.06°** |
| 1 s | Persistence | 0.1412 | 0.3046 | **0.1138** | 11.13° |
| 5 s | Ridge | 0.2451 | 0.4634 | 0.2442 | 19.96° |
| 5 s | Persistence | 0.2554 | 0.5140 | **0.2254** | **19.95°** |
| 10 s | Ridge | 0.2971 | 0.5343 | 0.3081 | 25.69° |
| 10 s | Persistence | 0.3171 | 0.6147 | **0.2830** | **25.41°** |
| 30 s | Ridge | 0.3706 | 0.6174 | 0.4004 | 37.50° |
| 30 s | Persistence | 0.4220 | 0.7523 | **0.3760** | **37.16°** |

| Method | Mean component MAE over four horizons |
|---|---:|
| Ridge | **0.2632 m/s** |
| EMA (`alpha=0.5`) | 0.2778 m/s |
| Kalman (`q=0.1`) | 0.2779 m/s |
| Persistence | 0.2839 m/s |

Ridge reduces mean vector-component MAE by 7.3% versus persistence. The gain grows from about 0.8% at 1 s to 12.2% at 30 s, and component RMSE is lower at all horizons. This does **not** make Ridge uniformly better: its speed MAE is 6.5–8.9% higher than persistence at every horizon, and its direction MAE is slightly worse at 5, 10, and 30 s. At 1 s persistence also has lower speed MAE. EMA and Kalman do not beat Ridge on the selected vector-component objective, though they are not consistently better or worse on every metric.

The model is therefore a modest improvement for the chosen vector-component loss, not an all-purpose detector or a demonstrated improvement to aircraft navigation. Select a method based on the actual downstream objective; this result alone does not justify replacing an existing controller.

## Runtime and memory

On the local Windows/Python environment, the complete train, validation-selection, and test-evaluation run took 144.3 seconds. Peak training RSS was not captured. A separate warm inference microbenchmark ran 5,000 calls per method on a preloaded 60-vector history:

| Method | Median per call | p95 per call |
|---|---:|---:|
| Ridge, including feature construction | 100.1 µs | 123.9 µs |
| Persistence | 2.7 µs | 3.1 µs |
| EMA (`alpha=0.5`) | 101.0 µs | 117.1 µs |
| Kalman (`q=0.1`) | 291.0 µs | 373.9 µs |

The inference process used 31.2 MiB RSS after loading NumPy and the model artifact (13.4 MiB above the process reading `psutil` before those imports). This is a desktop process measurement, not an embedded target or aircraft memory specification. Timing includes Python-call overhead and is environment-specific.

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
