"""One causal interface for the frozen 1 Hz mathematical and ML models.

Inputs and outputs use the sensor frame. No geographic orientation is inferred.
Only predict() builds features; importing this module does not import CatBoost.
"""
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from ml_wind.long_model import HISTORY, FEATURE_COUNT, features

HORIZONS = (1, 5, 10, 30, 60, 120, 240, 400)
METHODS = ('persistence', 'ema', 'kalman', 'ridge', 'catboost')
ARTIFACTS = Path(__file__).with_name('long_horizon_artifacts')


def simulation_profile(profile=None, environ=None):
    """Explicit/app profile > profile environment > legacy mode > Ridge default.

    Map ENU is treated as the sensor frame in this synthetic demonstration.
    This is an assumption, not recovered orientation of the source sensor.
    """
    import os
    environ = os.environ if environ is None else environ
    selected = profile or environ.get('AVIAHACK_FORECAST_PROFILE')
    if not selected:
        legacy = environ.get('AVIAHACK_CONTROL_MODE')
        if legacy:
            if legacy not in ('legacy', 'autopilot', 'persistence', 'ema', 'kalman'):
                raise ValueError(f'Unknown AVIAHACK_CONTROL_MODE: {legacy}')
            return f'archive:{legacy}', dict(control_mode=legacy)
        selected = 'ridge'
    if selected in ('auto', 'shadow'):
        from ml_wind.online import OnlineSimulationAdapter, selected_margin
        return selected, dict(control_mode='persistence', wind_predictor=OnlineSimulationAdapter(
            shadow=selected=='shadow',margin=selected_margin()))
    if selected=='blend':
        from ml_wind.averaging import AveragingWindForecaster,selected_weight
        return selected,dict(control_mode='persistence',wind_predictor=SimulationForecastAdapter(
            AveragingWindForecaster(selected_weight()),rotation_deg=0.))
    if selected not in ('ridge', 'ema'):
        raise ValueError('Forecast profile must be ridge, ema, auto, shadow or blend')
    adapter = SimulationForecastAdapter(WindForecaster(selected), rotation_deg=0.)
    return selected, dict(control_mode='persistence', wind_predictor=adapter)


def validation_choice(report):
    candidates = report['validation_selection']['candidate_metrics']
    selected = report['validation_selection']['selected_models']
    keys = {'ridge': f"ridge_matched_alpha_{selected['ridge_matched']['parameter']:g}",
            'catboost': f"catboost_depth_{selected['catboost']['parameter']}"}
    scores = {name: float(np.mean([
        candidates[key]['all'][str(h)]['vector_component_mae_mps'] for h in HORIZONS]))
        for name, key in keys.items()}
    return min(scores, key=lambda name: (scores[name], name != 'ridge')), scores


@dataclass(frozen=True)
class ForecastPlan:
    latest: np.ndarray
    vectors: np.ndarray
    sigma: np.ndarray

    def at(self, horizon):
        """Linear interpolation of predictions, never of observed targets."""
        if not np.isfinite(horizon) or not 0 <= horizon <= max(HORIZONS):
            raise ValueError('Forecast horizon must be within 0..400 seconds')
        knots = (0,) + HORIZONS
        values = np.vstack((self.latest, self.vectors))
        vector = np.array([np.interp(horizon, knots, values[:, j]) for j in range(2)])
        sigma = float(np.interp(horizon, knots, np.r_[0., self.sigma]))
        return vector, sigma


class WindForecaster:
    def __init__(self, method='selected', directory=ARTIFACTS):
        root = Path(directory)
        report = json.loads((root/'results.json').read_text(encoding='utf-8'))
        self.method = validation_choice(report)[0] if method == 'selected' else method
        if self.method not in METHODS:
            raise ValueError(f'Unknown method: {self.method}')
        selected = report['validation_selection']['selected_models']
        self.model = None
        if self.method == 'ridge':
            with np.load(root/selected['ridge_matched']['file'], allow_pickle=False) as artifact:
                self.mean = artifact['feature_mean'].copy()
                self.scale = artifact['feature_scale'].copy()
                self.weights = artifact['weights'].copy()
                if tuple(artifact['horizons']) != HORIZONS:
                    raise ValueError('Incompatible horizons')
            if (self.weights.shape != (FEATURE_COUNT+1, 2*len(HORIZONS)) or
                    self.mean.shape != (FEATURE_COUNT,) or self.scale.shape != (FEATURE_COUNT,) or
                    not np.isfinite(self.weights).all() or not np.isfinite(self.mean).all() or
                    not np.isfinite(self.scale).all() or np.any(self.scale <= 0)):
                raise ValueError('Incompatible Ridge feature schema')
            key = f"ridge_matched_alpha_{selected['ridge_matched']['parameter']:g}"
        elif self.method == 'catboost':
            from catboost import CatBoostRegressor
            self.model = CatBoostRegressor()
            self.model.load_model(str(root/selected['catboost']['file']))
            key = f"catboost_depth_{selected['catboost']['parameter']}"
        elif self.method == 'ema':
            self.parameter = float(selected['ema']['parameter'])
            key = f'ema_alpha_{self.parameter:g}'
        elif self.method == 'kalman':
            self.parameter = float(selected['kalman']['parameter'])
            key = f'kalman_q_{self.parameter:g}'
        else:
            key = 'persistence'
        metrics = report['validation_selection']['candidate_metrics'][key]['all']
        # Validation residual RMSE, NOT a Gaussian confidence bound or real IMU spec.
        self.sigma = np.array([metrics[str(h)]['vector_component_rmse_mps'] for h in HORIZONS])

    def predict_batch(self, x, latest, histories=None):
        """Batched scoring. Histories have shape (N,60,2) for math methods."""
        latest = np.asarray(latest, dtype=float)
        if self.method == 'ridge':
            design = np.column_stack((np.ones(len(x)), (x-self.mean)/self.scale))
            return latest[:, None, :] + (design@self.weights).reshape(-1, len(HORIZONS), 2)
        if self.method == 'catboost':
            delta = np.asarray(self.model.predict(x, thread_count=1))
            return latest[:, None, :] + delta.reshape(-1, len(HORIZONS), 2)
        state = latest.copy()
        if self.method != 'persistence':
            state = np.array(histories[:, 0], dtype=float, copy=True)
            variance = np.full_like(state, 4.)
            for offset in range(1, HISTORY):
                if self.method == 'ema':
                    gain = self.parameter
                else:
                    prior = variance+self.parameter
                    gain = prior/(prior+.25)
                    variance = (1-gain)*prior
                state += gain*(histories[:, offset]-state)
        return np.broadcast_to(state[:, None, :], (len(latest), len(HORIZONS), 2)).copy()

    def predict(self, history):
        values = np.asarray(history, dtype=float)
        if values.shape != (HISTORY, 2) or not np.isfinite(values).all():
            raise ValueError('Need 60 finite consecutive sensor-frame wind vectors')
        # Mathematical methods do not need ML feature construction.
        x = features(values)[None, :] if self.method in ('ridge', 'catboost') else np.empty((1, 0))
        predicted = self.predict_batch(x, values[-1:], values[None, :, :])[0]
        return ForecastPlan(values[-1].copy(), predicted.copy(), self.sigma.copy())


class SimulationForecastAdapter:
    """Optional simulator hook, fed exclusively delivered GNSS telemetry.

    Rotation is an explicit synthetic sensor-to-map scenario, not metadata.
    A plan is frozen once per upload. No observations enter it while offline.
    """
    def __init__(self, forecaster, rotation_deg=0., history=(), timestamps=()):
        self.forecaster = forecaster
        angle = np.deg2rad(rotation_deg)
        self.rotation = np.array([[np.cos(angle), -np.sin(angle)],
                                  [np.sin(angle), np.cos(angle)]])
        self.samples = deque(maxlen=HISTORY)
        self.times = deque(maxlen=HISTORY)
        for stamp, value in zip(timestamps, history):
            self.observe(stamp, np.asarray(value)@self.rotation.T)
        self.plan = None
        self.issued_at = None
        self.initial_samples = [value.copy() for value in self.samples]
        self.initial_times = list(self.times)

    def reset(self):
        self.samples = deque((value.copy() for value in self.initial_samples), maxlen=HISTORY)
        self.times = deque(self.initial_times, maxlen=HISTORY)
        self.plan = None
        self.issued_at = None

    def observe(self, timestamp, map_wind):
        if self.times and timestamp <= self.times[-1]:
            return
        if self.times and not .95 <= timestamp-self.times[-1] <= 1.05:
            self.samples.clear()
            self.times.clear()
        self.times.append(float(timestamp))
        self.samples.append(np.asarray(map_wind, dtype=float)@self.rotation)

    def prepare(self):
        if len(self.samples) != HISTORY:
            self.plan = None
            return
        self.plan = self.forecaster.predict(np.asarray(self.samples))
        self.issued_at = self.times[-1]

    def at(self, timestamp, normal):
        if self.plan is None:
            latest = self.samples[-1] if self.samples else np.zeros(2)
            vector, sigma = latest, 10.  # declared unavailable-history fallback
        else:
            age = max(0., timestamp-self.issued_at)
            vector, sigma = self.plan.at(min(age, 400.))
            # Beyond the trained range hold the last forecast with inflated
            # uncertainty. This is a fallback, not an ML forecast at >400 s.
            sigma += max(0., age-400.)*.1
        return float(np.dot(vector@self.rotation.T, normal[:2])), sigma
