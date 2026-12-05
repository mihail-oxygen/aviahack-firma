"""Fixed convex averaging of sensor-frame wind components; no online fitting."""
import json
from pathlib import Path
import numpy as np
from ml_wind.forecast import WindForecaster, ForecastPlan


def selected_weight():
    path=Path(__file__).with_name('averaging_artifacts')/'selection.json'
    return float(json.loads(path.read_text(encoding='utf-8'))['ridge_weight']) if path.exists() else .5


class AveragingWindForecaster:
    def __init__(self, ridge_weight=.5, models=None):
        if not np.isfinite(ridge_weight) or not 0 <= ridge_weight <= 1:
            raise ValueError('Ridge weight must be finite and within [0,1]')
        self.method='blend'
        self.ridge_weight=float(ridge_weight)
        self.models=models or {name:WindForecaster(name) for name in ('ridge','ema')}

    def predict(self, history):
        ridge=self.models['ridge'].predict(history)
        ema=self.models['ema'].predict(history)
        w=self.ridge_weight
        # Triangle bound for L2 validation residual scale. Do not assume
        # independent errors or invent a reduction of uncertainty by sqrt(2).
        return ForecastPlan(ridge.latest.copy(),w*ridge.vectors+(1-w)*ema.vectors,
                            w*ridge.sigma+(1-w)*ema.sigma)
