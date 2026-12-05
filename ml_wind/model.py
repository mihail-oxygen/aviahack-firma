"""Hourly ERA5 U/V forecasting. No interpolation or access to future truth."""
from datetime import datetime
import numpy as np

LAGS = (0, 1, 2, 3, 6, 12, 24)
HORIZONS = (1, 3, 6)

def features(history, timestamp, latitude, longitude):
    history = np.asarray(history, dtype=float)
    if history.shape != (25, 2) or not np.isfinite(history).all():
        raise ValueError('Need 25 consecutive hourly U/V values, oldest first')
    stamp = datetime.fromisoformat(str(timestamp).replace('Z', '+00:00'))
    if stamp.tzinfo is None or stamp.utcoffset().total_seconds() != 0:
        raise ValueError('Timestamp must explicitly specify UTC')
    hour = stamp.hour*2*np.pi/24
    season = stamp.timetuple().tm_yday*2*np.pi/365.25
    return np.r_[*[history[-1-lag] for lag in LAGS], history[-1]-history[-2],
                 np.mean(history[-6:],axis=0), latitude, longitude,
                 np.sin(hour),np.cos(hour),np.sin(season),np.cos(season)]

def chronological_split(origin_year, target_year):
    if origin_year != target_year:
        return None
    return {2023: 'train', 2024: 'validation', 2025: 'test'}.get(origin_year)

class OfflineWindForecast:
    """Frozen hourly forecast for an adapter; latest fix/history supplied before outage."""
    def __init__(self, directory):
        from pathlib import Path
        import json
        self.root=Path(directory)
        self.meta=json.loads((self.root/'results.json').read_text(encoding='utf-8'))
        self.method=self.meta['selected_ml']
        if self.method=='ridge':
            import joblib
            self.model=joblib.load(self.root/'ridge.joblib')
        else:
            from catboost import CatBoostRegressor
            self.model=CatBoostRegressor().load_model(str(self.root/'catboost.cbm'))
    def predict(self, history, timestamp, latitude, longitude):
        x=features(history,timestamp,latitude,longitude)[None,:]
        return self.model.predict(x).reshape(3,2)
    def freeze(self, history, timestamp, latitude, longitude):
        prediction=self.predict(history,timestamp,latitude,longitude)
        latest=np.asarray(history)[-1].copy()
        def field(x_m,y_m,z_m,t_s):
            if not 0 <= t_s <= 21600:
                raise ValueError('Forecast valid only for elapsed time 0..6 hours')
            # Zero-order hold: this is an explicit adapter assumption, not hourly observations.
            index=0 if t_s < 10800 else 1 if t_s < 21600 else 2
            value=latest if t_s < 3600 else prediction[index]
            return np.r_[value,0.]
        return field
