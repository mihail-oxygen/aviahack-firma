"""Causal second-scale forecasting in a declared sensor coordinate convention."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
HORIZONS=(30,60,120,240,400)
HISTORY=60

def sensor_vectors(speed,direction):
    # X points toward sensor nose; Y points toward increasing reported angle.
    # Negative sign converts direction of origin to flow. No geographic azimuth known.
    radians=np.deg2rad(direction)
    return np.column_stack((-np.asarray(speed)*np.cos(radians),-np.asarray(speed)*np.sin(radians)))

def features(history):
    h=np.asarray(history,dtype=float)
    if h.shape!=(HISTORY,2) or not np.isfinite(h).all():
        raise ValueError('Need 60 consecutive one-second sensor-frame vectors')
    return np.r_[*[h[-1-lag] for lag in (0,1,2,5,10,20,30,59)],
                 *[h[-n:].mean(axis=0) for n in (5,15,30,60)],
                 *[h[-n:].std(axis=0) for n in (5,15,30,60)],
                 (h[-1]-h[-6])/5,(h[-1]-h[0])/59]

def source_segments(root):
    manifest=json.loads((root/'data/raw/high_frequency_wind/manifest.json').read_text(encoding='utf-8'))
    result=[]
    for item in manifest['selected_raw_files']:
        path=root/item['local_file'];raw=path.read_bytes()
        restored=raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
        if item['sha256'] not in (hashlib.sha256(raw).hexdigest(),hashlib.sha256(restored).hexdigest()):
            raise ValueError('Source hash mismatch: '+str(path))
        frame=pd.read_csv(path)
        timestamps=pd.to_datetime(frame.ts)
        if timestamps.duplicated().any() or not timestamps.is_monotonic_increasing:
            raise ValueError('Unordered source')
        if not (frame.valid==1).all():raise ValueError('Invalid source samples')
        uv=sensor_vectors(frame.windspd.to_numpy(),frame.winddir.to_numpy())
        if not np.isfinite(uv).all():raise ValueError('Non-finite source')
        frame['sensor_x']=uv[:,0];frame['sensor_y']=uv[:,1]
        # Average vectors, never the angle: a 359/1 degree pair must not become 180.
        aggregate=frame.groupby(timestamps.dt.floor('s'))[['sensor_x','sensor_y']].mean()
        if not (aggregate.index.to_series().diff().dropna()==pd.Timedelta(seconds=1)).all():
            raise ValueError('Missing seconds: do not interpolate')
        result.append((path.stem,aggregate))
    result.sort(key=lambda pair:pair[1].index[0])
    return result

def examples(values):
    values=np.asarray(values)
    origins=np.arange(HISTORY-1,len(values)-max(HORIZONS))
    x=np.array([features(values[i-HISTORY+1:i+1]) for i in origins])
    y=np.array([values[i+np.array(HORIZONS)].ravel() for i in origins])
    histories=np.array([values[i-HISTORY+1:i+1] for i in origins])
    return x,y,histories,origins

def baseline(histories,method,param=None):
    states=[]
    for h in histories:
        state=h[-1].copy() if method=='persistence' else h[0].copy()
        variance=np.ones(2)*4
        if method=='ema':
            for obs in h[1:]:state+=param*(obs-state)
        elif method=='kalman':
            for obs in h[1:]:
                prior=variance+param;gain=prior/(prior+.25)
                state+=gain*(obs-state);variance=(1-gain)*prior
        states.append(np.tile(state,len(HORIZONS)))
    return np.asarray(states)

class SecondWindForecast:
    def __init__(self,directory,method=None):
        self.root=Path(directory)
        self.report=json.loads((self.root/'results.json').read_text(encoding='utf-8'))
        self.method=method or self.report['selected_ml']
        if self.method=='ridge':
            import joblib
            self.model=joblib.load(self.root/'ridge.joblib')
        elif self.method=='catboost':
            from catboost import CatBoostRegressor
            self.model=CatBoostRegressor().load_model(str(self.root/'catboost.cbm'))
        else:raise ValueError('Unknown ML method')
    def predict(self,history):
        h=np.asarray(history)
        delta=self.model.predict(features(h)[None,:]).reshape(len(HORIZONS),2)
        return delta+h[-1]
    def freeze(self,history):
        prediction=self.predict(history);latest=np.asarray(history)[-1].copy()
        def field(x,y,z,elapsed_s):
            if not 0<=elapsed_s<=max(HORIZONS):raise ValueError('Forecast expired')
            # Hold policy is explicit; no future observation required.
            index=np.searchsorted(HORIZONS,elapsed_s,side='right')-1
            vector=latest if index<0 else prediction[index]
            return np.r_[vector,0.]
        return field
