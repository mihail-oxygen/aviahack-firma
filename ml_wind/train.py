"""CPU experiment: train 2023 / validation 2024 / untouched test 2025."""
import hashlib,json,time,threading,platform
from pathlib import Path
import numpy as np
import pandas as pd
import psutil,joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor
from ml_wind.model import features,HORIZONS,chronological_split
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'ml_wind/artifacts'

def score(y,p):
    e=p-y
    return {'mae':float(np.abs(e).mean()),'rmse':float(np.sqrt((e*e).mean())),
            'by_horizon':{str(h):{'mae':float(np.abs(e[:,i*2:i*2+2]).mean()),'rmse':float(np.sqrt((e[:,i*2:i*2+2]**2).mean()))} for i,h in enumerate(HORIZONS)}}

def main():
    OUT.mkdir(exist_ok=True)
    source=ROOT/'data/processed/wind_dataset.csv.gz'
    df=pd.read_csv(source)
    sets={k:[[],[],[],[],[]] for k in ('train','validation','test')}
    for key,g in df.groupby(['source_latitude','source_longitude']):
        g=g.drop_duplicates('timestamp_utc').sort_values('timestamp_utc')
        times=pd.to_datetime(g.timestamp_utc,utc=True)
        if not (times.diff().dropna()==pd.Timedelta(hours=1)).all():raise ValueError('Non-hourly data')
        uv=g[['u_100m','v_100m']].to_numpy()
        for i in range(24,len(g)-6):
            origin=times.iloc[i]; end=times.iloc[i+6]
            split=chronological_split(origin.year,end.year)
            if split is None:continue
            hist=uv[i-24:i+1]
            ema=hist[0].copy(); kal=hist[0].copy(); covariance=np.ones(2)*4
            for obs in hist[1:]:
                ema+=.25*(obs-ema)
                prior=covariance+.03; gain=prior/(prior+.25);kal+=gain*(obs-kal);covariance=(1-gain)*prior
            s=sets[split];s[0].append(features(hist,origin.isoformat(),*key));s[1].append(uv[i+np.array(HORIZONS)].ravel());s[2].append(np.tile(hist[-1],3));s[3].append(np.tile(ema,3));s[4].append(np.tile(kal,3))
        print('prepared cell',key,flush=True)
    sets={k:[np.asarray(a,dtype=np.float32) for a in v] for k,v in sets.items()}
    train,val,test=(sets[k] for k in ('train','validation','test'))
    results={'dataset_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'rows':{k:len(v[0]) for k,v in sets.items()},'horizons_hours':HORIZONS,'candidates':{},'test':{},'platform':platform.platform()}
    best={}
    for name in ('ridge','catboost'):
        trials=[]
        for param in ((1.,100.,10000.) if name=='ridge' else (4,6)):
            model=make_pipeline(StandardScaler(),Ridge(alpha=param)) if name=='ridge' else CatBoostRegressor(iterations=180,depth=param,loss_function='MultiRMSE',thread_count=4,random_seed=7,verbose=False,allow_writing_files=False)
            peak=[psutil.Process().memory_info().rss];stop=threading.Event()
            def monitor():
                while not stop.wait(.02):peak[0]=max(peak[0],psutil.Process().memory_info().rss)
            watcher=threading.Thread(target=monitor);watcher.start();start=time.perf_counter()
            try:model.fit(train[0],train[1])
            finally:stop.set();watcher.join()
            elapsed=time.perf_counter()-start
            metrics=score(val[1],model.predict(val[0]));trials.append((metrics['mae'],model,param,elapsed,peak[0]))
            print(name,param,metrics['mae'],flush=True)
        chosen=min(trials,key=lambda t:t[0]);best[name]=chosen[1]
        results['candidates'][name]=[{'parameter':t[2],'validation_mae':t[0],'train_seconds':t[3],'peak_process_rss_bytes':t[4]} for t in trials]
        path=OUT/('ridge.joblib' if name=='ridge' else 'catboost.cbm')
        if name=='ridge':joblib.dump(chosen[1],path)
        else:chosen[1].save_model(str(path))
        pred=chosen[1].predict(test[0]);metrics=score(test[1],pred)
        # Warm single-row CPU latency; full process RSS includes training data and libraries.
        for _ in range(10):chosen[1].predict(test[0][:1])
        start=time.perf_counter()
        for _ in range(500):chosen[1].predict(test[0][:1])
        metrics.update(inference_us=(time.perf_counter()-start)*1e6/500,model_bytes=path.stat().st_size,selected_parameter=chosen[2])
        results['test'][name]=metrics
    for name,index in [('persistence',2),('ema',3),('kalman',4)]:results['test'][name]=score(test[1],test[index])
    # Model choice uses validation only. Test is reporting, never a tuning source.
    results['selected_ml']=min(best,key=lambda n:min(t['validation_mae'] for t in results['candidates'][n]))
    results['ml_beats_persistence_test']=results['test'][results['selected_ml']]['mae']<results['test']['persistence']['mae']
    (OUT/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps(results,indent=2),flush=True)
if __name__=='__main__':main()
