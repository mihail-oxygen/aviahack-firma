"""CPU Ridge/CatBoost and mathematical baselines, with chronological whole-session split."""
import json,time,platform,threading
from pathlib import Path
import numpy as np
import joblib,psutil
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor
from ml_wind.second_model import source_segments,examples,baseline,HORIZONS
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'ml_wind/second_artifacts'

def score(y,p):
    error=np.asarray(p)-y
    return dict(mae=float(np.mean(np.abs(error))),rmse=float(np.sqrt(np.mean(error**2))),
                horizons={str(h):dict(mae=float(np.abs(error[:,i*2:i*2+2]).mean()),
                                     rmse=float(np.sqrt((error[:,i*2:i*2+2]**2).mean()))) for i,h in enumerate(HORIZONS)})

def main():
    OUT.mkdir(exist_ok=True)
    sources=source_segments(ROOT)
    if len(sources)!=3:raise ValueError('Expected exactly three sessions')
    sets=[examples(frame.to_numpy()) for _,frame in sources]
    train,val,test=sets
    latest=lambda split:np.tile(split[2][:,-1],(1,len(HORIZONS)))
    test_predictions={}
    for name,frame in sources:
        frame.to_csv(OUT/(name+'_vectors_1s.csv'),index_label='timestamp_local')
    report=dict(source='Zenodo 10.5281/zenodo.17988010; real 10Hz aggregated vectors to 1s',
                frame='sensor X toward nose; Y toward increasing reported angle; flow vector = -speed*(cos,sin); NOT geographic U/V',
                split={name:dict(segment=sources[i][0],seconds=len(sources[i][1]),examples=len(sets[i][0])) for i,name in enumerate(('train','validation','test'))},
                selection='mean component MAE across 30/60/120/240/400 s on validation ONLY',
                candidates={},test={},selected_parameters={},platform=platform.platform())
    for method,params in [('persistence',[None]),('ema',[.1,.25,.5]),('kalman',[.001,.03,.3])]:
        trials=[(score(val[1],baseline(val[2],method,p))['mae'],p) for p in params]
        loss,param=min(trials,key=lambda t:t[0])
        report['candidates'][method]=[dict(parameter=p,validation_mae=v) for v,p in trials]
        report['selected_parameters'][method]=param
        test_predictions[method]=baseline(test[2],method,param)
        report['test'][method]=score(test[1],test_predictions[method])
    for method,params in [('ridge',[1.,100.,10000.]),('catboost',[3,5])]:
        trials=[]
        for param in params:
            model=make_pipeline(StandardScaler(),Ridge(alpha=param)) if method=='ridge' else CatBoostRegressor(iterations=200,depth=param,loss_function='MultiRMSE',thread_count=4,random_seed=7,allow_writing_files=False,verbose=False)
            peak=[psutil.Process().memory_info().rss];stop=threading.Event()
            def monitor():
                while not stop.wait(.01):peak[0]=max(peak[0],psutil.Process().memory_info().rss)
            watcher=threading.Thread(target=monitor);watcher.start();start=time.perf_counter()
            try:model.fit(train[0],train[1]-latest(train))
            finally:stop.set();watcher.join()
            seconds=time.perf_counter()-start
            metrics=score(val[1],model.predict(val[0])+latest(val))
            trials.append((metrics['mae'],param,model,seconds,peak[0]))
            print(method,param,'validation MAE',metrics['mae'],flush=True)
        best=min(trials,key=lambda t:t[0]);model=best[2]
        report['candidates'][method]=[dict(validation_mae=t[0],parameter=t[1],train_s=t[3],peak_training_process_rss_bytes=t[4]) for t in trials]
        report['selected_parameters'][method]=best[1]
        pred=model.predict(test[0])+latest(test)
        test_predictions[method]=pred
        report['test'][method]=score(test[1],pred)
        path=OUT/('ridge.joblib' if method=='ridge' else 'catboost.cbm')
        if method=='ridge':joblib.dump(model,path)
        else:model.save_model(str(path))
        report['test'][method]['model_bytes']=path.stat().st_size
    report['selected_ml']=min(('ridge','catboost'),key=lambda m:min(t['validation_mae'] for t in report['candidates'][m]))
    report['selected_math']=min(('persistence','ema','kalman'),key=lambda m:min(t['validation_mae'] for t in report['candidates'][m]))
    report['selected_overall']=min(report['candidates'],key=lambda m:min(t['validation_mae'] for t in report['candidates'][m]))
    np.savez_compressed(OUT/'test_predictions.npz',target=test[1],origins=test[3],**test_predictions)
    (OUT/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
