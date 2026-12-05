"""Measure load + inference memory separately in fresh CPU processes."""
import json,subprocess,sys
from pathlib import Path
if len(sys.argv)>1:
 import psutil,time,numpy as np
 process=psutil.Process();base=process.memory_info().rss
 method=sys.argv[1];root=Path('ml_wind/artifacts')
 if method=='ridge':
  import joblib
  model=joblib.load(root/'ridge.joblib')
 else:
  from catboost import CatBoostRegressor
  model=CatBoostRegressor().load_model(str(root/'catboost.cbm'))
 loaded=process.memory_info().rss
 x=np.ones((1,24));model.predict(x)
 start=time.perf_counter()
 for _ in range(1000):model.predict(x)
 print(json.dumps({'inference_us':(time.perf_counter()-start)*1000,'rss_loaded_bytes':loaded,'rss_load_increment_bytes':max(0,loaded-base),'rss_after_inference_bytes':process.memory_info().rss}))
else:
 report={m:json.loads(subprocess.check_output([sys.executable,'-m','ml_wind.benchmark',m],text=True)) for m in ('ridge','catboost')}
 Path('ml_wind/artifacts/runtime.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(report)

