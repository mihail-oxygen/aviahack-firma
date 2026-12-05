"""Paired trajectory comparison using unchanged CellularSimulation.
ML hourly hold is primary; linear transition is an explicitly synthetic sensitivity.
"""
import csv,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.compare_forecasts import ROUTES,GAP_LENGTHS_M,PHASES,signal
from cellular_sim import CellularSimulation
from archived_wind import ArchivedWind
from ml_wind.model import features

LABELS=('autopilot','persistence','ema','kalman','ridge_hold','catboost_hold','ridge_linear','catboost_linear')

class FrozenPrior:
 def __init__(self,last,prediction,linear=False):
  self.last=np.asarray(last).copy();self.prediction=np.asarray(prediction).copy();self.linear=linear
 def __call__(self,x,y,z,t):
  if t<0 or t>21600:raise ValueError('Forecast expired')
  hours=np.array([0.,3600.,10800.,21600.])
  values=np.vstack((self.last,self.prediction))
  if self.linear:
   uv=np.array([np.interp(t,hours,values[:,i]) for i in range(2)])
  else:
   uv=values[max(i for i,start in enumerate(hours) if start<=t)]
  return np.r_[uv,0.]

def run(method,phase,gap,route,priors):
 truth=ArchivedWind(truth=True)
 def wind(x,y,z,t):
  strength=float(np.clip((x-2200)/1200,0,1)*np.clip((7000-x)/1200,0,1))
  return truth(x,y,z,t+phase)*(1.+.7*strength)
 forecast=priors.get(method,ArchivedWind(truth=False))
 control=method if method in ('autopilot','persistence','ema','kalman') else 'persistence'
 sim=CellularSimulation(ROUTES[route],wind=wind,forecast_wind=forecast,
   signal_quality=lambda x,y:signal(x,y,gap),
   gnss_available=lambda x,y:not(3100<x<2900+gap),control_mode=control,
   measurement_noise_m=.8,wind_measurement_noise_mps=.6,seed=7)
 errors=[];nav=[];start=time.perf_counter()
 while not sim.finished:
  sim.step(1.)
  errors.append(sim.error)
  if not sim.gnss_up:nav.append(float(np.linalg.norm(sim.estimated_xy-sim.actual_xy)))
  if sim.time>2000:raise RuntimeError('Flight timeout')
 return dict(method=method,phase_s=phase,gap_m=gap,route=route,
   mae_m=float(np.mean(np.abs(errors))),rmse_m=float(np.sqrt(np.mean(np.square(errors)))),
   max_cross_track_m=float(np.max(np.abs(errors))),
   endpoint_error_m=float(np.linalg.norm(sim.actual_xy-ROUTES[route][-1,:2])),
   nav_mae_m=float(np.mean(nav)),nav_max_m=float(np.max(nav)),
   nav_final_m=float(nav[-1]),outage_samples=len(nav),
   endpoint_within_10m=bool(np.linalg.norm(sim.actual_xy-ROUTES[route][-1,:2])<=10.),
   runtime_s=time.perf_counter()-start)

def main():
 import joblib
 from catboost import CatBoostRegressor
 df=pd.read_csv(ROOT/'data/processed/wind_dataset.csv.gz')
 g=df[(df.source_latitude==65.5)&(df.source_longitude==130.5)].drop_duplicates('timestamp_utc').sort_values('timestamp_utc')
 times=pd.to_datetime(g.timestamp_utc,utc=True)
 origin=pd.Timestamp('2025-09-25T23:00:00Z')
 hist=g.loc[(times<=origin)&(times>=origin-pd.Timedelta(hours=24)),['u_100m','v_100m']].to_numpy()
 if hist.shape!=(25,2):raise ValueError('Incomplete prior history')
 x=features(hist,origin.isoformat(),65.5,130.5)[None,:]
 models={'ridge':joblib.load(ROOT/'ml_wind/artifacts/ridge.joblib'),
   'catboost':CatBoostRegressor().load_model(str(ROOT/'ml_wind/artifacts/catboost.cbm'))}
 priors={}
 for name,model in models.items():
  prediction=model.predict(x).reshape(3,2)
  for policy in ('hold','linear'):priors[name+'_'+policy]=FrozenPrior(hist[-1],prediction,policy=='linear')
 rows=[]
 for route in ROUTES:
  for gap in GAP_LENGTHS_M:
   for phase in PHASES:
    for method in LABELS:
     rows.append(run(method,phase,gap,route,priors))
     print(f'{len(rows)}/64 {route} {gap} {phase} {method}',flush=True)
 out=ROOT/'ml_wind/artifacts/flight_comparison.csv'
 with out.open('w',newline='',encoding='utf-8') as f:
  writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
 metrics=('mae_m','rmse_m','max_cross_track_m','endpoint_error_m','nav_mae_m','nav_max_m','nav_final_m','runtime_s')
 summary={m:{k:float(np.mean([r[k] for r in rows if r['method']==m])) for k in metrics} for m in LABELS}
 report={'flight_count':len(rows),'summary':summary,'history_end_utc':origin.isoformat(),
   'history_cell':[65.5,130.5],'truth':'Existing synthetic sinusoidal speed and spatial strengthening with ERA5 direction; not observed subhourly weather',
   'policies':'hold is deployed hourly adapter; linear is sensitivity only, not validated minute-scale ML',
   'arrival':'All flights stop at planned along-track length; endpoint distance reported. Endpoint within 10m is environment metric, not guaranteed mission success.'}
 (ROOT/'ml_wind/artifacts/flight_comparison.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 lines=['# Отклонения от маршрута: математические модели и ML','','64 парных полёта: два маршрута, два размера разрыва, две фазы ветра, восемь вариантов. Симулятор и существующие математические формулы не изменены. «Без прогнозной модели» — autopilot с бортовой инерциальной оценкой. Все методы имеют одинаковые датчики, шум и ограничения.','','История ML: 25 часов до 2025-09-25 23:00 UTC, ячейка 65,5/130,5. Будущий фактический ветер не передаётся. Ridge/CatBoost входят через существующий forecast_wind; та же схема поправки по доставленным наблюдениям используется как в persistence.','','**hold** — действующая политика: до первого часа последнее значение. **linear** — отдельное допущение о плавном переходе от последнего значения к часовому прогнозу; оно не подтверждено часовыми данными и показано только как чувствительность к адаптеру.','','| Вариант | MAE отклонения, м | RMSE, м | Средний максимум, м | Конечная ошибка, м | MAE координат без GNSS, м |','| --- | ---: | ---: | ---: | ---: | ---: |']
 for m,s in summary.items():lines.append('| '+m+' | '+' | '.join(f'{s[k]:.2f}' for k in ('mae_m','rmse_m','max_cross_track_m','endpoint_error_m','nav_mae_m'))+' |')
 lines+=['','Это синтетический стресс-сценарий прежнего симулятора: плавная синусоидальная скорость и усиление ветра около зоны, направление из ERA5. Он не совпадает с часовым распределением обучающих данных. Поэтому результат не является оценкой реальной точности ML на минутных горизонтах. Средний максимум — среднее максимальных ошибок отдельных полётов, не абсолютный максимум всех полётов; подробности в CSV. Конечная ошибка измерена при завершении плановой длины и не означает достигнутую цель.','','Прогнозная поправка подаётся только в прежний контур, который продолжает работать по инерциальной оценке. При hold предсказания Ridge/CatBoost на этих коротких полётах не вступают в действие; возможные различия с persistence связаны с исходным метеополем адаптера, а не с преимуществом обучения. Для linear изменение результата показывает только чувствительность к условному введению часового прогноза.','','Воспроизведение: `python -B -m ml_wind.compare_flights`. Истина доступна среде для интегрирования движения и расчёта метрик; контроллеры при потере GNSS используют свои оценки. Все 64 строки и измерения сохранены в `artifacts/flight_comparison.csv` и `artifacts/flight_comparison.json`.','']
 (ROOT/'ml_wind/FLIGHT_COMPARISON.md').write_text('\n'.join(lines),encoding='utf-8')
 print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
