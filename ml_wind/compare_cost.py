"""Compare end-to-end forecast costs, including features, in fresh processes.
Energy is a scenario E=P*t, never a measured joule value.
"""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
METHODS=('no_forecast','persistence','ema','kalman','ridge','catboost')

def child(method):
 import time
 import numpy as np
 import psutil
 from ml_wind.model import features
 process=psutil.Process();start=time.perf_counter();cpu_start=time.process_time()
 if method=='ridge':
  import joblib
  model=joblib.load(ROOT/'ml_wind/artifacts/ridge.joblib')
 elif method=='catboost':
  from catboost import CatBoostRegressor
  model=CatBoostRegressor().load_model(str(ROOT/'ml_wind/artifacts/catboost.cbm'))
 cold=time.perf_counter()-start
 hist=np.random.default_rng(7).normal(size=(25,2))
 def predict():
  if method=='no_forecast':return np.zeros((3,2))
  if method=='persistence':return np.tile(hist[-1],(3,1))
  if method=='ema':
   state=hist[0].copy()
   for obs in hist[1:]:state+=.25*(obs-state)
   return np.tile(state,(3,1))
  if method=='kalman':
   state=hist[0].copy();covariance=np.ones(2)*4
   for obs in hist[1:]:
    prior=covariance+.03;gain=prior/(prior+.25)
    state+=gain*(obs-state);covariance=(1-gain)*prior
   return np.tile(state,(3,1))
  return model.predict(features(hist,'2025-01-01T00:00:00Z',65.5,130.5)[None,:]).reshape(3,2)
 for _ in range(50):predict()
 blocks=[];cpu_blocks=[];rss=process.memory_info().rss
 for _ in range(7):
  start=time.perf_counter();cpu_start=time.process_time()
  for _ in range(1000):predict()
  blocks.append((time.perf_counter()-start)/1000)
  cpu_blocks.append((time.process_time()-cpu_start)/1000)
  rss=max(rss,process.memory_info().rss)
 seconds=float(np.median(blocks))
 print(json.dumps(dict(method=method,median_forecast_s=seconds,
                      min_forecast_s=min(blocks),max_forecast_s=max(blocks),
                      median_process_cpu_s=float(np.median(cpu_blocks)),
                      cold_import_load_s=cold,rss_bytes=rss,
                      assumed_energy_j={str(watts):watts*seconds for watts in (5,15,45)},
                      measured_energy_j=None)))

def main():
 report={m:json.loads(subprocess.check_output([sys.executable,'-m','ml_wind.compare_cost',m],text=True)) for m in METHODS}
 # Zero-wind/no-feedforward reference on precisely the held-out target hours.
 import numpy as np
 import pandas as pd
 df=pd.read_csv(ROOT/'data/processed/wind_dataset.csv.gz')
 targets=[]
 for _,g in df.groupby(['source_latitude','source_longitude']):
  g=g.drop_duplicates('timestamp_utc').sort_values('timestamp_utc')
  uv=g[['u_100m','v_100m']].to_numpy()
  years=pd.to_datetime(g.timestamp_utc,utc=True).dt.year.to_numpy()
  origins=np.flatnonzero((years==2025)&(np.arange(len(g))<len(g)-6))
  targets.append(np.stack([uv[origins+h] for h in (1,3,6)],axis=1).reshape(-1,6))
 y=np.concatenate(targets)
 from ml_wind.train import score
 result=json.loads((ROOT/'ml_wind/artifacts/results.json').read_text(encoding='utf-8'))
 result['test']['no_forecast']=score(y,np.zeros_like(y))
 output=dict(cost=report,accuracy=result['test'],target_rows=len(y),
             energy_note='No power meter. E=P*t scenario using assumed total active platform power 5/15/45 W; not measured CPU energy or aircraft energy.',
             timing_note='7 blocks x 1000 predictions, median; 50 warmup calls; feature extraction included; cold import/load separate. EMA/Kalman rebuild 25-hour history for parity with training. Incremental implementations could be faster.')
 (ROOT/'ml_wind/artifacts/comparison_cost.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
 lines=['# Качество прогнозов и вычислительные затраты','','Точность: отложенный 2025 год, те же '+str(len(y))+' целевых примеров, U/V на 100 м, горизонты 1/3/6 часов. Вариант без прогнозной модели — persistence: удержание последней оценки ветра. no_forecast — дополнительная нулевая база, а не штатный автопилот. Это сравнение ветра, не повторная оценка полётных траекторий.','','| Метод | MAE, м/с | RMSE, м/с | Полный прогноз, мкс | CPU, мкс | RSS, МиБ | Загрузка, с | Энергия при 15 Вт, мДж |','| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
 for m in METHODS:
  a=output['accuracy'][m];c=report[m]
  lines.append(f"| {m} | {a['mae']:.4f} | {a['rmse']:.4f} | {c['median_forecast_s']*1e6:.1f} | {c['median_process_cpu_s']*1e6:.1f} | {c['rss_bytes']/1048576:.1f} | {c['cold_import_load_s']:.3f} | {c['assumed_energy_j']['15']*1000:.4f} |")
 lines+=['','Время включает подготовку признаков и прогноз сразу шести выходов; загрузка модели измерена отдельно. 7 серий по 1000 вызовов, 50 прогревочных вызовов; минимум/максимум времени серий сохранены в JSON. RSS включает Python и зависимости. Нулевое CPU-время коротких методов означает предел разрешения таймера, а не отсутствие расхода энергии. Для EMA/Калмана выполняется пересчёт истории как при обучающем эксперименте; инкрементальная реализация могла бы быть дешевле.','','**Энергия не измерена.** Последний столбец — расчёт `E=P*t` при условной постоянной активной мощности платформы 15 Вт. В JSON также есть сценарии 5 и 45 Вт. Это не характеристики TFM-15-8E/T-300-8E; расход полёта, передача данных, ожидание и обучение не входят. Для измерения нужны аппаратный счётчик энергии/ваттметр и целевой бортовой компьютер.','','На частоте один прогноз в 10 секунд средняя условная мощность от вычислений равна `E/10`, в час выполняется 360 прогнозов. Это бюджетная оценка активности, а не измеренный добавочный расход батареи; потребление платформы в ожидании может быть больше.','','Польза ML подтверждена только для часового реанализа в том же регионе. Разрыв связи в симуляторе длится минуты, и до первого часа адаптер пока держит последнее наблюдение: текущий выигрыш ML нельзя выдавать за улучшение такого полёта. Нужен отдельный согласованный эксперимент, не растягивание часовых данных до секунд и не подгонка ветра под модель.','']
 (ROOT/'ml_wind/COST_COMPARISON.md').write_text('\n'.join(lines),encoding='utf-8')
 print(json.dumps(report,indent=2))
if __name__=='__main__':
 if len(sys.argv)>1:child(sys.argv[1])
 else:main()
