"""Fresh-process runtime and report for second-scale models."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'ml_wind/second_artifacts'
if len(sys.argv)>1:
 import time,numpy as np,psutil
 from ml_wind.second_model import SecondWindForecast
 start=time.perf_counter();model=SecondWindForecast(OUT,sys.argv[1]);load=time.perf_counter()-start
 h=np.ones((60,2))
 for _ in range(50):model.predict(h)
 times=[]
 for _ in range(5):
  start=time.perf_counter()
  for _ in range(1000):model.predict(h)
  times.append((time.perf_counter()-start)/1000)
 print(json.dumps(dict(median_forecast_s=float(np.median(times)),min_s=min(times),max_s=max(times),rss_bytes=psutil.Process().memory_info().rss,load_s=load)))
else:
 runtime={m:json.loads(subprocess.check_output([sys.executable,'-m','ml_wind.second_report',m],text=True)) for m in ('ridge','catboost')}
 (OUT/'runtime.json').write_text(json.dumps(runtime,indent=2),encoding='utf-8')
 r=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
 lines=['# Обучение на реальных секундных измерениях','','Источник: Koji Ito, Turbulence Dataset, Zenodo DOI 10.5281/zenodo.17988010, CC BY 4.0. Сохранённые в main три фрагмента 10 Гц агрегированы по секундам. Хеши сверены с манифестом; Git заменил CRLF на LF, поэтому при сверке также проверяется обратное восстановление CRLF. Данные не интерполировались и не соединялись через паузы между днями.','','## Что предсказывается','','Вектор в условной фиксированной системе датчика: X направлен к носу, Y — в сторону увеличения зарегистрированного угла; поток определён как (-speed*cos(direction), -speed*sin(direction)). Географический азимут и физическая ориентация Y не подтверждены. Это НЕ географические U/V. Сначала вычисляется вектор каждого исходного отсчёта, затем среднее по секунде: арифметическое среднее углов не используется. Известная headwind-компонента хранится в источнике, но не подменяет вычисленный вектор. Привязка к Якутии и высоте БВС отсутствует.','','История 60 с; лаги 0/1/2/5/10/20/30/59 с, средние и стандартные отклонения за 5/15/30/60 с, две оценки изменения. Горизонты 30/60/120/240/400 с. ML прогнозирует приращение к последнему измерению, а не запоминает абсолютный средний ветер. Ни времени дня, ни ID записи в признаках нет.','','## Разделение','','Train — запись 7 декабря: 971 с, 512 примеров; validation — 8 декабря: 1020 с, 561 пример; test — 12 декабря: 1186 с, 727 примеров. Окно истории и все цели каждого примера находятся внутри одной записи. Параметры выбираются только на validation; обучение после выбора на validation не повторяется. Набор очень мал: соседние окна перекрываются, поэтому 727 тестовых примеров не являются 727 независимыми испытаниями.','','Ridge alpha: 1/100/10000 со StandardScaler только по train; CatBoost CPU: 200 деревьев, глубина 3/5, 4 потока, MultiRMSE, seed 7. Для математических баз также выбираются настройки по validation: EMA alpha 0,1/0,25/0,5; Калман Q 0,001/0,03/0,3 при R=0,25. Последнее наблюдение без настройки. Все используют одну историю.','','## Результаты test','','| Метод | MAE компонент, м/с | RMSE, м/с | Полный прогноз, мс | Размер файла, байт | RSS, МиБ |','| --- | ---: | ---: | ---: | ---: | ---: |']
 for method,s in r['test'].items():
  rt=runtime.get(method)
  cost=f"{rt['median_forecast_s']*1000:.3f} | {s['model_bytes']} | {rt['rss_bytes']/1048576:.1f}" if rt else '— | — | —'
  lines.append(f"| {method} | {s['mae']:.4f} | {s['rmse']:.4f} | {cost} |")
 lines+=['','| Метод | Горизонт, с | MAE | RMSE |','| --- | ---: | ---: | ---: |']
 for method,s in r['test'].items():
  for horizon,v in s['horizons'].items():lines.append(f"| {method} | {horizon} | {v['mae']:.4f} | {v['rmse']:.4f} |")
 chosen=r['selected_ml'];math=r['selected_math'];change=100*(r['test'][chosen]['mae']/r['test'][math]['mae']-1)
 lines+=['',f"По validation выбрана ML-модель **{chosen}**, математическая база **{math}**. На test MAE выбранной ML-модели на **{change:.2f}% больше** выбранной математической базы. Следовательно, на данном разделении польза ML относительно Калмана не подтверждена. Test не использовался для смены настроек или выбора другой ML-модели.",'', '## Автономное использование','', '```python','from ml_wind.second_model import SecondWindForecast',"model = SecondWindForecast('ml_wind/second_artifacts')",'prediction = model.predict(history_sensor_xy)  # shape (5, 2), 60 секунд истории','field = model.freeze(history_sensor_xy)','wind = field(0, 0, 500, 60)  # (sensor_x, sensor_y, 0)','```','', 'Callback принимает прошедшее время от выдачи прогноза, не читает истину или сеть. До 30 с держится последнее значение; затем прогнозы удерживаются до следующего горизонта; после 400 с выбрасывается ошибка. Это явно заданный адаптер. Перед подачей в симулятор требуется преобразование координат датчика в систему карты с известной ориентацией; неизвестный азимут нельзя подменять догадкой. Симулятор и прежние матмодели не изменялись.','','## Воспроизведение и ограничения','','```powershell','python -m pip install -r ml_wind/requirements.txt','python -B -m ml_wind.second_train','python -B -m ml_wind.second_report','python -B -m unittest -v test_second_wind.py','```','', 'Обе модели, все метрики, секундные векторы трёх записей и массивы test-прогнозов сохранены в second_artifacts. Runtime: 5 серий по 1000 прогнозов после 50 прогревов, включая признаки, RSS включает Python/библиотеки. Это не параметры бортового компьютера. Энергия здесь не измерялась.','','Нельзя объявлять обучение на 53 минутах обобщением на другие районы/высоты/сезоны. Один тестовый день не даёт устойчивой оценки обобщения; он отличается по ветру от обучения. Для следующего независимого эксперимента нужны дополнительные сессии из того же источника с проверенной системой координат. Менять настройки по текущему test и затем называть его независимым запрещено. Результат hourly Ridge хранится отдельно и к этому эксперименту не относится.','']
 (ROOT/'ml_wind/SECOND_SCALE_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
 print(json.dumps(runtime,indent=2))
