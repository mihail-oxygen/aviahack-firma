"""Summarize saved, paired simulation results; does not run a flight model."""
from __future__ import annotations
import csv
import hashlib
import html
import io
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/processed/simulation_comparison'
SOURCE = OUT / 'source'
LABELS = {
 'mean_abs_cross_track_m': ('Среднее абсолютное поперечное отклонение (MAE)', 'м'),
 'max_abs_cross_track_m': ('Максимальное абсолютное поперечное отклонение', 'м'),
 'endpoint_error_m': ('Ошибка конечного позиционирования по горизонтали', 'м'),
 'actual_path_3d_km': ('Фактическая длина моделируемой траектории, 3D', 'км'),
 'flight_time_s': ('Продолжительность моделируемого рейса', 'с'),
 'run_count': ('Количество прогонов на вариант', 'прогонов'),
 'actual_path_horizontal_km': ('Фактическая длина траектории по горизонтали', 'км'),
 'horizontal_excess_over_plan_km': ('Превышение горизонтальной длины над плановой', 'км'),
 'mean_signed_cross_track_m': ('Среднее знаковое поперечное отклонение', 'м'),
 'mean_run_max_cross_track_m': ('Среднее из максимумов отдельных прогонов', 'м'),
}
CORE = tuple(LABELS)[:6]


def number(value):
    n = float(value)
    if not math.isfinite(n):
        raise ValueError('Non-finite source metric')
    return n


def metric(key, before, after, *, aggregation, missing_reason=None):
    a = None if before is None else number(before)
    b = None if after is None else number(after)
    delta = None if a is None or b is None else b-a
    pct = None if delta is None or a <= 0 or key == 'run_count' else -100*delta/a
    return dict(metric=key, label=LABELS[key][0], unit=LABELS[key][1],
                without_firma=a, with_firma=b, difference=delta,
                absolute_difference=None if delta is None else abs(delta),
                improvement_pct=pct, aggregation=aggregation,
                status='missing' if delta is None else 'available',
                missing_reason=missing_reason)


def validate_pairs(rows):
    expected={(route,gap,phase,method) for route in ('straight','dogleg')
              for gap in (1500,3500) for phase in (0,120)
              for method in ('autopilot','persistence','ema','kalman')}
    keys=[(r['route'],int(r['gap_m']),int(r['phase_s']),r['method']) for r in rows]
    if len(keys) != 32 or set(keys) != expected:
        raise ValueError('Expected exactly 32 unique, complete flight cases')
    for r in rows:
        for k in ('mae_m','rmse_m','max_abs_cross_track_m','endpoint_error_m'):
            if number(r[k]) < 0: raise ValueError('Negative error magnitude')
        if int(r['samples']) < 1: raise ValueError('No trajectory error samples')


def build_report(rows, energy, source_report, manifest, route):
    validate_pairs(rows)
    methods=('autopilot','persistence','ema','kalman')
    stats={m:{k:statistics.mean(number(r[k]) for r in rows if r['method']==m)
              for k in ('mae_m','rmse_m','mean_cross_track_m','max_abs_cross_track_m','endpoint_error_m')}
           for m in methods}
    for method in methods:
        for key,val in stats[method].items():
            if not math.isclose(val,number(source_report['summary'][method][key]),abs_tol=1e-8):
                raise ValueError(f'Saved JSON/CSV mismatch: {method}/{key}')
    # Fixed for both experiments; do not choose a winner separately for each metric/scenario.
    selected=min(methods[1:],key=lambda m:stats[m]['mae_m'])
    if selected != 'persistence' or energy['experiment']['forecast_method'] != selected:
        raise ValueError('Forecast selection no longer matches the saved energy pair')
    def group_metrics(forecast):
        a=[r for r in rows if r['method']=='autopilot']
        b=[r for r in rows if r['method']==forecast]
        return [
          metric('mean_abs_cross_track_m',stats['autopilot']['mae_m'],stats[forecast]['mae_m'],aggregation='unweighted mean of 8 per-flight MAEs; source sampling ~1 s'),
          metric('max_abs_cross_track_m',max(number(r['max_abs_cross_track_m']) for r in a),max(number(r['max_abs_cross_track_m']) for r in b),aggregation='maximum across all 8 flights, at saved error sample times'),
          metric('endpoint_error_m',stats['autopilot']['endpoint_error_m'],stats[forecast]['endpoint_error_m'],aggregation='unweighted mean of 8 per-flight horizontal endpoint errors'),
          metric('actual_path_3d_km',None,None,aggregation='not recorded',missing_reason='Per-step XYZ trajectories/path integrals are absent for this 32-flight experiment.'),
          metric('flight_time_s',None,None,aggregation='not recorded',missing_reason='total_compute_s is Python wall-clock computation, not simulated flight duration; samples are not a time series.'),
          metric('run_count',len(a),len(b),aggregation='8 distinct paired scenario configurations, one fixed seed; not independent Monte Carlo trials'),
          metric('mean_signed_cross_track_m',stats['autopilot']['mean_cross_track_m'],stats[forecast]['mean_cross_track_m'],aggregation='unweighted mean of signed per-flight means; percent not used as a quality criterion'),
          metric('mean_run_max_cross_track_m',stats['autopilot']['max_abs_cross_track_m'],stats[forecast]['max_abs_cross_track_m'],aggregation='mean of 8 maxima; NOT the overall maximum'),
        ]
    grid=group_metrics(selected)
    # Signed means are diagnostic only: a decrease need not imply better tracking.
    for row in grid:
        if row['metric']=='mean_signed_cross_track_m': row['improvement_pct']=None
    flights=energy['flights']
    if len(flights)!=2 or {f['method'] for f in flights}!={'autopilot',selected}:
        raise ValueError('Energy pair must contain one flight per compared method')
    a=next(f for f in flights if f['method']=='autopilot')
    b=next(f for f in flights if f['method']==selected)
    xyz=[tuple(number(r[k]) for k in ('x_m','y_m','z_m')) for r in route]
    plan_xy=sum(math.dist(p[:2],q[:2]) for p,q in zip(xyz,xyz[1:]))
    plan_xyz=sum(math.dist(p,q) for p,q in zip(xyz,xyz[1:]))
    if not math.isclose(plan_xy,energy['experiment']['planned_length_m'],abs_tol=1e-6):
        raise ValueError('Energy summary does not match the saved route')
    for f in flights:
        if number(f['path_length_3d_m']) < number(f['path_length_horizontal_m']):
            raise ValueError('3D path shorter than horizontal path')
        if f['success'] != f['goal_reached'] or f['success'] == f['goal_missed']:
            raise ValueError('Inconsistent saved arrival flags')
        if f['success'] != (number(f['final_horizontal_error_m'])<=energy['experiment']['goal_tolerance_m']):
            raise ValueError('Saved success contradicts endpoint tolerance')
    route_metrics=[
      metric('mean_abs_cross_track_m',None,None,aggregation='not recorded',missing_reason='Energy summary has no cross-track errors; referenced raw energy_*.csv are not in the published source tree.'),
      metric('max_abs_cross_track_m',None,None,aggregation='not recorded',missing_reason='No raw cross-track samples/XYZ trajectory files available for this pair.'),
      metric('endpoint_error_m',a['final_horizontal_error_m'],b['final_horizontal_error_m'],aggregation='one saved flight per variant, at simulation termination'),
      metric('actual_path_3d_km',a['path_length_3d_m']/1000,b['path_length_3d_m']/1000,aggregation='sum of 3D XYZ step distances in source exporter; carried from saved summary, not reintegrated'),
      metric('flight_time_s',a['flight_time_s'],b['flight_time_s'],aggregation='source simulation elapsed time, not Python wall-clock'),
      metric('run_count',1,1,aggregation='one saved pair, fixed seed 7'),
      metric('actual_path_horizontal_km',a['path_length_horizontal_m']/1000,b['path_length_horizontal_m']/1000,aggregation='sum of horizontal XYZ step distances in source exporter'),
      metric('horizontal_excess_over_plan_km',(a['path_length_horizontal_m']-plan_xy)/1000,(b['path_length_horizontal_m']-plan_xy)/1000,aggregation='horizontal actual path minus horizontal planned polyline; failed arrivals, not delivery overhead'),
    ]
    paired=[]
    for route_name in ('straight','dogleg'):
        for gap in (1500,3500):
            for phase in (0,120):
                pair=[r for r in rows if r['route']==route_name and int(r['gap_m'])==gap and int(r['phase_s'])==phase]
                first=next(r for r in pair if r['method']=='autopilot')
                second=next(r for r in pair if r['method']==selected)
                paired.append(dict(route=route_name,gap_m=gap,phase_s=phase,
                  metrics=[metric(k,first[v],second[v],aggregation='one paired scenario') for k,v in (
                    ('mean_abs_cross_track_m','mae_m'),('max_abs_cross_track_m','max_abs_cross_track_m'),('endpoint_error_m','endpoint_error_m'))]))
    return dict(schema_version=1,date='2026-12-05',evidence_type='software_simulation_saved_results',
      source_commit=manifest['source_commit'],baseline='autopilot',with_firma_method=selected,
      interpretation='With Firma denotes only the implemented forecast add-on, not the complete proposed product.',
      selection='persistence chosen by lowest mean MAE among forecast methods on these same 8 scenarios; exploratory, no held-out validation',
      difference_definition='with_firma - without_firma; absolute_difference = abs(difference)',
      improvement_definition='100*(without_firma-with_firma)/without_firma; positive is lower, negative is worse for error/path/time; counts have no improvement percentage',
      missing_encoding='JSON null; empty numeric CSV cells, with an explicit reason; never zero-fill',
      limitations=['Saved results aggregated without re-running simulations.',
        'Same initial configuration, weather field function and RNG seed within a pair; sampled winds/noise need not match pointwise when trajectories or event times diverge.',
        'No real flight tests, no calibrated TFM dynamics, no estimate of aircraft-loss probability.',
        'Horizontal kinematics; source Z follows a reference path, ground_vz=0. 3D distance is an exported geometric statistic, not a physical vertical energy model.',
        'The two experiments use different routes and outage conditions and MUST NOT be joined into a single flight table.'],
      experiments={
       'existing_route_94km':dict(planned_length_horizontal_km=plan_xy/1000,planned_length_3d_km=plan_xyz/1000,
         paired_runs=1,total_analyzed_flights=2,metrics=route_metrics,
         settings=energy['experiment'],success_without_firma=a['success'],success_with_firma=b['success'],
         goal_tolerance_m=energy['experiment']['goal_tolerance_m'],
         independent_trajectory_recalculation_available=False,
         availability='Saved summary only; raw trajectory CSVs not tracked in the source commit.'),
       'paired_scenario_grid':dict(paired_runs=8,total_analyzed_flights=16,source_flights_all_methods=32,
         metrics=grid,paired_scenarios=paired,
         settings=dict(routes=['straight','dogleg'],eastbound_extent_m=9000,gap_lengths_m=[1500,3500],wind_phases_s=[0,120],seed=7,
                       measurement_noise_m=.8,wind_measurement_noise_mps=.6,
                       wind='ArchivedWind truth=True plus prescribed spatial amplification; forecast truth=False',
                       gnss_unavailable_rule='3100 < x < 2900 + gap_m; evaluated on actual position',
                       weather_times=['2025-09-25T23:00','2025-09-26T00:00'],weather_type='ERA5 historical direction plus prescribed synthetic speed/time and spatial scenario'),
         alternative_forecasts={m:{'mae_m':stats[m]['mae_m'],'endpoint_error_m':stats[m]['endpoint_error_m']} for m in methods[1:]},
         success_rate=None,success_reason='This experiment does not enable the 10 m goal check; final error is not an arrival certificate.')})


def fmt(value):
    return 'нет данных' if value is None else f'{value:,.3f}'.replace(',',' ').replace('.',',')


def table(metrics):
    lines=['| Метрика | Без ФиРМа | С ФиРМа | Разница | Улучшение, % |',
           '| --- | ---: | ---: | ---: | ---: |']
    for r in metrics:
        pct='—' if r['improvement_pct'] is None else f"{r['improvement_pct']:+.3f}".replace('.',',')
        d='—' if r['difference'] is None else f"{r['difference']:+.3f}".replace('.',',')
        lines.append(f"| {r['label']}, {r['unit']} | {fmt(r['without_firma'])} | {fmt(r['with_firma'])} | {d} | {pct} |")
    return '\n'.join(lines)


def chart(path,title,subtitle,metrics,footer):
    # Independent zero-based panels: no mixing metres, km, seconds on one axis.
    esc=html.escape
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="650" viewBox="0 0 1200 650"><rect width="1200" height="650" fill="#f8fafc"/>',
      '<g font-family="Arial, sans-serif" fill="#0f172a">',
      f'<text x="38" y="42" font-size="25" font-weight="bold">{esc(title)}</text>',
      f'<text x="38" y="74" font-size="16">{esc(subtitle)}</text>',
      '<rect x="38" y="98" width="18" height="18" fill="#475569"/><text x="66" y="113" font-size="16">Без ФиРМа: autopilot</text>',
      '<rect x="450" y="98" width="18" height="18" fill="#2563eb"/><text x="478" y="113" font-size="16">С ФиРМа: autopilot + persistence</text>']
    short={'mean_abs_cross_track_m':'Среднее |отклонение|', 'max_abs_cross_track_m':'Максимум |отклонения|',
           'endpoint_error_m':'Конечная ошибка','actual_path_3d_km':'Длина 3D','flight_time_s':'Модельное время'}
    for i,r in enumerate(metrics):
        x=38+i*390; y=180
        a,b=r['without_firma'],r['with_firma']; ymax=max(a,b)*1.25 or 1
        parts.append(f'<text x="{x}" y="{y}" font-size="20" font-weight="bold">{esc(short[r["metric"]])}, {esc(r["unit"])}</text>')
        parts.append(f'<line x1="{x}" y1="490" x2="{x+325}" y2="490" stroke="#64748b"/>')
        parts.append(f'<text x="{x}" y="514" font-size="14">0; ось от нуля</text>')
        for j,(value,color) in enumerate(((a,'#475569'),(b,'#2563eb'))):
            h=250*value/ymax; bx=x+50+j*140
            parts.append(f'<rect x="{bx}" y="{490-h}" width="92" height="{h}" fill="{color}"/>')
            parts.append(f'<text x="{bx+46}" y="{480-h}" font-size="17" text-anchor="middle">{fmt(value)}</text>')
        parts.append(f'<text x="{x}" y="551" font-size="17">Δ = {fmt(r["difference"])} {esc(r["unit"])}</text>')
        parts.append(f'<text x="{x}" y="578" font-size="17">Уменьшение: {r["improvement_pct"]:+.3f}%</text>')
    parts.extend([f'<text x="38" y="625" font-size="16" fill="#991b1b">{esc(footer)}</text>','</g></svg>'])
    path.write_text('\n'.join(parts)+'\n',encoding='utf-8')


def generate(out=OUT):
    manifest=json.loads((out/'source_manifest.json').read_text(encoding='utf-8'))
    source=out/'source'
    for item in manifest['files']:
        if hashlib.sha256((source/item['path']).read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Source hash mismatch: '+item['path'])
    def load(p): return json.loads((source/p).read_text(encoding='utf-8-sig'))
    with (source/'data/routes/forecast_comparison.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    with (source/'data/routes/route.csv').open(encoding='utf-8-sig',newline='') as f: route=list(csv.DictReader(f))
    report=build_report(rows,load('data/routes/energy_trajectories_summary.json'),load('data/routes/forecast_comparison.json'),manifest,route)
    (out/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    allrows=[dict(experiment=name,**r) for name,e in report['experiments'].items() for r in e['metrics']]
    with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=allrows[0].keys());writer.writeheader();writer.writerows(allrows)
    paired=[dict(route=p['route'],gap_m=p['gap_m'],phase_s=p['phase_s'],**r)
            for p in report['experiments']['paired_scenario_grid']['paired_scenarios'] for r in p['metrics']]
    with (out/'paired_scenarios.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=paired[0].keys());w.writeheader();w.writerows(paired)
    route_exp=report['experiments']['existing_route_94km']; grid_exp=report['experiments']['paired_scenario_grid']
    route_by={r['metric']:r for r in route_exp['metrics']}; grid_by={r['metric']:r for r in grid_exp['metrics']}
    handoff=dict(schema_version=1,eligible_for_completed_delivery_comparison=False,
      reason='Both saved 94.76 km flights miss the 10 m goal tolerance. Raw trajectory CSVs unavailable; no power/thrust model.',
      source_commit=manifest['source_commit'],
      accepted_economics_route_metrics=None,measured_energy_savings_wh=None,
      diagnostic_only={k:dict(without_firma=route_by[k]['without_firma'],with_firma=route_by[k]['with_firma'],unit=route_by[k]['unit'])
                       for k in ('actual_path_3d_km','actual_path_horizontal_km','horizontal_excess_over_plan_km','flight_time_s','endpoint_error_m')},
      simulation_summary_verified=True,trajectory_reintegrated=False,
      required_next=['Publish full XYZ/time/cross-track traces for this same pair.',
        'Obtain comparable completed routes and phase durations before delivery savings claims.',
        'Use validated aircraft power versus flight mode, battery temperature and payload.'])
    (out/'energy_economics_handoff.json').write_text(json.dumps(handoff,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    chart(out/'existing_route_comparison.svg','Существующий маршрут: одна пара прогонов',
      'Плановая горизонтальная длина 94,761 км; одинаковая конфигурация среды и seed=7.',
      [route_by[k] for k in ('endpoint_error_m','actual_path_3d_km','flight_time_s')],
      'Оба варианта НЕ достигли цели: допуск 10 м. Меньшая длина не доказывает экономию доставки.')
    chart(out/'scenario_grid_comparison.svg','Восемь пар исследовательских сценариев',
      'Два маршрута × два разрыва × две фазы ветра; одна реализация на условие.',
      [grid_by[k] for k in ('mean_abs_cross_track_m','max_abs_cross_track_m','endpoint_error_m')],
      'Прогнозная добавка ухудшила агрегированные ошибки. Максимум взят по всем восьми прогонам.')
    text='''# Количественное сравнение сохранённых симуляций

Дата: 2026-12-05. Это программная симуляция, не реальные полётные испытания. Версия источника: `SOURCE_COMMIT` из ветки `feature/route-wind-cellular-simulation`.

**Без ФиРМа** — базовый бортовой контур `autopilot`, сохраняющий коррекцию по доступной оценке положения и ветра. **С ФиРМа** — тот же контур с прогнозной добавкой `persistence`, реализованной в исследовательской модели; это не весь предлагаемый продукт. Persistence выбран по наименьшей средней MAE среди прогнозов на тех же восьми условиях, без независимой контрольной выборки. EMA и Kalman также сохранены в источниках; алгоритмы и физика не изменялись, новые симуляции не запускались.

В каждой паре заданы одинаковые маршрут, начальное состояние, функции ветра и доступности связи/GNSS, параметры датчиков, seed и ограничения управления. Ветер в разных фактических точках и моменты событий могут различаться вследствие разных траекторий: одинаковая среда не означает искусственно одинаковые отсчёты вдоль разных путей. Прогноз не получает будущее поле среды.

## Существующий маршрут 94,761 км

Сравниваются только два рейса из `source/data/routes/energy_trajectories_summary.json`. Плановая длина — горизонтальная; Z в модели назначается по опорному пути, вертикальная динамика не моделируется. Полные `energy_autopilot.csv` и `energy_persistence.csv`, на которые ссылается исходное описание, **отсутствуют в Git-дереве источника**. Поэтому длины и время перенесены из сводки, а не независимо пересчитаны по первичным траекториям.

ROUTE_TABLE

Время: 39 мин 9,62 с без добавки и 39 мин 9,36 с с добавкой. Длина 3D меньше на 37,279 м, время меньше на 0,26 с, но конечная ошибка больше на 2,118 м. **Оба рейса завершились без достижения цели с допуском 10 м**. Нельзя трактовать меньшую длину и время как экономию сопоставимых успешных доставок. Отсутствующие MAE и максимум отклонения нельзя подменять цифрами из следующей таблицы.

![Одна пара на существующем маршруте](existing_route_comparison.svg)

## Восемь пар сценариев: отклонения

Это отдельный эксперимент: прямой и ломаный маршруты с восточным размахом 9 км; разрывы 1500/3500 м, фазы ветра 0/120 с. Источник — `source/data/routes/forecast_comparison.csv`: 32 записи для четырёх методов, из них здесь используются 8 `autopilot` и 8 `persistence`. Это восемь различных конфигураций с одним seed=7, не восемь независимых случайных повторов одного рейса. Ветер использует исторические направления ERA5 двух часов 25–26 сентября 2025 года с синтетически заданной динамикой скорости/усилением.

GRID_TABLE

MAE — среднее абсолютное поперечное отклонение, чтобы противоположные ошибки не погашали друг друга. Для дополнительного анализа сохранено и среднее **знаковое** отклонение. MAE и конечная ошибка агрегируются как среднее по восьми прогонам с одинаковыми весами. Главный максимум — максимум среди всех восьми прогонов по сохранённым отсчётам, **не среднее максимумов**; последнее вынесено отдельной строкой. Ошибки в исходнике отбирались примерно раз в секунду, поэтому между отсчётами возможны незафиксированные пики.

У добавки MAE больше на 1,766 м, общий максимум больше на 9,636 м, средняя конечная ошибка больше на 1,626 м. Уменьшение MAE наблюдается в двух из восьми пар; этого недостаточно для утверждения общего выигрыша. Длины траекторий и модельное время здесь не сохранены. `total_compute_s` — время вычисления Python, **не длительность рейса**; число отсчётов не используется вместо времени. Признак успешного прилёта с допуском 10 м в этом эксперименте не включён.

![Восемь пар сценариев](scenario_grid_comparison.svg)

## Формулы, файлы и передача аналитикам

- `Разница = С − Без`, `absolute_difference = |С − Без|`.
- `Улучшение, % = 100 × (Без − С) / Без` для ошибок, длины и времени. Положительное значение означает уменьшение, отрицательное — увеличение. У счётчиков и знаковой ошибки процент улучшения не определяем.
- JSON хранит отсутствующие значения как `null`; в числовых CSV-ячейках они пустые, причина записана отдельно. Нулями пропуски не заменяются. Все величины вычисляются до округления.
- PNG для слайдов: [существующий маршрут](existing_route_comparison.png), [восемь пар](scenario_grid_comparison.png); SVG доступны рядом для масштабирования. Скрипт Python воспроизводит CSV/JSON/README/SVG; PNG — экспорт этих SVG.
- [comparison.csv](comparison.csv) и [comparison.json](comparison.json) — обе таблицы и определения; [paired_scenarios.csv](paired_scenarios.csv) — результаты и разницы каждой из восьми пар.
- [energy_economics_handoff.json](energy_economics_handoff.json) — диагностические длины/времена и явный запрет трактовать их как сопоставление успешных доставок. `accepted_economics_route_metrics=null`: готовый файл подмены входов экономического калькулятора намеренно не формируется из неуспешных рейсов.
- Геометрическая длина — сумма расстояний соседних XYZ-точек; горизонтальная длина — сумма XY-шагов. Поперечное отклонение не является добавочным пробегом. Превышение горизонтальной длины над планом посчитано отдельно и имеет смысл только в пределах этой модели; цель не достигнута.
- Эти данные не содержат фактической мощности, тяги, температурного профиля АКБ или энергии. В модели нет вертикальной динамики, а 3D-длина не заменяет профиль набора высоты. Для оценки энергии нужны проверенные параметры аппарата и полный профиль полёта.
- По этим опытам не оценивается вероятность потери БАС; не делаются выводы об эксплуатационной безопасности, снижении аварийности или доказанной экономии заказчика.

## Дополнительная проверка веток

Проверена новая ветка `feature/ml-wind-forecast` на `d07225a`: её показатели Ridge/CatBoost относятся к офлайн-прогнозу ветра в м/с, а не к отклонению траектории в метрах. Полётные CSV и сводка энергетических траекторий там побайтово совпадают с использованными источниками. Метрики прогноза ветра не подставлялись вместо результатов полёта. Исторический `legacy` против режима вообще без коррекции также не выбран базой: он не оценивает дополнительную ценность поверх штатного бортового регулятора.

## Что отсутствует для полной таблицы одного эксперимента

Для пары 94,761 км: первичные XYZ/время/поперечные ошибки, необходимые для независимой проверки длины и расчёта MAE/максимума. Для восьми пар: полные траектории и точное модельное время. Для вывода об экономии доставки: сопоставимые успешные рейсы и энергетический профиль. Новые испытания должны сохранять все эти поля одновременно; результаты разных маршрутов не склеиваются.

## Воспроизведение сводки

Из корня проекта в CMD/PowerShell: `python -B scripts/summarize_simulation.py`. Требуется только стандартная библиотека. Источники и модель сохранены в `source/`, их SHA-256 и ссылки на исходный коммит — в [source_manifest.json](source_manifest.json). Исходные симуляции находятся в зафиксированной ветке; этот скрипт повторяет агрегацию, а не физический эксперимент.
'''
    text=text.replace('SOURCE_COMMIT',manifest['source_commit']).replace('ROUTE_TABLE',table(route_exp['metrics'])).replace('GRID_TABLE',table(grid_exp['metrics']))
    (out/'README.md').write_text(text,encoding='utf-8')
    return report


if __name__ == '__main__':
    report=generate()
    print('Saved comparison, paired results, handoff and two SVG charts to',OUT)
    for name,e in report['experiments'].items():
        print(name,':',e['paired_runs'],'pairs')
        print(table([r for r in e['metrics'] if r['metric'] in CORE]))