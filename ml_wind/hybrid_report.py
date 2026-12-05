"""Report validation-selected control/navigation pairing without test retuning."""
import json
from pathlib import Path
import numpy as np
from ml_wind.hybrid_experiment import OUTPUT, CONFIGS, selection_scores


def main(output=OUTPUT):
    output = Path(output)
    result = json.loads((output/'results.json').read_text(encoding='utf-8'))
    runtime = json.loads((output/'runtime.json').read_text(encoding='utf-8'))
    episodes = json.loads((output/'episodes.json').read_text(encoding='utf-8'))
    selected = result['selection']['selected']
    test = result['summary']['test']
    scores = result['test_scores_for_reporting_only']
    best_test = min(scores, key=scores.get)
    lines = ['# Проверка отдельных и совместных прогнозных контуров', '',
        f"Выполнено {result['flight_count']} парных программных полётов. "
        f'По заранее заданному критерию validation выбран **{selected}**. '
        f'На последующей проверке минимальный описательный test-score у **{best_test}**. '
        'Test не изменяет сделанный выбор; основной режим приложения автоматически не переключался.', '',
        '## Что проверялось', '',
        'Обозначение `A+B`: A прогнозирует ветер для коррекций, B — для инерциальной '
        'оценки положения. Без `+` одна модель используется в обоих контурах. '
        'EMA здесь прогнозирует ветер, а не измеряет координаты. Отдельный прогноз '
        'в навигации заменяет только прежний поперечный ветровой prior; модель ИНС '
        'и продольная оценка ветра сохранены.', '',
        'Сравнивались autopilot, persistence, EMA, Калман, Ridge, CatBoost, Ridge+EMA '
        'и EMA+Ridge. Это поиск среди восьми заранее заданных вариантов, '
        'не доказательство глобально оптимальной архитектуры.', '',
        'На каждом из трёх validation- и трёх test-эпизодов: два маршрута '
        '(прямой/излом), поворот осей 0°/90°, одновременная потеря GNSS/связи '
        '60/240 с, одинаковые измерения и seed=7. Получается 24 условия на метод '
        'в каждом разделе, 48 полётов на метод всего.', '',
        'Эпизоды: первые допустимые после 20%, 50%, 70% календарного диапазона раздела; '
        'для третьего предпочитается текущая скорость [5,10) м/с. Отбор использует '
        'только время, текущую скорость и наличие полного непрерывного окна, '
        'не будущую силу ветра и не ошибку модели. Эпизоды разнесены минимум на сутки. '
        'Test-эпизоды не совпадают с двумя пилотными эпизодами прежнего отчёта.', '',
        '| Раздел | UTC origin | Текущая скорость, м/с |', '|---|---|---:|']
    for split, entries in episodes.items():
        for entry in entries:
            lines.append(f"| {split} | {entry['origin_utc']} | {entry['speed_at_origin_mps']:.2f} |")
    lines += ['', '## Критерий выбора', '',
        '`score = mean_cases(0.5 × route_MAE / max(1m, baseline_route_MAE) '
        '+ 0.5 × nav_MAE / max(1m, baseline_nav_MAE))`.', '',
        'Чем ниже score, тем лучше. Порог 1 м защищает от деления на почти нулевую '
        'ошибку спокойного автопилота. Равный вес двух задач выбран до полётов; '
        'это инженерное предпочтение, а не физическая константа. Среди вариантов '
        'в пределах 1% от лучшего validation-score выбирается меньшая измеренная '
        'медиана времени прогноза; далее полный RSS и score. Стоимость измерена '
        'до оценки validation. Решение сохранено в selection.json до первого test-полёта.', '',
        '| Вариант | Validation-score | Test-score (проверка) |', '|---|---:|---:|']
    for method in CONFIGS:
        mark = ' **выбран**' if method == selected else ''
        lines.append(f"| {method}{mark} | {result['selection']['scores'][method]:.4f} | {scores[method]:.4f} |")
    lines += ['', 'Близкие по validation точности варианты: '+', '.join(result['selection']['within_one_percent'])+'.', '',
              '## Ошибки на test', '',
        '| Вариант | MAE маршрута, м | RMSE, м | Средний максимум, м | Конечное отклонение, м | MAE координат, м | RMSE координат, м | Конечная ошибка координат, м |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for method, row in test.items():
        fields = ('mae_m','rmse_m','max_deviation_m','final_deviation_m','nav_mae_m','nav_rmse_m','nav_final_m')
        lines.append(f'| {method} | '+' | '.join(f'{row[k]:.2f}' for k in fields)+' |')
    lines += ['', 'Отклонение — расстояние до полилинии, среднее по всему полёту. '
        'Ошибка координат — расстояние между инерциальной оценкой и истиной, '
        'только во время отсутствия GNSS. Максимумы в таблице усреднены по полётам; '
        'отдельные реальные максимумы симуляции находятся в CSV. Конечное отклонение '
        'измерено через 25 с после восстановления сигналов, а конечная ошибка '
        'координат — на последнем отсчёте без GNSS. Это не проверка достижения цели.', '',
        '| Вариант | Test-эпизод 0: маршрут / навигация, м | Эпизод 1 | Эпизод 2 |',
        '|---|---:|---:|---:|']
    for method in CONFIGS:
        cells=[]
        for index in range(3):
            subset=[r for r in result['rows'] if r['method']==method and r['episode']==f'test_{index}']
            cells.append(f"{np.mean([r['mae_m'] for r in subset]):.2f} / {np.mean([r['nav_mae_m'] for r in subset]):.2f}")
        lines.append(f'| {method} | '+' | '.join(cells)+' |')
    lines += ['', '![Точность вариантов](hybrid_artifacts/comparison.png)', '',
        '## Вычислительная стоимость', '',
        'Каждый вариант замерен в свежем Python-процессе: 50 прогревов, 1000 '
        'вызовов для median/p95, CPU-время усредняется минимум за 0,5 с. Вызов '
        'содержит признаки и прогноз всех восьми горизонтов. Для гибрида это '
        'два последовательных прогноза из одной истории. RSS включает зависимости. '
        'Для autopilot дополнительного прогноза нет; это не нулевая стоимость автопилота.', '',
        '| Вариант | Median / p95, мкс | CPU, мкс/вызов | RSS, МиБ | Веса, байт |',
        '|---|---:|---:|---:|---:|---:|']
    for method, cost in runtime.items():
        if method=='autopilot':
            lines.append('| autopilot | — | — | — | — |')
            continue
        lines.append(f"| {method} | {cost['inference_median_us']:.1f} / {cost['inference_p95_us']:.1f} | "
            f"{cost['cpu_us_per_prediction']:.1f} | {cost['loaded_process_rss_bytes']/2**20:.1f} | {cost['model_file_bytes']} |")
    lines += ['', 'Это стоимость данной реализации на CPU Windows/Python. EMA/Калман '
        'пересчитывают всю историю; потоковая реализация могла бы быть дешевле. '
        'Время всей симуляции, время подготовки расписаний и CPU каждого полёта '
        'также записаны в flights.csv, но не равны времени автономного прогноза. '
        'Электрическая энергия не измерена; требуется измерение мощности целевой платы.', '',
        '## Проверка переноса и вывод', '']
    if selected == best_test:
        lines += [f'Выбранный по validation {selected} сохранил минимальный test-score '
                  'на этих трёх новых полётных эпизодах.']
    else:
        lines += [f'На новых эпизодах лучший описательный score у {best_test}, '
                  f'а выбранный по validation {selected} не сохранил первое место. '
                  'Это ограничение переноса; менять выбор по этому test нельзя.']
    for hybrid in ('ridge+ema','ema+ridge'):
        row=test[hybrid]
        ref=test['ridge']
        lines += ['', f'{hybrid} относительно Ridge на test: изменение MAE маршрута '
            f"{100*(row['mae_m']/ref['mae_m']-1):+.1f}%, MAE координат "
            f"{100*(row['nav_mae_m']/ref['nav_mae_m']-1):+.1f}%. Отрицательное число — улучшение."]
    hybrid, ema = test['ridge+ema'], test['ema']
    lines += ['', f"Ridge+EMA против одной EMA на test: MAE маршрута меньше на "
        f"{ema['mae_m']-hybrid['mae_m']:.3f} м "
        f"({100*(1-hybrid['mae_m']/ema['mae_m']):.2f}%), "
        f"изменение MAE координат {hybrid['nav_mae_m']-ema['nav_mae_m']:+.6f} м. "
        f"Медиана прогноза больше в {runtime['ridge+ema']['inference_median_us']/runtime['ema']['inference_median_us']:.2f} раза. "
        'Малый выигрыш на трёх эпизодах не доказывает полезность дополнительной '
        'модели в общем случае. Рабочий выбор Ridge по validation сохраняется '
        'как кандидат; устойчивый универсальный победитель не установлен. '
        'EMA остаётся обоснованным простым альтернативным профилем; '
        'автоматический погодный переключатель по этому исследованию не обучается.']
    lines += ['', 'Три ветровых эпизода на раздел дают только предварительную оценку. '
        'Вариации маршрута, поворота осей и продолжительности разрыва не являются '
        'независимыми погодными событиями; доверительные интервалы по 24 полётам '
        'как независимым наблюдениям не рассчитываются. Общий метеорологический '
        'test ранее использовался для сравнения прогнозов; это новые полётные '
        'эпизоды, а не полностью новый внешний датасет.', '',
        'Исходный validation ранее использовался для гиперпараметров и оценки '
        'неопределённости прогнозов; выбор сочетания контуров использует этот же '
        'раздел. Повторный выбор на нём может переобучать инженерные решения. '
        'Проверен один seed шумов; устойчивость к другому качеству датчиков '
        'и множеству реализаций погрешностей здесь не установлена.', '',
        'Все измерения до разрыва доступны обоим адаптерам одинаково. Расписания '
        'заморожены до потери связи; при отсутствии GNSS ни один адаптер не '
        'получает истинную позицию/скорость или фактическое отклонение. Контроллер '
        'использует собственную оценку. Обратная связь по этой оценке связывает '
        'задачи: отдельные лучшие прогнозы не обязаны давать лучший общий контур.', '',
        'Условия прежние: однородный в пространстве секундный ряд с линейной '
        'интерполяцией только для шага физики; условная ориентация датчика; '
        'скорость 20 м/с, шум ветрового измерения 0,3 м/с, GNSS 0,8 м, INS bias '
        '(0,03; −0,02) м/с. Это допущения, не характеристики TFM-15-8E/T-300-8E. '
        'ИНС интегрирует известную воздушную скорость и оценку ветра; '
        'реалистичная модель IMU и независимая навигационная наблюдаемость отсутствуют. '
        'Источник одной установки с неизвестными высотой/координатами/азимутом '
        'и конфликтующими дублями сохраняет прежние ограничения. Источник: '
        'Koji Ito, Turbulence Dataset, DOI 10.5281/zenodo.17988010, CC BY 4.0.', '',
        'Веса не переобучались. Прежняя визуализация и режим без отдельного '
        'navigation_predictor сохранены. По результату эксперимента основной '
        'режим приложения пока не заменяется автоматически.', '',
        '## Воспроизведение', '', '```powershell',
        'python -B -m ml_wind.hybrid_experiment --data-dir <папка_шардов_1Гц>',
        'python -B -m ml_wind.hybrid_report',
        'python -B -m unittest discover -q', '```', '',
        'Протокол и хеши моделей — [protocol.json](hybrid_artifacts/protocol.json); '
        'эпизоды, UTC и их хеши — [episodes.json](hybrid_artifacts/episodes.json); '
        'зафиксированный выбор — [selection.json](hybrid_artifacts/selection.json); '
        'все полёты — [flights.csv](hybrid_artifacts/flights.csv), '
        '[результаты](hybrid_artifacts/results.json), '
        '[стоимость](hybrid_artifacts/runtime.json). Возобновление использует '
        '`progress.json`; для полного нового запуска используйте отдельную '
        'папку --output-dir и соответствующий вызов генератора отчёта.', '']
    Path(__file__).with_name('HYBRID_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    names=list(CONFIGS)
    colors=['#dd8b25' if n==selected else '#527fa9' for n in names]
    for axis,metric,title in zip(axes,('mae_m','nav_mae_m'),('Route deviation','Position estimate during GNSS loss')):
        axis.bar(names,[test[n][metric] for n in names],color=colors)
        axis.tick_params(axis='x',labelrotation=50)
        axis.set(title=title,ylabel='MAE, m')
        axis.grid(axis='y',alpha=.2)
    fig.suptitle('Test: 3 weather episodes; 24 paired conditions per candidate')
    fig.savefig(output/'comparison.png',dpi=150)
    plt.close(fig)
    print(f'Validation selected {selected}; descriptive test leader {best_test}')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=OUTPUT)
    main(parser.parse_args().output_dir)
