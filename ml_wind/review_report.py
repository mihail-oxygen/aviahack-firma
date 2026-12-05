"""Render the review report from reproducible numerical artifacts."""
import json
from pathlib import Path

import numpy as np

from ml_wind.forecast import HORIZONS, METHODS
from ml_wind.review_experiment import OUTPUT


def main(output=OUTPUT):
    output = Path(output)
    result = json.loads((output/'results.json').read_text(encoding='utf-8'))
    flights = json.loads((output/'flights.json').read_text(encoding='utf-8'))
    runtime = json.loads((output/'runtime.json').read_text(encoding='utf-8'))
    lines = ['# Проверка прогноза ветра и навигационного контура', '',
        'Веса Copilot сохранены. Повторно оценены все 1 866 362 общих test-окна '
        'на восьми горизонтах; обучение и подбор по test не выполнялись. '
        'Сравнение полётов — отдельный программный эксперимент, не реальная точность БАС.', '',
        '## Выбор модели', '',
        f"Основной ML-метод интерфейса — **{result['selected_ml_on_validation']}**. "
        'Критерий зафиксирован до чтения test: равное среднее компонентных MAE по горизонтам validation. '
        f"Ridge: {result['validation_component_mae_mps']['ridge']:.9f} м/с; "
        f"CatBoost: {result['validation_component_mae_mps']['catboost']:.9f} м/с. "
        'Практически ничья; ресурсная стоимость дополнительно поддерживает выбор Ridge. '
        'CatBoost доступен явно как альтернативный метод. Автоматического переключателя по погоде нет.', '',
        '## Исправленные метрики', '',
        'У направления теперь общий знаменатель: фактическая скорость >0,1 м/с. '
        'Прогноз со скоростью ≤0,1 м/с не имеет направления и получает явно заданный '
        'штраф 180°; число таких прогнозов записано отдельно. Это консервативная штрафная '
        'метрика, а не физически наблюдённый угол штиля. Прежняя методика исключала '
        'такие прогнозы и сравнивала разные подмножества. Исторический вывод о лучшем '
        'направлении ML отозван. MAE/RMSE компонент от исправления не меняются.', '',
        '| Метод | MAE компонент, м/с | RMSE компонент, м/с | MAE модуля, м/с | Штрафная MAE направления, ° |',
        '|---|---:|---:|---:|---:|']
    for method in METHODS:
        values = list(result['metrics'][method]['all'].values())
        means = [np.mean([v[key] for v in values]) for key in (
            'vector_component_mae_mps', 'vector_component_rmse_mps',
            'speed_mae_mps', 'direction_circular_mae_deg')]
        lines.append(f'| {method} | '+ ' | '.join(f'{v:.4f}' for v in means)+' |')
    lines += ['', 'Это невзвешенное среднее восьми метрик горизонтов. '
        'На каждом горизонте число углов одинаково у всех моделей; на 400 с — 1 797 361. '
        'Полные значения и числа неопределённых прогнозных направлений: '
        '[metrics.csv](review_artifacts/metrics.csv).', '',
        '## Устойчивость и абсолютные скорости', '',
        'Парный moving-block bootstrap: 2000 повторов, seed=7, круговые блоки календарных '
        'дней длиной 1 и 4 дня, общий вес окон сохранён. Период содержит 30 дней с '
        'допустимыми окнами и один пустой календарный день. Ни отдельные окна, ни '
        'два полётных эпизода не объявляются независимыми испытаниями.', '',
        '| Разность MAE | Значение, м/с | 95% интервал, блок 1 день | 95% интервал, блок 4 дня |',
        '|---|---:|---:|---:|']
    for name, comparisons in result['paired_day_bootstrap'].items():
        a = comparisons['1']
        b = comparisons['4']
        fmt = lambda value: f'[{value[0]:.5f}; {value[1]:.5f}]'
        lines.append(f"| {name} | {a['difference_mps']:.5f} | {fmt(a['ci95_mps'])} | {fmt(b['ci95_mps'])} |")
    lines += ['', 'На этом периоде небольшой выигрыш CatBoost по test MAE сохраняется '
        'при обоих размерах блока. Это подтверждает отличие внутри данного ряда, '
        'но не переносимость на другую станцию и не основание заменить validation-выбор.', '',
        'Группы ниже определены по **текущему** наблюдению, без будущих целей. '
        'Показана компонентная MAE на 400 с; это диагностические группы, не правила выбора модели.', '',
        '| Скорость сейчас, м/с | Окон | Persistence | EMA | Калман | Ridge | CatBoost |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for group, label in [('lt2','[0;2)'), ('2to5','[2;5)'), ('5to10','[5;10)'), ('ge10','≥10')]:
        count = result['metrics']['ridge'][group]['400']['examples']
        values = [result['metrics'][m][group]['400']['vector_component_mae_mps'] for m in METHODS]
        lines.append(f'| {label} | {count} | '+' | '.join('—' if v is None else f'{v:.4f}' for v in values)+' |')
    lines += ['', '6020 перекрывающихся окон при 5–10 м/с не равны 6020 независимым '
        'ветровым событиям; 17 окон ≥10 м/с недостаточны для уверенного вывода. '
        'Ridge лучше CatBoost в группе 5–10 на 400 с; это результат среза test, '
        'а не обученное правило переключения. Разметка «резкое будущее изменение» '
        'из прежнего отчёта остаётся исключительно постфактум диагностикой.', '',
        '## Сравнение полётных отклонений', '',
        f"Выполнено **{flights['flight_count']} полётов**: 2 неперекрывающихся эпизода, "
        '2 маршрута (прямой и плавный излом), 2 условных поворота осей датчика (0°/90°), '
        '2 длительности одновременного отсутствия GNSS и сотовой связи (60/240 с), 6 методов. '
        'До разрыва сотовый сигнал снижается 15 с, планы передаются с задержкой. '
        'Эпизоды — первые допустимые по текущей скорости, разнесённые с предыдущими '
        'выбранными эпизодами минимум на сутки; будущая ошибка не участвует в выборе.', '',
        '| Эпизод | UTC начала | Скорость сейчас | Максимум следующих 400 с |',
        '|---|---|---:|---:|']
    for name in ('lt2', '5to10'):
        episode = result['flight_episodes'][name]
        lines.append(f"| {name} | {episode['origin_utc']} | {episode['current_speed_mps']:.2f} | {episode['future_max_speed_mps']:.2f} |")
    lines += ['', 'Один эпизод начинается при >5 м/с, но затем ветер ослабевает: '
        'будущее не отбиралось для искусственного преимущества прогноза. Поле ветра '
        'пространственно однородно; повороты осей — объявленная синтетическая проверка, '
        'а не привязка анемометра к Якутии. Истинный ветер/позиция нужны только среде. '
        'Адаптер получает только доставленные GNSS-пакеты ground−air до разрыва. '
        'Все методы имеют одинаковую предысторию и реализацию шума. Во время потери '
        'сигналов используется сохранённый план и прежняя инерциальная обратная связь.', '',
        '| Метод | MAE маршрута, м | RMSE, м | Средний максимум, м | Конечное отклонение, м | MAE координат без GNSS, м | Конечная ошибка координат без GNSS, м |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for method, row in flights['summary'].items():
        keys = ('mae_m','rmse_m','max_deviation_m','final_deviation_m','nav_mae_m','nav_final_m')
        lines.append(f'| {method} | '+' | '.join(f'{row[k]:.2f}' for k in keys)+' |')
    baseline = flights['summary']['autopilot']
    lines += ['', 'Ridge имеет наименьшую среднюю ошибку маршрута, но **EMA лучше '
        'по средней ошибке оценки координат** (41,86 м против 42,62 м Ridge). '
        'Следовательно, единого победителя по всем задачам нет; общий выигрыш '
        'компонентного прогноза не гарантирует лучшую навигацию в каждом случае.', '',
        '| Метод | MAE маршрута, эпизод lt2 | MAE маршрута, эпизод 5to10 | MAE координат, lt2 | MAE координат, 5to10 |',
        '|---|---:|---:|---:|---:|']
    for method in flights['summary']:
        values = [np.mean([row[key] for row in flights['rows']
            if row['method']==method and row['episode']==episode])
            for key, episode in [('mae_m','lt2'), ('mae_m','5to10'),
                                 ('nav_mae_m','lt2'), ('nav_mae_m','5to10')]]
        lines.append(f'| {method} | '+' | '.join(f'{v:.2f}' for v in values)+' |')
    for method in ('ridge', 'catboost'):
        row = flights['summary'][method]
        route_change = 100*(row['mae_m']/baseline['mae_m']-1)
        nav_change = 100*(row['nav_mae_m']/baseline['nav_mae_m']-1)
        lines += ['', f'{method}: изменение средней MAE маршрута относительно автопилота '
            f'{route_change:+.1f}%; ошибки оценки координат {nav_change:+.1f}% '
            '(отрицательное число — улучшение). Это вывод по двум диагностическим эпизодам.']
    lines += ['', 'Метрики — равное среднее метрик отдельных полётов. Отклонение — '
        'кратчайшее расстояние до полилинии, а не расстояние до условной временной точки. '
        'Конечное отклонение измеряется через 25 с после восстановления сигналов; '
        'это не проверка достижения цели. Ошибки координат считаются только без GNSS, '
        'включая последний отсчёт перед его восстановлением. Все случаи, максимумы, '
        'время и RSS: [flights.csv](review_artifacts/flights.csv), [JSON](review_artifacts/flights.json).', '',
        '![Сравнение прогноза и навигационной ошибки](review_artifacts/comparison.png)', '',
        '## Стоимость автономного прогноза', '',
        'Свежий процесс для каждого метода, 50 прогревов, 1000 измерений. Полный вызов '
        'включает признаки ML и восемь горизонтов; математическим методам признаки не '
        'строятся. EMA/Калман пересчитывают 60 наблюдений, потоковая версия была бы дешевле. '
        'RSS — весь процесс с зависимостями, не только прибавка от файла весов.', '',
        '| Метод | Median / p95, мкс | CPU, мкс/прогноз | Полный RSS после загрузки, МиБ | Файл, байт | Загрузка с импортами, с |',
        '|---|---:|---:|---:|---:|---:|']
    for method, row in runtime.items():
        lines.append(f"| {method} | {row['inference_median_us']:.1f} / {row['inference_p95_us']:.1f} | "
            f"{row['cpu_us_per_prediction']:.1f} | {row['loaded_process_rss_bytes']/2**20:.1f} | "
            f"{row['model_file_bytes']} | {row['load_with_imports_s']:.3f} |")
    lines += ['', 'Энергия не измерена: CPU-время и задержка не являются энергопотреблением. '
        'Нужны измерения дополнительной электрической мощности на целевой плате; '
        'тогда E=∫Pdt. Эти числа относятся к текущему Windows/Python CPU, не к автопилоту БАС.', '',
        '## Интерфейс и ограничения', '',
        '```python', 'from ml_wind.forecast import WindForecaster',
        'model = WindForecaster("selected")  # Ridge по validation',
        'plan = model.predict(history)      # shape (60, 2), последовательные секунды, оси датчика',
        'vector, sigma = plan.at(120)       # горизонты 0..400 с', '```', '',
        '`SimulationForecastAdapter` — необязательный hook `wind_predictor` существующего '
        '`CellularSimulation`; без него прежние режимы и визуализация работают как раньше. '
        'Добавленные методы не заменяют матмодели симулятора: в парном эксперименте '
        'все пять прогнозов проходят один и тот же прежний контур. Нет GPS, координат '
        'или истории будущего в аргументах ML. При разрыве истории прогноз заменяется '
        'явным fallback; исходная история не склеивается через пропуски.', '',
        'Значение sigma — RMSE validation для горизонта, не доверительный интервал и '
        'не паспортная точность. Между горизонтами интерполируются прогнозы, а не реальные '
        'наблюдения. Интерфейс запрещает горизонт >400 с. Старый симулятор составляет '
        'расписание до 420 с: адаптер после 400 удерживает последний прогноз и увеличивает '
        'неопределённость; в этих полётах это продолжение не используется.', '',
        'Упрощённая ИНС по-прежнему интегрирует известную воздушную скорость и оценку '
        'ветра с постоянным смещением скорости; это не реалистичная модель IMU. '
        'Скорость 20 м/с, шум ветрового измерения 0,3 м/с, GNSS 0,8 м, INS bias '
        '(0,03; −0,02) м/с и пределы управления — допущения симуляции, '
        'не характеристики TFM-15-8E/T-300-8E. Прогноз не создаёт независимую '
        'навигационную наблюдаемость и не гарантирует устранение дрейфа.', '',
        'Данные одной установки, неизвестные координаты/высота/ориентация, конфликтующие '
        'дубли и экстремумы сохраняют прежние ограничения. Публичный pipeline '
        'импорта выбирает первую строку повторной временной метки; это правило, '
        'а не доказательство правильности значения. Лицензия источника CC BY 4.0, '
        'Koji Ito, Turbulence Dataset, DOI 10.5281/zenodo.17988010. '
        'Сохранённые короткие эпизоды — извлечения наблюдений с указанными UTC, '
        'не интерполяция и не дополнительные обучающие данные.', '',
        '## Воспроизведение', '', '```powershell',
        'python -B -m ml_wind.review_experiment --data-dir <папка_шардов_1Гц>',
        'python -B -m ml_wind.review_flights',
        'python -B -m ml_wind.runtime_benchmark',
        'python -B -m ml_wind.review_report',
        'python -B -m unittest discover -v', '```', '',
        'Для нового полного запуска полётов удалите только `review_artifacts/flight_progress.json`; '
        'он используется для возобновления. Веса и исходные test-данные менять не нужно. '
        'Проверяются SHA-256 манифеста и всех используемых шардов. Исторический отчёт '
        '[EXPANDED_HORIZON_RESULTS.md](EXPANDED_HORIZON_RESULTS.md) сохранён как протокол '
        'обучения; текущие исправленные выводы находятся здесь.', '']
    target = Path(__file__).with_name('REVIEW_RESULTS.md')
    target.write_text('\n'.join(lines), encoding='utf-8')
    plot(result, flights, output)
    print(target)


def plot(result, flights, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for method in METHODS:
        values = [result['metrics'][method]['all'][str(h)]['vector_component_mae_mps'] for h in HORIZONS]
        axes[0].plot(HORIZONS, values, marker='o', label=method)
    axes[0].set(xscale='log', xlabel='Forecast horizon, s', ylabel='Component MAE, m/s',
                title='Full chronological test: wind')
    axes[0].legend(fontsize=8)
    labels = list(flights['summary'])
    values = [flights['summary'][m]['nav_mae_m'] for m in labels]
    axes[1].bar(labels, values, color=['#888888']+['#5681b8']*3+['#df8d26', '#4b9b75'])
    axes[1].set(ylabel='Position estimate MAE during GNSS loss, m',
                title='96 paired flights; two diagnostic episodes')
    axes[1].tick_params(axis='x', labelrotation=25)
    for axis in axes:
        axis.grid(axis='y', alpha=.2)
    fig.savefig(output/'comparison.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
