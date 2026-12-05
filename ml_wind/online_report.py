"""Render the online-selection flight experiment without changing its decision."""
import json
from pathlib import Path
import numpy as np
from ml_wind.forecast import HORIZONS
from ml_wind.online_experiment import OUTPUT


def main(output=OUTPUT):
    output=Path(output)
    result=json.loads((output/'results.json').read_text(encoding='utf-8'))
    cost=json.loads((output/'runtime.json').read_text(encoding='utf-8'))
    episodes=json.loads((output/'episodes.json').read_text(encoding='utf-8'))
    selected=result['selection']['policy']
    test=result['summary']['test']
    lines=['# Фоновая EMA и автоматический выбор Ridge/EMA', '',
        f"Выполнено {result['flight_count']} полётов. По validation выбрана политика "
        f"**{selected}**, относительное преимущество для переключения "
        f"{result['selection']['margin']*100:.0f}%. "
        f"Заранее заданный порог внедрения по умолчанию: **{'выполнен' if result['promotion_gate_passed'] else 'не выполнен'}**. "
        'В приложении основной профиль Ridge сохраняется; Auto и Shadow доступны отдельно.', '',
        '## Реализованный механизм', '',
        '- Ridge и EMA получают одинаковые доставленные GNSS-наблюдения ветра. '
        'После 60 последовательных секунд оба прогноза выпускаются каждые 10 с.',
        '- Ошибка оценивается только по наступившему целевому моменту и реально '
        'полученному измерению. Прогноз, чей целевой момент уже наступил к моменту '
        'его вычисления после задержки телеметрии, не регистрируется для оценки. '
        'Пропущенные цели не заменяются интерполяцией.',
        '- Для каждого горизонта отдельно хранится до 20 последних парных '
        'компонентных MAE. Нельзя переносить победу на 1 с на горизонт 240 с.',
        '- Нужны минимум три оценённых пары, преимущество больше 0,02 м/с и '
        'больше выбранного относительного порога, три последовательных подтверждения '
        'и не менее 60 с после предыдущего переключения этого горизонта.',
        '- Изначально везде Ridge. При недостатке зрелых прогнозов он остаётся '
        'активным; в этом опыте для 400 с до разрыва ещё нет зрелой истории.',
        '- При подготовке плана выбор и прогноз копируются. Между контрольными '
        'горизонтами интерполируются выбранные прогнозные значения, как в прежнем '
        'адаптере. Это один управляющий контур, не две противоречащие команды.',
        '- При потере GNSS оценки ошибок и переключения останавливаются, включая '
        'поздно пришедшие пакеты. Борт использует загруженный план. После восстановления '
        'GNSS разрыв последовательности очищает устаревшие оценки и история собирается заново.',
        '- В Shadow расчёты и оценки выполняются, но план всегда остаётся Ridge. '
        'Это контроль отсутствия влияния фоновых вычислений на физику.', '',
        '## Эксперимент', '',
        '216 полётов: validation — три эпизода × два маршрута × два поворота осей '
        '× два разрыва × пять вариантов; test — те же размеры, четыре варианта. '
        'Каждый полёт начинается с 360 с связи/GNSS, затем сигнал сотовой сети '
        'плавно снижается последние 15 с перед одновременным разрывом на 60/240 с. '
        'После восстановления наблюдаем ещё 25 с. Все методы имеют одинаковую '
        'предысторию, шум и seed=7. Длинный участок нужен для оценки дальних прогнозов.', '',
        'Модели не переобучались. Эпизоды новые для полётных сравнений: первые '
        'допустимые после 35%, 65%, 90% календарного диапазона раздела; третий '
        'предпочитает текущую скорость [5,10) м/с. Используется 60 с истории '
        'и 625 с непрерывного будущего только для среды. Истина не поступает в selector.', '',
        '| Раздел | UTC origin | Начальная скорость, м/с |', '|---|---|---:|']
    for split,entries in episodes.items():
        for entry in entries:
            lines.append(f"| {split} | {entry['origin_utc']} | {entry['speed_at_origin_mps']:.2f} |")
    lines += ['', '## Зафиксированное правило выбора', '',
        'Два кандидата отличаются относительным порогом 10%/20%; остальные '
        'настройки одинаковы и заданы до опыта. Выбирается минимальный validation-score: '
        'равное среднее отношений маршрутной и навигационной MAE к парному Ridge '
        '(знаменатели ограничены снизу 1 м). При точной ничьей — больший порог. '
        'Файл selection.json сохраняется до первого test-полёта и после test не меняется.', '',
        'Порог внедрения тоже задан до опыта: на каждом разделе нужно минимум '
        '2% улучшения score относительно лучшего из фиксированных Ridge/EMA и '
        'не больше 5% ухудшения среднего максимума ошибки координат. Это '
        'инженерный критерий, не доказательство статистической значимости.', '',
        '| Вариант | Validation-score | Test-score |', '|---|---:|---:|']
    for name in ('ridge','ema','shadow','auto10','auto20'):
        val=result['scores']['validation'].get(name)
        tst=result['scores']['test'].get(name)
        lines.append(f"| {name}{' (выбран)' if name==selected else ''} | "
                     f"{'—' if val is None else f'{val:.4f}'} | {'—' if tst is None else f'{tst:.4f}'} |")
    lines += ['', '## Ошибки на test', '',
        '| Вариант | MAE маршрута, м | RMSE, м | Средний максимум маршрута, м | Конечное отклонение, м | MAE координат без GNSS, м | Конечная ошибка координат, м |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,row in test.items():
        fields=('mae_m','rmse_m','max_deviation_m','final_deviation_m','nav_mae_m','nav_final_m')
        lines.append(f'| {name} | '+' | '.join(f'{row[k]:.2f}' for k in fields)+' |')
    auto=test[selected]; ridge=test['ridge']
    lines += ['', f"На test Auto относительно Ridge: MAE маршрута "
        f"{100*(auto['mae_m']/ridge['mae_m']-1):+.2f}%, MAE координат "
        f"{100*(auto['nav_mae_m']/ridge['nav_mae_m']-1):+.2f}%. "
        'Условие перевода в основной режим не выполнено. Улучшение по прошлым '
        'прогнозным ошибкам не обеспечило улучшения следующих полётов. '
        'Auto сохраняется как экспериментальная опция; Shadow полезен для '
        'проверки прогнозов без изменения управления. Подгонки порогов по этому test не было.']
    lines += ['', 'MAE маршрута усредняется за весь полёт, включая 360 с доступных '
        'сигналов. Поэтому отдельно приводим MAE только во время двойной потери:', '',
        '| Вариант | MAE маршрута без сигналов, м | Средний максимум ошибки координат, м |',
        '|---|---:|---:|']
    for name,row in test.items():
        lines.append(f"| {name} | {row['outage_mae_m']:.2f} | {row['nav_max_m']:.2f} |")
    lines += ['', 'Конечное отклонение — через 25 с после восстановления сигналов, '
        'не факт достижения цели. Конечная ошибка координат — последний отсчёт '
        'без GNSS. Максимумы в таблицах усреднены по полётам; все отдельные '
        'максимумы и RMSE находятся в CSV.', '',
        '## Действительно ли происходили переключения', '',
        '| Вариант | Среднее переключений / полёт test | Среднее зрелых пар | Среднее дополнительных вычислений за полёт, мс |',
        '|---|---:|---:|---:|']
    for name in ('shadow',selected):
        rows=[r for r in result['rows'] if r['split']=='test' and r['method']==name]
        lines.append(f"| {name} | {np.mean([r['switches'] for r in rows]):.2f} | "
            f"{np.mean([r['mature_pairs'] for r in rows]):.1f} | {1000*np.mean([r['online_compute_s'] for r in rows]):.2f} |")
    rows=[r for r in result['rows'] if r['split']=='test' and r['method']==selected]
    lines += ['', 'Выбор в последнем подготовленном плане перед потерей сигналов:', '',
              '| Горизонт, с | Полётов с Ridge | Полётов с EMA |', '|---:|---:|---:|']
    for i,h in enumerate(HORIZONS):
        names=[r['uploaded_choices'][i] for r in rows if r.get('uploaded_choices')]
        lines.append(f"| {h} | {names.count('ridge')} | {names.count('ema')} |")
    lines += ['', 'Повторы маршрутов и поворотов не являются независимыми погодными '
        'событиями. Журналы переключений сохраняют момент решения, наблюдения, '
        'origin оценённого прогноза и его целевую метку. Они позволяют проверить '
        'причинность выбора; выбор после фактического разрыва GNSS запрещён.', '',
        '## Стоимость', '',
        '| Метод | Подготовка снимка median/p95, мкс | Полный RSS, МиБ | Веса, байт |',
        '|---|---:|---:|---:|']
    for name,row in cost.items():
        lines.append(f"| {name} | {row['inference_median_us']:.1f} / {row['inference_p95_us']:.1f} | "
            f"{row['loaded_process_rss_bytes']/2**20:.1f} | {row['model_file_bytes']} |")
    lines += ['', 'Свежие процессы, 50 прогревов, 1000 вызовов. Это получение '
        'снимка из 60 наблюдений на восемь горизонтов. Для Auto/Shadow включает '
        'оба прогноза, но не потоковую оценку зрелых целей. Последняя отдельно '
        'учтена в online_compute_s каждого полёта (включая инициализацию предыстории); '
        'подготовка/интерполяция расписания учтена в prediction_compute_s. '
        'Электрическая энергия не измерена.', '',
        '![Результат автоматического выбора](online_artifacts/comparison.png)', '',
        '## Ограничения и запуск', '',
        'Три validation- и три test-эпизода одной установки не дают универсальной '
        'гарантии преимущества. Разделы ранее использовались для метеопрогнозных '
        'сравнений; это новые полётные эпизоды, не внешний независимый датасет. '
        'Параметры шума и ИНС те же условные: 0,3 м/с для оценки ветра, GNSS 0,8 м, '
        'INS bias (0,03; −0,02) м/с, известная воздушная скорость 20 м/с. '
        'Это не характеристики реальных БАС. Оси датчика условно повёрнуты '
        'на 0°/90°, пространственное поле однородно; интерполяция 1 Гц используется '
        'только средой физики. Источник: Koji Ito, Turbulence Dataset, '
        'DOI 10.5281/zenodo.17988010, CC BY 4.0; неизвестные ориентация/высота '
        'и конфликтующие исходные дубли остаются ограничениями.', '',
        'В форме запуска доступны «Авто Ridge/EMA — эксперимент» и '
        '«Ridge + фоновая EMA — диагностика». Команды: `app.py --profile auto` '
        'или `app.py --profile shadow`. На карте АВТО R/E означает разные '
        'выбранные модели на разных горизонтах; это один план. '
        'Старые Ridge и EMA сохраняются; default — Ridge.', '',
        '```powershell',
        'python -B -m ml_wind.online_experiment --data-dir <папка_шардов_1Гц>',
        'python -B -m ml_wind.online_report',
        'python -B -m unittest discover -q', '```', '',
        'Полный протокол и хеши: [protocol.json](online_artifacts/protocol.json); '
        'эпизоды: [episodes.json](online_artifacts/episodes.json); '
        'выбор до test: [selection.json](online_artifacts/selection.json); '
        'все полёты и switch_log: [results.json](online_artifacts/results.json), '
        '[flights.csv](online_artifacts/flights.csv); '
        'стоимость: [runtime.json](online_artifacts/runtime.json). '
        'Прерванный предварительный запуск с прежним учётом времени не смешивался '
        'с итоговым протоколом v2; итоговые полёты выполнены заново.', '']
    Path(__file__).with_name('ONLINE_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=list(test)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for axis,metric,title in zip(axes,('outage_mae_m','nav_mae_m'),
        ('Route deviation during dual signal loss','Position estimate during GNSS loss')):
        axis.bar(names,[test[n][metric] for n in names],color=['#df8a25' if n==selected else '#527fa9' for n in names])
        axis.set(title=title,ylabel='MAE, m');axis.grid(axis='y',alpha=.2)
    fig.savefig(output/'comparison.png',dpi=150);plt.close(fig)
    print('Selected',selected,'promotion gate',result['promotion_gate_passed'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,default=OUTPUT)
    main(p.parse_args().output_dir)
