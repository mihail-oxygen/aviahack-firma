"""Render exact measured results and a cautious conclusion."""
import json
from pathlib import Path
root=Path('ml_wind/artifacts')
r=json.loads((root/'results.json').read_text(encoding='utf-8'));runtime=json.loads((root/'runtime.json').read_text(encoding='utf-8'))
lines=['# Результат ML-эксперимента','','Модель выбрана по validation 2024; test 2025 использован только для отчёта. Метрики — м/с, средние по U и V и трём горизонтам.','', '| Метод | MAE | RMSE | Инференс, мкс | Размер, байт | RSS после загрузки, МиБ |','| --- | ---: | ---: | ---: | ---: | ---: |']
for m,s in r['test'].items():
 b=runtime.get(m)
 lines.append(f"| {m} | {s['mae']:.4f} | {s['rmse']:.4f} | "+(f"{b['inference_us']:.1f} | {s['model_bytes']} | {b['rss_loaded_bytes']/1048576:.1f}" if b else '— | — | —')+' |')
lines+=['','## По горизонтам','','| Метод | Горизонт, ч | MAE | RMSE |','| --- | ---: | ---: | ---: |']
for m,s in r['test'].items():
 for h,v in s['by_horizon'].items():lines.append(f"| {m} | {h} | {v['mae']:.4f} | {v['rmse']:.4f} |")
best=r['selected_ml'];math=min(('persistence','ema','kalman'),key=lambda m:r['test'][m]['mae']);gain=100*(1-r['test'][best]['mae']/r['test'][math]['mae'])
lines+=['',f"Выбранная ML-модель: **{best}**. Лучшая математическая база на test: **{math}**. Изменение MAE относительно неё: **{gain:+.2f}%** (положительное означает уменьшение ошибки).",'', 'Этот результат относится к часовому прогнозу в том же регионе. Он не подтверждает уменьшение ошибки координат при минутной потере GNSS/связи. Перед применением требуется отдельный полётный эксперимент; действующие математические контуры и симулятор не изменены.','',f"Примеров: {r['rows']}. Параметры, обучение, потребление памяти процесса и источник сохранены в results.json; изолированный runtime — в runtime.json. RSS содержит интерпретатор и зависимости, а не только массив коэффициентов. По одной машине нельзя оценить производительность конкретного бортового компьютера.",'']
Path('ml_wind/RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
print(best,gain)
